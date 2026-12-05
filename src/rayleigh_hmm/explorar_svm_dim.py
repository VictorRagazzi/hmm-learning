"""Exploratorio: SVM linear com transformacoes de dimensionalidade por janela (LOSO).

Para cada paciente retirado (h) em validacao leave-one-subject-out (11 folds),
usa-se APENAS os outros 10 pacientes (T) para:
  1. Extrair vetores causais de alta dimensionalidade por janela (delay embedding
     + estatisticas locais/acumuladas de Rayleigh + coerencia de fase + log N);
  2. Ajustar a padronizacao e cada transformacao de dimensionalidade:
       - Embedding (Random Fourier Features, 14D -> 64D, nao linear)
       - PCA linear (projecao nos componentes que explicam >= 95% da variancia)
       - Kernel PCA (PCA nao linear com kernel RBF via Nystrom, 32 componentes)
       - Linear direto (referencia: SVM linear direto nas 14 features janeladas)
  3. Treinar um SVM linear basico (L2 + squared hinge loss, pesos balanceados)
     separando alvos com estimulo (30-70 dB, freqEstim 81-95 Hz) de alvos ESP;
  4. Fazer grid search do protocolo de deteccao (tamanho de janela M, C do SVM,
     limiar de score e regra de parada sequencial) maximizando a deteccao nos
     alvos de treino sujeita ao teto de FP lateral = FP do Rayleigh bruto de
     referencia (alfa=0,05, M=10, 3 consecutivas) no treino do fold.
  5. Aplicar a configuracao escolhida ao paciente held-out h, sem vazamento.

Compara com o Rayleigh bruto de referencia (M=10, alfa=0,05, 3 consecutivas) e
com o Rayleigh bruto otimizado na mesma grade de janelas M e regras (LOSO).

Saidas: results/rayleigh_hmm/exploratorio_svm_dim/{resultados.json,tabelas.md}
Execucao: .venv/bin/python src/rayleigh_hmm/explorar_svm_dim.py
"""

import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np
from scipy import linalg, optimize

# Garante import local independente do diretorio de chamada
DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
if DIR_ATUAL not in sys.path:
    sys.path.insert(0, DIR_ATUAL)

import dados
import experimento as ex

# ============================================================
# Configuracao
# ============================================================
PASTA_SAIDA = os.path.join(ex.PASTA_RESULTADOS, "exploratorio_svm_dim")
N_PROCESSOS = min(6, os.cpu_count() or 1)
SEMENTE = 42

# Grade de protocolo de deteccao
GRADE_JANELAS = [5, 10, 15]  # tamanho da janela M em epocas (segundos)
TEMPO_MINIMO_S = 30  # nenhuma regra dispara antes de 30 s (igual ao oficial)
ORDEM_ATRASO = 3  # delay embedding causal (passos t, t-1, t-2)

# Grade do SVM e transformacoes
GRADE_C = [0.01, 0.1, 1.0, 10.0]
N_LIMIARES = 25
DIM_RFF = 64  # dimensao do Embedding (Random Fourier Features)
VAR_PCA = 0.95  # fracao minima de variancia explicada na PCA linear
N_MARCOS_KPCA = 400  # marcos estratificados (200 pos + 200 neg) para Kernel PCA
DIM_KPCA = 32  # componentes principais nao lineares (Kernel PCA)

INTENSIDADES = ["30dB", "40dB", "50dB", "60dB", "70dB"]
METODOS_SVM = ["SVM-Embedding", "SVM-PCA", "SVM-KernelPCA", "SVM-Janelado"]
TODOS_METODOS = METODOS_SVM + ["Rayleigh-otimizado-M", "Rayleigh-referencia"]

# Estado global somente-leitura compartilhado via fork
COEF_BRUTOS = None
DADOS_POR_M = None


# ============================================================
# 1) Carregamento e extracao de features causais por janela
# ============================================================
def carregar_todos_coeficientes():
    """Carrega coeficientes FFT do sinal oficial (FC, sem rejeicao) uma unica vez."""
    arquivos = []
    for caminho, participante, condicao in dados.listar_arquivos(ex.PASTA_DADOS):
        d = dados.carregar_coeficientes(caminho, **ex.SINAL)
        arquivos.append(
            {
                "participante": participante,
                "condicao": condicao,
                "fs": d["fs"],
                "n_epocas": d["n_epocas"],
                "duracao_epoca_s": d["duracao_epoca_s"],
                "freq_estim": d["freq_estim"],
                "bins_m": d["bins_m"],
                "coef_alvo": d["coef_alvo"],
                "coef_lateral": d["coef_lateral"],
                "epoca_valida": d["epoca_valida"],
            }
        )
    return arquivos


def extrair_features_bloco(coef_janelas, valida_janelas, m):
    """Extrai matriz de features causais (n_janelas, n_freqs, D) para uma gravacao.

    Cada passo k usa APENAS epocas 0..(k+1)*m - 1 (estritamente causal).
    Features (D = 14):
      0..2:  log(1 + Z_acum(k)), log(1 + Z_acum(k-1)), log(1 + Z_acum(k-2))
      3..5:  log(1 + Z_bloco(k)), log(1 + Z_bloco(k-1)), log(1 + Z_bloco(k-2))
      6:     delta log(1 + Z_acum(k)) = lza(k) - lza(k-1)
      7:     media causal de log(1 + Z_acum) em 0..k
      8:     maximo causal de log(1 + Z_acum) em 0..k
      9:     desvio padrao causal de log(1 + Z_acum) em 0..k
      10:    PLV acumulado sqrt(Z_acum / N_k)
      11:    PLV do bloco sqrt(Z_bloco / m_k)
      12:    alinhamento de fase cos(fase_bloco(k) - fase_acum(k-1))
      13:    log(N_k)
    """
    n_janelas, _, n_freqs = coef_janelas.shape
    fases = coef_janelas / (np.abs(coef_janelas) + dados.EPS) * valida_janelas[:, :, None]

    soma_bloco = fases.sum(axis=1)  # (K, F) complexo
    n_bloco = valida_janelas.sum(axis=1)  # (K,)
    z_bloco = np.abs(soma_bloco) ** 2 / np.maximum(n_bloco, 1)[:, None]

    soma_acum = np.cumsum(soma_bloco, axis=0)  # (K, F) complexo
    n_acum = np.cumsum(n_bloco)  # (K,)
    z_acum = np.abs(soma_acum) ** 2 / np.maximum(n_acum, 1)[:, None]

    lza = np.log1p(z_acum)
    lzb = np.log1p(z_bloco)

    def atraso(arr, lag):
        if lag == 0:
            return arr
        out = np.empty_like(arr)
        out[:lag] = arr[0:1]
        out[lag:] = arr[:-lag]
        return out

    # Estatisticas causais acumuladas de lza
    passos = np.arange(1, n_janelas + 1, dtype=float)[:, None]
    media_acum = np.cumsum(lza, axis=0) / passos
    media_q_acum = np.cumsum(lza**2, axis=0) / passos
    dp_acum = np.sqrt(np.maximum(media_q_acum - media_acum**2, 0.0))
    max_acum = np.maximum.accumulate(lza, axis=0)

    delta_lza = lza - atraso(lza, 1)
    plv_acum = np.sqrt(z_acum / np.maximum(n_acum, 1)[:, None])
    plv_bloco = np.sqrt(z_bloco / np.maximum(n_bloco, 1)[:, None])

    # Coerencia de fase entre bloco atual e acumulado anterior
    soma_acum_prev = np.zeros_like(soma_acum)
    soma_acum_prev[1:] = soma_acum[:-1]
    denom = np.abs(soma_bloco) * np.abs(soma_acum_prev) + dados.EPS
    alinhamento_fase = np.real(soma_bloco * np.conj(soma_acum_prev)) / denom
    alinhamento_fase[0, :] = 0.0

    log_n = np.broadcast_to(np.log(np.maximum(n_acum, 1.0))[:, None], (n_janelas, n_freqs))

    feats = np.stack(
        [
            lza,
            atraso(lza, 1),
            atraso(lza, 2),
            lzb,
            atraso(lzb, 1),
            atraso(lzb, 2),
            delta_lza,
            media_acum,
            max_acum,
            dp_acum,
            plv_acum,
            plv_bloco,
            alinhamento_fase,
            log_n,
        ],
        axis=-1,
    )
    return feats, z_acum, n_acum


def construir_sequencias_para_m(arquivos, m):
    """Monta sequencias (alvo + lateral) com features causais e Z acumulado para janela m."""
    sequencias = []
    min_aval = math.ceil(TEMPO_MINIMO_S / m)
    for d in arquivos:
        n_janelas = d["n_epocas"] // m
        if n_janelas < min_aval:
            continue
        valida = dados.janelar(d["epoca_valida"], m)
        for tipo, chave, freqs in (
            ("alvo", "coef_alvo", d["freq_estim"]),
            ("lateral", "coef_lateral", d["bins_m"]),
        ):
            coef_j = dados.janelar(d[chave], m)
            feats, z_acum, n_ep = extrair_features_bloco(coef_j, valida, m)
            for i, freq in enumerate(freqs):
                sequencias.append(
                    {
                        "participante": d["participante"],
                        "condicao": d["condicao"],
                        "tipo": tipo,
                        "frequencia_hz": float(freq),
                        "duracao_epoca_s": d["duracao_epoca_s"],
                        "n_janelas": n_janelas,
                        "m": m,
                        "z": z_acum[:, i],
                        "n_ep": n_ep,
                        "X": feats[:, i, :],  # (n_janelas, 14)
                    }
                )
    return sequencias


# ============================================================
# 2) Transformacoes de dimensionalidade e SVM linear basico
# ============================================================
def padronizar_ajustar(X):
    media = X.mean(axis=0)
    dp = X.std(axis=0)
    dp = np.where(dp < 1e-8, 1.0, dp)
    return {"media": media, "dp": dp}


def padronizar_aplicar(X, esc):
    return (X - esc["media"]) / esc["dp"]


def estimar_gamma_mediana(X, rng, n_amostra=500):
    """Heuristica da mediana das distancias quadradas para kernel RBF / RFF."""
    n = X.shape[0]
    if n > n_amostra:
        idx = rng.choice(n, size=n_amostra, replace=False)
        Xs = X[idx]
    else:
        Xs = X
    sq = np.sum(Xs**2, axis=1, keepdims=True)
    d2 = np.maximum(sq + sq.T - 2.0 * (Xs @ Xs.T), 0.0)
    tri = d2[np.triu_indices(Xs.shape[0], k=1)]
    med = float(np.median(tri))
    if med <= 1e-8:
        return 1.0 / X.shape[1]
    return 1.0 / (2.0 * med)


def ajustar_transformacao(nome, X_tr, y_tr, semente=SEMENTE):
    """Ajusta a transformacao de dimensionalidade usando APENAS X_tr (treino)."""
    rng = np.random.default_rng(semente)
    esc = padronizar_ajustar(X_tr)
    Xs = padronizar_aplicar(X_tr, esc)

    if nome == "SVM-Janelado":
        return {"tipo": nome, "esc": esc, "dim_saida": Xs.shape[1]}

    if nome == "SVM-Embedding":
        gamma = estimar_gamma_mediana(Xs, rng)
        W = rng.normal(0.0, np.sqrt(2.0 * gamma), size=(Xs.shape[1], DIM_RFF))
        b = rng.uniform(0.0, 2.0 * np.pi, size=(DIM_RFF,))
        return {"tipo": nome, "esc": esc, "W": W, "b": b, "gamma": gamma, "dim_saida": DIM_RFF}

    if nome == "SVM-PCA":
        # SVD em Xs ja centrado (media 0)
        cov = (Xs.T @ Xs) / max(Xs.shape[0] - 1, 1)
        vals, vecs = linalg.eigh(cov)
        ordem = np.argsort(vals)[::-1]
        vals, vecs = np.maximum(vals[ordem], 0.0), vecs[:, ordem]
        acum = np.cumsum(vals) / max(vals.sum(), 1e-12)
        k = int(np.searchsorted(acum, VAR_PCA) + 1)
        k = max(2, min(k, Xs.shape[1]))
        return {
            "tipo": nome,
            "esc": esc,
            "componentes": vecs[:, :k],
            "var_explicada": float(acum[k - 1]),
            "dim_saida": k,
        }

    if nome == "SVM-KernelPCA":
        gamma = estimar_gamma_mediana(Xs, rng)
        # Seleciona marcos estratificados (positivos e negativos) do treino
        idx_pos = np.where(y_tr == 1)[0]
        idx_neg = np.where(y_tr == -1)[0]
        n_pos = min(N_MARCOS_KPCA // 2, idx_pos.size)
        n_neg = min(N_MARCOS_KPCA - n_pos, idx_neg.size)
        marcos_idx = np.concatenate(
            [
                rng.choice(idx_pos, size=n_pos, replace=False),
                rng.choice(idx_neg, size=n_neg, replace=False),
            ]
        )
        Z = Xs[marcos_idx]
        L = Z.shape[0]
        sq = np.sum(Z**2, axis=1, keepdims=True)
        K = np.exp(-gamma * np.maximum(sq + sq.T - 2.0 * (Z @ Z.T), 0.0))
        media_col = K.mean(axis=0, keepdims=True)
        media_tot = float(K.mean())
        Kc = K - media_col - media_col.T + media_tot
        vals, vecs = linalg.eigh(Kc)
        ordem = np.argsort(vals)[::-1]
        vals, vecs = vals[ordem], vecs[:, ordem]
        validos = vals > 1e-6
        k = int(min(DIM_KPCA, validos.sum()))
        proj = vecs[:, :k] / np.sqrt(vals[:k])[None, :]
        return {
            "tipo": nome,
            "esc": esc,
            "Z": Z,
            "Z_sq": np.sum(Z**2, axis=1)[None, :],
            "gamma": gamma,
            "media_col": media_col,
            "media_tot": media_tot,
            "proj": proj,
            "dim_saida": k,
        }

    raise ValueError(f"Transformacao desconhecida: {nome}")


def aplicar_transformacao(X, trf):
    """Aplica a transformacao ajustada no treino a qualquer matriz X."""
    Xs = padronizar_aplicar(X, trf["esc"])
    tipo = trf["tipo"]
    if tipo == "SVM-Janelado":
        return Xs
    if tipo == "SVM-Embedding":
        return np.sqrt(2.0 / trf["b"].size) * np.cos(Xs @ trf["W"] + trf["b"])
    if tipo == "SVM-PCA":
        return Xs @ trf["componentes"]
    if tipo == "SVM-KernelPCA":
        x_sq = np.sum(Xs**2, axis=1, keepdims=True)
        d2 = np.maximum(x_sq + trf["Z_sq"] - 2.0 * (Xs @ trf["Z"].T), 0.0)
        K_new = np.exp(-trf["gamma"] * d2)
        media_lin = K_new.mean(axis=1, keepdims=True)
        Kc_new = K_new - media_lin - trf["media_col"] + trf["media_tot"]
        return Kc_new @ trf["proj"]
    raise ValueError(f"Transformacao desconhecida: {tipo}")


def treinar_svm_linear(Phi, y, C):
    """SVM linear L2-regularizado com squared hinge loss e pesos balanceados.

    Minimiza: 0.5 * ||w||^2 + C * sum_i omega_i * max(0, 1 - y_i * (Phi_i . w + b))^2
    Equivalente ao sklearn.svm.LinearSVC(loss='squared_hinge', class_weight='balanced').
    """
    n, d = Phi.shape
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == -1).sum()), 1)
    # Pesos balanceados normalizados pela media (escala independente de n)
    pesos = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg) * n

    def obj_e_grad(theta):
        w = theta[:d]
        b = theta[d]
        margem = 1.0 - y * (Phi @ w + b)
        ativo = margem > 0.0
        if not np.any(ativo):
            loss = 0.5 * float(np.dot(w, w))
            grad = np.zeros_like(theta)
            grad[:d] = w
            return loss, grad
        m_at = margem[ativo]
        pw = pesos[ativo] * m_at
        loss = 0.5 * float(np.dot(w, w)) + C * float(np.dot(pw, m_at))
        fator = -2.0 * C * pw * y[ativo]
        grad = np.empty_like(theta)
        grad[:d] = w + Phi[ativo].T @ fator
        grad[d] = float(fator.sum())
        return loss, grad

    theta0 = np.zeros(d + 1, dtype=float)
    res = optimize.minimize(
        obj_e_grad,
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200, "ftol": 1e-8},
    )
    return {"w": res.x[:d], "b": float(res.x[d]), "sucesso": bool(res.success)}


def pontuar_sequencias(sequencias, trf, svm):
    """Calcula o score continuo do SVM para cada passo de cada sequencia."""
    comprimentos = [s["n_janelas"] for s in sequencias]
    X_all = np.vstack([s["X"] for s in sequencias])
    Phi = aplicar_transformacao(X_all, trf)
    scores_all = Phi @ svm["w"] + svm["b"]
    saida = []
    pos = 0
    for comp in comprimentos:
        saida.append(scores_all[pos : pos + comp])
        pos += comp
    return saida


# ============================================================
# 3) Regras de parada generalizadas para qualquer janela M
# ============================================================
def primeiro_disparo_m(fracao, corrida, regra, min_aval):
    familia = regra["familia"]
    por_fracao = fracao >= regra.get("fracao", 0.0) - 1e-9
    por_consecutivas = corrida >= regra.get("consecutivas", 0)
    if familia == "fracao":
        dispara = por_fracao
    elif familia == "consecutivas":
        dispara = por_consecutivas
    elif familia == "fracao_e_consecutivas":
        dispara = por_fracao & por_consecutivas
    else:
        dispara = por_fracao | por_consecutivas
    if min_aval > 1:
        dispara[:, : min_aval - 1] = False
    return np.where(dispara.any(axis=1), dispara.argmax(axis=1), -1)


def decidir_m(grupos_det, n_seq, regra, m):
    min_aval = math.ceil(TEMPO_MINIMO_S / m)
    detectado = np.zeros(n_seq, dtype=bool)
    tempo = np.full(n_seq, np.nan)
    for idx, fracao, corrida, duracao in grupos_det:
        passo = primeiro_disparo_m(fracao, corrida, regra, min_aval)
        ok = passo >= 0
        detectado[idx] = ok
        tempo[idx[ok]] = (passo[ok] + 1) * m * duracao[ok]
    return detectado, tempo


def avaliar_regras_m(sequencias, masc, grupos_det, parametros, melhores, fp_maximo, m):
    for regra in ex.REGRAS:
        detectado, tempo = decidir_m(grupos_det, len(sequencias), regra, m)
        candidato = {**parametros, "m": m, "regra": regra, "metricas": ex.metricas(masc, detectado, tempo)}
        if candidato["metricas"]["fp_lateral"] > fp_maximo + 1e-12:
            continue
        atual = melhores.get(regra["familia"])
        if atual is None or ex.chave_ordem(candidato) > ex.chave_ordem(atual):
            melhores[regra["familia"]] = {**candidato, "detectado": detectado, "tempo_s": tempo}


def grupos_scores(sequencias, scores):
    grupos = {}
    for i, s in enumerate(sequencias):
        grupos.setdefault(s["n_janelas"], []).append(i)
    return [
        (
            np.array(idx),
            np.array([sequencias[i]["duracao_epoca_s"] for i in idx]),
            np.stack([scores[i] for i in idx]),
        )
        for idx in grupos.values()
    ]


# ============================================================
# 4) Execucao de um fold do LOSO
# ============================================================
def rodar_fold(fold):
    t0 = time.time()
    seq_ref_all = DADOS_POR_M[10]
    participantes = sorted({s["participante"] for s in seq_ref_all})
    h = participantes[fold]

    # Teto de FP lateral do fold = FP lateral do Rayleigh de referencia (M=10) no treino
    seq_ref_tr = [s for s in seq_ref_all if s["participante"] != h]
    seq_ref_h = [s for s in seq_ref_all if s["participante"] == h]
    i_ref_h = [i for i, s in enumerate(seq_ref_all) if s["participante"] == h]
    masc_ref_tr = ex.mascaras(seq_ref_tr)
    ref_tr = ex.calcular_referencia(seq_ref_tr, masc_ref_tr)
    teto_fold = ref_tr["metricas"]["fp_lateral"]

    # Rayleigh de referencia no held-out
    masc_ref_h = ex.mascaras(seq_ref_h)
    ref_h = ex.calcular_referencia(seq_ref_h, masc_ref_h)

    resultados_fold = {
        "fold": fold,
        "participante": h,
        "teto_fp_treino": float(teto_fold),
        "indices_h": i_ref_h,
        "metodos": {
            "Rayleigh-referencia": {
                "detectado_h": ref_h["detectado"],
                "tempo_h": ref_h["tempo_s"],
                "escolha": {"m": 10, "alfa": ex.REFERENCIA_BRUTO["alfa"], "regra": ex.REFERENCIA_BRUTO["regra"]},
                "metricas_h": ref_h["metricas"],
            }
        },
    }

    # --- A) Rayleigh otimizado no LOSO (buscando tambem M em GRADE_JANELAS) ---
    melhores_ray = {}
    for m in GRADE_JANELAS:
        seq_m = DADOS_POR_M[m]
        seq_tr = [s for s in seq_m if s["participante"] != h]
        masc_tr = ex.mascaras(seq_tr)
        grupos_z = grupos_scores(seq_tr, [s["z"] for s in seq_tr])
        for alfa in ex.GRADE_ALFA:
            gd = [(idx, *ex.indicadores(np.exp(-z) <= alfa), dur) for idx, dur, z in grupos_z]
            avaliar_regras_m(seq_tr, masc_tr, gd, {"alfa": alfa}, melhores_ray, teto_fold, m)

    melhor_ray = ex.melhor_geral(melhores_ray)
    m_esc = melhor_ray["m"]
    seq_h_m = [s for s in DADOS_POR_M[m_esc] if s["participante"] == h]
    grupos_z_h = grupos_scores(seq_h_m, [s["z"] for s in seq_h_m])
    gd_h = [(idx, *ex.indicadores(np.exp(-z) <= melhor_ray["alfa"]), dur) for idx, dur, z in grupos_z_h]
    det_h, tempo_h = decidir_m(gd_h, len(seq_h_m), melhor_ray["regra"], m_esc)
    resultados_fold["metodos"]["Rayleigh-otimizado-M"] = {
        "detectado_h": det_h,
        "tempo_h": tempo_h,
        "escolha": {
            "m": m_esc,
            "alfa": melhor_ray["alfa"],
            "regra": melhor_ray["regra"],
            "metricas_treino": melhor_ray["metricas"],
        },
        "metricas_h": ex.metricas(ex.mascaras(seq_h_m), det_h, tempo_h),
    }

    # --- B) Os 4 pipelines SVM (3 transformacoes de dimensionalidade + linear direto) ---
    # Prepara conjuntos de treino (X_tr, y_tr) por tamanho de janela M
    treino_por_m = {}
    for m in GRADE_JANELAS:
        seq_m = DADOS_POR_M[m]
        seq_tr = [s for s in seq_m if s["participante"] != h]
        seq_h = [s for s in seq_m if s["participante"] == h]
        masc_tr = ex.mascaras(seq_tr)
        # Treino do SVM: apenas alvos (freqEstim 81-95 Hz): 30-70 dB (+1) vs ESP (-1)
        X_pos = np.vstack([s["X"] for s in seq_tr if s["tipo"] == "alvo" and s["condicao"] != "ESP"])
        X_neg = np.vstack([s["X"] for s in seq_tr if s["tipo"] == "alvo" and s["condicao"] == "ESP"])
        X_tr = np.vstack([X_pos, X_neg])
        y_tr = np.concatenate([np.ones(X_pos.shape[0]), -np.ones(X_neg.shape[0])])
        treino_por_m[m] = (seq_tr, seq_h, masc_tr, X_tr, y_tr)

    for nome_metodo in METODOS_SVM:
        melhores = {}
        cache_modelos = {}
        for m in GRADE_JANELAS:
            seq_tr, _, masc_tr, X_tr, y_tr = treino_por_m[m]
            trf = ajustar_transformacao(nome_metodo, X_tr, y_tr, semente=SEMENTE + fold * 100 + m)
            Phi_tr = aplicar_transformacao(X_tr, trf)

            for C in GRADE_C:
                svm = treinar_svm_linear(Phi_tr, y_tr, C)
                cache_modelos[(m, C)] = (trf, svm)
                scores_tr = pontuar_sequencias(seq_tr, trf, svm)
                grupos_s = grupos_scores(seq_tr, scores_tr)

                # Grade adaptativa de limiares usando quantis dos scores negativos/laterais no treino
                sc_neg = np.concatenate([scores_tr[i] for i, ok in enumerate(masc_tr["lateral"] | masc_tr["alvo_esp"]) if ok])
                sc_pos = np.concatenate([scores_tr[i] for i, ok in enumerate(masc_tr["alvo_estimulo"]) if ok])
                q_neg = np.quantile(sc_neg, np.linspace(0.50, 0.995, N_LIMIARES - 5))
                q_pos = np.quantile(sc_pos, np.linspace(0.20, 0.90, 5))
                limiares = np.unique(np.concatenate([q_neg, q_pos]))

                for limiar in limiares:
                    gd = [(idx, *ex.indicadores(sc >= limiar), dur) for idx, dur, sc in grupos_s]
                    avaliar_regras_m(
                        seq_tr,
                        masc_tr,
                        gd,
                        {"C": C, "limiar": float(limiar), "dim_saida": trf["dim_saida"]},
                        melhores,
                        teto_fold,
                        m,
                    )

        melhor = ex.melhor_geral(melhores)
        if melhor is None:
            det_h = np.zeros(len(seq_ref_h), dtype=bool)
            tempo_h = np.full(len(seq_ref_h), np.nan)
            escolha = None
            met_h = ex.metricas(masc_ref_h, det_h, tempo_h)
        else:
            m_esc = melhor["m"]
            _, seq_h, _, _, _ = treino_por_m[m_esc]
            trf, svm = cache_modelos[(m_esc, melhor["C"])]
            scores_h = pontuar_sequencias(seq_h, trf, svm)
            grupos_h = grupos_scores(seq_h, scores_h)
            gd_h = [(idx, *ex.indicadores(sc >= melhor["limiar"]), dur) for idx, dur, sc in grupos_h]
            det_h, tempo_h = decidir_m(gd_h, len(seq_h), melhor["regra"], m_esc)
            met_h = ex.metricas(ex.mascaras(seq_h), det_h, tempo_h)
            escolha = {
                "m": m_esc,
                "C": melhor["C"],
                "limiar": melhor["limiar"],
                "dim_saida": melhor["dim_saida"],
                "regra": melhor["regra"],
                "metricas_treino": melhor["metricas"],
            }

        resultados_fold["metodos"][nome_metodo] = {
            "detectado_h": det_h,
            "tempo_h": tempo_h,
            "escolha": escolha,
            "metricas_h": met_h,
        }

    resultados_fold["segundos"] = time.time() - t0
    print(f"Fold {fold + 1:2d}/11 ({h}) concluido em {resultados_fold['segundos']:.1f} s", flush=True)
    return resultados_fold


# ============================================================
# 5) Agregacao, significancia e relatorio
# ============================================================
def fmt_t(x):
    return "-" if x is None else f"{x:.1f}"


def txt_regra(r):
    if r is None:
        return "-"
    return ", ".join(f"{k}={v}" for k, v in r.items() if k != "familia") + f" ({r['familia']})"


def main():
    global COEF_BRUTOS, DADOS_POR_M
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    t_inicio = time.time()

    print("Carregando coeficientes FFT (sinal oficial: canal FC, sem rejeicao)...", flush=True)
    COEF_BRUTOS = carregar_todos_coeficientes()
    DADOS_POR_M = {m: construir_sequencias_para_m(COEF_BRUTOS, m) for m in GRADE_JANELAS}

    # Confere alinhamento exato das 1056 sequencias entre todos os tamanhos de janela M
    n_seq = len(DADOS_POR_M[10])
    for m, seqs in DADOS_POR_M.items():
        assert len(seqs) == n_seq, f"M={m} gerou {len(seqs)} != {n_seq} sequencias"
        for a, b in zip(DADOS_POR_M[10], seqs):
            assert (a["participante"], a["condicao"], a["tipo"], a["frequencia_hz"]) == (
                b["participante"],
                b["condicao"],
                b["tipo"],
                b["frequencia_hz"],
            )

    print(
        f"Iniciando LOSO (11 folds) com {N_PROCESSOS} processos; "
        f"janelas M={GRADE_JANELAS}, C={GRADE_C}, {len(ex.REGRAS)} regras...",
        flush=True,
    )
    ctx = mp.get_context("fork")
    with ctx.Pool(N_PROCESSOS) as pool:
        folds = pool.map(rodar_fold, range(11))

    # Agrega decisoes held-out
    seq_ref = DADOS_POR_M[10]
    masc = ex.mascaras(seq_ref)
    agregados = {}
    for nome in TODOS_METODOS:
        det = np.zeros(n_seq, dtype=bool)
        tempo = np.full(n_seq, np.nan)
        for f in folds:
            det[f["indices_h"]] = f["metodos"][nome]["detectado_h"]
            tempo[f["indices_h"]] = f["metodos"][nome]["tempo_h"]
        agregados[nome] = {"detectado": det, "tempo_s": tempo, "metricas": ex.metricas(masc, det, tempo)}

    # Monta tabelas Markdown
    md = [
        "# SVM linear + transformacoes de dimensionalidade por janela (LOSO)",
        "",
        f"- **Sinal:** canal FC (indice 0), sem rejeicao de artefatos.",
        f"- **Validacao:** LOSO (11 folds); normalizacao, transformacao de dimensionalidade, SVM e grid search de protocolo ajustados apenas nos 10 participantes de treino.",
        f"- **Treino do SVM:** alvos com estimulo (30-70 dB, 81-95 Hz) vs alvos ESP (81-95 Hz).",
        f"- **Teto de FP lateral por fold:** FP lateral do Rayleigh de referencia (alfa=0,05, M=10, 3 consecutivas) no treino.",
        f"- **Features causais por janela (14D):** atrasos de log(1+Z_acum) e log(1+Z_bloco) (ordem 3), delta log(1+Z_acum), media/max/dp acumulados, PLV acumulado e local, alinhamento de fase bloco x acumulado anterior, log(N).",
        f"- **Grade:** M em {GRADE_JANELAS} s, C em {GRADE_C}, {N_LIMIARES} limiares adaptativos, {len(ex.REGRAS)} regras de parada (minimo {TEMPO_MINIMO_S} s).",
        "",
        "## Tabela geral (fora da amostra, LOSO)",
        "",
        "| Metodo | Deteccao (/440) | FP lateral (/528) | FP ESP (/88) | Tempo medio / mediano (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for nome in TODOS_METODOS:
        c = agregados[nome]
        m = c["metricas"]
        n_det = int(c["detectado"][masc["alvo_estimulo"]].sum())
        n_fpl = int(c["detectado"][masc["lateral"]].sum())
        n_fpe = int(c["detectado"][masc["alvo_esp"]].sum())
        md.append(
            f"| {nome} | {n_det}/440 ({100*m['deteccao']:.1f}%) | "
            f"{n_fpl}/528 ({100*m['fp_lateral']:.1f}%) | "
            f"{n_fpe}/88 ({100*m['fp_alvo_esp']:.1f}%) | "
            f"{fmt_t(m['tempo_medio_s'])} / {fmt_t(m['tempo_mediano_s'])} |"
        )

    # Testes pareados contra Rayleigh-referencia
    md += [
        "",
        "## Comparacao pareada contra Rayleigh-referencia (McNemar e Wilcoxon)",
        "",
        "| Metodo vs Rayleigh-referencia | Alvos (so metodo - so ref, p) | Laterais (so metodo - so ref, p) | ESP (so metodo - so ref, p) | Tempo (n pares, dif media s, p) |",
        "|---|---|---|---|---|",
    ]
    comparacoes = {}
    for nome in TODOS_METODOS[:-1]:
        sig = ex.significancia(seq_ref, masc, agregados[nome], agregados["Rayleigh-referencia"])
        ambos = masc["alvo_estimulo"] & agregados[nome]["detectado"] & agregados["Rayleigh-referencia"]["detectado"]
        dif = agregados[nome]["tempo_s"][ambos] - agregados["Rayleigh-referencia"]["tempo_s"][ambos]
        dif_m = float(dif.mean()) if dif.size else None
        p_t = sig["tempo"]["p_valor"]
        comparacoes[nome] = {
            "alvos": sig["alvos"],
            "laterais": sig["laterais"],
            "esp": sig["esp"],
            "tempo": {"n_pares": int(ambos.sum()), "dif_media_s": dif_m, "p_valor": p_t},
        }
        md.append(
            f"| {nome} | {sig['alvos']['so_bruto']}-{sig['alvos']['so_hmm']} (p={sig['alvos']['p_valor']:.2g}) | "
            f"{sig['laterais']['so_bruto']}-{sig['laterais']['so_hmm']} (p={sig['laterais']['p_valor']:.2g}) | "
            f"{sig['esp']['so_bruto']}-{sig['esp']['so_hmm']} (p={sig['esp']['p_valor']:.2g}) | "
            f"n={ambos.sum()}, {dif_m:+.1f} s (p={'-' if p_t is None else f'{p_t:.2g}'}) |"
        )

    # Por intensidade
    md += [
        "",
        "## Por intensidade (Deteccao | FP lateral | Tempo medio s)",
        "",
        "| Intensidade | " + " | ".join(TODOS_METODOS) + " |",
        "|---|" + "---:|" * len(TODOS_METODOS),
    ]
    por_intensidade = {}
    for cond in INTENSIDADES:
        linha = [cond]
        for nome in TODOS_METODOS:
            r = ex.resumo(seq_ref, agregados[nome], lambda s, cond=cond: s["condicao"] == cond)
            por_intensidade[f"{cond}/{nome}"] = r
            linha.append(f"{100*r['deteccao']:.1f}% \\| {100*r['fp_lateral']:.1f}% \\| {fmt_t(r['tempo_medio_s'])}")
        md.append("| " + " | ".join(linha) + " |")

    # Escolhas por fold
    md += [
        "",
        "## Protocolos escolhidos no grid search por fold",
        "",
        "| Fold | Participante | Teto FP | " + " | ".join(METODOS_SVM + ["Rayleigh-otimizado-M"]) + " |",
        "|---|---|---:|" + "---|" * (len(METODOS_SVM) + 1),
    ]
    for f in folds:
        cels = []
        for nome in METODOS_SVM + ["Rayleigh-otimizado-M"]:
            esc = f["metodos"][nome]["escolha"]
            if esc is None:
                cels.append("inviavel")
            elif nome == "Rayleigh-otimizado-M":
                cels.append(f"M={esc['m']}, alfa={esc['alfa']}, {txt_regra(esc['regra'])}")
            else:
                cels.append(f"M={esc['m']}, C={esc['C']}, d={esc['dim_saida']}, {txt_regra(esc['regra'])}")
        md.append(f"| {f['fold']+1} | {f['participante']} | {100*f['teto_fp_treino']:.1f}% | " + " | ".join(cels) + " |")

    md_texto = "\n".join(md) + "\n"
    with open(os.path.join(PASTA_SAIDA, "tabelas.md"), "w") as f:
        f.write(md_texto)

    # Salva JSON resumido (sem arrays numpy)
    res_json = {
        "configuracao": {
            "sinal": ex.SINAL,
            "grade_janelas": GRADE_JANELAS,
            "tempo_minimo_s": TEMPO_MINIMO_S,
            "grade_c": GRADE_C,
            "n_limiares": N_LIMIARES,
            "dim_rff": DIM_RFF,
            "var_pca": VAR_PCA,
            "n_marcos_kpca": N_MARCOS_KPCA,
            "dim_kpca": DIM_KPCA,
            "semente": SEMENTE,
            "segundos_total": time.time() - t_inicio,
        },
        "geral": {nome: agregados[nome]["metricas"] for nome in TODOS_METODOS},
        "contagens": {
            nome: {
                "det": int(agregados[nome]["detectado"][masc["alvo_estimulo"]].sum()),
                "fp_lateral": int(agregados[nome]["detectado"][masc["lateral"]].sum()),
                "fp_esp": int(agregados[nome]["detectado"][masc["alvo_esp"]].sum()),
            }
            for nome in TODOS_METODOS
        },
        "comparacao_vs_referencia": comparacoes,
        "por_intensidade": por_intensidade,
        "folds": [
            {
                "fold": f["fold"],
                "participante": f["participante"],
                "teto_fp_treino": f["teto_fp_treino"],
                "segundos": f["segundos"],
                "metodos": {
                    nome: {
                        "escolha": f["metodos"][nome]["escolha"],
                        "metricas_h": f["metodos"][nome]["metricas_h"],
                    }
                    for nome in TODOS_METODOS
                },
            }
            for f in folds
        ],
    }
    with open(os.path.join(PASTA_SAIDA, "resultados.json"), "w") as f:
        json.dump(res_json, f, indent=2)

    print("\n" + "=" * 70)
    print(f"Concluido em {time.time() - t_inicio:.1f} s. Resultados em {PASTA_SAIDA}")
    print("=" * 70)
    for linha in md[12:20]:
        print(linha)


if __name__ == "__main__":
    main()
