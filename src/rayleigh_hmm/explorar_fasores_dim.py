"""Exploratorio: fasores crus da janela + PCA / Embedding / KernelPCA + k-means / kNN / SVM (LOSO).

Entrada (sem features extras): para cada janela nao sobreposta de M epocas no
canal FC (sem rejeicao), o vetor de entrada e apenas a concatenacao dos M
fasores unitarios (cos theta_1, sin theta_1, ..., cos theta_M, sin theta_M),
com dimensao 2*M.

Grid search por fold (LOSO, 11 folds, usando apenas os outros 10 pacientes):
  - Janela M em {5, 10, 15, 20} epocas (entrada 10D, 20D, 30D, 40D)
  - Dimensionalidade:
      * PCA (reducao):          d em {2, 4, 8}
      * Embedding (RFF):        d em {32, 64, 128}
      * KernelPCA (RBF):        d em {4, 16, 32, 64}
  - Classificadores (treinados em alvos 30-70 dB vs alvos ESP, 81-95 Hz):
      * k-means (distancia aos centroides de estimulo vs ESP)
      * kNN (k = 15, fracao de vizinhos positivos)
      * SVM linear basico (C = 1.0, pesos balanceados)
  - Protocolo de parada: limiar + regra sequencial (minimo 30 s), sob teto de
    FP lateral = FP do Rayleigh bruto de referencia no treino do fold.

Saidas: results/rayleigh_hmm/exploratorio_fasores_dim/{resultados.json,tabelas.md}
Execucao: .venv/bin/python src/rayleigh_hmm/explorar_fasores_dim.py
"""

import itertools
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np
from scipy import linalg

DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
if DIR_ATUAL not in sys.path:
    sys.path.insert(0, DIR_ATUAL)

import dados
import experimento as ex
import explorar_svm_dim as esvm

# ============================================================
# Configuracao
# ============================================================
PASTA_SAIDA = os.path.join(ex.PASTA_RESULTADOS, "exploratorio_fasores_dim")
N_PROCESSOS = min(6, os.cpu_count() or 1)
SEMENTE = 42

GRADE_M = [5, 10, 15, 20]
TEMPO_MINIMO_S = 30
GRADE_DIMS = {
    "PCA": [2, 4, 8],
    "Embedding": [32, 64, 128],
    "KernelPCA": [4, 16, 32, 64],
}
CLASSIFICADORES = ["kmeans", "kNN", "SVM"]

K_KNN = 15
MAX_REF_KNN = 1600  # 800 pos + 800 neg estratificados
N_MARCOS_KPCA = 300
C_SVM = 1.0
N_LIMIARES = 15

# Grade enxuta de regras de parada (58 regras)
GRADE_FRACAO = [0.2, 0.4, 0.6, 0.8]
GRADE_CONSEC = [1, 2, 3, 4, 5, 6]
REGRAS = (
    [{"familia": "fracao", "fracao": f} for f in GRADE_FRACAO]
    + [{"familia": "consecutivas", "consecutivas": c} for c in GRADE_CONSEC]
    + [
        {"familia": f"fracao_{modo}_consecutivas", "fracao": f, "consecutivas": c}
        for modo in ("e", "ou")
        for f, c in itertools.product(GRADE_FRACAO, GRADE_CONSEC)
    ]
)

DADOS_POR_M = None


# ============================================================
# 1) Construcao dos vetores crus de fasores por janela
# ============================================================
def carregar_fasores_por_m():
    """Carrega coeficientes FFT do canal FC e monta vetores crus (cos, sin) para cada M."""
    arqs = []
    for caminho, participante, condicao in dados.listar_arquivos(ex.PASTA_DADOS):
        d = dados.carregar_coeficientes(caminho, **ex.SINAL)
        arqs.append((participante, condicao, d))

    por_m = {}
    for m in GRADE_M:
        seqs = []
        for participante, condicao, d in arqs:
            n_janelas = d["n_epocas"] // m
            valida = dados.janelar(d["epoca_valida"], m)
            for tipo, chave, freqs in (("alvo", "coef_alvo", d["freq_estim"]), ("lateral", "coef_lateral", d["bins_m"])):
                cj = dados.janelar(d[chave], m)  # (K, m, F)
                fases = cj / (np.abs(cj) + dados.EPS)
                # Vetor cru: [cos(theta_1), ..., cos(theta_m), sin(theta_1), ..., sin(theta_m)] -> (K, F, 2*m)
                X_all = np.concatenate([np.real(fases), np.imag(fases)], axis=1).transpose(0, 2, 1)
                z_acum, _ = dados.rayleigh_z_acumulado(cj, valida)
                for i, freq in enumerate(freqs):
                    seqs.append(
                        {
                            "participante": participante,
                            "condicao": condicao,
                            "tipo": tipo,
                            "frequencia_hz": float(freq),
                            "duracao_epoca_s": d["duracao_epoca_s"],
                            "n_janelas": n_janelas,
                            "m": m,
                            "z": z_acum[:, i],
                            "X": X_all[:, i, :],  # (K, 2*m)
                        }
                    )
        por_m[m] = seqs
    return por_m


# ============================================================
# 2) Transformacoes de dimensionalidade (reduzindo e aumentando)
# ============================================================
def ajustar_dim(algo, dim, X_tr, y_tr, semente):
    rng = np.random.default_rng(semente)
    esc = esvm.padronizar_ajustar(X_tr)
    Xs = esvm.padronizar_aplicar(X_tr, esc)

    if algo == "PCA":
        cov = (Xs.T @ Xs) / max(Xs.shape[0] - 1, 1)
        vals, vecs = linalg.eigh(cov)
        ordem = np.argsort(vals)[::-1]
        k = min(dim, Xs.shape[1])
        return {"algo": algo, "esc": esc, "V": vecs[:, ordem[:k]], "dim": k}

    if algo == "Embedding":
        gamma = esvm.estimar_gamma_mediana(Xs, rng)
        W = rng.normal(0.0, np.sqrt(2.0 * gamma), size=(Xs.shape[1], dim))
        b = rng.uniform(0.0, 2.0 * np.pi, size=(dim,))
        return {"algo": algo, "esc": esc, "W": W, "b": b, "dim": dim}

    if algo == "KernelPCA":
        gamma = esvm.estimar_gamma_mediana(Xs, rng)
        idx_p = np.where(y_tr == 1)[0]
        idx_n = np.where(y_tr == -1)[0]
        n_p = min(N_MARCOS_KPCA // 2, idx_p.size)
        n_n = min(N_MARCOS_KPCA - n_p, idx_n.size)
        marcos = np.concatenate([rng.choice(idx_p, n_p, replace=False), rng.choice(idx_n, n_n, replace=False)])
        Z = Xs[marcos]
        sq = np.sum(Z**2, axis=1, keepdims=True)
        K = np.exp(-gamma * np.maximum(sq + sq.T - 2.0 * (Z @ Z.T), 0.0))
        mc = K.mean(axis=0, keepdims=True)
        mt = float(K.mean())
        Kc = K - mc - mc.T + mt
        vals, vecs = linalg.eigh(Kc)
        ordem = np.argsort(vals)[::-1]
        vals, vecs = vals[ordem], vecs[:, ordem]
        k = int(min(dim, (vals > 1e-6).sum()))
        P = vecs[:, :k] / np.sqrt(vals[:k])[None, :]
        return {
            "algo": algo,
            "esc": esc,
            "Z": Z,
            "Z_sq": np.sum(Z**2, axis=1)[None, :],
            "gamma": gamma,
            "mc": mc,
            "mt": mt,
            "P": P,
            "dim": k,
        }

    raise ValueError(algo)


def aplicar_dim(X, trf):
    Xs = esvm.padronizar_aplicar(X, trf["esc"])
    algo = trf["algo"]
    if algo == "PCA":
        return Xs @ trf["V"]
    if algo == "Embedding":
        return np.sqrt(2.0 / trf["b"].size) * np.cos(Xs @ trf["W"] + trf["b"])
    if algo == "KernelPCA":
        x_sq = np.sum(Xs**2, axis=1, keepdims=True)
        d2 = np.maximum(x_sq + trf["Z_sq"] - 2.0 * (Xs @ trf["Z"].T), 0.0)
        Kn = np.exp(-trf["gamma"] * d2)
        ml = Kn.mean(axis=1, keepdims=True)
        return (Kn - ml - trf["mc"] + trf["mt"]) @ trf["P"]
    raise ValueError(algo)


# ============================================================
# 3) Classificadores e avaliacao de regras
# ============================================================
def pontuar_knn(Phi, R, yr, r_sq, k=K_KNN, bloco=2048):
    n = Phi.shape[0]
    out = np.empty(n, dtype=float)
    for ini in range(0, n, bloco):
        fim = min(ini + bloco, n)
        B = Phi[ini:fim]
        b_sq = np.sum(B**2, axis=1, keepdims=True)
        d2 = np.maximum(b_sq + r_sq - 2.0 * (B @ R.T), 0.0)
        idx_k = np.argpartition(d2, kth=k, axis=1)[:, :k]
        out[ini:fim] = yr[idx_k].mean(axis=1)
    return out


def fatiar(arr, seqs):
    out, pos = [], 0
    for s in seqs:
        c = s["n_janelas"]
        out.append(arr[pos : pos + c])
        pos += c
    return out


def avaliar_regras_enxutas(seqs, masc, grupos_det, params, melhores, fp_max, m):
    for regra in REGRAS:
        det, tempo = esvm.decidir_m(grupos_det, len(seqs), regra, m)
        cand = {**params, "m": m, "regra": regra, "metricas": ex.metricas(masc, det, tempo)}
        if cand["metricas"]["fp_lateral"] > fp_max + 1e-12:
            continue
        atual = melhores.get(regra["familia"])
        if atual is None or ex.chave_ordem(cand) > ex.chave_ordem(atual):
            melhores[regra["familia"]] = {**cand, "detectado": det, "tempo_s": tempo}


def buscar_limiar_regra(seq_tr, masc_tr, scores_tr, teto_fold, m, params, melhores):
    grupos = esvm.grupos_scores(seq_tr, scores_tr)
    sc_neg = np.concatenate([scores_tr[i] for i, ok in enumerate(masc_tr["lateral"] | masc_tr["alvo_esp"]) if ok])
    sc_pos = np.concatenate([scores_tr[i] for i, ok in enumerate(masc_tr["alvo_estimulo"]) if ok])
    limiares = np.unique(
        np.concatenate(
            [
                np.quantile(sc_neg, np.linspace(0.55, 0.995, N_LIMIARES - 3)),
                np.quantile(sc_pos, np.linspace(0.30, 0.90, 3)),
            ]
        )
    )
    for lim in limiares:
        gd = [(idx, *ex.indicadores(sc >= lim), dur) for idx, dur, sc in grupos]
        avaliar_regras_enxutas(seq_tr, masc_tr, gd, {**params, "limiar": float(lim)}, melhores, teto_fold, m)


# ============================================================
# 4) Um fold do LOSO
# ============================================================
def rodar_fold(fold):
    t0 = time.time()
    seq_ref_all = DADOS_POR_M[10]
    participantes = sorted({s["participante"] for s in seq_ref_all})
    h = participantes[fold]

    seq_ref_tr = [s for s in seq_ref_all if s["participante"] != h]
    seq_ref_h = [s for s in seq_ref_all if s["participante"] == h]
    i_ref_h = [i for i, s in enumerate(seq_ref_all) if s["participante"] == h]
    teto_fold = ex.calcular_referencia(seq_ref_tr, ex.mascaras(seq_ref_tr))["metricas"]["fp_lateral"]

    # Prepara treino e teste por janela M
    por_m = {}
    for m in GRADE_M:
        seq_m = DADOS_POR_M[m]
        seq_tr = [s for s in seq_m if s["participante"] != h]
        seq_h = [s for s in seq_m if s["participante"] == h]
        masc_tr = ex.mascaras(seq_tr)
        X_pos = np.vstack([s["X"] for s in seq_tr if s["tipo"] == "alvo" and s["condicao"] != "ESP"])
        X_neg = np.vstack([s["X"] for s in seq_tr if s["tipo"] == "alvo" and s["condicao"] == "ESP"])
        X_tr = np.vstack([X_pos, X_neg])
        y_tr = np.concatenate([np.ones(X_pos.shape[0]), -np.ones(X_neg.shape[0])])
        X_all_tr = np.vstack([s["X"] for s in seq_tr])
        X_all_h = np.vstack([s["X"] for s in seq_h])
        por_m[m] = (seq_tr, seq_h, masc_tr, X_tr, y_tr, X_all_tr, X_all_h)

    melhores = {(algo, clf): {} for algo in GRADE_DIMS for clf in CLASSIFICADORES}
    scores_h_cache = {}

    for m in GRADE_M:
        seq_tr, seq_h, masc_tr, X_tr, y_tr, X_all_tr, X_all_h = por_m[m]
        for algo, dims in GRADE_DIMS.items():
            for dim in dims:
                trf = ajustar_dim(algo, dim, X_tr, y_tr, semente=SEMENTE + fold * 100 + m * 10 + dim)
                Phi_tr = aplicar_dim(X_tr, trf)
                Phi_all_tr = aplicar_dim(X_all_tr, trf)
                Phi_all_h = aplicar_dim(X_all_h, trf)

                # 1) k-means (distancia aos centroides de estimulo vs ESP)
                mu_p = Phi_tr[y_tr == 1].mean(axis=0)
                mu_n = Phi_tr[y_tr == -1].mean(axis=0)
                sc_km_tr = fatiar(np.linalg.norm(Phi_all_tr - mu_n, axis=1) - np.linalg.norm(Phi_all_tr - mu_p, axis=1), seq_tr)
                sc_km_h = fatiar(np.linalg.norm(Phi_all_h - mu_n, axis=1) - np.linalg.norm(Phi_all_h - mu_p, axis=1), seq_h)
                scores_h_cache[(algo, "kmeans", m, trf["dim"])] = sc_km_h
                buscar_limiar_regra(seq_tr, masc_tr, sc_km_tr, teto_fold, m, {"dim": trf["dim"]}, melhores[(algo, "kmeans")])

                # 2) kNN (k = 15)
                rng = np.random.default_rng(SEMENTE + fold * 100 + m * 10 + dim)
                idx_p = np.where(y_tr == 1)[0]
                idx_n = np.where(y_tr == -1)[0]
                sel = np.concatenate(
                    [
                        rng.choice(idx_p, min(MAX_REF_KNN // 2, idx_p.size), replace=False),
                        rng.choice(idx_n, min(MAX_REF_KNN // 2, idx_n.size), replace=False),
                    ]
                )
                R = Phi_tr[sel]
                yr = (y_tr[sel] == 1).astype(float)
                r_sq = np.sum(R**2, axis=1)[None, :]
                sc_knn_tr = fatiar(pontuar_knn(Phi_all_tr, R, yr, r_sq), seq_tr)
                sc_knn_h = fatiar(pontuar_knn(Phi_all_h, R, yr, r_sq), seq_h)
                scores_h_cache[(algo, "kNN", m, trf["dim"])] = sc_knn_h
                buscar_limiar_regra(seq_tr, masc_tr, sc_knn_tr, teto_fold, m, {"dim": trf["dim"]}, melhores[(algo, "kNN")])

                # 3) SVM linear basico
                svm = esvm.treinar_svm_linear(Phi_tr, y_tr, C_SVM)
                sc_svm_tr = fatiar(Phi_all_tr @ svm["w"] + svm["b"], seq_tr)
                sc_svm_h = fatiar(Phi_all_h @ svm["w"] + svm["b"], seq_h)
                scores_h_cache[(algo, "SVM", m, trf["dim"])] = sc_svm_h
                buscar_limiar_regra(seq_tr, masc_tr, sc_svm_tr, teto_fold, m, {"dim": trf["dim"]}, melhores[(algo, "SVM")])

    # Aplica melhor configuracao no held-out
    saida_metodos = {}
    for algo in GRADE_DIMS:
        for clf in CLASSIFICADORES:
            nome = f"{algo} + {clf}"
            melhor = ex.melhor_geral(melhores[(algo, clf)])
            if melhor is None:
                det_h = np.zeros(len(seq_ref_h), dtype=bool)
                tempo_h = np.full(len(seq_ref_h), np.nan)
                escolha = None
            else:
                m_esc = melhor["m"]
                seq_h = por_m[m_esc][1]
                sc_h = scores_h_cache[(algo, clf, m_esc, melhor["dim"])]
                grupos_h = esvm.grupos_scores(seq_h, sc_h)
                gd_h = [(idx, *ex.indicadores(sc >= melhor["limiar"]), dur) for idx, dur, sc in grupos_h]
                det_h, tempo_h = esvm.decidir_m(gd_h, len(seq_h), melhor["regra"], m_esc)
                escolha = {"m": m_esc, "dim": melhor["dim"], "limiar": melhor["limiar"], "regra": melhor["regra"]}
            saida_metodos[nome] = {"detectado_h": det_h, "tempo_h": tempo_h, "escolha": escolha}

    print(f"Fold {fold + 1:2d}/11 ({h}) concluido em {time.time() - t0:.1f} s", flush=True)
    return {"fold": fold, "participante": h, "indices_h": i_ref_h, "teto_fp": float(teto_fold), "metodos": saida_metodos}


# ============================================================
# 5) Main e tabelas
# ============================================================
def main():
    global DADOS_POR_M
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    t0 = time.time()

    print("Carregando fasores crus (canal FC, sem rejeicao) para M =", GRADE_M, flush=True)
    DADOS_POR_M = carregar_fasores_por_m()
    seq_ref = DADOS_POR_M[10]
    n_seq = len(seq_ref)
    masc = ex.mascaras(seq_ref)
    ref = ex.calcular_referencia(seq_ref, masc)

    print(f"Rodando LOSO (11 folds) com {N_PROCESSOS} processos...", flush=True)
    ctx = mp.get_context("fork")
    with ctx.Pool(N_PROCESSOS) as pool:
        folds = pool.map(rodar_fold, range(11))

    nomes = [f"{a} + {c}" for a in GRADE_DIMS for c in CLASSIFICADORES]
    agregados = {}
    for nome in nomes:
        det = np.zeros(n_seq, dtype=bool)
        tempo = np.full(n_seq, np.nan)
        for f in folds:
            det[f["indices_h"]] = f["metodos"][nome]["detectado_h"]
            tempo[f["indices_h"]] = f["metodos"][nome]["tempo_h"]
        agregados[nome] = {"detectado": det, "tempo_s": tempo, "metricas": ex.metricas(masc, det, tempo)}

    md = [
        "# Fasores crus da janela + Dimensionalidade (PCA / Embedding / KernelPCA) + k-means / kNN / SVM (LOSO)",
        "",
        "- **Entrada:** apenas os M fasores unitarios (cos, sin) da janela no canal FC (dimensao 2*M), sem features extras.",
        f"- **Busca por fold (LOSO, 11 folds):** M em {GRADE_M}, PCA em {GRADE_DIMS['PCA']}, Embedding (RFF) em {GRADE_DIMS['Embedding']}, KernelPCA (RBF) em {GRADE_DIMS['KernelPCA']}, limiar + regra (minimo {TEMPO_MINIMO_S} s).",
        "- **Teto de FP lateral por fold:** FP lateral do Rayleigh bruto de referencia (M=10, alfa=0,05, 3 consecutivas) no treino.",
        "",
        "## Resultado geral (fora da amostra, LOSO)",
        "",
        "| Metodo | Deteccao (/440) | FP lateral (/528) | FP ESP (/88) | Tempo medio / mediano (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for nome in nomes:
        c = agregados[nome]
        m = c["metricas"]
        nd = int(c["detectado"][masc["alvo_estimulo"]].sum())
        nfpl = int(c["detectado"][masc["lateral"]].sum())
        nfpe = int(c["detectado"][masc["alvo_esp"]].sum())
        md.append(
            f"| {nome} | {nd}/440 ({100*m['deteccao']:.1f}%) | "
            f"{nfpl}/528 ({100*m['fp_lateral']:.1f}%) | "
            f"{nfpe}/88 ({100*m['fp_alvo_esp']:.1f}%) | "
            f"{esvm.fmt_t(m['tempo_medio_s'])} / {esvm.fmt_t(m['tempo_mediano_s'])} |"
        )
    mr = ref["metricas"]
    md.append(
        f"| **Rayleigh bruto (referencia)** | {int(ref['detectado'][masc['alvo_estimulo']].sum())}/440 ({100*mr['deteccao']:.1f}%) | "
        f"{int(ref['detectado'][masc['lateral']].sum())}/528 ({100*mr['fp_lateral']:.1f}%) | "
        f"{int(ref['detectado'][masc['alvo_esp']].sum())}/88 ({100*mr['fp_alvo_esp']:.1f}%) | "
        f"{esvm.fmt_t(mr['tempo_medio_s'])} / {esvm.fmt_t(mr['tempo_mediano_s'])} |"
    )

    md += [
        "",
        "## Escolhas de (M, dim) por fold",
        "",
        "| Fold | Part. | " + " | ".join(nomes) + " |",
        "|---|---|" + "---|" * len(nomes),
    ]
    for f in folds:
        cels = []
        for nome in nomes:
            e = f["metodos"][nome]["escolha"]
            cels.append("-" if e is None else f"M={e['m']}, d={e['dim']}")
        md.append(f"| {f['fold']+1} | {f['participante']} | " + " | ".join(cels) + " |")

    with open(os.path.join(PASTA_SAIDA, "tabelas.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(PASTA_SAIDA, "resultados.json"), "w") as f:
        json.dump(
            {
                "segundos": time.time() - t0,
                "geral": {n: agregados[n]["metricas"] for n in nomes},
                "referencia": mr,
                "folds": [
                    {
                        "fold": f["fold"],
                        "participante": f["participante"],
                        "teto_fp": f["teto_fp"],
                        "escolhas": {n: f["metodos"][n]["escolha"] for n in nomes},
                    }
                    for f in folds
                ],
            },
            f,
            indent=2,
        )

    print(f"\nConcluido em {time.time() - t0:.1f} s. Resultados em {PASTA_SAIDA}")


if __name__ == "__main__":
    main()
