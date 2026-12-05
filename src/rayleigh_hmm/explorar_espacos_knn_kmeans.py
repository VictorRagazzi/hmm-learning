"""Exploratorio: separabilidade e deteccao sequencial com k-means (centroide) e kNN
em espacos invariantes a duracao N (sem log N): FC temporal, Espectro local e Multi-canal (16 eletrodos).

Valida em LOSO (11 folds) usando apenas os 10 outros participantes para ajustar
padronizacao, PCA / Kernel PCA, centroides (k-means supervisionado), base de
vizinhos (kNN) e protocolo de deteccao (limiar + regra de parada), sujeito ao
teto de FP lateral do Rayleigh de referencia no treino do fold.

Espacos avaliados (todos estritamente causais, janela M = 10 s, invariantes a N sob H0):
  1. Rayleigh-1D         (1D):  log(1 + Z_acum) no canal FC
  2. FC-sem-logN         (8D):  atrasos de Z_acum e Z_bloco + delta + alinhamento de fase (FC)
  3. Espectro-FC         (16D): Rayleigh + MSC + F espectral (ruido 70-79/98-107 Hz) + atrasos (FC)
  4. MultiCanal-16       (47D): Z_acum (16) + Z_bloco (16) + alinhamento de fase vs FC (15)
  5. MultiCanal+Espectro (60D): combinacao de MultiCanal-16 e Espectro-FC

Saidas: results/rayleigh_hmm/exploratorio_espacos_knn/{resultados.json,tabelas.md}
Execucao: .venv/bin/python src/rayleigh_hmm/explorar_espacos_knn_kmeans.py
"""

import json
import os
import sys
import time

import numpy as np
from scipy import linalg, stats

DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
if DIR_ATUAL not in sys.path:
    sys.path.insert(0, DIR_ATUAL)

import dados
import experimento as ex
import explorar_svm_dim as esvm

# ============================================================
# Configuracao
# ============================================================
PASTA_SAIDA = os.path.join(ex.PASTA_RESULTADOS, "exploratorio_espacos_knn")
M_JANELA = 10
MIN_AVAL = 3  # 30 s
SEMENTE = 42
K_KNN = 15
MAX_REF_KNN = 2000  # 1000 pos + 1000 neg estratificados do treino
N_LIMIARES = 20
INTENSIDADES = ["30dB", "40dB", "50dB", "60dB", "70dB"]
BANDA_RUIDO = list(range(70, 80)) + list(range(98, 108))  # 20 bins fora de 81-96 Hz


def atraso(arr, lag):
    if lag == 0:
        return arr
    out = np.empty_like(arr)
    out[:lag] = arr[0:1]
    out[lag:] = arr[:-lag]
    return out


def auc_roc(y_true, scores):
    y = np.asarray(y_true) == 1
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    postos = stats.rankdata(scores)
    return (float(postos[y].sum()) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


# ============================================================
# 1) Extracao de features multi-canal e espectrais (invariantes a N)
# ============================================================
def carregar_sequencias_espacos():
    """Carrega todos os 16 canais e extrai os 5 espacos de features (M = 10 s)."""
    sequencias = []
    for caminho, participante, condicao in dados.listar_arquivos(ex.PASTA_DADOS):
        bruto = dados.carregar_x(caminho)
        x = bruto["x"]  # (16, epocas, amostras)
        fs = bruto["fs"]
        n_canais, n_epocas, n_amostras = x.shape
        n_janelas = n_epocas // M_JANELA
        if n_janelas < MIN_AVAL:
            continue

        # FFT de todos os 16 canais: (16, epocas, freqs_fft)
        x_trim = x[:, : n_janelas * M_JANELA, :]
        freqs_fft = np.fft.rfftfreq(n_amostras, d=1.0 / fs)
        espectro = np.fft.rfft(x_trim, axis=2)

        def idx_freqs(freqs):
            return np.array([int(np.argmin(np.abs(freqs_fft - f))) for f in freqs])

        idx_ruido = idx_freqs(BANDA_RUIDO)
        # Potencia de ruido no canal FC: (n_janelas, M, 20)
        ruido_fc = espectro[0, :, :][:, idx_ruido].reshape(n_janelas, M_JANELA, len(BANDA_RUIDO))
        pot_ruido_bloco = np.mean(np.abs(ruido_fc) ** 2, axis=(1, 2))  # (K,)
        pot_ruido_acum = np.cumsum(np.sum(np.abs(ruido_fc) ** 2, axis=(1, 2))) / (
            np.arange(1, n_janelas + 1) * M_JANELA * len(BANDA_RUIDO)
        )  # (K,)
        df2_f = 2.0 * np.arange(1, n_janelas + 1) * M_JANELA * len(BANDA_RUIDO)

        for tipo, freqs in (("alvo", bruto["freq_estim"]), ("lateral", bruto["bins_m"])):
            idx_f = idx_freqs(freqs)
            # (16, K, M, F)
            coef_all = espectro[:, :, idx_f].reshape(n_canais, n_janelas, M_JANELA, len(freqs))
            fases_all = coef_all / (np.abs(coef_all) + dados.EPS)

            # Rayleigh bloco e acumulado para todos os 16 canais: (16, K, F)
            soma_b = fases_all.sum(axis=2)
            z_b_all = np.abs(soma_b) ** 2 / M_JANELA
            soma_a = np.cumsum(soma_b, axis=1)
            n_acum = np.arange(1, n_janelas + 1, dtype=float) * M_JANELA  # (K,)
            z_a_all = np.abs(soma_a) ** 2 / n_acum[None, :, None]

            lza_all = np.log1p(z_a_all)  # (16, K, F)
            lzb_all = np.log1p(z_b_all)

            # Alinhamento de fase entre cada canal c=1..15 e canal FC (c=0) no acumulado
            s_fc = soma_a[0:1]  # (1, K, F)
            s_outros = soma_a[1:]  # (15, K, F)
            alinh_espacial = np.real(s_outros * np.conj(s_fc)) / (
                np.abs(s_outros) * np.abs(s_fc) + dados.EPS
            )  # (15, K, F)

            # Canal FC (indice 0): features temporais invariantes a N
            lza_fc = lza_all[0]  # (K, F)
            lzb_fc = lzb_all[0]
            delta_lza = lza_fc - atraso(lza_fc, 1)
            soma_fc_prev = np.zeros_like(soma_a[0])
            soma_fc_prev[1:] = soma_a[0][:-1]
            alinh_temp = np.real(soma_b[0] * np.conj(soma_fc_prev)) / (
                np.abs(soma_b[0]) * np.abs(soma_fc_prev) + dados.EPS
            )
            alinh_temp[0, :] = 0.0

            # MSC acumulado no canal FC -> convertido para Z_msc = -ln(p_msc) ~ Exp(1) sob H0
            c_fc = coef_all[0]  # (K, M, F)
            soma_c = np.cumsum(c_fc.sum(axis=1), axis=0)  # (K, F)
            soma_p = np.cumsum(np.sum(np.abs(c_fc) ** 2, axis=1), axis=0)  # (K, F)
            msc = np.clip(np.abs(soma_c) ** 2 / (n_acum[:, None] * soma_p + dados.EPS), 0.0, 1.0 - 1e-12)
            z_msc = -(n_acum[:, None] - 1.0) * np.log(1.0 - msc)  # = -ln((1-msc)^(N-1))
            lmsc = np.log1p(z_msc)
            delta_lmsc = lmsc - atraso(lmsc, 1)

            # F espectral acumulado no canal FC -> Z_f = -ln(p_f) ~ Exp(1) sob H0
            # F = (|media_epoca X|^2 * N) / media_ruido = |soma_c|^2 / (N * pot_ruido_acum)
            f_stat = (np.abs(soma_c) ** 2 / n_acum[:, None]) / (pot_ruido_acum[:, None] + dados.EPS)
            p_f = np.maximum(stats.f.sf(f_stat, 2.0, df2_f[:, None]), 1e-300)
            zf = -np.log(p_f)
            lzf = np.log1p(zf)

            # Razao de potencia local (bloco) no bin f sobre ruido 70-79 / 98-107 Hz
            pot_bin_b = np.mean(np.abs(c_fc) ** 2, axis=1)  # (K, F)
            razao_pot_b = np.log1p(pot_bin_b / (pot_ruido_bloco[:, None] + dados.EPS))

            for i, freq in enumerate(freqs):
                x_1d = lza_fc[:, i : i + 1]
                x_fc8 = np.column_stack(
                    [
                        lza_fc[:, i],
                        atraso(lza_fc[:, i], 1),
                        atraso(lza_fc[:, i], 2),
                        lzb_fc[:, i],
                        atraso(lzb_fc[:, i], 1),
                        atraso(lzb_fc[:, i], 2),
                        delta_lza[:, i],
                        alinh_temp[:, i],
                    ]
                )
                x_esp16 = np.column_stack(
                    [
                        lza_fc[:, i],
                        atraso(lza_fc[:, i], 1),
                        atraso(lza_fc[:, i], 2),
                        lzb_fc[:, i],
                        atraso(lzb_fc[:, i], 1),
                        atraso(lzb_fc[:, i], 2),
                        lmsc[:, i],
                        atraso(lmsc[:, i], 1),
                        atraso(lmsc[:, i], 2),
                        lzf[:, i],
                        atraso(lzf[:, i], 1),
                        atraso(lzf[:, i], 2),
                        delta_lza[:, i],
                        delta_lmsc[:, i],
                        alinh_temp[:, i],
                        razao_pot_b[:, i],
                    ]
                )
                # Multi-canal: (K, 47)
                x_mc47 = np.column_stack(
                    [
                        lza_all[:, :, i].T,  # (K, 16)
                        lzb_all[:, :, i].T,  # (K, 16)
                        alinh_espacial[:, :, i].T,  # (K, 15)
                    ]
                )
                # Combinado: Multi-canal + MSC/F-espectral/atrasos de FC (sem duplicar lza_fc/lzb_fc)
                x_comb = np.column_stack([x_mc47, x_esp16[:, [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]]])

                sequencias.append(
                    {
                        "participante": participante,
                        "condicao": condicao,
                        "tipo": tipo,
                        "frequencia_hz": float(freq),
                        "duracao_epoca_s": n_amostras / fs,
                        "n_janelas": n_janelas,
                        "z": z_a_all[0, :, i],
                        "espacos": {
                            "Rayleigh-1D": x_1d,
                            "FC-sem-logN": x_fc8,
                            "Espectro-FC": x_esp16,
                            "MultiCanal-16": x_mc47,
                            "MultiCanal+Espectro": x_comb,
                        },
                    }
                )
    return sequencias


# ============================================================
# 2) Projecoes (Nenhuma, PCA, KernelPCA) e Classificadores (Centroide / kNN)
# ============================================================
def ajustar_projecao(proj_nome, X_tr, y_tr, semente):
    rng = np.random.default_rng(semente)
    esc = esvm.padronizar_ajustar(X_tr)
    Xs = esvm.padronizar_aplicar(X_tr, esc)

    if proj_nome == "Direto" or Xs.shape[1] <= 2:
        return {"proj": "Direto", "esc": esc, "dim": Xs.shape[1]}

    if proj_nome == "PCA":
        cov = (Xs.T @ Xs) / max(Xs.shape[0] - 1, 1)
        vals, vecs = linalg.eigh(cov)
        ordem = np.argsort(vals)[::-1]
        vals, vecs = np.maximum(vals[ordem], 0.0), vecs[:, ordem]
        acum = np.cumsum(vals) / max(vals.sum(), 1e-12)
        k = int(np.searchsorted(acum, 0.90) + 1)
        k = max(2, min(k, 16, Xs.shape[1]))
        return {"proj": "PCA", "esc": esc, "V": vecs[:, :k], "dim": k}

    if proj_nome == "KernelPCA":
        gamma = esvm.estimar_gamma_mediana(Xs, rng)
        idx_p = np.where(y_tr == 1)[0]
        idx_n = np.where(y_tr == -1)[0]
        n_m = min(300, idx_p.size + idx_n.size)
        n_p = min(n_m // 2, idx_p.size)
        n_n = min(n_m - n_p, idx_n.size)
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
        k = int(min(16, (vals > 1e-6).sum()))
        proj = vecs[:, :k] / np.sqrt(vals[:k])[None, :]
        return {
            "proj": "KernelPCA",
            "esc": esc,
            "Z": Z,
            "Z_sq": np.sum(Z**2, axis=1)[None, :],
            "gamma": gamma,
            "mc": mc,
            "mt": mt,
            "P": proj,
            "dim": k,
        }

    raise ValueError(proj_nome)


def aplicar_projecao(X, trf):
    Xs = esvm.padronizar_aplicar(X, trf["esc"])
    if trf["proj"] == "Direto":
        return Xs
    if trf["proj"] == "PCA":
        return Xs @ trf["V"]
    if trf["proj"] == "KernelPCA":
        x_sq = np.sum(Xs**2, axis=1, keepdims=True)
        d2 = np.maximum(x_sq + trf["Z_sq"] - 2.0 * (Xs @ trf["Z"].T), 0.0)
        Kn = np.exp(-trf["gamma"] * d2)
        ml = Kn.mean(axis=1, keepdims=True)
        return (Kn - ml - trf["mc"] + trf["mt"]) @ trf["P"]
    raise ValueError(trf["proj"])


def pontuar_centroide(Phi, mu_p, mu_n):
    """Score tipo k-means / nearest centroid: dist(x, mu-) - dist(x, mu+)."""
    return np.linalg.norm(Phi - mu_n, axis=1) - np.linalg.norm(Phi - mu_p, axis=1)


def pontuar_knn(Phi, R, yr, r_sq, k=K_KNN, bloco=2048):
    """Fracao de vizinhos positivos entre os k mais proximos (em blocos p/ economizar RAM)."""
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


def fatiar_scores(scores_all, sequencias):
    saida, pos = [], 0
    for s in sequencias:
        c = s["n_janelas"]
        saida.append(scores_all[pos : pos + c])
        pos += c
    return saida


def buscar_protocolo_e_aplicar(seq_tr, masc_tr, scores_tr, seq_h, scores_h, teto_fold):
    """Grid search de limiar + 144 regras de parada no treino, aplicando no held-out."""
    grupos_tr = esvm.grupos_scores(seq_tr, scores_tr)
    sc_neg = np.concatenate([scores_tr[i] for i, ok in enumerate(masc_tr["lateral"] | masc_tr["alvo_esp"]) if ok])
    sc_pos = np.concatenate([scores_tr[i] for i, ok in enumerate(masc_tr["alvo_estimulo"]) if ok])
    limiares = np.unique(
        np.concatenate(
            [
                np.quantile(sc_neg, np.linspace(0.55, 0.995, N_LIMIARES - 4)),
                np.quantile(sc_pos, np.linspace(0.25, 0.90, 4)),
            ]
        )
    )
    melhores = {}
    for lim in limiares:
        gd = [(idx, *ex.indicadores(sc >= lim), dur) for idx, dur, sc in grupos_tr]
        esvm.avaliar_regras_m(seq_tr, masc_tr, gd, {"limiar": float(lim)}, melhores, teto_fold, M_JANELA)

    melhor = ex.melhor_geral(melhores)
    if melhor is None:
        return np.zeros(len(seq_h), dtype=bool), np.full(len(seq_h), np.nan), None
    grupos_h = esvm.grupos_scores(seq_h, scores_h)
    gd_h = [(idx, *ex.indicadores(sc >= melhor["limiar"]), dur) for idx, dur, sc in grupos_h]
    det_h, tempo_h = esvm.decidir_m(gd_h, len(seq_h), melhor["regra"], M_JANELA)
    return det_h, tempo_h, {"limiar": melhor["limiar"], "regra": melhor["regra"]}


# ============================================================
# 3) Execucao principal (LOSO)
# ============================================================
def main():
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    t0 = time.time()
    print("Carregando 16 canais e extraindo espacos invariantes a N (M = 10 s)...", flush=True)
    sequencias = carregar_sequencias_espacos()
    participantes = sorted({s["participante"] for s in sequencias})
    masc_all = ex.mascaras(sequencias)
    n_seq = len(sequencias)

    # Referencia Rayleigh oficial
    ref_all = ex.calcular_referencia(sequencias, masc_all)

    # Combinacoes (espaco, projecao)
    configs = [
        ("Rayleigh-1D", "Direto"),
        ("FC-sem-logN", "Direto"),
        ("FC-sem-logN", "KernelPCA"),
        ("Espectro-FC", "Direto"),
        ("Espectro-FC", "PCA"),
        ("Espectro-FC", "KernelPCA"),
        ("MultiCanal-16", "Direto"),
        ("MultiCanal-16", "PCA"),
        ("MultiCanal-16", "KernelPCA"),
        ("MultiCanal+Espectro", "PCA"),
        ("MultiCanal+Espectro", "KernelPCA"),
    ]

    # Acumuladores
    sep_res = {}
    det_res = {}
    for esp, proj in configs:
        chave = f"{esp} [{proj}]"
        sep_res[chave] = {
            "d_prime": [],
            "auc_cent": [],
            "auc_knn": [],
            "auc_int_cent": {c: [] for c in INTENSIDADES},
            "auc_int_knn": {c: [] for c in INTENSIDADES},
            "dims": [],
        }
        for clf in ("Centroide", "kNN"):
            det_res[f"{chave} + {clf}"] = {
                "detectado": np.zeros(n_seq, dtype=bool),
                "tempo_s": np.full(n_seq, np.nan),
            }

    for fold, h in enumerate(participantes):
        tf = time.time()
        i_tr = [i for i, s in enumerate(sequencias) if s["participante"] != h]
        i_h = [i for i, s in enumerate(sequencias) if s["participante"] == h]
        seq_tr = [sequencias[i] for i in i_tr]
        seq_h = [sequencias[i] for i in i_h]
        masc_tr = ex.mascaras(seq_tr)
        teto_fold = ex.calcular_referencia(seq_tr, masc_tr)["metricas"]["fp_lateral"]

        # Indices de treino (alvos 30-70 dB vs alvos ESP) e teste para separabilidade
        seq_tr_pos = [s for s in seq_tr if s["tipo"] == "alvo" and s["condicao"] != "ESP"]
        seq_tr_neg = [s for s in seq_tr if s["tipo"] == "alvo" and s["condicao"] == "ESP"]
        seq_h_pos = [s for s in seq_h if s["tipo"] == "alvo" and s["condicao"] != "ESP"]
        seq_h_neg = [s for s in seq_h if s["tipo"] == "alvo" and s["condicao"] == "ESP"]
        cond_h_pos = np.concatenate([np.full(s["n_janelas"], s["condicao"]) for s in seq_h_pos])

        for esp, proj in configs:
            chave = f"{esp} [{proj}]"
            rng = np.random.default_rng(SEMENTE + fold * 100 + len(chave))

            X_pos_tr = np.vstack([s["espacos"][esp] for s in seq_tr_pos])
            X_neg_tr = np.vstack([s["espacos"][esp] for s in seq_tr_neg])
            X_tr = np.vstack([X_pos_tr, X_neg_tr])
            y_tr = np.concatenate([np.ones(X_pos_tr.shape[0]), -np.ones(X_neg_tr.shape[0])])

            trf = ajustar_projecao(proj, X_tr, y_tr, semente=SEMENTE + fold * 100)
            sep_res[chave]["dims"].append(trf["dim"])

            Phi_tr = aplicar_projecao(X_tr, trf)
            mu_p = Phi_tr[y_tr == 1].mean(axis=0)
            mu_n = Phi_tr[y_tr == -1].mean(axis=0)

            # Base balanceada do treino para kNN
            idx_p = np.where(y_tr == 1)[0]
            idx_n = np.where(y_tr == -1)[0]
            sel = np.concatenate(
                [
                    rng.choice(idx_p, min(MAX_REF_KNN // 2, idx_p.size), replace=False),
                    rng.choice(idx_n, min(MAX_REF_KNN // 2, idx_n.size), replace=False),
                ]
            )
            R_knn = Phi_tr[sel]
            yr_knn = (y_tr[sel] == 1).astype(float)
            r_sq = np.sum(R_knn**2, axis=1)[None, :]

            # 1) Separabilidade no held-out (alvos estimulo vs ESP)
            Phi_h_pos = aplicar_projecao(np.vstack([s["espacos"][esp] for s in seq_h_pos]), trf)
            Phi_h_neg = aplicar_projecao(np.vstack([s["espacos"][esp] for s in seq_h_neg]), trf)
            Phi_h_eval = np.vstack([Phi_h_pos, Phi_h_neg])
            y_h_eval = np.concatenate([np.ones(Phi_h_pos.shape[0]), -np.ones(Phi_h_neg.shape[0])])

            w = mu_p - mu_n
            nw = np.linalg.norm(w)
            w = w / nw if nw > 1e-12 else np.ones_like(w)
            pp, pn = Phi_h_pos @ w, Phi_h_neg @ w
            dp = float((pp.mean() - pn.mean()) / np.sqrt(0.5 * (pp.var() + pn.var()) + 1e-12))
            sep_res[chave]["d_prime"].append(dp)

            sc_c_eval = pontuar_centroide(Phi_h_eval, mu_p, mu_n)
            sc_k_eval = pontuar_knn(Phi_h_eval, R_knn, yr_knn, r_sq)
            sep_res[chave]["auc_cent"].append(auc_roc(y_h_eval, sc_c_eval))
            sep_res[chave]["auc_knn"].append(auc_roc(y_h_eval, sc_k_eval))

            for sc_arr, destino in ((sc_c_eval, "auc_int_cent"), (sc_k_eval, "auc_int_knn")):
                sp = sc_arr[: Phi_h_pos.shape[0]]
                sn = sc_arr[Phi_h_pos.shape[0] :]
                for cond in INTENSIDADES:
                    sc_c = sp[cond_h_pos == cond]
                    yc = np.concatenate([np.ones(sc_c.size), -np.ones(sn.size)])
                    sep_res[chave][destino][cond].append(auc_roc(yc, np.concatenate([sc_c, sn])))

            # 2) Deteccao sequencial (grid search de protocolo no treino -> aplica no held-out)
            Phi_all_tr = aplicar_projecao(np.vstack([s["espacos"][esp] for s in seq_tr]), trf)
            Phi_all_h = aplicar_projecao(np.vstack([s["espacos"][esp] for s in seq_h]), trf)

            # Centroide (k-means supervisionado)
            sc_c_tr = fatiar_scores(pontuar_centroide(Phi_all_tr, mu_p, mu_n), seq_tr)
            sc_c_h = fatiar_scores(pontuar_centroide(Phi_all_h, mu_p, mu_n), seq_h)
            dh, th, _ = buscar_protocolo_e_aplicar(seq_tr, masc_tr, sc_c_tr, seq_h, sc_c_h, teto_fold)
            det_res[f"{chave} + Centroide"]["detectado"][i_h] = dh
            det_res[f"{chave} + Centroide"]["tempo_s"][i_h] = th

            # kNN (k=15)
            sc_k_tr = fatiar_scores(pontuar_knn(Phi_all_tr, R_knn, yr_knn, r_sq), seq_tr)
            sc_k_h = fatiar_scores(pontuar_knn(Phi_all_h, R_knn, yr_knn, r_sq), seq_h)
            dh, th, _ = buscar_protocolo_e_aplicar(seq_tr, masc_tr, sc_k_tr, seq_h, sc_k_h, teto_fold)
            det_res[f"{chave} + kNN"]["detectado"][i_h] = dh
            det_res[f"{chave} + kNN"]["tempo_s"][i_h] = th

        print(f"Fold {fold+1:2d}/11 ({h}) concluido em {time.time()-tf:.1f} s", flush=True)

    # Monta tabelas Markdown
    md = [
        "# Espacos invariantes a duracao N (sem log N): Separabilidade e Deteccao com Centroide (k-means) e kNN (LOSO)",
        "",
        "- **Janela:** M = 10 s (minimo 30 s), sem rejeicao de artefatos.",
        "- **Invariancia a N:** removidos `log(N)`, `PLV_acum` e `max_acum` para eliminar o vies de duracao entre 30-40 dB (480 s) e 70 dB (60 s).",
        "- **Teto de FP lateral por fold:** FP lateral do Rayleigh de referencia (FC, alfa=0,05, 3 consecutivas) no treino.",
        "",
        "## 1. Separabilidade geometrica fora da amostra (Estimulo 30-70 dB vs ESP, media nos 11 folds)",
        "",
        "| Espaco [Projecao] | Dim | d' | AUC Cent | AUC kNN | Cent 30dB | Cent 40dB | Cent 50dB | Cent 60dB | Cent 70dB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    resumo_sep = {}
    for esp, proj in configs:
        chave = f"{esp} [{proj}]"
        r = sep_res[chave]
        ai = {c: float(np.mean(r["auc_int_cent"][c])) for c in INTENSIDADES}
        resumo_sep[chave] = {
            "dim_media": float(np.mean(r["dims"])),
            "d_prime": float(np.mean(r["d_prime"])),
            "auc_cent": float(np.mean(r["auc_cent"])),
            "auc_knn": float(np.mean(r["auc_knn"])),
            "auc_int_cent": ai,
            "auc_int_knn": {c: float(np.mean(r["auc_int_knn"][c])) for c in INTENSIDADES},
        }
        md.append(
            f"| {chave} | {np.mean(r['dims']):.0f} | {np.mean(r['d_prime']):.3f} | "
            f"{np.mean(r['auc_cent']):.3f} | {np.mean(r['auc_knn']):.3f} | "
            f"{ai['30dB']:.3f} | {ai['40dB']:.3f} | {ai['50dB']:.3f} | {ai['60dB']:.3f} | {ai['70dB']:.3f} |"
        )

    md += [
        "",
        "## 2. Deteccao sequencial fora da amostra (LOSO) vs Rayleigh-referencia",
        "",
        "| Metodo | Deteccao (/440) | FP lateral (/528) | FP ESP (/88) | Tempo medio / mediano (s) | McNemar alvos vs ref |",
        "|---|---:|---:|---:|---:|---|",
    ]
    resumo_det = {}
    for nome, c in det_res.items():
        m = ex.metricas(masc_all, c["detectado"], c["tempo_s"])
        sig = ex.significancia(sequencias, masc_all, c, ref_all)
        n_det = int(c["detectado"][masc_all["alvo_estimulo"]].sum())
        n_fpl = int(c["detectado"][masc_all["lateral"]].sum())
        n_fpe = int(c["detectado"][masc_all["alvo_esp"]].sum())
        resumo_det[nome] = {
            "metricas": m,
            "contagens": {"det": n_det, "fp_lateral": n_fpl, "fp_esp": n_fpe},
            "mcnemar_alvos": sig["alvos"],
            "mcnemar_laterais": sig["laterais"],
        }
        md.append(
            f"| {nome} | {n_det}/440 ({100*m['deteccao']:.1f}%) | "
            f"{n_fpl}/528 ({100*m['fp_lateral']:.1f}%) | "
            f"{n_fpe}/88 ({100*m['fp_alvo_esp']:.1f}%) | "
            f"{esvm.fmt_t(m['tempo_medio_s'])} / {esvm.fmt_t(m['tempo_mediano_s'])} | "
            f"{sig['alvos']['so_bruto']}-{sig['alvos']['so_hmm']} (p={sig['alvos']['p_valor']:.2g}) |"
        )

    m_ref = ref_all["metricas"]
    md.append(
        f"| **Rayleigh-referencia (FC, alfa=0,05, 3 consec.)** | "
        f"{int(ref_all['detectado'][masc_all['alvo_estimulo']].sum())}/440 ({100*m_ref['deteccao']:.1f}%) | "
        f"{int(ref_all['detectado'][masc_all['lateral']].sum())}/528 ({100*m_ref['fp_lateral']:.1f}%) | "
        f"{int(ref_all['detectado'][masc_all['alvo_esp']].sum())}/88 ({100*m_ref['fp_alvo_esp']:.1f}%) | "
        f"{esvm.fmt_t(m_ref['tempo_medio_s'])} / {esvm.fmt_t(m_ref['tempo_mediano_s'])} | referencia |"
    )

    with open(os.path.join(PASTA_SAIDA, "tabelas.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(PASTA_SAIDA, "resultados.json"), "w") as f:
        json.dump(
            {
                "segundos": time.time() - t0,
                "separabilidade": resumo_sep,
                "deteccao": resumo_det,
                "referencia": m_ref,
            },
            f,
            indent=2,
        )

    print(f"\nConcluido em {time.time() - t0:.1f} s. Resultados em {PASTA_SAIDA}")


if __name__ == "__main__":
    main()
