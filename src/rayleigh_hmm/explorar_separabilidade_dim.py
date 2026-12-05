"""Analise de separabilidade/distanciamento entre classes por dimensionalidade (LOSO).

Mede o quanto os dados de estimulo (30-70 dB, freqEstim 81-95 Hz) se distanciam
dos dados de ESP (81-95 Hz) em diferentes espacos de dimensionalidade, sempre
ajustando a transformacao nos 10 pacientes de treino e avaliando no paciente
held-out (LOSO, 11 folds, janela M = 10 s, canal FC sem rejeicao).

Espacos avaliados:
  - Rayleigh 1D: log(1 + Z_acum)
  - Janelado 14D: vetor causal por janela (atrasos + local/acum + fase + log N)
  - PCA linear: d em {2, 4, 6, 8, 10}
  - Embedding (RFF): d em {16, 32, 64, 128}
  - Kernel PCA (RBF): d em {4, 8, 16, 32, 64}

Metricas de distanciamento (todas fora da amostra, media nos 11 folds):
  - d_centroide: ||mu+ - mu-|| / sqrt(0.5 * (tr(Cov+) + tr(Cov-)))
  - d_prime (projecao nos centroides do treino): separacao 1D normalizada
  - AUC_centroide: AUC ROC da diferenca de distancias aos centroides (estilo k-means)
  - AUC_kNN: AUC ROC da fracao de vizinhos positivos (k=15) no treino (estilo kNN)
  - Silhouette medio entre classes (+1 vs -1) no espaco projetado

Saidas: results/rayleigh_hmm/exploratorio_svm_dim/separabilidade.md e .json
Execucao: .venv/bin/python src/rayleigh_hmm/explorar_separabilidade_dim.py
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

import explorar_svm_dim as esvm

PASTA_SAIDA = esvm.PASTA_SAIDA
M_JANELA = 10
SEMENTE = 42
K_KNN = 15
MAX_REF_KNN = 2000  # subamostra estratificada do treino para kNN rapido e balanceado
INTENSIDADES = ["30dB", "40dB", "50dB", "60dB", "70dB"]


def auc_roc(y_true, scores):
    """AUC ROC exata via posto de Mann-Whitney (sem sklearn)."""
    y = np.asarray(y_true) == 1
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    postos = stats.rankdata(scores)
    soma_pos = float(postos[y].sum())
    return (soma_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def silhouette_binario(Phi, y, rng, max_n=600):
    """Silhouette score medio entre duas classes (+1 vs -1) em subamostra balanceada."""
    idx_p = np.where(y == 1)[0]
    idx_n = np.where(y == -1)[0]
    np_s = min(max_n // 2, idx_p.size)
    nn_s = min(max_n // 2, idx_n.size)
    sel = np.concatenate([rng.choice(idx_p, np_s, replace=False), rng.choice(idx_n, nn_s, replace=False)])
    X = Phi[sel]
    ys = y[sel]
    sq = np.sum(X**2, axis=1, keepdims=True)
    D = np.sqrt(np.maximum(sq + sq.T - 2.0 * (X @ X.T), 0.0))
    sils = np.empty(X.shape[0])
    for i in range(X.shape[0]):
        mesma = (ys == ys[i])
        mesma[i] = False
        outra = ys != ys[i]
        a = D[i, mesma].mean() if np.any(mesma) else 0.0
        b = D[i, outra].mean()
        denom = max(a, b)
        sils[i] = (b - a) / denom if denom > 1e-12 else 0.0
    return float(sils.mean())


def ajustar_espaco(familia, dim, X_tr, y_tr, semente):
    rng = np.random.default_rng(semente)
    if familia == "Rayleigh-1D":
        esc = esvm.padronizar_ajustar(X_tr[:, :1])
        return {"familia": familia, "esc": esc}

    esc = esvm.padronizar_ajustar(X_tr)
    Xs = esvm.padronizar_aplicar(X_tr, esc)

    if familia == "Janelado-14D":
        return {"familia": familia, "esc": esc}

    if familia == "PCA":
        cov = (Xs.T @ Xs) / max(Xs.shape[0] - 1, 1)
        vals, vecs = linalg.eigh(cov)
        ordem = np.argsort(vals)[::-1]
        return {"familia": familia, "esc": esc, "V": vecs[:, ordem[:dim]]}

    if familia == "Embedding-RFF":
        gamma = esvm.estimar_gamma_mediana(Xs, rng)
        W = rng.normal(0.0, np.sqrt(2.0 * gamma), size=(Xs.shape[1], dim))
        b = rng.uniform(0.0, 2.0 * np.pi, size=(dim,))
        return {"familia": familia, "esc": esc, "W": W, "b": b}

    if familia == "KernelPCA-RBF":
        gamma = esvm.estimar_gamma_mediana(Xs, rng)
        idx_p = np.where(y_tr == 1)[0]
        idx_n = np.where(y_tr == -1)[0]
        n_m = min(400, idx_p.size + idx_n.size)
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
        k = int(min(dim, (vals > 1e-6).sum()))
        proj = vecs[:, :k] / np.sqrt(vals[:k])[None, :]
        return {
            "familia": familia,
            "esc": esc,
            "Z": Z,
            "Z_sq": np.sum(Z**2, axis=1)[None, :],
            "gamma": gamma,
            "mc": mc,
            "mt": mt,
            "proj": proj,
        }

    raise ValueError(familia)


def aplicar_espaco(X, trf):
    fam = trf["familia"]
    if fam == "Rayleigh-1D":
        return esvm.padronizar_aplicar(X[:, :1], trf["esc"])
    Xs = esvm.padronizar_aplicar(X, trf["esc"])
    if fam == "Janelado-14D":
        return Xs
    if fam == "PCA":
        return Xs @ trf["V"]
    if fam == "Embedding-RFF":
        return np.sqrt(2.0 / trf["b"].size) * np.cos(Xs @ trf["W"] + trf["b"])
    if fam == "KernelPCA-RBF":
        x_sq = np.sum(Xs**2, axis=1, keepdims=True)
        d2 = np.maximum(x_sq + trf["Z_sq"] - 2.0 * (Xs @ trf["Z"].T), 0.0)
        Kn = np.exp(-trf["gamma"] * d2)
        ml = Kn.mean(axis=1, keepdims=True)
        return (Kn - ml - trf["mc"] + trf["mt"]) @ trf["proj"]
    raise ValueError(fam)


def score_knn(Phi_tr, y_tr, Phi_te, rng, k=K_KNN):
    """Fracao de vizinhos positivos entre os k mais proximos no treino (balanceado)."""
    idx_p = np.where(y_tr == 1)[0]
    idx_n = np.where(y_tr == -1)[0]
    n_p = min(MAX_REF_KNN // 2, idx_p.size)
    n_n = min(MAX_REF_KNN // 2, idx_n.size)
    sel = np.concatenate([rng.choice(idx_p, n_p, replace=False), rng.choice(idx_n, n_n, replace=False)])
    R = Phi_tr[sel]
    yr = (y_tr[sel] == 1).astype(float)

    r_sq = np.sum(R**2, axis=1)[None, :]
    t_sq = np.sum(Phi_te**2, axis=1, keepdims=True)
    d2 = np.maximum(t_sq + r_sq - 2.0 * (Phi_te @ R.T), 0.0)
    idx_k = np.argpartition(d2, kth=k, axis=1)[:, :k]
    return yr[idx_k].mean(axis=1)


def avaliar_espaco_loso(sequencias, participantes, familia, dim):
    d_cents, d_primes, aucs_c, aucs_knn, sils = [], [], [], [], []
    aucs_por_int = {c: [] for c in INTENSIDADES}

    for fold, h in enumerate(participantes):
        rng = np.random.default_rng(SEMENTE + fold * 31 + dim)
        X_pos_tr = np.vstack([s["X"] for s in sequencias if s["participante"] != h and s["tipo"] == "alvo" and s["condicao"] != "ESP"])
        X_neg_tr = np.vstack([s["X"] for s in sequencias if s["participante"] != h and s["tipo"] == "alvo" and s["condicao"] == "ESP"])
        X_tr = np.vstack([X_pos_tr, X_neg_tr])
        y_tr = np.concatenate([np.ones(X_pos_tr.shape[0]), -np.ones(X_neg_tr.shape[0])])

        seq_h_pos = [s for s in sequencias if s["participante"] == h and s["tipo"] == "alvo" and s["condicao"] != "ESP"]
        seq_h_neg = [s for s in sequencias if s["participante"] == h and s["tipo"] == "alvo" and s["condicao"] == "ESP"]
        X_pos_te = np.vstack([s["X"] for s in seq_h_pos])
        X_neg_te = np.vstack([s["X"] for s in seq_h_neg])
        cond_pos_te = np.concatenate([np.full(s["n_janelas"], s["condicao"]) for s in seq_h_pos])
        X_te = np.vstack([X_pos_te, X_neg_te])
        y_te = np.concatenate([np.ones(X_pos_te.shape[0]), -np.ones(X_neg_te.shape[0])])

        trf = ajustar_espaco(familia, dim, X_tr, y_tr, semente=SEMENTE + fold * 100 + dim)
        Phi_tr = aplicar_espaco(X_tr, trf)
        Phi_te = aplicar_espaco(X_te, trf)

        # Centroides no treino
        mu_p = Phi_tr[y_tr == 1].mean(axis=0)
        mu_n = Phi_tr[y_tr == -1].mean(axis=0)

        # Metricas geometricas no held-out
        P_pos = Phi_te[y_te == 1]
        P_neg = Phi_te[y_te == -1]
        disp = np.sqrt(0.5 * (np.sum(P_pos.var(axis=0)) + np.sum(P_neg.var(axis=0))) + 1e-12)
        d_cents.append(float(np.linalg.norm(P_pos.mean(axis=0) - P_neg.mean(axis=0)) / disp))

        w = mu_p - mu_n
        nw = np.linalg.norm(w)
        w = w / nw if nw > 1e-12 else np.ones_like(w)
        proj_p = P_pos @ w
        proj_n = P_neg @ w
        d_primes.append(float((proj_p.mean() - proj_n.mean()) / np.sqrt(0.5 * (proj_p.var() + proj_n.var()) + 1e-12)))

        # Score estilo k-means / nearest centroid: dist(x, mu-) - dist(x, mu+)
        sc_cent = np.linalg.norm(Phi_te - mu_n, axis=1) - np.linalg.norm(Phi_te - mu_p, axis=1)
        aucs_c.append(auc_roc(y_te, sc_cent))

        # Score estilo kNN
        sc_knn = score_knn(Phi_tr, y_tr, Phi_te, rng, k=K_KNN)
        aucs_knn.append(auc_roc(y_te, sc_knn))

        # Silhouette
        sils.append(silhouette_binario(Phi_te, y_te, rng))

        # AUC por intensidade (usando nearest-centroid)
        sc_neg = sc_cent[y_te == -1]
        sc_pos_all = sc_cent[y_te == 1]
        for cond in INTENSIDADES:
            sc_c = sc_pos_all[cond_pos_te == cond]
            y_c = np.concatenate([np.ones(sc_c.size), -np.ones(sc_neg.size)])
            aucs_por_int[cond].append(auc_roc(y_c, np.concatenate([sc_c, sc_neg])))

    return {
        "familia": familia,
        "dim": dim,
        "d_centroide": float(np.mean(d_cents)),
        "d_prime": float(np.mean(d_primes)),
        "auc_centroide": float(np.mean(aucs_c)),
        "auc_knn": float(np.mean(aucs_knn)),
        "silhouette": float(np.mean(sils)),
        "auc_por_intensidade": {c: float(np.mean(v)) for c, v in aucs_por_int.items()},
    }


def main():
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    t0 = time.time()
    arqs = esvm.carregar_todos_coeficientes()
    seqs = esvm.construir_sequencias_para_m(arqs, M_JANELA)
    participantes = sorted({s["participante"] for s in seqs})

    configuracoes = [
        ("Rayleigh-1D", 1),
        ("Janelado-14D", 14),
        ("PCA", 2),
        ("PCA", 4),
        ("PCA", 6),
        ("PCA", 8),
        ("PCA", 10),
        ("Embedding-RFF", 16),
        ("Embedding-RFF", 32),
        ("Embedding-RFF", 64),
        ("Embedding-RFF", 128),
        ("KernelPCA-RBF", 4),
        ("KernelPCA-RBF", 8),
        ("KernelPCA-RBF", 16),
        ("KernelPCA-RBF", 32),
        ("KernelPCA-RBF", 64),
    ]

    resultados = []
    for fam, dim in configuracoes:
        r = avaliar_espaco_loso(seqs, participantes, fam, dim)
        resultados.append(r)
        print(
            f"{fam:14s} d={dim:3d} | d_cent={r['d_centroide']:.3f} | d'={r['d_prime']:.3f} | "
            f"AUC_cent={r['auc_centroide']:.3f} | AUC_kNN={r['auc_knn']:.3f} | Sil={r['silhouette']:.3f}",
            flush=True,
        )

    md = [
        "# Separabilidade geometrica entre Estimulo (30-70 dB) e ESP por dimensionalidade (LOSO)",
        "",
        f"Janela M = {M_JANELA} s, canal FC sem rejeicao, media nos 11 folds held-out.",
        "",
        "| Espaco | Dim | d_centroide | d' (Fisher) | AUC Centroide | AUC kNN (k=15) | Silhouette | 30dB | 40dB | 50dB | 60dB | 70dB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in resultados:
        ai = r["auc_por_intensidade"]
        md.append(
            f"| {r['familia']} | {r['dim']} | {r['d_centroide']:.3f} | {r['d_prime']:.3f} | "
            f"{r['auc_centroide']:.3f} | {r['auc_knn']:.3f} | {r['silhouette']:.3f} | "
            f"{ai['30dB']:.3f} | {ai['40dB']:.3f} | {ai['50dB']:.3f} | {ai['60dB']:.3f} | {ai['70dB']:.3f} |"
        )

    with open(os.path.join(PASTA_SAIDA, "separabilidade.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(PASTA_SAIDA, "separabilidade.json"), "w") as f:
        json.dump({"m": M_JANELA, "segundos": time.time() - t0, "resultados": resultados}, f, indent=2)
    print(f"\nConcluido em {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
