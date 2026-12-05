"""Exploratorio: visao macro por frequencia (5 caracteristicas + PCA 2D e Kernel PCA 2D).

Cada ponto representa uma sequencia completa (participante x condicao x frequencia)
no canal FC (sem rejeicao de artefatos): 440 alvos 30-70 dB, 88 alvos ESP e
528 laterais (1056 pontos no total).

Caracteristicas macro (exatamente 5):
  1. rayleigh_z     - Z de Rayleigh usando todas as epocas da gravacao
  2. entropia_fase  - entropia de Shannon normalizada (0..1) do histograma de fases (12 bins)
  3. autocorr_fase  - media de cos(theta_t - theta_{t-1}) entre epocas consecutivas
  4. razao_energia  - potencia media no bin f / potencia media na banda de ruido (70-79, 98-107 Hz)
  5. cv_amplitude   - coeficiente de variacao (dp / media) da amplitude |X_t(f)|

Saidas em results/rayleigh_hmm/exploratorio_macro/:
  - tabelas.md, resultados.json
  - pca_kpca_2d.png (projecao 2D de PCA e Kernel PCA colorida por condicao)

Execucao: .venv/bin/python src/rayleigh_hmm/explorar_macro_frequencia.py
"""

import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg, stats

DIR_ATUAL = os.path.dirname(os.path.abspath(__file__))
if DIR_ATUAL not in sys.path:
    sys.path.insert(0, DIR_ATUAL)

import dados
import experimento as ex

# ============================================================
# Configuracao
# ============================================================
PASTA_SAIDA = os.path.join(ex.PASTA_RESULTADOS, "exploratorio_macro")
BANDA_RUIDO = list(range(70, 80)) + list(range(98, 108))
N_BINS_ENTROPIA = 12
CONDICOES_ORDEM = ["ESP", "30dB", "40dB", "50dB", "60dB", "70dB"]
CARACTERISTICAS = [
    ("rayleigh_z", "Rayleigh Z"),
    ("entropia_fase", "Entropia de fase"),
    ("autocorr_fase", "Autocorrelacao de fase"),
    ("razao_energia", "Razao de energia"),
    ("cv_amplitude", "CV da amplitude"),
]


def auc_roc(y_pos, valores):
    """AUC ROC via Mann-Whitney (valores maiores = mais positivo)."""
    y = np.asarray(y_pos, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    postos = stats.rankdata(valores)
    return float((postos[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def extrair_pontos_macro():
    pontos = []
    for caminho, participante, condicao in dados.listar_arquivos(ex.PASTA_DADOS):
        bruto = dados.carregar_x(caminho)
        sinal = dados.combinar_canais(bruto["x"], ex.SINAL["combinacao"], ex.SINAL["canais"])
        n_epocas, n_amostras = sinal.shape
        freqs_fft = np.fft.rfftfreq(n_amostras, d=1.0 / bruto["fs"])
        espectro = np.fft.rfft(sinal, axis=1)  # (epocas, freqs)

        def idx_f(freqs):
            return np.array([int(np.argmin(np.abs(freqs_fft - f))) for f in freqs])

        pot_ruido = float(np.mean(np.abs(espectro[:, idx_f(BANDA_RUIDO)]) ** 2))

        for tipo, freqs in (("alvo", bruto["freq_estim"]), ("lateral", bruto["bins_m"])):
            coefs = espectro[:, idx_f(freqs)]  # (epocas, F)
            for i, freq in enumerate(freqs):
                c = coefs[:, i]
                amp = np.abs(c)
                ang = np.angle(c)
                fases = c / (amp + dados.EPS)

                # 1) Rayleigh Z na gravacao inteira
                z = float(np.abs(fases.sum()) ** 2 / n_epocas)

                # 2) Entropia de Shannon normalizada do histograma de fases
                cont, _ = np.histogram(ang, bins=N_BINS_ENTROPIA, range=(-np.pi, np.pi))
                p = cont / cont.sum()
                p_nz = p[p > 0]
                entropia = float(-np.sum(p_nz * np.log(p_nz)) / np.log(N_BINS_ENTROPIA))

                # 3) Autocorrelacao de fase passo a passo: media de cos(theta_t - theta_{t-1})
                autocorr = float(np.mean(np.cos(np.diff(ang))))

                # 4) Razao de energia espectral: potencia no bin / potencia na banda de ruido
                razao_en = float(np.mean(amp**2) / (pot_ruido + dados.EPS))

                # 5) Coeficiente de variacao da amplitude
                cv_amp = float(np.std(amp) / (np.mean(amp) + dados.EPS))

                pontos.append(
                    {
                        "participante": participante,
                        "condicao": condicao,
                        "tipo": tipo,
                        "grupo": "Lateral" if tipo == "lateral" else ("ESP" if condicao == "ESP" else "Estimulo"),
                        "frequencia_hz": float(freq),
                        "n_epocas": int(n_epocas),
                        "rayleigh_z": z,
                        "entropia_fase": entropia,
                        "autocorr_fase": autocorr,
                        "razao_energia": razao_en,
                        "cv_amplitude": cv_amp,
                    }
                )
    return pontos


def pca_2d(X):
    cov = (X.T @ X) / max(X.shape[0] - 1, 1)
    vals, vecs = linalg.eigh(cov)
    ordem = np.argsort(vals)[::-1]
    vals = np.maximum(vals[ordem], 0.0)
    vecs = vecs[:, ordem]
    var_exp = vals[:2] / max(vals.sum(), 1e-12)
    return X @ vecs[:, :2], var_exp, vecs[:, :2]


def kernel_pca_2d(X):
    sq = np.sum(X**2, axis=1, keepdims=True)
    d2 = np.maximum(sq + sq.T - 2.0 * (X @ X.T), 0.0)
    med = float(np.median(d2[np.triu_indices(X.shape[0], k=1)]))
    gamma = 1.0 / (2.0 * max(med, 1e-8))
    K = np.exp(-gamma * d2)
    mc = K.mean(axis=0, keepdims=True)
    Kc = K - mc - mc.T + float(K.mean())
    vals, vecs = linalg.eigh(Kc)
    ordem = np.argsort(vals)[::-1]
    vals, vecs = np.maximum(vals[ordem], 1e-12), vecs[:, ordem]
    proj = vecs[:, :2] * np.sqrt(vals[:2])[None, :]
    return proj, gamma


def gerar_grafico(pontos, Z_pca, var_exp, Z_kpca, caminho_png):
    grupos = [p["grupo"] for p in pontos]
    conds = [p["condicao"] for p in pontos]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=150)
    estilos = [
        ("Lateral", lambda g, c: g == "Lateral", "#9e9e9e", "o", 18, 0.35),
        ("ESP (alvo)", lambda g, c: g == "ESP", "#1f77b4", "s", 28, 0.75),
        ("30 dB", lambda g, c: g == "Estimulo" and c == "30dB", "#ffbb78", "^", 28, 0.70),
        ("40 dB", lambda g, c: g == "Estimulo" and c == "40dB", "#ff7f0e", "^", 30, 0.75),
        ("50 dB", lambda g, c: g == "Estimulo" and c == "50dB", "#d62728", "^", 32, 0.80),
        ("60 dB", lambda g, c: g == "Estimulo" and c == "60dB", "#9467bd", "D", 32, 0.85),
        ("70 dB", lambda g, c: g == "Estimulo" and c == "70dB", "#2ca02c", "D", 34, 0.90),
    ]

    for ax, Z, titulo, xl, yl in (
        (
            axes[0],
            Z_pca,
            f"PCA 2D ({100*var_exp.sum():.1f}% var. explicada)",
            f"PC1 ({100*var_exp[0]:.1f}%)",
            f"PC2 ({100*var_exp[1]:.1f}%)",
        ),
        (axes[1], Z_kpca, "Kernel PCA 2D (RBF)", "KPC1", "KPC2"),
    ):
        for rotulo, fn, cor, marc, tam, alfa in estilos:
            idx = [i for i, (g, c) in enumerate(zip(grupos, conds)) if fn(g, c)]
            ax.scatter(Z[idx, 0], Z[idx, 1], c=cor, marker=marc, s=tam, alpha=alfa, edgecolors="none", label=rotulo)
        ax.set_title(titulo, fontsize=11)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, fontsize=9)
    fig.suptitle("Visao macro por frequencia (1056 pontos, canal FC, 5 caracteristicas)", fontsize=12)
    plt.tight_layout(rect=[0, 0.07, 1, 0.95])
    fig.savefig(caminho_png)
    plt.close(fig)


def main():
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    pontos = extrair_pontos_macro()

    # Matriz para projecoes (log1p em rayleigh_z e razao_energia para nao distorcer a escala)
    X_raw = np.array(
        [
            [
                np.log1p(p["rayleigh_z"]),
                p["entropia_fase"],
                p["autocorr_fase"],
                np.log1p(p["razao_energia"]),
                p["cv_amplitude"],
            ]
            for p in pontos
        ],
        dtype=float,
    )
    Xs = (X_raw - X_raw.mean(axis=0)) / np.where(X_raw.std(axis=0) < 1e-8, 1.0, X_raw.std(axis=0))

    Z_pca, var_exp, loadings = pca_2d(Xs)
    Z_kpca, gamma = kernel_pca_2d(Xs)
    caminho_png = os.path.join(PASTA_SAIDA, "pca_kpca_2d.png")
    gerar_grafico(pontos, Z_pca, var_exp, Z_kpca, caminho_png)

    # Tabela 1: separacao isolada de cada caracteristica
    idx_est = np.array([p["grupo"] == "Estimulo" for p in pontos])
    idx_esp = np.array([p["grupo"] == "ESP" for p in pontos])
    idx_lat = np.array([p["grupo"] == "Lateral" for p in pontos])

    md = [
        "# Visao macro por frequencia (canal FC, 1056 pontos, 5 caracteristicas)",
        "",
        "Cada ponto e uma sequencia completa (participante x condicao x frequencia): 440 alvos com estimulo (30-70 dB), 88 alvos ESP e 528 laterais.",
        "",
        "## 1. Separacao isolada de cada caracteristica (media / mediana)",
        "",
        "| Caracteristica | Estimulo (n=440) | ESP (n=88) | Lateral (n=528) | AUC Est vs ESP (p) | AUC Est vs Lat (p) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    res_carac = {}
    for chave, nome in CARACTERISTICAS:
        v = np.array([p[chave] for p in pontos])
        ve, vesp, vlat = v[idx_est], v[idx_esp], v[idx_lat]
        # Direcao: para entropia_fase e cv_amplitude, valores menores podem indicar sinal; reporta AUC com sinal natural
        auc_esp = auc_roc(np.concatenate([np.ones(ve.size), np.zeros(vesp.size)]), np.concatenate([ve, vesp]))
        p_esp = float(stats.mannwhitneyu(ve, vesp, alternative="two-sided").pvalue)
        auc_lat = auc_roc(np.concatenate([np.ones(ve.size), np.zeros(vlat.size)]), np.concatenate([ve, vlat]))
        p_lat = float(stats.mannwhitneyu(ve, vlat, alternative="two-sided").pvalue)
        # Mostra direcao efetiva (max(auc, 1-auc)) quando invertida, sinalizando com (-)
        s_esp = f"{1-auc_esp:.3f} (-)" if auc_esp < 0.5 else f"{auc_esp:.3f}"
        s_lat = f"{1-auc_lat:.3f} (-)" if auc_lat < 0.5 else f"{auc_lat:.3f}"
        res_carac[chave] = {
            "estimulo_media": float(ve.mean()),
            "estimulo_mediana": float(np.median(ve)),
            "esp_media": float(vesp.mean()),
            "esp_mediana": float(np.median(vesp)),
            "lateral_media": float(vlat.mean()),
            "lateral_mediana": float(np.median(vlat)),
            "auc_est_vs_esp": auc_esp,
            "p_est_vs_esp": p_esp,
            "auc_est_vs_lat": auc_lat,
            "p_est_vs_lat": p_lat,
        }
        md.append(
            f"| {nome} | {ve.mean():.3f} / {np.median(ve):.3f} | "
            f"{vesp.mean():.3f} / {np.median(vesp):.3f} | "
            f"{vlat.mean():.3f} / {np.median(vlat):.3f} | "
            f"{s_esp} (p={p_esp:.2g}) | {s_lat} (p={p_lat:.2g}) |"
        )

    # Tabela 2: mediana por intensidade (alvos)
    md += [
        "",
        "## 2. Mediana nos alvos por condicao",
        "",
        "| Condicao | " + " | ".join(nome for _, nome in CARACTERISTICAS) + " |",
        "|---|" + "---:|" * len(CARACTERISTICAS),
    ]
    for cond in CONDICOES_ORDEM:
        sub = [p for p in pontos if p["tipo"] == "alvo" and p["condicao"] == cond]
        vals = [f"{np.median([p[ch] for p in sub]):.3f}" for ch, _ in CARACTERISTICAS]
        md.append(f"| {cond} | " + " | ".join(vals) + " |")

    # Tabela 3: pesos da PCA 2D
    md += [
        "",
        f"## 3. Pesos (loadings) da PCA 2D (PC1 = {100*var_exp[0]:.1f}%, PC2 = {100*var_exp[1]:.1f}%)",
        "",
        "| Caracteristica (padronizada) | PC1 | PC2 |",
        "|---|---:|---:|",
    ]
    nomes_pad = ["log(1 + Rayleigh Z)", "Entropia de fase", "Autocorrelacao de fase", "log(1 + Razao energia)", "CV da amplitude"]
    for i, nm in enumerate(nomes_pad):
        md.append(f"| {nm} | {loadings[i, 0]:+.3f} | {loadings[i, 1]:+.3f} |")

    with open(os.path.join(PASTA_SAIDA, "tabelas.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(PASTA_SAIDA, "resultados.json"), "w") as f:
        json.dump(
            {
                "n_pontos": len(pontos),
                "caracteristicas": res_carac,
                "pca_var_explicada": var_exp.tolist(),
                "pca_loadings": loadings.tolist(),
                "kpca_gamma": gamma,
                "grafico": caminho_png,
            },
            f,
            indent=2,
        )

    print("\n".join(md))
    print(f"\nGrafico salvo em: {caminho_png}")


if __name__ == "__main__":
    main()
