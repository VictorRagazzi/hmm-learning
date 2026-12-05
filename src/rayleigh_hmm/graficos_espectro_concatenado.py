"""Mapa de calor (tempo x frequencia) e histogramas da FFT concatenada por paciente.

Concatena as gravacoes na ordem do protocolo (ESP -> 30 -> 40 -> 50 -> 60 -> 70 dB)
usando o sinal oficial do experimento (canal FC, sem rejeicao) e gera uma figura por
participante com:
  - Painel superior: espectrograma da FFT normal por epoca (10 a 220 Hz), com
    divisorias entre os arquivos e marcacao da faixa-alvo (81-95 Hz).
  - Painel inferior: histograma da distribuicao das magnitudes FFT (dB re 1 uV)
    em cada arquivo.

Execucao (da raiz do repositorio):
    .venv/bin/python src/rayleigh_hmm/graficos_espectro_concatenado.py

Saidas:
    outputs/rayleigh_hmm/espectro_concatenado/<participante>_espectro_fft.png
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import dados
import experimento as ex

# ============================================================
# Configuracao
# ============================================================
ORDEM_CONDICOES = ["ESP", "30dB", "40dB", "50dB", "60dB", "70dB"]
FREQ_MIN_HZ = 10.0
FREQ_MAX_HZ = 220.0
FAIXA_ALVO_HZ = (81.0, 95.0)
PASTA_SAIDA = os.path.join(ex.PASTA_FIGURAS, "espectro_concatenado")
CORES_CONDICAO = {
    "ESP": "#7f7f7f",
    "30dB": "#4e79a7",
    "40dB": "#59a14f",
    "50dB": "#f28e2b",
    "60dB": "#e15759",
    "70dB": "#b07aa1",
}
TINTA = "#3d3d3a"
EPS_DB = 1e-12

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": TINTA,
        "xtick.color": TINTA,
        "ytick.color": TINTA,
        "font.size": 9.5,
    }
)


def fft_faixa_db(caminho):
    """Calcula magnitude single-sided da FFT por epoca em dB re 1 uV na faixa configurada.

    Normaliza por n_amostras (2 * |rfft| / n_amostras) para manter a mesma escala fisica
    entre arquivos com diferentes Fs (ex.: ESP a 1750 Hz e estimulos a 1000 Hz).
    """
    bruto = dados.carregar_x(caminho)
    sinal = dados.combinar_canais(bruto["x"], ex.SINAL["combinacao"], ex.SINAL["canais"])
    n_amostras = sinal.shape[1]
    freqs = np.fft.rfftfreq(n_amostras, d=1.0 / bruto["fs"])
    mascara = (freqs >= FREQ_MIN_HZ - 1e-6) & (freqs <= FREQ_MAX_HZ + 1e-6)
    espectro = np.abs(np.fft.rfft(sinal, axis=1))[:, mascara] * (2.0 / n_amostras)
    mag_uv = espectro * 1e6
    mag_db = 20.0 * np.log10(np.maximum(mag_uv, EPS_DB))
    return freqs[mascara], mag_db, float(n_amostras / bruto["fs"])


def carregar_por_participante():
    """Agrupa caminhos dos .mat por participante e condicao."""
    por_part = {}
    for caminho, part, cond in dados.listar_arquivos(ex.PASTA_DADOS):
        por_part.setdefault(part, {})[cond] = caminho
    return por_part


def plotar_participante(participante, caminhos_cond, pasta_saida):
    """Gera figura com espectrograma concatenado e histogramas por arquivo."""
    blocos = []
    freqs_ref = None
    inicio_s = 0.0

    for cond in ORDEM_CONDICOES:
        freqs, mag_db, dur_epoca = fft_faixa_db(caminhos_cond[cond])
        if freqs_ref is None:
            freqs_ref = freqs
        else:
            if freqs.shape != freqs_ref.shape or np.max(np.abs(freqs - freqs_ref)) > 1e-6:
                raise ValueError(
                    f"Grade de frequencias divergente em {participante}{cond}"
                )
        dur_s = mag_db.shape[0] * dur_epoca
        blocos.append(
            {
                "cond": cond,
                "mag_db": mag_db,
                "inicio_s": inicio_s,
                "fim_s": inicio_s + dur_s,
                "n_epocas": mag_db.shape[0],
            }
        )
        inicio_s += dur_s

    matriz_db = np.vstack([b["mag_db"] for b in blocos])  # (tempo_total, n_freqs)
    tempo_total = inicio_s
    vmin, vmax = np.percentile(matriz_db, [2, 98])
    hist_min, hist_max = np.percentile(matriz_db, [0.5, 99.5])

    fig = plt.figure(figsize=(15, 7.6))
    gs = fig.add_gridspec(
        2,
        len(ORDEM_CONDICOES),
        height_ratios=[2.35, 1.0],
        hspace=0.38,
        wspace=0.18,
    )

    # ---- Painel superior: mapa de calor tempo x frequencia ----
    ax_map = fig.add_subplot(gs[0, :])
    img = ax_map.imshow(
        matriz_db.T,
        aspect="auto",
        origin="lower",
        extent=[0.0, tempo_total, freqs_ref[0], freqs_ref[-1]],
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    ax_map.grid(False)

    # Faixa dos alvos ASSR (81-95 Hz)
    for f_lim in FAIXA_ALVO_HZ:
        ax_map.axhline(f_lim, color="white", ls=":", lw=0.8, alpha=0.65)
    ax_map.text(
        tempo_total * 0.005,
        FAIXA_ALVO_HZ[1] + 2.5,
        "alvos 81–95 Hz",
        color="white",
        fontsize=8,
        alpha=0.85,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.35, lw=0),
    )

    # Divisorias e rotulos dos arquivos
    for idx, b in enumerate(blocos):
        if idx > 0:
            ax_map.axvline(b["inicio_s"], color="white", ls="--", lw=1.2, alpha=0.9)
        meio_x = 0.5 * (b["inicio_s"] + b["fim_s"])
        if b["n_epocas"] <= 90:
            rotulo = f"{b['cond']}\n({b['n_epocas']} s)"
        else:
            rotulo = f"{b['cond']} ({b['n_epocas']} s)"
        if idx == 0 and b["n_epocas"] <= 90:
            pos_x, ha = 0.0, "left"
        elif idx == len(blocos) - 1:
            pos_x, ha = b["fim_s"], "right"
        else:
            pos_x, ha = meio_x, "center"
        ax_map.text(
            pos_x,
            FREQ_MAX_HZ + 3.0,
            rotulo,
            ha=ha,
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=CORES_CONDICAO[b["cond"]],
            linespacing=0.95,
        )

    ax_map.set_xlim(0.0, tempo_total)
    ax_map.set_ylim(FREQ_MIN_HZ, FREQ_MAX_HZ)
    ax_map.set_xlabel("Tempo concatenado (s)")
    ax_map.set_ylabel("Frequência (Hz)")
    ax_map.set_title(
        f"Participante {participante} — Evolução temporal da FFT (canal FC, {int(FREQ_MIN_HZ)}–{int(FREQ_MAX_HZ)} Hz)",
        loc="left",
        pad=22,
        fontsize=11.5,
        fontweight="bold",
        color=TINTA,
    )

    cbar = fig.colorbar(img, ax=ax_map, pad=0.012, aspect=26)
    cbar.set_label("Magnitude FFT (dB re 1 µV)")

    # ---- Painel inferior: histogramas por arquivo ----
    bins = np.linspace(hist_min, hist_max, 45)
    ax_hists = []
    for idx, b in enumerate(blocos):
        ax_h = fig.add_subplot(gs[1, idx], sharey=ax_hists[0] if ax_hists else None)
        ax_hists.append(ax_h)
        vals = b["mag_db"].ravel()
        med = float(np.median(vals))
        p95 = float(np.percentile(vals, 95))

        ax_h.hist(
            vals,
            bins=bins,
            density=True,
            color=CORES_CONDICAO[b["cond"]],
            alpha=0.78,
            edgecolor="white",
            linewidth=0.35,
        )
        ax_h.axvline(med, color=TINTA, ls="--", lw=1.1)
        ax_h.set_title(f"{b['cond']} (med {med:.1f} dB)", fontsize=9, color=TINTA)
        ax_h.text(
            0.97,
            0.92,
            f"p95: {p95:.1f}",
            transform=ax_h.transAxes,
            ha="right",
            va="top",
            fontsize=7.5,
            color=TINTA,
        )
        ax_h.set_xlim(hist_min, hist_max)
        ax_h.grid(axis="y", color="#e8e7e2", lw=0.7)
        if idx == 0:
            ax_h.set_ylabel("Densidade")
        else:
            plt.setp(ax_h.get_yticklabels(), visible=False)
        ax_h.set_xlabel("dB re 1 µV", fontsize=8.5)

    fig.subplots_adjust(left=0.06, right=0.96, top=0.90, bottom=0.09)
    destino = os.path.join(pasta_saida, f"{participante}_espectro_fft.png")
    fig.savefig(destino, dpi=150)
    plt.close(fig)
    return destino


def main():
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    por_part = carregar_por_participante()
    gerados = []
    for part in sorted(por_part):
        faltando = [c for c in ORDEM_CONDICOES if c not in por_part[part]]
        if faltando:
            raise FileNotFoundError(f"Participante {part} sem condicoes: {faltando}")
        destino = plotar_participante(part, por_part[part], PASTA_SAIDA)
        gerados.append(destino)
        print(f"Gerado: {destino}")
    print(f"Total de figuras geradas: {len(gerados)}")


if __name__ == "__main__":
    main()
