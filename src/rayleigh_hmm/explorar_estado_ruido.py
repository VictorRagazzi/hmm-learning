"""Exploratorio: estado oculto de ruido (limpo / ruidoso) para ponderar o Rayleigh acumulado.

Ideia: uma epoca ruidosa (artefato, musculo) tem fase ~aleatoria no bin-alvo e dilui o
Rayleigh acumulado. Um HMM de 2 estados (0 = limpo, 1 = ruidoso) sobre a potencia de ruido
por epoca (bins 70-79 e 98-107 Hz, que nao contem alvos 81..95 nem laterais 82..96) estima,
de forma causal (posteriori filtrada), P(limpo) por epoca. As epocas sao ponderadas no Rayleigh:

    u_n = X_n(f) / |X_n(f)|;  Z_w = |soma w_n u_n|^2 / soma w_n^2;  N_eff = (soma w_n)^2 / soma w_n^2.

Sob H0 (pesos independentes das fases-alvo, pois vem de outros bins) Z_w ~ Exp(1) e p = exp(-Z_w).
N_eff substitui N na media da emissao Presente.

Ponderacoes: peso_hmm (w = P(limpo)), rejeita_hmm (w = 1 se P(limpo) >= 0,5, senao 0),
peso_inverso (w = 1 / potencia de ruido normalizada; baseline sem Markov), sem_peso (Z oficial).

Bracos (LOSO, 11 folds; HMM de ruido ajustado por Baum-Welch no treino; teto de FP lateral por
fold = FP do bruto_referencia no treino sem ponderar): Rayleigh-W fixo (alfa 0,05, 3 consecutivas),
Rayleigh-W otimizado (alfa x regra no treino) e HMM-W (HMM oficial de 2 estados com Viterbi
causal, emissoes ajustadas em Z_w do treino).

Saidas: results/rayleigh_hmm/exploratorio_estado_ruido/{tabelas.md,resultados.json}
Execucao: .venv/bin/python src/rayleigh_hmm/explorar_estado_ruido.py   (--teste 0,1 = so 2 folds, so imprime)
"""

import argparse
import itertools
import json
import multiprocessing as mp
import os
import time

import numpy as np
from scipy import stats

import dados
import experimento as ex
import explorar_loso as el
from explorar_busca import GRADE_A01, GRADE_A10, GRADE_PI
from explorar_calibracao_50_70 import ajustar_emissao_real
from explorar_loso_fc import teto_referencia

# ---------------- configuracao ----------------
PASTA = os.path.join(ex.PASTA_RESULTADOS, "exploratorio_estado_ruido")
N_PROCESSOS = 11
FAIXAS_RUIDO_HZ = ((70, 79), (98, 107))  # inclusivas; fora de alvos (81..95) e laterais (82..96)
N_CALIBRACAO = 30  # epocas iniciais cuja mediana normaliza log-potencia de ruido
LIMIAR_LIMPO = 0.5  # rejeita_hmm: w = 1 se P(limpo) >= limiar
PONDERACOES = ("peso_hmm", "rejeita_hmm", "peso_inverso")
TODAS_PONDERACOES = ("sem_peso",) + PONDERACOES
CONDICOES = ("30dB", "40dB", "50dB", "60dB", "70dB")
EM_MAX_ITER, EM_TOL, VAR_MIN = 50, 1e-4, 1e-3
ALFA_NULO = 0.05

# Estado global lido pelos processos filhos (fork)
SEQ = None
REC = None
SEQ_REC = None
SEQW = {}


# ---------------- dados ----------------
def indices_ruido(freqs_fft):
    """Indices na grade rfft dos bins inteiros das faixas de ruido (checa que estao na grade)."""
    hz = np.concatenate([np.arange(a, b + 1) for a, b in FAIXAS_RUIDO_HZ]).astype(float)
    idx = np.array([int(np.argmin(np.abs(freqs_fft - f))) for f in hz])
    if np.max(np.abs(freqs_fft[idx] - hz)) > 1e-6:
        raise ValueError("bins de ruido fora da grade da FFT")
    return idx


def carregar_registros():
    """Por arquivo: fasores unitarios de alvos e laterais e log-potencia de ruido normalizada.

    Mesma ordem e mesmos descartes de ex.carregar_sequencias; devolve tambem o mapa
    sequencia -> (registro, tipo, coluna).
    """
    registros, mapa = [], []
    for caminho, participante, condicao in dados.listar_arquivos(ex.PASTA_DADOS):
        bruto = dados.carregar_x(caminho)
        d = dados.coeficientes_do_sinal(bruto, **ex.SINAL)
        n_janelas = d["n_epocas"] // ex.EPOCAS_POR_JANELA
        if n_janelas < ex.MINIMO_AVALIACOES:
            continue
        n_use = n_janelas * ex.EPOCAS_POR_JANELA
        sinal = dados.combinar_canais(bruto["x"], ex.SINAL["combinacao"], ex.SINAL["canais"])
        espectro = np.fft.rfft(sinal, axis=1)
        freqs_fft = np.fft.rfftfreq(sinal.shape[1], d=1.0 / d["fs"])
        pot = (np.abs(espectro[:, indices_ruido(freqs_fft)]) ** 2).mean(axis=1)
        y = np.log(pot)[:n_use]
        y = y - np.median(y[:N_CALIBRACAO])
        u = {t: d[c][:n_use] / (np.abs(d[c][:n_use]) + dados.EPS)
             for t, c in (("alvo", "coef_alvo"), ("lateral", "coef_lateral"))}
        r = len(registros)
        registros.append({"participante": participante, "condicao": condicao, "y": y, "u": u,
                          "n_janelas": n_janelas})
        for tipo, n_f in (("alvo", len(d["freq_estim"])), ("lateral", len(d["bins_m"]))):
            mapa.extend((r, tipo, i) for i in range(n_f))
    return registros, mapa


# ---------------- HMM de ruido (Baum-Welch, 2 estados gaussianos) ----------------
def _prob_emissao(y, mu, sd):
    lb = -0.5 * ((y[:, None] - mu[None, :]) / sd[None, :]) ** 2 - np.log(sd)[None, :]
    return np.exp(lb - lb.max(axis=1, keepdims=True))  # escala por passo nao altera posterioris


def _forward(b, pi, A):
    """alfa filtrado (T, 2), normalizado por passo; c = constantes de escala."""
    T = b.shape[0]
    alfa, c = np.empty((T, 2)), np.empty(T)
    a = pi * b[0]
    c[0] = a.sum()
    alfa[0] = a / c[0]
    for t in range(1, T):
        a = (alfa[t - 1] @ A) * b[t]
        c[t] = a.sum()
        alfa[t] = a / c[t]
    return alfa, c


def _backward(b, A, c):
    T = b.shape[0]
    beta = np.ones((T, 2))
    for t in range(T - 2, -1, -1):
        beta[t] = (A @ (b[t + 1] * beta[t + 1])) / c[t + 1]
    return beta


def ajustar_hmm_ruido(ys):
    """EM sobre varias sequencias (pooled). Estado 0 = limpo (menor media), 1 = ruidoso."""
    todos = np.concatenate(ys)
    mu = np.array([np.quantile(todos, 0.25), np.quantile(todos, 0.90)])
    sd = np.array([todos.std() * 0.5, todos.std()])
    pi, A = np.array([0.9, 0.1]), np.array([[0.95, 0.05], [0.2, 0.8]])
    n_iter = 0
    for n_iter in range(1, EM_MAX_ITER + 1):
        s_pi, s_xi = np.zeros(2), np.zeros((2, 2))
        s_g, s_gy, s_gy2 = np.zeros(2), np.zeros(2), np.zeros(2)
        for y in ys:
            b = _prob_emissao(y, mu, sd)
            alfa, c = _forward(b, pi, A)
            beta = _backward(b, A, c)
            g = alfa * beta
            g /= g.sum(axis=1, keepdims=True)
            xi = alfa[:-1, :, None] * A[None] * (b[1:] * beta[1:])[:, None, :]
            xi /= xi.sum(axis=(1, 2), keepdims=True)
            s_pi += g[0]
            s_xi += xi.sum(axis=0)
            s_g += g.sum(axis=0)
            s_gy += g.T @ y
            s_gy2 += g.T @ y**2
        novo_pi, novo_A = s_pi / s_pi.sum(), s_xi / s_xi.sum(axis=1, keepdims=True)
        novo_mu = s_gy / s_g
        novo_sd = np.sqrt(np.maximum(s_gy2 / s_g - novo_mu**2, VAR_MIN))
        delta = max(np.abs(novo_mu - mu).max(), np.abs(novo_sd - sd).max(), np.abs(novo_A - A).max())
        pi, A, mu, sd = novo_pi, novo_A, novo_mu, novo_sd
        if delta < EM_TOL:
            break
    if mu[0] > mu[1]:  # rotulo: estado 1 = maior media
        mu, sd, pi, A = mu[::-1].copy(), sd[::-1].copy(), pi[::-1].copy(), A[::-1, ::-1].copy()
    # fracao estacionaria de ruidoso
    autoval, autovet = np.linalg.eig(A.T)
    est = np.real(autovet[:, np.argmax(np.real(autoval))])
    est = est / est.sum()
    return {"mu": mu.tolist(), "sd": sd.tolist(), "pi": pi.tolist(), "A": A.tolist(),
            "fracao_estacionaria_ruidoso": float(est[1]), "n_iter": n_iter, "delta_final": float(delta)}


def p_limpo_filtrada(y, modelo):
    """P(limpo | y_1..y_n) causal (so forward)."""
    mu, sd = np.array(modelo["mu"]), np.array(modelo["sd"])
    alfa, _ = _forward(_prob_emissao(y, mu, sd), np.array(modelo["pi"]), np.array(modelo["A"]))
    return alfa[:, 0]


# ---------------- Rayleigh ponderado ----------------
def pesos(y, p_limpo, ponderacao):
    if ponderacao == "sem_peso":
        return np.ones_like(y)
    if ponderacao == "peso_hmm":
        return p_limpo
    if ponderacao == "rejeita_hmm":
        return (p_limpo >= LIMIAR_LIMPO).astype(float)
    if ponderacao == "peso_inverso":
        return np.exp(-y)  # 1 / potencia de ruido (escala nao altera Z_w nem N_eff)
    raise ValueError(ponderacao)


def z_ponderado(u, w):
    """Z_w e N_eff nos passos de EPOCAS_POR_JANELA epocas. u: (n, F); w: (n,). Retorna (K, F) e (K,)."""
    passo = np.arange(ex.EPOCAS_POR_JANELA, len(w) + 1, ex.EPOCAS_POR_JANELA) - 1
    soma = np.cumsum(w[:, None] * u, axis=0)[passo]
    w1, w2 = np.cumsum(w)[passo], np.cumsum(w**2)[passo]
    ok = w2 > 1e-12
    z = np.where(ok[:, None], np.abs(soma) ** 2 / np.where(ok, w2, 1.0)[:, None], 0.0)
    neff = np.where(ok, w1**2 / np.where(ok, w2, 1.0), 0.0)
    return z, neff


def preparar_fold(fold):
    """Ajusta o HMM de ruido nos recordings de treino e calcula Z_w de todas as sequencias."""
    participantes = sorted({r["participante"] for r in REC})
    h = participantes[fold]
    modelo = ajustar_hmm_ruido([r["y"] for r in REC if r["participante"] != h])
    z_reg = {w: [] for w in TODAS_PONDERACOES}
    diag = []
    for r in REC:
        pl = p_limpo_filtrada(r["y"], modelo)
        if r["participante"] == h:
            diag.append({"condicao": r["condicao"], "n_epocas": len(pl), "n_ruidoso": int((pl < LIMIAR_LIMPO).sum())})
        for w in TODAS_PONDERACOES:
            peso = pesos(r["y"], pl, w)
            z_reg[w].append({t: z_ponderado(r["u"][t], peso) for t in ("alvo", "lateral")})
    zs = {w: [(z_reg[w][r][t][0][:, c], z_reg[w][r][t][1]) for r, t, c in SEQ_REC] for w in TODAS_PONDERACOES}
    return {"fold": fold, "participante": h, "modelo": modelo, "z": zs, "diag": diag}


def sequencias_ponderadas(zs):
    """Copia das sequencias oficiais com z := Z_w e n_ep := N_eff."""
    return [{**s, "z": z, "n_ep": neff} for s, (z, neff) in zip(SEQ, zs)]


# ---------------- um (fold, ponderacao) ----------------
def tarefa(args):
    fold, ponderacao = args
    t0 = time.time()
    seq_w = SEQW[(fold, ponderacao)]
    participantes = sorted({s["participante"] for s in SEQ})
    h = participantes[fold]
    i_tr = [i for i, s in enumerate(SEQ) if s["participante"] != h]
    i_h = [i for i, s in enumerate(SEQ) if s["participante"] == h]
    seq_tr, seq_h = [seq_w[i] for i in i_tr], [seq_w[i] for i in i_h]
    teto = teto_referencia([SEQ[i] for i in i_tr], ex.mascaras([SEQ[i] for i in i_tr]))  # oficial, sem peso
    masc_tr, masc_h = ex.mascaras(seq_tr), ex.mascaras(seq_h)
    saida = {"fold": fold, "ponderacao": ponderacao, "participante": h, "indices_h": i_h, "teto_treino": teto}

    def grupos_z(seqs):
        return [(idx, dur, np.stack([seqs[i]["z"] for i in idx])) for idx, dur in ex.indices_por_comprimento(seqs)]

    def aplicar_bruto(alfa, regra):
        gd = [(idx, *ex.indicadores(np.exp(-z) <= alfa), dur) for idx, dur, z in grupos_z(seq_h)]
        return ex.decidir(gd, len(seq_h), regra)

    # a. Rayleigh-W fixo (referencia, sem ajuste)
    det, tempo = aplicar_bruto(ex.REFERENCIA_BRUTO["alfa"], ex.REFERENCIA_BRUTO["regra"])
    saida["fixo"] = {"detectado_h": det, "tempo_h": tempo}

    # b. Rayleigh-W otimizado (alfa x regra no treino, sob o teto)
    melhores, _ = ex.buscar_bruto(seq_tr, masc_tr, teto)
    melhor = ex.melhor_geral(melhores)
    if melhor is None:
        det, tempo, esc = np.zeros(len(seq_h), bool), np.full(len(seq_h), np.nan), None
    else:
        det, tempo = aplicar_bruto(melhor["alfa"], melhor["regra"])
        esc = {"alfa": melhor["alfa"], "regra": melhor["regra"], "metricas_treino": melhor["metricas"]}
    saida["otimizado"] = {"detectado_h": det, "tempo_h": tempo, "escolha": esc}

    # c. HMM-W: HMM oficial de 2 estados (Viterbi causal) com emissoes ajustadas em Z_w do treino
    emi = ajustar_emissao_real(seq_tr, CONDICOES)
    grupos_tr = el.grupos_log_em(seq_tr, emi)
    melhores = {}
    for p1, a01, a10 in itertools.product(GRADE_PI, GRADE_A01, GRADE_A10):
        pi = np.array([1.0 - p1, p1])
        A = np.array([[1.0 - a01, a01], [a10, 1.0 - a10]])
        ex.avaliar_regras(seq_tr, masc_tr, el.detectores_hmm(grupos_tr, pi, A),
                          {"pi": pi.tolist(), "A": A.tolist()}, melhores, teto)
    melhor = ex.melhor_geral(melhores)
    if melhor is None:
        det, tempo, esc = np.zeros(len(seq_h), bool), np.full(len(seq_h), np.nan), None
    else:
        pi, A = np.array(melhor["pi"]), np.array(melhor["A"])
        gd_h = el.detectores_hmm(el.grupos_log_em(seq_h, emi), pi, A)
        det, tempo = ex.decidir(gd_h, len(seq_h), melhor["regra"])
        esc = {"pi": melhor["pi"], "A": melhor["A"], "regra": melhor["regra"], "metricas_treino": melhor["metricas"]}
    saida["hmm"] = {"detectado_h": det, "tempo_h": tempo, "escolha": esc}
    saida["fp_lateral_h"] = {k: float(saida[k]["detectado_h"][masc_h["lateral"]].mean()) for k in ("fixo", "otimizado", "hmm")}
    saida["segundos"] = time.time() - t0
    return saida


# ---------------- testes pareados e tabelas ----------------
def tempo_censurado(seqs, masc, c):
    dur = np.array([s["duracao_gravacao_s"] for s in seqs])
    t = np.where(c["detectado"], c["tempo_s"], dur)
    return t[masc["alvo_estimulo"]]


def pareado(seqs, masc, a, b):
    """McNemar (alvos, laterais, ESP) + Wilcoxon do tempo (ambos detectaram) e do tempo censurado."""
    sig = ex.significancia(seqs, masc, a, b)  # so_bruto = so A; so_hmm = so B
    ambos = masc["alvo_estimulo"] & a["detectado"] & b["detectado"]
    d = a["tempo_s"][ambos] - b["tempo_s"][ambos]
    pw = sig["tempo"]["p_valor"]
    ta, tb = tempo_censurado(seqs, masc, a), tempo_censurado(seqs, masc, b)
    dc = ta - tb
    pc = float(stats.wilcoxon(ta, tb).pvalue) if np.any(dc != 0) else None
    return {"mcnemar": {k: sig[k] for k in ("alvos", "laterais", "esp")},
            "tempo": {"n_pares": int(ambos.sum()), "a_mais_rapido": int((d < 0).sum()), "a_mais_lento": int((d > 0).sum()),
                      "iguais": int((d == 0).sum()), "dif_media_s": float(d.mean()) if ambos.sum() else 0.0, "p_valor": pw},
            "tempo_censurado": {"dif_media_s": float(dc.mean()), "p_valor": pc}}


def fmt_p(p):
    return "-" if p is None else f"{p:.3g}"


def pct(x):
    return f"{100*x:.1f}%".replace(".", ",")


def linha_pareada(nome, p):
    mc = [f"{p['mcnemar'][k]['so_bruto']}-{p['mcnemar'][k]['so_hmm']}, p={fmt_p(p['mcnemar'][k]['p_valor'])}"
          for k in ("alvos", "laterais", "esp")]
    w, c = p["tempo"], p["tempo_censurado"]
    return (f"| {nome} | {mc[0]} | {mc[1]} | {mc[2]} | n={w['n_pares']}, {w['a_mais_rapido']}/{w['a_mais_lento']}/{w['iguais']}, "
            f"{w['dif_media_s']:+.1f} s, p={fmt_p(w['p_valor'])} | {c['dif_media_s']:+.1f} s, p={fmt_p(c['p_valor'])} |")


def checagem_nula(seqs, masc, zs_held):
    """KS de exp(-Z) no ultimo passo (alvos ESP) e fracao p <= 0,05 em todos os passos (ESP e laterais)."""
    saida = {}
    for w, zl in zs_held.items():
        z_ult = np.array([zl[i][-1] for i in np.where(masc["alvo_esp"])[0]])
        ks = stats.kstest(np.exp(-z_ult), "uniform")
        fr = {k: float(np.concatenate([np.exp(-zl[i]) <= ALFA_NULO for i in np.where(masc[k])[0]]).mean())
              for k in ("alvo_esp", "lateral")}
        saida[w] = {"ks_p": float(ks.pvalue), "ks_estat": float(ks.statistic), "n_ks": int(z_ult.size),
                    "frac_p_005_esp": fr["alvo_esp"], "frac_p_005_lateral": fr["lateral"]}
    return saida


# ---------------- principal ----------------
def main():
    global SEQ, REC, SEQ_REC
    ap = argparse.ArgumentParser()
    ap.add_argument("--teste", default=None, help="lista de folds (ex.: 0,1): so imprime, nao grava")
    args = ap.parse_args()
    assert ex.SINAL == {"combinacao": "canal", "canais": [0], "rejeicao_fator": None}
    t0 = time.time()
    SEQ, _ = ex.carregar_sequencias()
    REC, SEQ_REC = carregar_registros()
    assert len(SEQ) == len(SEQ_REC)
    for s, (r, tipo, _c) in zip(SEQ, SEQ_REC):
        assert (s["participante"], s["condicao"], s["tipo"]) == (REC[r]["participante"], REC[r]["condicao"], tipo)
    participantes = sorted({s["participante"] for s in SEQ})
    n_seq, masc = len(SEQ), ex.mascaras(SEQ)
    folds = [int(f) for f in args.teste.split(",")] if args.teste else list(range(len(participantes)))
    print(f"{n_seq} sequencias, {len(REC)} registros, folds {folds}", flush=True)

    ctx = mp.get_context("fork")
    with ctx.Pool(min(N_PROCESSOS, len(folds))) as pool:
        prep = pool.map(preparar_fold, folds)
    prep = {p["fold"]: p for p in prep}
    print(f"HMM de ruido ajustado em {time.time()-t0:.0f} s", flush=True)

    # sanidade: sem_peso == z oficial
    erro = max(np.abs(z - s["z"]).max() for p in prep.values() for s, (z, _n) in zip(SEQ, p["z"]["sem_peso"]))
    erro_n = max(np.abs(n - s["n_ep"]).max() for p in prep.values() for s, (_z, n) in zip(SEQ, p["z"]["sem_peso"]))
    print(f"sanidade sem_peso: max|Z - z oficial| = {erro:.2e}; max|N_eff - n_ep| = {erro_n:.2e}", flush=True)
    assert erro < 1e-9 and erro_n < 1e-9

    # Z_w "held-out" de cada sequencia (modelo de ruido do fold em que ela e held-out)
    zs_held = {w: [None] * n_seq for w in TODAS_PONDERACOES}
    neff_held = {w: [None] * n_seq for w in TODAS_PONDERACOES}
    for f, p in prep.items():
        for i, s in enumerate(SEQ):
            if s["participante"] == p["participante"]:
                for w in TODAS_PONDERACOES:
                    zs_held[w][i], neff_held[w][i] = p["z"][w][i]
    sel = [i for i in range(n_seq) if zs_held["sem_peso"][i] is not None]
    seq_sel = [SEQ[i] for i in sel]
    masc_sel = ex.mascaras(seq_sel)
    nulo = checagem_nula(seq_sel, masc_sel, {w: [zs_held[w][i] for i in sel] for w in TODAS_PONDERACOES})

    # diagnosticos do HMM de ruido
    por_cond = {}
    for p in prep.values():
        for d in p["diag"]:
            a = por_cond.setdefault(d["condicao"], [0, 0])
            a[0] += d["n_ruidoso"]
            a[1] += d["n_epocas"]
    neff_cond = {}
    for w in PONDERACOES:
        for cond in ("ESP",) + CONDICOES:
            r = [neff_held[w][i][-1] / SEQ[i]["n_ep"][-1] for i in sel
                 if SEQ[i]["tipo"] == "alvo" and SEQ[i]["condicao"] == cond]
            neff_cond[f"{w}/{cond}"] = float(np.mean(r))

    sequencias_w = {}
    tarefas = []
    for f, p in prep.items():
        for w in TODAS_PONDERACOES:
            SEQW[(f, w)] = sequencias_ponderadas(p["z"][w])
            tarefas.append((f, w))
    print(f"Rodando {len(tarefas)} tarefas LOSO em {N_PROCESSOS} processos...", flush=True)
    saidas = []
    with ctx.Pool(N_PROCESSOS) as pool:
        for k, r in enumerate(pool.imap_unordered(tarefa, tarefas), 1):
            saidas.append(r)
            print(f"[{k}/{len(tarefas)}] fold {r['participante']} {r['ponderacao']}: {r['segundos']:.0f}s "
                  f"(decorrido {time.time()-t0:.0f}s) FPlat held-out {r['fp_lateral_h']}", flush=True)

    if args.teste:
        for w, v in nulo.items():
            print("nulo", w, v)
        print("fracao ruidoso por condicao:", {c: a[0] / a[1] for c, a in por_cond.items()})
        print("N_eff/N:", neff_cond)
        for p in prep.values():
            print(p["participante"], p["modelo"])
        for r in sorted(saidas, key=lambda r: (r["fold"], r["ponderacao"])):
            h = r["indices_h"]
            m = ex.mascaras([SEQ[i] for i in h])
            print(r["participante"], r["ponderacao"], {k: (int(r[k]["detectado_h"][m["alvo_estimulo"]].sum()),
                  int(r[k]["detectado_h"][m["lateral"]].sum()), int(r[k]["detectado_h"][m["alvo_esp"]].sum()))
                  for k in ("fixo", "otimizado", "hmm")})
        return

    # ---- bracos ----
    por_arm = {}
    for w in TODAS_PONDERACOES:
        for k in ("fixo", "otimizado", "hmm"):
            rs = [r for r in saidas if r["ponderacao"] == w]
            c = el.juntar([{"indices_h": r["indices_h"], "detectado_h": r[k]["detectado_h"], "tempo_h": r[k]["tempo_h"]}
                           for r in rs], n_seq)
            por_arm[(w, k)] = c
    _, ref = ex.buscar_bruto(SEQ, masc)
    bracos = {"bruto_referencia": {"detectado": ref["detectado"], "tempo_s": ref["tempo_s"]},
              "HMM-REAL (oficial)": por_arm[("sem_peso", "hmm")],
              "Rayleigh otimizado (sem peso)": por_arm[("sem_peso", "otimizado")]}
    nome_k = {"fixo": "Rayleigh-{} fixo", "otimizado": "Rayleigh-{} otimizado", "hmm": "HMM-{}"}
    for w in PONDERACOES:
        for k in ("fixo", "otimizado", "hmm"):
            bracos[nome_k[k].format(w)] = por_arm[(w, k)]
    # sanidade: oficiais
    fixo_sem = por_arm[("sem_peso", "fixo")]
    print("sanidade: Rayleigh fixo sem_peso == referencia:",
          bool(np.array_equal(fixo_sem["detectado"], ref["detectado"])), flush=True)

    # ---- tabela principal ----
    def linha_principal(nome, c):
        m = ex.metricas(masc, c["detectado"], c["tempo_s"])
        n = [int(c["detectado"][masc[k]].sum()) for k in ("alvo_estimulo", "lateral", "alvo_esp")]
        tc = tempo_censurado(SEQ, masc, c).mean()
        return (f"| {nome} | {n[0]}/{int(masc['alvo_estimulo'].sum())} ({pct(m['deteccao'])}) | "
                f"{n[1]}/{int(masc['lateral'].sum())} ({pct(m['fp_lateral'])}) | "
                f"{n[2]}/{int(masc['alvo_esp'].sum())} ({pct(m['fp_alvo_esp'])}) | "
                f"{el.fmt_t(m['tempo_medio_s'])} / {el.fmt_t(m['tempo_mediano_s'])} | {tc:.1f} |")

    # ---- pareados ----
    pares = [(n, "bruto_referencia") for n in bracos if n != "bruto_referencia"]
    pares += [(f"HMM-{w}", f"Rayleigh-{w} otimizado") for w in PONDERACOES]
    for k in ("fixo", "otimizado", "hmm"):
        pares.append((nome_k[k].format("peso_hmm"), nome_k[k].format("peso_inverso")))
    pares.append(("HMM-peso_hmm", "HMM-REAL (oficial)"))
    par_dados = {f"{a} vs {b}": pareado(SEQ, masc, bracos[a], bracos[b]) for a, b in pares}

    # ---- por intensidade ----
    inten = ["| Braco | " + " | ".join(CONDICOES) + " |", "|---|" + "---|" * len(CONDICOES)]
    dados_i = {}
    for nome, c in bracos.items():
        cel = []
        for cond in CONDICOES:
            r = ex.resumo(SEQ, c, lambda s, cond=cond: s["condicao"] == cond)
            dados_i[f"{cond}/{nome}"] = r
            cel.append(f"{pct(r['deteccao'])} / {pct(r['fp_lateral'])}")
        inten.append(f"| {nome} | " + " | ".join(cel) + " |")

    # ---- escolhas por fold ----
    def txt_regra(r):
        return el.txt_regra(r)
    linhas_fold = ["| Held-out | Ponderacao | Teto FP lat | Otimizado: alfa, regra | HMM: pi, A01, A10, regra | FP lat held-out (fixo/otim/HMM) |",
                   "|---|---|---|---|---|---|"]
    for r in sorted(saidas, key=lambda r: (r["fold"], TODAS_PONDERACOES.index(r["ponderacao"]))):
        o, h = r["otimizado"]["escolha"], r["hmm"]["escolha"]
        to = "inviavel" if o is None else f"{o['alfa']}, {txt_regra(o['regra'])}"
        th = "inviavel" if h is None else f"{h['pi'][1]:g}, {h['A'][0][1]:g}, {h['A'][1][0]:g}, {txt_regra(h['regra'])}"
        fp = r["fp_lateral_h"]
        linhas_fold.append(f"| {r['participante']} | {r['ponderacao']} | {pct(r['teto_treino'])} | {to} | {th} | "
                           f"{pct(fp['fixo'])} / {pct(fp['otimizado'])} / {pct(fp['hmm'])} |")

    linhas_modelo = ["| Held-out | mu limpo, ruidoso | sd limpo, ruidoso | A (L->L, L->R, R->L, R->R) | pi | fracao estacionaria ruidoso | iter. EM |",
                     "|---|---|---|---|---|---|---|"]
    for p in sorted(prep.values(), key=lambda p: p["fold"]):
        m = p["modelo"]
        A = m["A"]
        linhas_modelo.append(f"| {p['participante']} | {m['mu'][0]:.2f}, {m['mu'][1]:.2f} | {m['sd'][0]:.2f}, {m['sd'][1]:.2f} | "
                             f"{A[0][0]:.3f}, {A[0][1]:.3f}, {A[1][0]:.3f}, {A[1][1]:.3f} | "
                             f"{m['pi'][0]:.2f}, {m['pi'][1]:.2f} | {pct(m['fracao_estacionaria_ruidoso'])} | {m['n_iter']} |")

    linhas_nulo = ["| Ponderacao | KS p (ESP alvos, ultimo passo) | % p <= 0,05 ESP alvos (todos os passos) | % p <= 0,05 laterais (todos os passos) |",
                   "|---|---|---|---|"]
    for w, v in nulo.items():
        linhas_nulo.append(f"| {w} | {v['ks_p']:.3g} | {pct(v['frac_p_005_esp'])} | {pct(v['frac_p_005_lateral'])} |")

    tempo = time.time() - t0
    md = [
        "# Exploratorio: estado oculto de ruido (limpo/ruidoso) ponderando o Rayleigh acumulado\n",
        "## Desenho\n",
        "Sinal FC, sem rejeicao de artefatos. Observacao de ruido por epoca: y_n = log(media |X_n(f)|^2) nos bins "
        f"{FAIXAS_RUIDO_HZ[0][0]}-{FAIXAS_RUIDO_HZ[0][1]} e {FAIXAS_RUIDO_HZ[1][0]}-{FAIXAS_RUIDO_HZ[1][1]} Hz, "
        f"normalizada por registro com a mediana das {N_CALIBRACAO} primeiras epocas. HMM de ruido de 2 estados "
        "(0 limpo, 1 ruidoso), emissao gaussiana, ajustado por Baum-Welch em todas as epocas de todos os registros "
        "(ESP e estimulo) dos 10 participantes de treino de cada fold; w_n = P(limpo | y_1..y_n) filtrada (causal). "
        "Z_w = |soma w_n u_n|^2 / soma w_n^2, N_eff = (soma w_n)^2 / soma w_n^2 (substitui N na media do Presente). "
        "peso_hmm: w = P(limpo); rejeita_hmm: w = 1 se P(limpo) >= 0,5; peso_inverso: w = 1/potencia de ruido (sem Markov). "
        "Teto de FP lateral por fold = FP do bruto_referencia (alfa 0,05, 3 consecutivas) no treino sem ponderar. "
        "Bracos: Rayleigh-W fixo (sem ajuste), Rayleigh-W otimizado (alfa x regra no treino), HMM-W (HMM oficial de 2 estados, "
        "Viterbi causal, grade pi x A01 x A10 x regras). Tempo censurado = media nos 440 alvos, usando a duracao do registro quando nao detectou.\n",
        "## Diagnostico do HMM de ruido\n", *linhas_modelo,
        "\nFracao de epocas com P(limpo) < 0,5 (held-out, por condicao):\n",
        "| " + " | ".join(["ESP"] + list(CONDICOES)) + " |", "|" + "---|" * 6,
        "| " + " | ".join(pct(por_cond[c][0] / por_cond[c][1]) for c in ("ESP",) + CONDICOES) + " |",
        "\nN_eff/N medio no ultimo passo (alvos, held-out):\n",
        "| Ponderacao | " + " | ".join(("ESP",) + CONDICOES) + " |", "|---|" + "---|" * 6,
        *[f"| {w} | " + " | ".join(f"{neff_cond[f'{w}/{c}']:.3f}" for c in ("ESP",) + CONDICOES) + " |" for w in PONDERACOES],
        "\n## Checagem da nula (Z_w sob H0, held-out)\n", *linhas_nulo,
        "\n## Resultado principal (LOSO, fora da amostra)\n",
        "| Braco | Deteccao | FP lateral | FP ESP | Tempo medio / mediano (s) | Tempo medio censurado (s) |",
        "|---|---|---|---|---|---|",
        *[linha_principal(n, c) for n, c in bracos.items()],
        "\n## Testes pareados (A vs B; McNemar so_A-so_B; Wilcoxon de tempo nos detectados por ambos: n, A mais rapido/mais lento/igual, dif media A-B; Wilcoxon do tempo censurado nos 440 alvos)\n",
        "| A vs B | McNemar alvos | McNemar laterais | McNemar ESP | Tempo (ambos detectaram) | Tempo censurado |",
        "|---|---|---|---|---|---|",
        *[linha_pareada(k, v) for k, v in par_dados.items()],
        "\n## Por intensidade (deteccao / FP lateral)\n", *inten,
        "\n## Escolhas por fold\n", *linhas_fold,
        f"\nTempo de execucao: {tempo:.0f} s.",
    ]
    os.makedirs(PASTA, exist_ok=True)
    with open(os.path.join(PASTA, "tabelas.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    out = {
        "aviso": "exploratorio, LOSO, N=11; nao e estimativa clinica validada",
        "modelos_ruido": {p["participante"]: p["modelo"] for p in prep.values()},
        "fracao_ruidoso_por_condicao": {c: a[0] / a[1] for c, a in por_cond.items()},
        "neff_sobre_n": neff_cond, "nulo": nulo,
        "pooled": {n: ex.metricas(masc, c["detectado"], c["tempo_s"]) | {"tempo_censurado_medio_s": float(tempo_censurado(SEQ, masc, c).mean())}
                   for n, c in bracos.items()},
        "pareados": par_dados, "por_intensidade": dados_i,
        "folds": [{k: (v if k in ("fold", "ponderacao", "participante", "teto_treino", "fp_lateral_h", "segundos")
                       else {kk: vv for kk, vv in v.items() if kk == "escolha"}) for k, v in r.items()
                   if k not in ("indices_h",)} for r in sorted(saidas, key=lambda r: (r["fold"], r["ponderacao"]))],
        "tempo_execucao_s": tempo,
    }
    with open(os.path.join(PASTA, "resultados.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
