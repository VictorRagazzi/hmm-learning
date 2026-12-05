"""Exploratorio: regra de PARADA POR AUSENCIA (parada antecipada) no exame sequencial.

O Rayleigh so diz "detectei" ou "ainda nao"; nunca declara ausencia, entao frequencias sem
resposta ocupam o registro inteiro. O HMM bayesiano tem P(Ausente | z_1..t) (filtrada, causal).
Aqui a DETECCAO fica fixa (igual a oficial em cada braco) e so a PARADA muda:

  D-RAY: bruto_referencia (alfa 0,05, 3 consecutivas).  D-HMM: HMM-REAL oficial (pi, A, regra do fold).
  P-RAY (futilidade): para em t >= m avaliacoes se exp(-Z_t) > c por k avaliacoes consecutivas.
  P-HMM (bayesiana): para em t >= m se P(Ausente | z_1..t) >= s por k consecutivas, com o pi, A do D-HMM do fold.

Se a parada ocorre antes da deteccao, a sequencia fica nao detectada (deteccao perdida se ela
detectaria sem parada); no mesmo passo, a deteccao vence. Tempo de decisao = epoca da deteccao ou da
parada, ou a duracao do registro. Observacao = Z cumulativo oficial, passo de 10 epocas.
Selecao no treino de cada fold LOSO: para cada orcamento beta de deteccoes perdidas, a combinacao de
parada que minimiza o tempo medio de decisao em TODAS as sequencias de treino com perdas <= beta.

Saidas: results/rayleigh_hmm/exploratorio_parada_antecipada/{tabelas.md,resultados.json,por_sequencia.csv}
Execucao: .venv/bin/python src/rayleigh_hmm/explorar_parada_antecipada.py   (--teste 0,1 = so esses folds, so imprime)
"""

import argparse
import csv
import itertools
import json
import multiprocessing as mp
import os
import time

import numpy as np
from scipy import stats

import experimento as ex
import explorar_calibracao_50_70 as base
import explorar_loso as el
import hmm
from explorar_busca import GRADE_A01, GRADE_A10, GRADE_PI
from explorar_calibracao_50_70 import ajustar_emissao_real
from explorar_loso_fc import teto_referencia

# ---------------- configuracao ----------------
PASTA = os.path.join(ex.PASTA_RESULTADOS, "exploratorio_parada_antecipada")
N_PROCESSOS = 11
CONDICOES = base.INTENSIDADES_TODAS
GRADE_M = (3, 6, 9, 12)  # avaliacoes minimas antes de poder parar
GRADE_K = (1, 2, 3)
GRADE_C = (0.2, 0.3, 0.5, 0.7, 0.9)  # P-RAY: p = exp(-Z) > c
GRADE_S = (0.7, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999)  # P-HMM: P(Ausente) >= s (0,7 e 0,8 = extensao p/ saturacao)
BETAS_PRINCIPAIS = (0.01, 0.02, 0.05)
BETAS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20)  # curva economia x perdas
DETECCOES = ("D-RAY", "D-HMM")
PARADAS = ("P-RAY", "P-HMM")
GRANDE = 10**6  # "nunca" (passo)

SEQ = None


# ---------------- passos de deteccao e parada ----------------
def _preencher(n, grupos_passo):
    out = np.full(n, GRANDE, dtype=int)
    for idx, passo in grupos_passo:
        out[idx] = np.where(passo >= 0, passo, GRANDE)
    return out


def passos_d_ray(seqs):
    gr = []
    for idx, dur in ex.indices_por_comprimento(seqs):
        z = np.stack([seqs[i]["z"] for i in idx])
        fr, co = ex.indicadores(np.exp(-z) <= ex.REFERENCIA_BRUTO["alfa"])
        gr.append((idx, ex.primeiro_disparo(fr, co, ex.REFERENCIA_BRUTO["regra"])))
    return _preencher(len(seqs), gr)


def passos_d_hmm(grupos, pi, A, regra):
    gr = [(idx, ex.primeiro_disparo(fr, co, regra)) for idx, fr, co, _d in el.detectores_hmm(grupos, pi, A)]
    return _preencher(sum(len(g[0]) for g in grupos), gr)


def primeiro_passo(corrida, m, k):
    d = corrida >= k
    d[:, : m - 1] = False
    return np.where(d.any(axis=1), d.argmax(axis=1), -1)


def passos_parada(seqs, grupos_log_em, pi, A):
    """{(familia, m, parametro, k): passo de parada (n,)} para todas as combinacoes da grade."""
    n = len(seqs)
    saida = {}
    for idx, dur, le in grupos_log_em:
        p_aus = 1.0 - hmm.posteriori_filtrada(le, pi, A)
        z = np.stack([seqs[i]["z"] for i in idx])
        for fam, par_grade, cond in (("P-RAY", GRADE_C, lambda c: np.exp(-z) > c),
                                     ("P-HMM", GRADE_S, lambda s: p_aus >= s - 1e-12)):
            for par in par_grade:
                co = ex.indicadores(cond(par))[1]
                for m, k in itertools.product(GRADE_M, GRADE_K):
                    arr = saida.setdefault((fam, m, par, k), np.full(n, GRANDE, dtype=int))
                    p = primeiro_passo(co, m, k)
                    arr[idx] = np.where(p >= 0, p, GRANDE)
    return saida


def desfecho(seqs, d, s):
    """detectado, parou (parada antes de detectar), tempo de decisao (s) para passos de deteccao d e parada s."""
    dur_ep = np.array([q["duracao_epoca_s"] for q in seqs])
    fim = np.array([q["duracao_gravacao_s"] for q in seqs])
    det = (d < GRANDE) & (d <= s)
    parou = (s < GRANDE) & (s < d)
    passo = np.where(det, d, np.where(parou, s, 0))
    tempo = np.where(det | parou, (passo + 1) * ex.EPOCAS_POR_JANELA * dur_ep, fim)
    return det, parou, tempo


# ---------------- um fold ----------------
def escolher(seqs_tr, masc_tr, d_tr, stops_tr, fam, beta):
    """Combinacao de `fam` que minimiza o tempo medio de decisao no treino com perdas <= beta."""
    det0, _p0, t0 = desfecho(seqs_tr, d_tr, np.full(len(seqs_tr), GRANDE))
    alvo = masc_tr["alvo_estimulo"]
    n_det0 = int((det0 & alvo).sum())
    melhor = None
    for chave, s in stops_tr.items():
        if chave[0] != fam:
            continue
        det, _p, t = desfecho(seqs_tr, d_tr, s)
        perdas = int((det0 & alvo & ~det).sum())
        if perdas > beta * n_det0 + 1e-9:
            continue
        _f, m, par, k = chave
        cand = ((round(float(t.mean()), 6), perdas, -m, -k, -par), chave, perdas, float(t.mean()))
        if melhor is None or cand[0] < melhor[0]:
            melhor = cand
    # candidato "nunca parar" (zero perdas) como fallback/comparacao
    if melhor is None or t0.mean() < melhor[3] - 1e-9:
        return None, 0, float(t0.mean())
    return melhor[1], melhor[2], melhor[3]


def tarefa(fold):
    t0 = time.time()
    participantes = sorted({s["participante"] for s in SEQ})
    h = participantes[fold]
    i_tr = [i for i, s in enumerate(SEQ) if s["participante"] != h]
    i_h = [i for i, s in enumerate(SEQ) if s["participante"] == h]
    seq_tr, seq_h = [SEQ[i] for i in i_tr], [SEQ[i] for i in i_h]
    masc_tr, masc_h = ex.mascaras(seq_tr), ex.mascaras(seq_h)

    # D-HMM oficial do fold (caminho oficial) e conferencia
    of = base._rodar_hmm_fold(SEQ, fold, "HMM-30a70", CONDICOES)
    esc = of["escolha"]
    pi, A, regra = np.array(esc["pi"]), np.array(esc["A"]), esc["regra"]
    emi = ajustar_emissao_real(seq_tr, CONDICOES)
    g_tr, g_h = el.grupos_log_em(seq_tr, emi), el.grupos_log_em(seq_h, emi)
    d = {"D-HMM": (passos_d_hmm(g_tr, pi, A, regra), passos_d_hmm(g_h, pi, A, regra)),
         "D-RAY": (passos_d_ray(seq_tr), passos_d_ray(seq_h))}
    chk, _, _ = desfecho(seq_h, d["D-HMM"][1], np.full(len(seq_h), GRANDE))
    assert np.array_equal(chk, of["detectado_h"]), "D-HMM nao reproduz o caminho oficial"
    teto = teto_referencia(seq_tr, masc_tr)

    stops_tr = passos_parada(seq_tr, g_tr, pi, A)
    stops_h = passos_parada(seq_h, g_h, pi, A)
    # saturacao: max P(Ausente) a partir do 3o passo, por sequencia held-out
    pmax = np.zeros(len(seq_h))
    for idx, _dur, le in g_h:
        pmax[idx] = (1.0 - hmm.posteriori_filtrada(le, pi, A))[:, 2:].max(axis=1)

    saida = {"fold": fold, "participante": h, "indices_h": i_h, "teto_treino": teto,
             "escolha_d_hmm": {"pi": esc["pi"], "A": esc["A"], "regra": regra}, "pmax_aus_h": pmax, "bracos": {}}
    nada = np.full(len(seq_h), GRANDE)
    for dn in DETECCOES:
        d_tr, d_h = d[dn]
        det, _p, tempo = desfecho(seq_h, d_h, nada)
        saida["bracos"][(dn, None, None)] = {"detectado": det, "parou": np.zeros(len(seq_h), bool), "tempo": tempo,
                                             "perdida": np.zeros(len(seq_h), bool), "escolha": None}
        for fam in PARADAS:
            for beta in BETAS:
                chave, perdas_tr, t_tr = escolher(seq_tr, masc_tr, d_tr, stops_tr, fam, beta)
                s_h = nada if chave is None else stops_h[chave]
                det_h, parou, tempo_h = desfecho(seq_h, d_h, s_h)
                perdida = saida["bracos"][(dn, None, None)]["detectado"] & ~det_h
                saida["bracos"][(dn, fam, beta)] = {
                    "detectado": det_h, "parou": parou, "tempo": tempo_h, "perdida": perdida,
                    "escolha": None if chave is None else {"m": chave[1], "param": chave[2], "k": chave[3]},
                    "perdas_treino": perdas_tr, "tempo_treino": t_tr}
    saida["segundos"] = time.time() - t0
    return saida


# ---------------- agregacao ----------------
def pct(x):
    return f"{100*x:.1f}%".replace(".", ",")


def fmt_p(p):
    return "-" if p is None else f"{p:.3g}"


def juntar(saidas, n_seq):
    bracos = {}
    for r in saidas:
        for chave, v in r["bracos"].items():
            b = bracos.setdefault(chave, {"detectado": np.zeros(n_seq, bool), "parou": np.zeros(n_seq, bool),
                                          "perdida": np.zeros(n_seq, bool), "tempo": np.full(n_seq, np.nan)})
            for k in ("detectado", "parou", "perdida", "tempo"):
                b[k][r["indices_h"]] = v[k]
    return bracos


def resumo(seqs, masc, b, b0, sel):
    """Metricas pooled de um braco; b0 = mesma deteccao sem parada."""
    al, la, es = (masc[k] & sel for k in ("alvo_estimulo", "lateral", "alvo_esp"))
    ausente = la | es
    t, det = b["tempo"], b["detectado"]
    n_det0 = int((b0["detectado"] & al).sum())
    perdas = int((b["perdida"] & al).sum())
    parou_aus = b["parou"] & ausente
    t_global, t_global0 = t[sel].mean(), b0["tempo"][sel].mean()

    def mt(m):
        return float(t[m].mean()) if m.any() else None
    return {
        "det_alvos_n": int((det & al).sum()), "det_alvos": float((det & al).sum() / al.sum()),
        "perdas_n": perdas, "perdas_pct": perdas / n_det0 if n_det0 else 0.0,
        "fp_lateral_n": int((det & la).sum()), "fp_lateral": float((det & la).sum() / la.sum()),
        "fp_esp_n": int((det & es).sum()), "fp_esp": float((det & es).sum() / es.sum()),
        "tempo_alvos_detectados": mt(al & det), "tempo_alvos_nao_detectados": mt(al & ~det),
        "tempo_laterais": mt(la), "tempo_esp": mt(es), "tempo_global": float(t_global),
        "tempo_global_sem_parada": float(t_global0), "economia": float(1 - t_global / t_global0),
        "economia_ausentes": float(1 - t[ausente].mean() / b0["tempo"][ausente].mean()),
        "frac_ausentes_parou": float(parou_aus.sum() / ausente.sum()),
        "mediana_parada_ausentes_s": float(np.median(t[parou_aus])) if parou_aus.any() else None,
        "tempo_medio_detectados_alvos_oficial": mt(al & det),
        "tempo_mediano_detectados_alvos": float(np.median(t[al & det])) if (al & det).any() else None,
    }


def wilcoxon(a, b):
    d = a - b
    if not np.any(d != 0):
        return {"dif_media_s": 0.0, "p_valor": None, "n": int(len(a))}
    return {"dif_media_s": float(d.mean()), "p_valor": float(stats.wilcoxon(a, b).pvalue), "n": int(len(a))}


def pareado(seqs, masc, ba, bb, sel):
    al, la, es = (masc[k] & sel for k in ("alvo_estimulo", "lateral", "alvo_esp"))
    aus = la | es
    mc = {k: ex.mcnemar(seqs, ba["detectado"], bb["detectado"], m)
          for k, m in (("alvos", al), ("laterais", la), ("esp", es))}
    return {"mcnemar": mc, "tempo_global": wilcoxon(ba["tempo"][sel], bb["tempo"][sel]),
            "tempo_ausentes": wilcoxon(ba["tempo"][aus], bb["tempo"][aus]),
            "tempo_alvos": wilcoxon(ba["tempo"][al], bb["tempo"][al])}


def l_par(nome, p):
    mc = p["mcnemar"]["alvos"]
    g, a = p["tempo_global"], p["tempo_ausentes"]
    return (f"| {nome} | {mc['so_bruto']}-{mc['so_hmm']}, p={fmt_p(mc['p_valor'])} | "
            f"{g['dif_media_s']:+.1f} s, p={fmt_p(g['p_valor'])} | {a['dif_media_s']:+.1f} s, p={fmt_p(a['p_valor'])} |")


def nome_braco(dn, fam):
    return dn if fam is None else f"{dn}+{fam}"


# ---------------- principal ----------------
def main():
    global SEQ
    ap = argparse.ArgumentParser()
    ap.add_argument("--teste", default=None, help="lista de folds (ex.: 0,1): so imprime, nao grava")
    args = ap.parse_args()
    assert ex.SINAL == {"combinacao": "canal", "canais": [0], "rejeicao_fator": None}
    t0 = time.time()
    SEQ, _ = ex.carregar_sequencias()
    participantes = sorted({s["participante"] for s in SEQ})
    n_seq, masc = len(SEQ), ex.mascaras(SEQ)
    folds = [int(f) for f in args.teste.split(",")] if args.teste else list(range(len(participantes)))
    print(f"{n_seq} sequencias, folds {folds}", flush=True)
    ctx = mp.get_context("fork")
    saidas = []
    with ctx.Pool(min(N_PROCESSOS, len(folds))) as pool:
        for r in pool.imap_unordered(tarefa, folds):
            saidas.append(r)
            print(f"fold {r['participante']}: {r['segundos']:.0f}s (decorrido {time.time()-t0:.0f}s)", flush=True)
    saidas.sort(key=lambda r: r["fold"])
    sel = np.zeros(n_seq, bool)
    for r in saidas:
        sel[r["indices_h"]] = True
    bracos = juntar(saidas, n_seq)
    seq_sel = SEQ
    pmax = np.zeros(n_seq)
    for r in saidas:
        pmax[r["indices_h"]] = r["pmax_aus_h"]

    # ---- sanidade ----
    san = {}
    for dn in DETECCOES:
        b = bracos[(dn, None, None)]
        al, la, es = (masc[k] & sel for k in ("alvo_estimulo", "lateral", "alvo_esp"))
        det = b["detectado"]
        san[dn] = {"alvos": int((det & al).sum()), "n_alvos": int(al.sum()), "fp_lat": int((det & la).sum()),
                   "n_lat": int(la.sum()), "fp_esp": int((det & es).sum()), "n_esp": int(es.sum()),
                   "tempo_medio_s": float(b["tempo"][al & det].mean()), "tempo_mediano_s": float(np.median(b["tempo"][al & det]))}
        print("sanidade", dn, san[dn], flush=True)
    if not args.teste:
        ref = ex.calcular_referencia(SEQ, masc)
        assert np.array_equal(ref["detectado"], bracos[("D-RAY", None, None)]["detectado"]), "D-RAY != referencia"
        esperado = {"D-RAY": (246, 45, 3), "D-HMM": (238, 37, 6)}
        for dn, e in esperado.items():
            assert (san[dn]["alvos"], san[dn]["fp_lat"], san[dn]["fp_esp"]) == e, (dn, san[dn], e)

    # ---- resumos ----
    arms = [(dn, None, None) for dn in DETECCOES] + [(dn, f, b) for dn in DETECCOES for f in PARADAS for b in BETAS]
    res = {}
    for chave in arms:
        res[chave] = resumo(SEQ, masc, bracos[chave], bracos[(chave[0], None, None)], sel)

    if args.teste:
        for chave in arms:
            if chave[2] in (None, 0.02):
                r = res[chave]
                print(chave, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
        for r in saidas:
            print(r["participante"], {k: v["escolha"] for k, v in r["bracos"].items() if k[2] == 0.02})
        print("max P(Aus): frac>=s por classe")
        return

    # ---- pareados ----
    par = {}
    for dn in DETECCOES:
        for beta in BETAS_PRINCIPAIS:
            par[f"{dn}: P-HMM vs P-RAY (beta {pct(beta)})"] = pareado(SEQ, masc, bracos[(dn, "P-HMM", beta)], bracos[(dn, "P-RAY", beta)], sel)
            for fam in PARADAS:
                par[f"{dn}+{fam} (beta {pct(beta)}) vs {dn} sem parada"] = pareado(SEQ, masc, bracos[(dn, fam, beta)], bracos[(dn, None, None)], sel)

    # ---- saturacao ----
    sat = {}
    for nome, k in (("alvos", "alvo_estimulo"), ("laterais", "lateral"), ("ESP", "alvo_esp")):
        sat[nome] = {str(s): float((pmax[masc[k]] >= s - 1e-12).mean()) for s in GRADE_S}
    sat_q = {nome: float(np.quantile(pmax[masc[k]], 0.5)) for nome, k in (("alvos", "alvo_estimulo"), ("laterais", "lateral"), ("ESP", "alvo_esp"))}

    # ---- tabelas ----
    def l_princ(chave):
        r = res[chave]
        med = "-" if r["mediana_parada_ausentes_s"] is None else f"{r['mediana_parada_ausentes_s']:.0f}"
        ft = lambda x: "-" if x is None else f"{x:.1f}"
        return (f"| {nome_braco(chave[0], chave[1])} | {r['det_alvos_n']} ({pct(r['det_alvos'])}) | {r['perdas_n']} ({pct(r['perdas_pct'])}) | "
                f"{pct(r['fp_lateral'])} | {pct(r['fp_esp'])} | {ft(r['tempo_alvos_detectados'])} / {ft(r['tempo_alvos_nao_detectados'])} / "
                f"{ft(r['tempo_laterais'])} / {ft(r['tempo_esp'])} | {r['tempo_global']:.1f} | {pct(r['economia'])} | "
                f"{pct(r['frac_ausentes_parou'])} ({med} s) |")
    cab = ["| Braco | Alvos detectados | Perdidas | FP lat | FP ESP | Tempo (s) det / nao det / lat / ESP | Global (s) | Economia | Ausentes parados (mediana) |",
           "|---|---|---|---|---|---|---|---|---|"]
    secoes = []
    for beta in BETAS_PRINCIPAIS:
        secoes += [f"\n### Orcamento beta = {pct(beta)}\n", *cab]
        secoes += [l_princ((dn, None, None)) for dn in DETECCOES]
        secoes += [l_princ((dn, f, beta)) for dn in DETECCOES for f in PARADAS]
    par_md = ["| Comparacao (A vs B) | McNemar alvos (so A-so B) | Tempo global A-B (Wilcoxon) | Tempo so ausentes A-B (Wilcoxon) |", "|---|---|---|---|"]
    par_md += [l_par(k, v) for k, v in par.items()]
    fold_md = ["| Held-out | Deteccao | Parada | beta | Escolha (m, c ou s, k) | Perdas treino | Tempo treino (s) | Perdas held-out | Parou ausentes held-out |", "|---|---|---|---|---|---|---|---|---|"]
    for r in saidas:
        masc_h = ex.mascaras([SEQ[i] for i in r["indices_h"]])
        for dn in DETECCOES:
            for fam in PARADAS:
                for beta in BETAS_PRINCIPAIS:
                    v = r["bracos"][(dn, fam, beta)]
                    e = v["escolha"]
                    txt = "nunca parar" if e is None else f"{e['m']}, {e['param']}, {e['k']}"
                    aus = masc_h["lateral"] | masc_h["alvo_esp"]
                    fold_md.append(f"| {r['participante']} | {dn} | {fam} | {pct(beta)} | {txt} | {v['perdas_treino']} | {v['tempo_treino']:.1f} | "
                                   f"{int((v['perdida'] & masc_h['alvo_estimulo']).sum())} | {int((v['parou'] & aus).sum())}/{int(aus.sum())} |")
    curva_md = ["| Braco | " + " | ".join(f"beta {pct(b)}" for b in BETAS) + " |", "|---|" + "---|" * len(BETAS)]
    for dn in DETECCOES:
        for fam in PARADAS:
            curva_md.append(f"| {dn}+{fam} (perdas / economia) | " + " | ".join(
                f"{pct(res[(dn, fam, b)]['perdas_pct'])} / {pct(res[(dn, fam, b)]['economia'])}" for b in BETAS) + " |")
    sat_md = ["| Classe | mediana de max P(Ausente) | " + " | ".join(f">= {s}" for s in GRADE_S) + " |", "|---|---|" + "---|" * len(GRADE_S)]
    for nome in sat:
        sat_md.append(f"| {nome} | {sat_q[nome]:.4f} | " + " | ".join(pct(sat[nome][str(s)]) for s in GRADE_S) + " |")
    tempo = time.time() - t0
    md = ["# Exploratorio: parada por ausencia (parada antecipada), Rayleigh x HMM Gamma bayesiano\n",
          "## Desenho\n",
          "Deteccao fixa (D-RAY = bruto_referencia; D-HMM = HMM-REAL oficial do fold) e parada variavel. P-RAY: para em t >= m avaliacoes "
          f"se exp(-Z_t) > c por k consecutivas (m {GRADE_M}, c {GRADE_C}, k {GRADE_K}). P-HMM: para se P(Ausente | z_1..t) filtrada >= s "
          f"por k consecutivas, com pi, A e emissoes do D-HMM do fold (s {GRADE_S}; 0,7 e 0,8 acrescentados desde o inicio). "
          "Escolha no treino por beta: minimiza o tempo medio de decisao em todas as sequencias de treino com perdas <= beta x (deteccoes de alvos sem parada); "
          "desempate: menos perdas, depois mais conservador (maior m, k, c ou s); inclui a opcao 'nunca parar'. "
          "Deteccao e parada no mesmo passo: deteccao vence. Economia = 1 - tempo global medio / tempo global sem parada (mesma deteccao), sobre as 1056 sequencias. "
          "LOSO, 11 participantes: exploratorio, nao e estimativa clinica validada.\n",
          "## Sanidade (sem parada)\n",
          *[f"- {dn}: alvos {s['alvos']}/{s['n_alvos']}, FP lateral {s['fp_lat']}/{s['n_lat']}, FP ESP {s['fp_esp']}/{s['n_esp']}, "
            f"tempo medio/mediano dos alvos detectados {s['tempo_medio_s']:.1f}/{s['tempo_mediano_s']:.1f} s" for dn, s in san.items()],
          "\n## Resultado principal por beta (held-out pooled)\n", *secoes,
          "\n## Pareados (McNemar nos alvos; Wilcoxon no tempo de decisao por sequencia)\n", *par_md,
          "\n## Curva fora da amostra: perdas / economia por beta\n", *curva_md,
          "\n## Saturacao de P(Ausente) (max a partir do 3o passo, held-out; fracao das sequencias com max >= s)\n", *sat_md,
          "\n## Escolhas por fold\n", *fold_md,
          f"\nTempo de execucao: {tempo:.0f} s.\n"]
    os.makedirs(PASTA, exist_ok=True)
    with open(os.path.join(PASTA, "tabelas.md"), "w") as f:
        f.write("\n".join(md))
    out = {"aviso": "exploratorio, LOSO, N=11; nao e estimativa clinica validada",
           "grades": {"m": GRADE_M, "k": GRADE_K, "c": GRADE_C, "s": GRADE_S, "betas": BETAS},
           "sanidade": san, "resumo": {f"{nome_braco(k[0], k[1])}|beta={k[2]}": v for k, v in res.items()},
           "pareados": par, "saturacao": sat, "saturacao_mediana_max_p_aus": sat_q,
           "folds": [{"participante": r["participante"], "teto_treino": r["teto_treino"], "d_hmm": r["escolha_d_hmm"],
                      "escolhas": {f"{k[0]}+{k[1]}|beta={k[2]}": {"escolha": v["escolha"], "perdas_treino": v["perdas_treino"],
                                                                 "tempo_treino": v["tempo_treino"]}
                                   for k, v in r["bracos"].items() if k[1]}} for r in saidas],
           "tempo_execucao_s": tempo}
    with open(os.path.join(PASTA, "resultados.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    with open(os.path.join(PASTA, "por_sequencia.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["participante", "condicao", "tipo", "frequencia_hz", "braco", "beta", "detectado", "perdida", "parou", "tempo_s"])
        for chave in [(dn, None, None) for dn in DETECCOES] + [(dn, fam, b) for dn in DETECCOES for fam in PARADAS for b in BETAS_PRINCIPAIS]:
            b = bracos[chave]
            for i, s in enumerate(SEQ):
                w.writerow([s["participante"], s["condicao"], s["tipo"], s["frequencia_hz"], nome_braco(chave[0], chave[1]),
                            "" if chave[2] is None else chave[2], int(b["detectado"][i]), int(b["perdida"][i]), int(b["parou"][i]), f"{b['tempo'][i]:.2f}"])
    print("\n".join(md))


if __name__ == "__main__":
    main()
