"""Exploratorio: HMM de 6 estados (Ausente, 30, 40, 50, 60, 70 dB), LOSO, sinal FC, registros isolados.

Ideia: em vez de 2 curvas de emissao (Ausente / Presente conjunto), 6 curvas: Ausente (Gamma MLE no ESP de treino)
e uma Presente hierarquica marginal por intensidade, ajustada so com os alvos daquela intensidade do treino.
O HMM NAO conhece a condicao da gravacao: toda sequencia (alvo, lateral, ESP) recebe as 6 colunas.
Deteccao = Viterbi causal "caminho otimo em 1..t passa por algum estado nao-Ausente" (mesmas regras, mesma grade
de pi/A01/A10 e mesmo teto de FP lateral do metodo oficial). A intensidade e estimada pela posteriori filtrada
(causal) no passo da deteccao (argmax entre os estados 1..5) e tambem no ultimo passo da gravacao.

Parametrizacao (mesmos 3 parametros da grade oficial):
  pi = [1-p1, p1/5 x5];  A[Aus] = [1-a01, a01/5 x5];  A[int c] = a10 para Ausente, 1-a10 fica em c, 0 para as demais.

Bracos: HMM-6estados, HMM-30a70 (baseline oficial de 2 estados), bruto_referencia.
Nao altera arquivos existentes.

Saidas: results/rayleigh_hmm/exploratorio_hmm_6estados/{tabelas.md,resultados.json,por_sequencia.csv}
Execucao: .venv/bin/python src/rayleigh_hmm/explorar_hmm_6estados.py
"""

import csv
import itertools
import json
import multiprocessing as mp
import os
import time

import numpy as np

import emissao
import experimento as ex
import explorar_calibracao_50_70 as base
import explorar_loso as el
from explorar_busca import GRADE_A01, GRADE_A10, GRADE_PI
from explorar_loso_fc import teto_referencia

# ---------------- configuracao ----------------
PASTA = os.path.join(ex.PASTA_RESULTADOS, "exploratorio_hmm_6estados")
N_PROCESSOS = 11
INTENSIDADES = base.INTENSIDADES_TODAS  # estados 1..5
DB = np.array([30, 40, 50, 60, 70])
K = 6
ESPERADO_BASELINE = {"det": 238, "fp_lat": 37, "fp_esp": 6, "tempo": (124.1, 80.0)}
CAMPOS_HIPER = ("k_media", "rho_media", "na_borda")

SEQ_TODAS = None


# ---------------- HMM de K estados ----------------
def viterbi_alguma_presente_k(log_emissao, pi, A):
    """Como hmm.viterbi_alguma_presente, para K estados (0 = Ausente; 1..K-1 = presente). Empates -> menor indice."""
    n_seq, T, k = log_emissao.shape
    with np.errstate(divide="ignore"):
        log_pi, log_A = np.log(pi), np.log(A)
    linhas = np.arange(n_seq)
    delta = log_pi[None, :] + log_emissao[:, 0]
    tem = np.tile(np.arange(k) > 0, (n_seq, 1))
    det = np.empty((n_seq, T), dtype=bool)
    det[:, 0] = tem[linhas, delta.argmax(axis=1)]
    for t in range(1, T):
        candidatos = delta[:, :, None] + log_A[None, :, :]
        psi = candidatos.argmax(axis=1)
        delta = candidatos.max(axis=1) + log_emissao[:, t]
        tem = tem[linhas[:, None], psi]
        tem[:, 1:] = True
        det[:, t] = tem[linhas, delta.argmax(axis=1)]
    return det


def filtrada_k(log_emissao, pi, A):
    """P(estado_t | obs 1..t) para K estados, normalizada por passo. Retorna (n_seq, T, K)."""
    n_seq, T, k = log_emissao.shape
    em = np.exp(log_emissao - log_emissao.max(axis=2, keepdims=True))
    saida = np.empty((n_seq, T, k))
    a = pi[None, :] * em[:, 0]
    a /= a.sum(axis=1, keepdims=True)
    saida[:, 0] = a
    for t in range(1, T):
        a = (a @ A) * em[:, t]
        a /= a.sum(axis=1, keepdims=True)
        saida[:, t] = a
    return saida


def matrizes(p1, a01, a10):
    pi = np.array([1.0 - p1] + [p1 / 5] * 5)
    A = np.zeros((K, K))
    A[0] = [1.0 - a01] + [a01 / 5] * 5
    for c in range(1, K):
        A[c, 0] = a10
        A[c, c] = 1.0 - a10
    return pi, A


def log_emissoes_6(seqs, emis):
    """(T, 6) por sequencia: Ausente + 5 curvas por intensidade; agrupado por comprimento."""
    aus = emis["30dB"]["ausente"]
    grupos = []
    for idx, dur in ex.indices_por_comprimento(seqs):
        mats = []
        for i in idx:
            s = seqs[i]
            cols = [emissao.log_pdf_gamma(s["z"], aus["k"], aus["mu"])]
            cols += [emissao.log_pdf_preditiva(s["z"], s["n_ep"], emis[c]["marginal"]["pontos"]) for c in INTENSIDADES]
            mats.append(np.stack(cols, axis=1))
        grupos.append((idx, dur, np.stack(mats)))
    return grupos


def detectores_6(grupos, pi, A):
    return [(idx, *ex.indicadores(viterbi_alguma_presente_k(le, pi, A)), dur) for idx, dur, le in grupos]


# ---------------- um fold ----------------
def rodar_fold_6(fold):
    t0 = time.time()
    participantes = sorted({s["participante"] for s in SEQ_TODAS})
    h = participantes[fold]
    i_tr = [i for i, s in enumerate(SEQ_TODAS) if s["participante"] != h]
    i_h = [i for i, s in enumerate(SEQ_TODAS) if s["participante"] == h]
    seq_tr, seq_h = [SEQ_TODAS[i] for i in i_tr], [SEQ_TODAS[i] for i in i_h]
    masc_tr = ex.mascaras(seq_tr)
    teto = teto_referencia(seq_tr, masc_tr)
    emis = {c: base.ajustar_emissao_real(seq_tr, (c,)) for c in INTENSIDADES}

    grupos_tr = log_emissoes_6(seq_tr, emis)
    melhores = {}
    for p1, a01, a10 in itertools.product(GRADE_PI, GRADE_A01, GRADE_A10):
        pi, A = matrizes(p1, a01, a10)
        ex.avaliar_regras(seq_tr, masc_tr, detectores_6(grupos_tr, pi, A),
                          {"pi": pi.tolist(), "A": A.tolist(), "p1": p1, "a01": a01, "a10": a10}, melhores, teto)
    melhor = ex.melhor_geral(melhores)

    n_h = len(seq_h)
    det_h, tempo_h = np.zeros(n_h, bool), np.full(n_h, np.nan)
    est_det, est_fim = np.full(n_h, -1), np.full(n_h, -1)
    probs_det = np.full((n_h, 5), np.nan)
    escolha = None
    masc_h = ex.mascaras(seq_h)
    if melhor is not None:
        pi, A = np.array(melhor["pi"]), np.array(melhor["A"])
        regra = melhor["regra"]
        for idx, dur, le in log_emissoes_6(seq_h, emis):
            fracao, corrida = ex.indicadores(viterbi_alguma_presente_k(le, pi, A))
            passo = ex.primeiro_disparo(fracao, corrida, regra)
            ok = passo >= 0
            det_h[idx] = ok
            tempo_h[idx[ok]] = (passo[ok] + 1) * ex.EPOCAS_POR_JANELA * dur[ok]
            post = filtrada_k(le, pi, A)[:, :, 1:]
            post = post / post.sum(axis=2, keepdims=True)  # renormaliza entre as 5 intensidades
            est_fim[idx] = post[:, -1].argmax(axis=1)
            linhas = np.flatnonzero(ok)
            p_det = post[linhas, passo[linhas]]
            probs_det[idx[linhas]] = p_det
            est_det[idx[linhas]] = p_det.argmax(axis=1)
        escolha = {"pi": melhor["pi"], "A": melhor["A"], "regra": regra, "p1": melhor["p1"], "a01": melhor["a01"],
                   "a10": melhor["a10"], "metricas_treino": melhor["metricas"]}
    return {
        "modo": "HMM-6estados", "fold": fold, "participante": h, "indices_h": i_h,
        "detectado_h": det_h, "tempo_h": tempo_h, "est_det_h": est_det, "est_fim_h": est_fim, "probs_det_h": probs_det,
        "fp_lateral_h": float(det_h[masc_h["lateral"]].mean()),
        "teto_treino": teto, "escolha": escolha, "viavel": melhor is not None,
        "hiper": {c: {k: emis[c]["marginal"]["hiper"][k] for k in CAMPOS_HIPER} for c in INTENSIDADES},
        "segundos": time.time() - t0,
    }


def tarefa(args):
    modo, fold = args
    if modo == "HMM-30a70":
        return base._rodar_hmm_fold(SEQ_TODAS, fold, modo, INTENSIDADES) | {"modo": modo}
    return rodar_fold_6(fold)


# ---------------- estimacao da intensidade ----------------
def confusao(verdadeiro, estimado):
    """Matriz 5x5 (linhas = verdadeira, colunas = estimada) e metricas de acuracia."""
    M = np.zeros((5, 5), int)
    for v, e in zip(verdadeiro, estimado):
        M[v, e] += 1
    n = int(M.sum())
    if n == 0:
        return {"matriz": M.tolist(), "n": 0, "acc_exata": None, "acc_10dB": None, "mae_dB": None}
    dif = np.abs(DB[np.array(verdadeiro)] - DB[np.array(estimado)])
    return {"matriz": M.tolist(), "n": n, "acc_exata": float((dif == 0).mean()),
            "acc_10dB": float((dif <= 10).mean()), "mae_dB": float(dif.mean())}


def linhas_confusao(c):
    linhas = ["| Verdadeira \\ Estimada | " + " | ".join(INTENSIDADES) + " |", "|---|" + "---:|" * 5]
    linhas += [f"| {INTENSIDADES[i]} | " + " | ".join(str(x) for x in c["matriz"][i]) + " |" for i in range(5)]
    if c["n"]:
        linhas.append(f"\nn={c['n']}; acuracia exata {100*c['acc_exata']:.1f}%; dentro de +-10 dB {100*c['acc_10dB']:.1f}%; "
                      f"erro absoluto medio {c['mae_dB']:.1f} dB (acaso uniforme: 20%).")
    return linhas


def idx_inten(s):
    return INTENSIDADES.index(s["condicao"])


# ---------------- principal ----------------
def main():
    global SEQ_TODAS
    assert ex.SINAL == {"combinacao": "canal", "canais": [0], "rejeicao_fator": None}
    t0 = time.time()
    SEQ_TODAS, _ = ex.carregar_sequencias()
    participantes = sorted({s["participante"] for s in SEQ_TODAS})
    n_seq = len(SEQ_TODAS)
    masc = ex.mascaras(SEQ_TODAS)

    modos = ["HMM-6estados", "HMM-30a70"]
    tarefas = [(m, f) for m in modos for f in range(len(participantes))]
    print(f"Rodando {len(tarefas)} tarefas LOSO em {N_PROCESSOS} processos...", flush=True)
    with mp.get_context("fork").Pool(N_PROCESSOS) as pool:
        saidas = []
        for k, r in enumerate(pool.imap_unordered(tarefa, tarefas), 1):
            saidas.append(r)
            print(f"[{k}/{len(tarefas)}] {r['modo']} {r['participante']}: {r['segundos']:.0f}s "
                  f"(decorrido {time.time()-t0:.0f}s)", flush=True)
    por_modo = {m: sorted([r for r in saidas if r["modo"] == m], key=lambda r: r["fold"]) for m in modos}

    c_met = {m: el.juntar(por_modo[m], n_seq) for m in modos}
    _, ref = ex.buscar_bruto(SEQ_TODAS, masc)
    c_met["bruto_referencia"] = {"detectado": ref["detectado"], "tempo_s": ref["tempo_s"]}
    nomes = ["HMM-6estados", "HMM-30a70", "bruto_referencia"]

    # estimativas de intensidade por sequencia (indices globais)
    est_det, est_fim = np.full(n_seq, -1), np.full(n_seq, -1)
    probs = np.full((n_seq, 5), np.nan)
    for r in por_modo["HMM-6estados"]:
        est_det[r["indices_h"]], est_fim[r["indices_h"]] = r["est_det_h"], r["est_fim_h"]
        probs[r["indices_h"]] = r["probs_det_h"]

    # sanidade do baseline
    m30 = ex.metricas(masc, c_met["HMM-30a70"]["detectado"], c_met["HMM-30a70"]["tempo_s"])
    obtido = {"det": int(c_met["HMM-30a70"]["detectado"][masc["alvo_estimulo"]].sum()),
              "fp_lat": int(c_met["HMM-30a70"]["detectado"][masc["lateral"]].sum()),
              "fp_esp": int(c_met["HMM-30a70"]["detectado"][masc["alvo_esp"]].sum()),
              "tempo": (round(m30["tempo_medio_s"], 1), round(m30["tempo_mediano_s"], 1))}
    sanidade_ok = obtido == ESPERADO_BASELINE
    aviso = "" if sanidade_ok else f"AVISO: HMM-30a70 nao reproduz o oficial: obtido {obtido}, esperado {ESPERADO_BASELINE}"
    if aviso:
        print(aviso, flush=True)

    pareados = {
        "HMM-6estados vs HMM-30a70": base._pareado(SEQ_TODAS, masc, c_met["HMM-6estados"], c_met["HMM-30a70"]),
        "HMM-6estados vs bruto_referencia": base._pareado(SEQ_TODAS, masc, c_met["HMM-6estados"], c_met["bruto_referencia"]),
    }

    linhas_inten = ["| Intensidade | " + " | ".join(f"{m} det / FP lat / tempo medio" for m in nomes) + " |",
                    "|---|" + "---|" * len(nomes)]
    dados_inten = {}
    for cond in INTENSIDADES:
        cel = []
        for m in nomes:
            r = ex.resumo(SEQ_TODAS, c_met[m], lambda s, cond=cond: s["condicao"] == cond)
            dados_inten[f"{cond}/{m}"] = r
            cel.append(f"{r['deteccao_detectados']}/{r['deteccao_total']} ({100*r['deteccao']:.1f}%) / "
                       f"{r['fp_lateral_detectados']}/{r['fp_lateral_total']} ({100*r['fp_lateral']:.1f}%) / {el.fmt_t(r['tempo_medio_s'])}")
        linhas_inten.append(f"| {cond} | " + " | ".join(cel) + " |")

    # estimacao de intensidade
    det6 = c_met["HMM-6estados"]["detectado"]
    alvos_det = np.flatnonzero(masc["alvo_estimulo"] & det6)
    alvos_todos = np.flatnonzero(masc["alvo_estimulo"])
    conf_det = confusao([idx_inten(SEQ_TODAS[i]) for i in alvos_det], est_det[alvos_det])
    conf_fim = confusao([idx_inten(SEQ_TODAS[i]) for i in alvos_todos], est_fim[alvos_todos])
    fp_dist = {}
    for nome, m in (("lateral detectado", masc["lateral"]), ("alvo ESP detectado", masc["alvo_esp"])):
        sel = np.flatnonzero(m & det6)
        fp_dist[nome] = {"n": int(len(sel)), "contagem": [int((est_det[sel] == j).sum()) for j in range(5)]}
    linhas_fp = ["| FP | n | " + " | ".join(INTENSIDADES) + " |", "|---|---:|" + "---:|" * 5]
    linhas_fp += [f"| {n} | {v['n']} | " + " | ".join(str(x) for x in v["contagem"]) + " |" for n, v in fp_dist.items()]

    # escolhas por fold
    linhas_esc = ["| Fold | pi(Pres) | A(Aus->Pres) | A(Pres->Aus) | Regra | Teto | Retirado det / FP lat / FP ESP |", "|---|---|---|---|---|---:|---|"]
    folds_info = []
    for r in por_modo["HMM-6estados"]:
        if not r["escolha"]:
            linhas_esc.append(f"| {r['participante']} | inviavel | | | | {r['teto_treino']:.4f} | |")
            continue
        e, i_h = r["escolha"], np.array(r["indices_h"])
        d = r["detectado_h"]
        mh = {k: v[i_h] for k, v in masc.items()}
        linhas_esc.append(f"| {r['participante']} | {e['p1']:g} | {e['a01']:g} | {e['a10']:g} | {el.txt_regra(e['regra'])} | "
                          f"{r['teto_treino']:.4f} | {int(d[mh['alvo_estimulo']].sum())} / {int(d[mh['lateral']].sum())} / {int(d[mh['alvo_esp']].sum())} |")

    # hiperparametros
    resumo_hiper, linhas_hip = {}, ["| Intensidade | k medio | rho medio | folds na_borda |", "|---|---:|---:|---:|"]
    for c in INTENSIDADES:
        hs = [r["hiper"][c] for r in por_modo["HMM-6estados"]]
        resumo_hiper[c] = {"k_media": float(np.mean([x["k_media"] for x in hs])), "rho_media": float(np.mean([x["rho_media"] for x in hs])),
                           "na_borda_folds": sum(bool(x["na_borda"]) for x in hs)}
        v = resumo_hiper[c]
        linhas_hip.append(f"| {c} | {v['k_media']:.2f} | {v['rho_media']:.4f} | {v['na_borda_folds']}/11 |")

    tempo_total = time.time() - t0
    md = [
        "# HMM de 6 estados (Ausente + 30..70 dB), LOSO, sinal FC, registros isolados\n",
        "Estados: 0 = Ausente, 1..5 = 30..70 dB. Cada estado de intensidade tem a sua curva Presente hierarquica marginal, ajustada so com "
        "os alvos daquela intensidade dos 10 participantes de treino; Ausente = Gamma MLE no ESP de treino. O HMM nao sabe a condicao da "
        "gravacao (todas as sequencias recebem as 6 colunas). pi = [1-p1, p1/5 x5]; A: Ausente -> cada intensidade a01/5; intensidade -> "
        "Ausente a10, fica 1-a10, sem troca entre intensidades. Deteccao = Viterbi causal passando por algum estado nao-Ausente; mesma grade "
        "(pi, A01, A10, regra) e mesmo teto de FP lateral (FP do bruto_referencia no treino) do metodo oficial. Intensidade estimada = argmax "
        "da posteriori filtrada entre os estados 1..5 (renormalizada) no passo da deteccao.\n",
        f"Sanidade HMM-30a70 (oficial 238/440, 37/528, 6/88, 124.1/80.0 s): " + ("OK." if sanidade_ok else aviso) + "\n",
        "## Geral (440 alvos / 528 laterais / 88 ESP)\n",
        "| Metodo | Deteccao | FP lateral | FP ESP | Tempo medio/mediano (s) |", "|---|---|---|---|---|",
        *[base._linha_geral(n, SEQ_TODAS, masc, c_met[n]) for n in nomes],
        "\n## Testes pareados\n",
        "| A vs B | McNemar alvos | McNemar laterais | McNemar ESP | Wilcoxon tempo (n, A<B/A>B/A=B, dif media, p) |", "|---|---|---|---|---|",
        *[base._fmt_pareado(k.split(" vs ")[0], k.split(" vs ")[1], v) for k, v in pareados.items()],
        "\n## Por intensidade\n", *linhas_inten,
        "\n## Estimacao da intensidade (HMM-6estados)\n",
        "### No momento da deteccao (alvos estimulados detectados)\n", *linhas_confusao(conf_det),
        "\n### No fim da gravacao (todos os alvos estimulados, detectados ou nao)\n", *linhas_confusao(conf_fim),
        "\n### Intensidade estimada nos falsos positivos (no momento da deteccao)\n", *linhas_fp,
        "\n## Escolhas por fold (HMM-6estados)\n", *linhas_esc,
        "\n## Ajuste hierarquico por curva (media dos 11 folds)\n", *linhas_hip,
        f"\nTempo total de execucao: {tempo_total:.0f} s.",
    ]
    os.makedirs(PASTA, exist_ok=True)
    with open(os.path.join(PASTA, "tabelas.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    def folds_json(rs):
        out = []
        for r in rs:
            d = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()
                 if k not in ("indices_h", "detectado_h", "tempo_h", "est_det_h", "est_fim_h", "probs_det_h")}
            out.append(d)
        return out

    saida = {
        "pooled": {m: ex.metricas(masc, c["detectado"], c["tempo_s"]) for m, c in c_met.items()},
        "sanidade_baseline": {"obtido": obtido, "esperado": ESPERADO_BASELINE, "ok": sanidade_ok},
        "pareados": pareados, "por_intensidade": dados_inten,
        "estimacao_intensidade": {"deteccao": conf_det, "fim_gravacao": conf_fim, "falsos_positivos": fp_dist},
        "resumo_hiper": resumo_hiper,
        "folds": {m: folds_json(por_modo[m]) for m in modos},
        "tempo_execucao_s": tempo_total,
    }
    with open(os.path.join(PASTA, "resultados.json"), "w") as f:
        json.dump(saida, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else float(o))

    with open(os.path.join(PASTA, "por_sequencia.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["participante", "condicao", "tipo", "frequencia_hz"]
                   + [f"{m}_{c}" for m in nomes for c in ("detectado", "tempo_s")]
                   + ["intensidade_estimada_deteccao", "intensidade_estimada_final"] + [f"prob_{c}" for c in INTENSIDADES])
        for i, s in enumerate(SEQ_TODAS):
            linha = [s["participante"], s["condicao"], s["tipo"], s["frequencia_hz"]]
            for m in nomes:
                linha += [int(c_met[m]["detectado"][i]), c_met[m]["tempo_s"][i]]
            linha += [INTENSIDADES[est_det[i]] if est_det[i] >= 0 else "", INTENSIDADES[est_fim[i]] if est_fim[i] >= 0 else ""]
            linha += [("" if np.isnan(p) else f"{p:.4f}") for p in probs[i]]
            w.writerow(linha)
    print("\n".join(md))


if __name__ == "__main__":
    main()
