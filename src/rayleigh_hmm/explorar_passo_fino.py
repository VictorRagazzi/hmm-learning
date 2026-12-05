"""Exploratorio: passo de avaliacao mais fino (S = 10, 5, 2 epocas) no LOSO oficial.

Hipotese: avaliar com mais frequencia deixa o exame mais rapido. O Rayleigh puro
infla o FP com mais "olhadas" e precisa de alfa mais estrito; o HMM acumula
evidencia e pode lidar melhor com olhadas frequentes. Objetivo: HMM mais rapido que
o Rayleigh puro, com significancia, sem perder deteccao e com FP <= teto.

Desenho (tudo ajustado/escolhido so no treino de cada fold, LOSO com 11 folds):
  - teto de FP lateral do fold e deteccao de treino da referencia: SEMPRE os
    oficiais (referencia de passo 10, calculados antes de qualquer patch);
  - por S: ex.EPOCAS_POR_JANELA = S, ex.MINIMO_AVALIACOES = 30 // S (nada dispara
    antes de 30 s), GRADE_CONSECUTIVAS ampliada com round(c * 10 / S) (para que
    "3 consecutivas a 10 s" exista em S menor); patches restaurados no final;
  - bracos: HMM (HMM-REAL Viterbi como no oficial) e Rayleigh otimizado no mesmo S
    (alfa em [1e-4, 2e-4, 5e-4] + ex.GRADE_ALFA);
  - criterios: "deteccao" (oficial: max deteccao, min FP lateral, min tempo) e
    "rapido" (entre candidatos com deteccao de treino >= a da referencia de passo 10
    no fold: min tempo medio; desempate maior deteccao, menor FP; sem viavel = fold
    inviavel, sem deteccoes).
Saidas: results/rayleigh_hmm/exploratorio_passo_fino/{tabelas.md,resultados.json}
Execucao: .venv/bin/python src/rayleigh_hmm/explorar_passo_fino.py [--teste] [--refazer]
"""

import itertools
import json
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np
from scipy import stats

import experimento as ex
import explorar_calibracao_50_70 as base
import explorar_loso as el
import explorar_loso_fc as fc
import hmm
from explorar_busca import GRADE_A01, GRADE_A10, GRADE_PI

# ---------------- configuracao ----------------
PASTA = os.path.join(ex.PASTA_RESULTADOS, "exploratorio_passo_fino")
JSON_OFICIAL = os.path.join(ex.PASTA_RESULTADOS, "exploratorio_loso_fc", "resultados.json")
N_PROCESSOS = 11
PASSOS = (10, 5, 2)
TEMPO_MINIMO_S = 30
GRADE_ALFA_FINA = [1e-4, 2e-4, 5e-4] + list(ex.GRADE_ALFA)
CRITERIOS = ("deteccao", "rapido")
BRACOS = ("HMM", "Rayleigh")
INTENSIDADES = el.INTENSIDADES
FOLGA = 1e-12

# Estado global lido pelos processos filhos (fork): definido antes de cada pool
SEQ = None
TETOS = None      # {participante: teto de FP lateral do treino (referencia, passo 10)}
DET_REF = None    # {participante: deteccao de treino da referencia (passo 10)}
REGRAS = None


# ---------------- patches em memoria ----------------
def aplicar_passo(passo):
    """Ajusta experimento.py para o passo S; devolve os valores originais."""
    original = (ex.EPOCAS_POR_JANELA, ex.MINIMO_AVALIACOES, list(ex.GRADE_CONSECUTIVAS), ex.REGRAS)
    ex.EPOCAS_POR_JANELA = passo
    ex.MINIMO_AVALIACOES = TEMPO_MINIMO_S // passo
    ex.GRADE_CONSECUTIVAS = sorted(set(original[2]) | {round(c * 10 / passo) for c in original[2]})
    ex.REGRAS = ex.regras_de_decisao()
    return original


def restaurar(original):
    ex.EPOCAS_POR_JANELA, ex.MINIMO_AVALIACOES, ex.GRADE_CONSECUTIVAS, ex.REGRAS = original


# ---------------- busca (um fold) ----------------
def chave_rapido(c):
    """Menor tempo medio de treino; desempate maior deteccao e menor FP lateral."""
    m = c["metricas"]
    return (-(m["tempo_medio_s"] or np.inf), m["deteccao"], -m["fp_lateral"])


def buscar(candidatos, seq_tr, masc_tr, teto, det_ref):
    """Melhor candidato de cada criterio (so metricas; sem arrays por candidato)."""
    melhores = {c: {} for c in CRITERIOS}  # criterio -> familia -> candidato
    chaves = {"deteccao": ex.chave_ordem, "rapido": chave_rapido}
    for params, grupos_det in candidatos:
        for regra in REGRAS:
            detectado, tempo = ex.decidir(grupos_det, len(seq_tr), regra)
            m = ex.metricas(masc_tr, detectado, tempo)
            if m["fp_lateral"] > teto + FOLGA:
                continue
            cand = {**params, "regra": regra, "metricas": m}
            viavel = {"deteccao": True, "rapido": m["deteccao"] >= det_ref - FOLGA}
            for crit in CRITERIOS:
                atual = melhores[crit].get(regra["familia"])
                if viavel[crit] and (atual is None or chaves[crit](cand) > chaves[crit](atual)):
                    melhores[crit][regra["familia"]] = cand
    return {c: (max(v.values(), key=chaves[c]) if v else None) for c, v in melhores.items()}


def candidatos_hmm(grupos):
    for p1, a01, a10 in itertools.product(GRADE_PI, GRADE_A01, GRADE_A10):
        pi = np.array([1.0 - p1, p1])
        A = np.array([[1.0 - a01, a01], [a10, 1.0 - a10]])
        yield {"pi": pi.tolist(), "A": A.tolist()}, el.detectores_hmm(grupos, pi, A)


def candidatos_bruto(seqs):
    grupos = [(idx, dur, np.stack([seqs[i]["z"] for i in idx])) for idx, dur in ex.indices_por_comprimento(seqs)]
    for alfa in GRADE_ALFA_FINA:
        yield {"alfa": alfa}, [(idx, *ex.indicadores(np.exp(-z) <= alfa), dur) for idx, dur, z in grupos]


def grupos_alfa(seqs, alfa):
    return [(idx, *ex.indicadores(np.exp(-np.stack([seqs[i]["z"] for i in idx])) <= alfa), dur)
            for idx, dur in ex.indices_por_comprimento(seqs)]


def rodar_fold(args):
    """Um (braco, fold): busca no treino, aplica a escolha de cada criterio no held-out."""
    braco, fold = args
    t0 = time.time()
    h = sorted({s["participante"] for s in SEQ})[fold]
    i_tr = [i for i, s in enumerate(SEQ) if s["participante"] != h]
    i_h = [i for i, s in enumerate(SEQ) if s["participante"] == h]
    seq_tr, seq_h = [SEQ[i] for i in i_tr], [SEQ[i] for i in i_h]
    masc_tr = ex.mascaras(seq_tr)
    if braco == "HMM":
        emi = base.ajustar_emissao_real(seq_tr, base.INTENSIDADES_TODAS)
        melhores = buscar(candidatos_hmm(el.grupos_log_em(seq_tr, emi)), seq_tr, masc_tr, TETOS[h], DET_REF[h])
        grupos_h = el.grupos_log_em(seq_h, emi)
    else:
        melhores = buscar(candidatos_bruto(seq_tr), seq_tr, masc_tr, TETOS[h], DET_REF[h])
    saida = {"braco": braco, "fold": fold, "participante": h, "indices_h": i_h, "criterios": {}}
    for crit, m in melhores.items():
        if m is None:  # fold inviavel: nao detecta nada
            det, tempo, escolha = np.zeros(len(seq_h), bool), np.full(len(seq_h), np.nan), None
        else:
            if braco == "HMM":
                gd = el.detectores_hmm(grupos_h, np.array(m["pi"]), np.array(m["A"]))
                escolha = {"pi": m["pi"], "A": m["A"], "regra": m["regra"], "metricas_treino": m["metricas"]}
            else:
                gd = grupos_alfa(seq_h, m["alfa"])
                escolha = {"alfa": m["alfa"], "regra": m["regra"], "metricas_treino": m["metricas"]}
            det, tempo = ex.decidir(gd, len(seq_h), m["regra"])
        saida["criterios"][crit] = {"escolha": escolha, "viavel": m is not None, "detectado_h": det, "tempo_h": tempo}
    saida["segundos"] = time.time() - t0
    return saida


# ---------------- um passo S ----------------
def rodar_passo(passo, seq10, folds):
    """Roda os dois bracos nos folds para o passo S; devolve resultados por fold."""
    global SEQ, REGRAS
    original = aplicar_passo(passo)
    try:
        SEQ, _ = ex.carregar_sequencias()
        REGRAS = ex.REGRAS
        assert len(SEQ) == len(seq10) and all(
            (a["participante"], a["condicao"], a["tipo"], a["frequencia_hz"]) ==
            (b["participante"], b["condicao"], b["tipo"], b["frequencia_hz"]) for a, b in zip(SEQ, seq10)), \
            "sequencias de S diferem das de passo 10"
        print(f"S={passo}: {len(SEQ)} sequencias, {len(REGRAS)} regras, consecutivas={ex.GRADE_CONSECUTIVAS}, "
              f"minimo={ex.MINIMO_AVALIACOES}", flush=True)
        tarefas = [(b, f) for b in BRACOS for f in folds]  # HMM (lento) primeiro
        t0, saidas = time.time(), []
        with mp.get_context("fork").Pool(N_PROCESSOS) as pool:
            for k, r in enumerate(pool.imap_unordered(rodar_fold, tarefas), 1):
                saidas.append(r)
                print(f"  S={passo} [{k}/{len(tarefas)}] {r['participante']} {r['braco']}: {r['segundos']:.0f} s "
                      f"(decorrido {time.time() - t0:.0f} s)", flush=True)
        return saidas, time.time() - t0
    finally:
        restaurar(original)


# ---------------- agregacao e comparacoes ----------------
def tempo_censurado(masc, c, duracao):
    """Tempo de deteccao, ou duracao da gravacao se nao detectou, nos alvos com estimulo."""
    m = masc["alvo_estimulo"]
    return np.where(c["detectado"][m], c["tempo_s"][m], duracao[m])


def wilcoxon_censurado(masc, a, b, duracao):
    d = tempo_censurado(masc, a, duracao) - tempo_censurado(masc, b, duracao)
    p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else None
    return {"n": int(d.size), "a_mais_rapido": int((d < 0).sum()), "a_mais_lento": int((d > 0).sum()),
            "iguais": int((d == 0).sum()), "dif_media_s": float(d.mean()), "p_valor": p}


def comparar(seqs, masc, a, b, duracao):
    p = base._pareado(seqs, masc, a, b)
    p["censurado"] = wilcoxon_censurado(masc, a, b, duracao)
    return p


def montar_variantes(resultados, n_seq):
    """{(S, braco, criterio): {detectado, tempo_s}} concatenando os folds held-out."""
    var = {}
    for passo, saidas in resultados.items():
        for braco in BRACOS:
            for crit in CRITERIOS:
                itens = [{"indices_h": r["indices_h"], "detectado_h": r["criterios"][crit]["detectado_h"],
                          "tempo_h": r["criterios"][crit]["tempo_h"]} for r in saidas if r["braco"] == braco]
                var[(passo, braco, crit)] = el.juntar(itens, n_seq)
    return var


# ---------------- formatacao ----------------
def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%".replace(".", ",")


def seg(x):
    return "-" if x is None or np.isnan(x) else f"{x:.1f}".replace(".", ",")


def pv(p):
    return "-" if p is None else f"{p:.3g}".replace(".", ",")


def nome(chave):
    passo, braco, crit = chave
    return f"S={passo} {braco} ({crit})"


def linha_geral(rotulo, seq, masc, c, duracao):
    m = ex.metricas(masc, c["detectado"], c["tempo_s"])
    n = [int(c["detectado"][masc[k]].sum()) for k in ("alvo_estimulo", "lateral", "alvo_esp")]
    cens = tempo_censurado(masc, c, duracao).mean()
    return (f"| {rotulo} | {pct(m['deteccao'])} ({n[0]}/440) | {pct(m['fp_lateral'])} ({n[1]}/528) | "
            f"{pct(m['fp_alvo_esp'])} ({n[2]}/88) | {seg(m['tempo_medio_s'])} / {seg(m['tempo_mediano_s'])} | "
            f"{seg(cens)} |")


def linha_pareada(a_nome, b_nome, p):
    mc = [f"{p['mcnemar'][k]['so_bruto']}-{p['mcnemar'][k]['so_hmm']}, p={pv(p['mcnemar'][k]['p_valor'])}"
          for k in ("alvos", "laterais", "esp")]
    w, c = p["tempo"], p["censurado"]
    return (f"| {a_nome} vs {b_nome} | {mc[0]} | {mc[1]} | {mc[2]} | n={w['n_pares']}, {w['a_mais_rapido']}/"
            f"{w['a_mais_lento']}/{w['iguais']}, {w['dif_media_s']:+.1f} s, p={pv(w['p_valor'])} | "
            f"{c['a_mais_rapido']}/{c['a_mais_lento']}/{c['iguais']}, {c['dif_media_s']:+.1f} s, p={pv(c['p_valor'])} |")


def txt_escolha(e):
    if e is None:
        return "inviavel"
    r = e["regra"]
    regra = ", ".join(f"{k}={v}" for k, v in r.items() if k != "familia") + f" ({r['familia']})"
    mt = e["metricas_treino"]
    par = (f"pi={e['pi'][1]:g}, A01={e['A'][0][1]:g}, A10={e['A'][1][0]:g}" if "pi" in e else f"alfa={e['alfa']:g}")
    return f"{par}; {regra} | treino: det {pct(mt['deteccao'])}, FP {pct(mt['fp_lateral'])}, t {seg(mt['tempo_medio_s'])}"


def sanidade(resultados10, c_hmm10):
    """Compara S=10 / HMM / deteccao com o HMM-REAL oficial (escolhas por fold e totais)."""
    if not os.path.exists(JSON_OFICIAL):
        return ["Arquivo oficial nao encontrado; sanidade nao verificada."], None
    of = json.load(open(JSON_OFICIAL))
    ofi = {f["participante"]: f["escolha"] for f in of["folds_hmm"] if f["braco"] == "REAL"}
    linhas, iguais, total = [], 0, 0
    for r in sorted((r for r in resultados10 if r["braco"] == "HMM"), key=lambda r: r["fold"]):
        e, o = r["criterios"]["deteccao"]["escolha"], ofi.get(r["participante"])
        ok = (e is not None and o is not None and np.allclose(e["pi"], o["pi"]) and np.allclose(e["A"], o["A"])
              and e["regra"] == o["regra"])
        iguais, total = iguais + ok, total + 1
        linhas.append(f"- {r['participante']}: {'igual ao oficial' if ok else 'DIFERENTE do oficial'}")
    return [f"Escolhas por fold iguais ao oficial: {iguais}/{total}.", *linhas], of["pooled"]["HMM-REAL"]


# ---------------- principal ----------------
def main():
    global TETOS, DET_REF
    teste = "--teste" in sys.argv
    refazer = "--refazer" in sys.argv
    t_ini = time.time()
    assert ex.SINAL == {"combinacao": "canal", "canais": [0], "rejeicao_fator": None}

    # 1) tudo que depende do passo 10 original, ANTES de qualquer patch
    seq10, _ = ex.carregar_sequencias()
    participantes = sorted({s["participante"] for s in seq10})
    TETOS, DET_REF = {}, {}
    for h in participantes:
        tr = [s for s in seq10 if s["participante"] != h]
        ref_tr = ex.calcular_referencia(tr, ex.mascaras(tr))
        TETOS[h] = fc.teto_referencia(tr, ex.mascaras(tr))
        DET_REF[h] = ref_tr["metricas"]["deteccao"]
    n_seq, masc = len(seq10), ex.mascaras(seq10)
    duracao = np.array([s["duracao_gravacao_s"] for s in seq10])
    ref = ex.calcular_referencia(seq10, masc)
    c_ref = {"detectado": ref["detectado"], "tempo_s": ref["tempo_s"]}
    folds = [0, 1] if teste else list(range(len(participantes)))
    passos = (10,) if teste else PASSOS
    print(f"{n_seq} sequencias; participantes: {participantes}; tetos FP: "
          f"{ {h: round(t, 4) for h, t in TETOS.items()} }", flush=True)

    # 2) cada passo (com cache por passo para nao perder horas de calculo)
    resultados, segundos = {}, {}
    os.makedirs(PASTA, exist_ok=True)
    for passo in passos:
        cache = os.path.join(PASTA, f"cache_S{passo}.pkl")
        if os.path.exists(cache) and not refazer and not teste:
            resultados[passo], segundos[passo] = pickle.load(open(cache, "rb"))
            print(f"S={passo}: carregado do cache", flush=True)
            continue
        resultados[passo], segundos[passo] = rodar_passo(passo, seq10, folds)
        if not teste:
            pickle.dump((resultados[passo], segundos[passo]), open(cache, "wb"))
        print(f"S={passo}: {segundos[passo]:.0f} s", flush=True)

    if teste:  # so confere as escolhas do S=10 / HMM / deteccao contra o oficial
        of = json.load(open(JSON_OFICIAL))
        ofi = {f["participante"]: f["escolha"] for f in of["folds_hmm"] if f["braco"] == "REAL"}
        for r in sorted(resultados[10], key=lambda r: (r["braco"], r["fold"])):
            e = r["criterios"]["deteccao"]["escolha"]
            print(r["braco"], r["participante"], "deteccao:", txt_escolha(e))
            print(r["braco"], r["participante"], "rapido  :", txt_escolha(r["criterios"]["rapido"]["escolha"]))
            if r["braco"] == "HMM":
                o = ofi[r["participante"]]
                print("   oficial:", o["pi"], o["A"], o["regra"], "->",
                      "IGUAL" if np.allclose(e["pi"], o["pi"]) and np.allclose(e["A"], o["A"]) and e["regra"] == o["regra"] else "DIFERENTE")
        return

    var = montar_variantes(resultados, n_seq)
    chaves = list(var)

    # 3) tabelas
    cab = ["| Variante | Deteccao | FP lateral | FP ESP | Tempo medio / mediano (s) | Tempo com censura (s) |",
           "|---|---|---|---|---|---|"]
    geral = [*cab, linha_geral("Referencia oficial (passo 10, a=0,05, 3 consec.)", seq10, masc, c_ref, duracao)]
    geral += [linha_geral(nome(k), seq10, masc, var[k], duracao) for k in chaves]

    pares_dados, pares_linhas = {}, []
    cab_p = ["| A vs B | McNemar alvos (so A-so B, p) | laterais | ESP | Wilcoxon tempo nos detectados por ambos "
             "(n, A mais rapido/mais lento/igual, dif media A-B, p) | Tempo com censura, 440 alvos (A mais rapido/"
             "mais lento/igual, dif media, p) |", "|---|---|---|---|---|---|"]

    def par(a_nome, a, b_nome, b):
        p = comparar(seq10, masc, a, b, duracao)
        pares_dados[f"{a_nome} vs {b_nome}"] = p
        pares_linhas.append(linha_pareada(a_nome, b_nome, p))

    pares_linhas.append("| **HMM vs referencia oficial** | | | | | |")
    for k in chaves:
        if k[1] == "HMM":
            par(nome(k), var[k], "Referencia oficial", c_ref)
    pares_linhas.append("| **HMM vs Rayleigh no mesmo S e criterio** | | | | | |")
    for passo, _, crit in [k for k in chaves if k[1] == "HMM"]:
        par(nome((passo, "HMM", crit)), var[(passo, "HMM", crit)], nome((passo, "Rayleigh", crit)),
            var[(passo, "Rayleigh", crit)])
    pares_linhas.append("| **Rayleigh(S) vs referencia oficial** | | | | | |")
    for k in chaves:
        if k[1] == "Rayleigh":
            par(nome(k), var[k], "Referencia oficial", c_ref)

    cab_i = ["| Variante | " + " | ".join(f"{c.replace('dB', ' dB')} det / t medio" for c in INTENSIDADES) + " |",
             "|---|" + "---|" * len(INTENSIDADES)]
    inten, dados_i = list(cab_i), {}
    for rotulo, c in [("Referencia oficial", c_ref)] + [(nome(k), var[k]) for k in chaves]:
        cel = []
        for cond in INTENSIDADES:
            r = ex.resumo(seq10, c, lambda s, cond=cond: s["condicao"] == cond)
            dados_i[f"{rotulo}/{cond}"] = r
            cel.append(f"{pct(r['deteccao'])} / {seg(r['tempo_medio_s'])}")
        inten.append(f"| {rotulo} | " + " | ".join(cel) + " |")

    folds_md, inviaveis, folds_json = [], [], {}
    for passo in passos:
        for braco in BRACOS:
            for crit in CRITERIOS:
                folds_md.append(f"\n### S={passo}, {braco}, criterio {crit}\n")
                for r in sorted((r for r in resultados[passo] if r["braco"] == braco), key=lambda r: r["fold"]):
                    e = r["criterios"][crit]["escolha"]
                    folds_md.append(f"- {r['participante']}: {txt_escolha(e)}")
                    folds_json.setdefault(nome((passo, braco, crit)), []).append(
                        {"participante": r["participante"], "escolha": e})
                    if e is None:
                        inviaveis.append(f"{nome((passo, braco, crit))}: {r['participante']}")

    san, of_pooled = sanidade(resultados[10], var[(10, "HMM", "deteccao")])
    m10 = ex.metricas(masc, var[(10, "HMM", "deteccao")]["detectado"], var[(10, "HMM", "deteccao")]["tempo_s"])
    tempo_total = time.time() - t_ini
    md = ["# Exploratorio: passo de avaliacao mais fino (LOSO, 11 folds)\n",
          "Exploratorio, fora da amostra por participante (LOSO). Nao sao estimativas clinicas validadas "
          "(11 participantes). Sinal FC, sem rejeicao.\n",
          "## Desenho\n",
          f"- Passos S = {', '.join(map(str, passos))} epocas (1 epoca = 1 s); nenhuma regra dispara antes de "
          f"{TEMPO_MINIMO_S} s (MINIMO_AVALIACOES = 30 // S). GRADE_CONSECUTIVAS ampliada com round(c*10/S).",
          "- Teto de FP lateral de cada fold e deteccao de treino de referencia: sempre os oficiais (Rayleigh "
          "a=0,05, 3 consecutivas, passo 10, no treino do fold). A referencia dos testes pareados e a oficial de passo 10.",
          "- HMM = HMM-REAL Viterbi como no oficial (grade pi x A01 x A10 de explorar_busca, todas as regras). "
          f"Rayleigh = a otimizado no treino no mesmo S (a em {GRADE_ALFA_FINA}) x regras.",
          "- Criterio deteccao (oficial): max deteccao de treino, depois min FP lateral, depois min tempo medio. "
          "Criterio rapido: entre candidatos com deteccao de treino >= a da referencia de passo 10 no fold, "
          "min tempo medio de treino (desempate: maior deteccao, menor FP); sem candidato viavel o fold e "
          "inviavel (sem deteccoes). Ambos exigem FP lateral de treino <= teto do fold.",
          "- Tempo com censura: media sobre os 440 alvos do tempo de deteccao, ou da duracao da gravacao "
          "(passo 10) quando nao detectou. McNemar exato; Wilcoxon pareado no tempo.\n",
          "## Sanidade S=10 (HMM, criterio deteccao x oficial)\n", *san,
          f"\nHMM S=10: deteccao {pct(m10['deteccao'])}, FP lateral {pct(m10['fp_lateral'])}, FP ESP "
          f"{pct(m10['fp_alvo_esp'])}, tempo {seg(m10['tempo_medio_s'])} / {seg(m10['tempo_mediano_s'])} s; "
          + (f"oficial: deteccao {pct(of_pooled['deteccao'])}, FP lateral {pct(of_pooled['fp_lateral'])}, FP ESP "
             f"{pct(of_pooled['fp_alvo_esp'])}, tempo {seg(of_pooled['tempo_medio_s'])} / "
             f"{seg(of_pooled['tempo_mediano_s'])} s." if of_pooled else ""),
          "\n## Tabela principal (pooled, fora da amostra)\n", *geral,
          "\n## Testes pareados\n", *cab_p, *pares_linhas,
          "\n## Por intensidade (deteccao / tempo medio dos detectados, s)\n", *inten,
          "\n## Escolhas por fold\n", *folds_md,
          "\n## Folds inviaveis\n", *([f"- {i}" for i in inviaveis] or ["- nenhum"]),
          "\n## Tempo de execucao\n",
          *[f"- S={p}: {segundos[p]:.0f} s" for p in passos], f"- total: {tempo_total:.0f} s"]

    saida = {"aviso": "exploratorio, LOSO (fora da amostra), N=11; teto e referencia oficiais (passo 10)",
             "passos": list(passos), "grade_alfa": GRADE_ALFA_FINA, "tetos_fp": TETOS, "det_ref_treino": DET_REF,
             "pooled": {nome(k): {**ex.metricas(masc, var[k]["detectado"], var[k]["tempo_s"]),
                                  "tempo_censurado_s": float(tempo_censurado(masc, var[k], duracao).mean())}
                        for k in chaves},
             "referencia_oficial": {**ex.metricas(masc, c_ref["detectado"], c_ref["tempo_s"]),
                                    "tempo_censurado_s": float(tempo_censurado(masc, c_ref, duracao).mean())},
             "pareados": pares_dados, "por_intensidade": dados_i, "folds": folds_json, "inviaveis": inviaveis,
             "segundos_por_passo": segundos, "tempo_execucao_s": tempo_total}
    with open(os.path.join(PASTA, "resultados.json"), "w") as f:
        json.dump(saida, f, indent=1, default=float)
    with open(os.path.join(PASTA, "tabelas.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
