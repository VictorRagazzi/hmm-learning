"""Exploratorio: HMM com estado oculto no nivel da GRAVACAO, acoplando as 8 frequencias.

ATENCAO METODOLOGICA: esta exploracao QUEBRA DELIBERADAMENTE a regra de independencia entre
sequencias. As 8 frequencias estimuladas simultaneamente numa mesma gravacao (participante x
condicao) sao fortemente correlacionadas (variancia das medias por gravacao de -log p = 17,6
vs 6,08 esperado sob independencia). Aqui o estado oculto G_t in {Ausente, Presente} e do
GRUPO (participante, condicao, tipo) e as 8 frequencias sao observadas juntas, de modo que a
evidencia das outras frequencias ajuda cada uma. E operacionalmente legitimo (no exame as 8
portadoras sao apresentadas juntas), mas nao e comparavel a uma sequencia independente.
Alvos e laterais formam grupos separados (nunca misturados); o FP lateral e medido com o
mesmo modelo.

Bracos (LOSO, 11 folds; emissoes por fold como o HMM-REAL oficial: g0 = Gamma MLE nos alvos ESP
do treino, g1 = marginal hierarquica; teto de FP lateral por fold = FP do bruto_referencia no
treino; busca em grade no treino, desempate oficial = melhor_geral):
  HMM-ACOPLADO      : filtro forward causal de G_t com emissao do grupo
                      Ausente -> prod_f g0(z_f,t);  Presente -> prod_f [q g1 + (1-q) g0];
                      P_f,t = P(G_t=Presente | 8 freq. ate t) * r_f,t, r = q g1 / (q g1 + (1-q) g0);
                      deteccao se P_f,t >= d; regras oficiais (fracao/consecutivas/E/OU).
                      Grade: (pi, A01, A10) oficial x q x d.
  ESTATICO-ACOPLADO : mesma emissao, sem Markov: P(G=Presente | so o passo t), prior rho in GRADE_PI.
  HMM-INDIVIDUAL    : mesmo filtro, uma frequencia por vez (grupo de tamanho 1; q=1 = filtro oficial).
Linhas de base oficiais: bruto_referencia (Rayleigh alfa 0,05, 3 consecutivas) e HMM-REAL (Viterbi).

Saidas: results/rayleigh_hmm/exploratorio_acoplamento/{tabelas.md,resultados.json,por_sequencia.csv}
Execucao: .venv/bin/python src/rayleigh_hmm/explorar_acoplamento_frequencias.py [--teste 0,1] [--refazer]
"""

import argparse
import csv
import itertools
import json
import multiprocessing as mp
import os
import pickle
import time

import numpy as np

import experimento as ex
import explorar_calibracao_50_70 as base
import explorar_loso as el
import hmm
from explorar_busca import GRADE_A01, GRADE_A10, GRADE_PI
from explorar_estado_ruido import linha_pareada, pareado, pct, tempo_censurado
from explorar_loso_fc import teto_referencia

# ---------------- configuracao ----------------
PASTA = os.path.join(ex.PASTA_RESULTADOS, "exploratorio_acoplamento")
N_PROCESSOS = 16
GRADE_Q = (0.5, 0.75, 0.9, 1.0)
GRADE_D = (0.5, 0.8, 0.9, 0.95, 0.99)
BRACOS = ("HMM-ACOPLADO", "ESTATICO-ACOPLADO", "HMM-INDIVIDUAL")
N_FREQ = 8
ESPERADO = {"alvo_estimulo": (55, 8), "alvo_esp": (11, 8), "lateral": (66, 8)}  # (grupos, tamanho)
ALFA_CARREGADA = 0.05
FOLGA = 1e-12
SEM_ARQUIVO = "teste"

SEQ = None  # lido pelos processos filhos (fork)
FORCAR = False
MISTO = False  # --misto: grupo = (participante, condicao) com 8 alvos + 8 laterais
BRACOS_MISTO = ("HMM-ACOPLADO-MISTO", "ESTATICO-ACOPLADO-MISTO")


# ---------------- grupos ----------------
def chave_grupo(s):
    if MISTO:
        return (s["participante"], s["condicao"], "misto")
    return (s["participante"], s["condicao"], s["tipo"])


def agrupar(seqs):
    """{(participante, condicao, tipo): [indices ordenados por frequencia]}."""
    g = {}
    for i, s in enumerate(seqs):
        g.setdefault(chave_grupo(s), []).append(i)
    return {k: sorted(v, key=lambda i: (seqs[i]["tipo"], seqs[i]["frequencia_hz"])) for k, v in g.items()}


def checar_grupos(seqs):
    """Aborta se os grupos nao baterem com o esperado; devolve relatorio de truncamento."""
    g = agrupar(seqs)
    cont = {"alvo_estimulo": 0, "alvo_esp": 0, "lateral": 0}
    trunc = []
    for (p, c, t), idx in g.items():
        if len(idx) != N_FREQ * (2 if MISTO else 1):
            raise SystemExit(f"ERRO: grupo {(p, c, t)} tem {len(idx)} frequencias")
        if MISTO:
            cont["alvo_esp" if c == "ESP" else "alvo_estimulo"] += 1
            cont["lateral"] += 1
        else:
            cont["lateral" if t == "lateral" else ("alvo_esp" if c == "ESP" else "alvo_estimulo")] += 1
        T = [len(seqs[i]["z"]) for i in idx]
        if min(T) != max(T):
            trunc.append({"grupo": f"{p}/{c}/{t}", "comprimentos": T, "usado": min(T)})
    for k, (n, _) in ESPERADO.items():
        if MISTO:
            n = {"alvo_estimulo": 55, "alvo_esp": 11, "lateral": 66}[k]
        if cont[k] != n:
            raise SystemExit(f"ERRO: {cont[k]} grupos '{k}' (esperado {n}); contagens {cont}")
    return cont, trunc


def montar_baldes(seqs, emi):
    """Agrupa os grupos por numero de passos T (truncando ao minimo do grupo).

    Cada balde: idx (ng, 8) indices locais; le (ng, 8, T, 2) log-emissoes [Ausente, Presente];
    dur (ng*8,) duracao da epoca por sequencia (ordem de idx.ravel())."""
    por_T = {}
    for idx in agrupar(seqs).values():
        T = min(len(seqs[i]["z"]) for i in idx)
        por_T.setdefault(T, []).append(idx)
    baldes = []
    for T, grupos in por_T.items():
        idx = np.array(grupos)
        le = np.stack([[ex.log_emissoes(seqs[i], emi, "marginal")[:T] for i in g] for g in grupos])
        dur = np.array([seqs[i]["duracao_epoca_s"] for i in idx.ravel()])
        baldes.append({"idx": idx, "le": le, "dur": dur, "T": T})
    return baldes


# ---------------- modelo ----------------
def emissao_q(le, q):
    """le (ng, 8, T, 2) -> (log_amostra_grupo (ng, T, 2), log_individual (ng, 8, T, 2), r (ng, 8, T))."""
    l0, l1 = le[..., 0], le[..., 1]
    if q >= 1.0:
        lp = l1
        r = np.ones_like(l1)
    else:
        a, b = np.log(q) + l1, np.log1p(-q) + l0
        lp = np.logaddexp(a, b)
        r = np.exp(a - lp)
    ind = np.stack([l0, lp], axis=-1)
    grupo = np.stack([l0.sum(axis=1), lp.sum(axis=1)], axis=-1)
    return grupo, ind, r


def preparar_q(baldes, braco, q):
    """Por balde: emissao do nivel do braco (unidades x T x 2) e responsabilidade r."""
    out = []
    for b in baldes:
        grupo, ind, r = emissao_q(b["le"], q)
        ng, _, T, _ = ind.shape
        le_u = ind.reshape(ng * N_FREQ, T, 2) if braco == "HMM-INDIVIDUAL" else grupo
        out.append((le_u, r))
    return out


def prob_freq(pre, pi, A, braco):
    """Lista de P_f,t por balde, formato (ng, 8, T)."""
    saida = []
    for le_u, r in pre:
        post = hmm.posteriori_filtrada(le_u, pi, A)
        ng, _, T = r.shape
        saida.append(post.reshape(ng, N_FREQ, T) * r if braco == "HMM-INDIVIDUAL" else post[:, None, :] * r)
    return saida


def grupos_det(baldes, probs, d):
    return [(b["idx"].ravel(), *ex.indicadores((p >= d).reshape(-1, b["T"])), b["dur"])
            for b, p in zip(baldes, probs)]


def candidatos_markov(braco):
    for p1, a01, a10 in itertools.product(GRADE_PI, GRADE_A01, GRADE_A10):
        yield {"pi": [1.0 - p1, p1], "A": [[1.0 - a01, a01], [a10, 1.0 - a10]]}


def candidatos_estatico():
    for rho in GRADE_PI:
        yield {"rho": rho, "pi": [1.0 - rho, rho], "A": [[1.0 - rho, rho], [1.0 - rho, rho]]}


def candidatos(braco):
    return candidatos_estatico() if braco.startswith("ESTATICO") else candidatos_markov(braco)


def modelo_braco(braco):
    return "HMM-INDIVIDUAL" if braco == "HMM-INDIVIDUAL" else "HMM-ACOPLADO"  # demais usam emissao de grupo


# ---------------- um (fold, braco) ----------------
def rodar_braco(args):
    braco, fold = args
    arq = os.path.join(PASTA, "cache", f"{braco}_{fold}.pkl")
    if os.path.exists(arq) and not FORCAR:
        return pickle.load(open(arq, "rb"))
    t0 = time.time()
    h = sorted({s["participante"] for s in SEQ})[fold]
    i_tr = [i for i, s in enumerate(SEQ) if s["participante"] != h]
    i_h = [i for i, s in enumerate(SEQ) if s["participante"] == h]
    seq_tr, seq_h = [SEQ[i] for i in i_tr], [SEQ[i] for i in i_h]
    masc_tr = ex.mascaras(seq_tr)
    teto = teto_referencia(seq_tr, masc_tr)
    emi = base.ajustar_emissao_real(seq_tr, base.INTENSIDADES_TODAS)
    baldes_tr, baldes_h = montar_baldes(seq_tr, emi), montar_baldes(seq_h, emi)
    tipo_modelo = modelo_braco(braco)

    melhores, vistos, n_comb = {}, set(), 0
    for q in GRADE_Q:
        pre = preparar_q(baldes_tr, tipo_modelo, q)
        for par in candidatos(braco):
            pi, A = np.array(par["pi"]), np.array(par["A"])
            probs = prob_freq(pre, pi, A, tipo_modelo)
            for d in GRADE_D:
                n_comb += 1
                gd = grupos_det(baldes_tr, probs, d)
                chave = hash(b"".join(np.packbits(c >= 1, axis=None).tobytes() for _, _, c, _ in gd))
                if chave in vistos:  # indicadores identicos -> candidatos identicos (desempate = primeiro)
                    continue
                vistos.add(chave)
                ex.avaliar_regras(seq_tr, masc_tr, gd, {"q": q, "d": d, **par}, melhores, teto)
    melhor = ex.melhor_geral(melhores)

    if melhor is None:
        det, tempo, escolha = np.zeros(len(seq_h), bool), np.full(len(seq_h), np.nan), None
        probs_h = None
    else:
        pre = preparar_q(baldes_h, tipo_modelo, melhor["q"])
        probs_h = prob_freq(pre, np.array(melhor["pi"]), np.array(melhor["A"]), tipo_modelo)
        det, tempo = ex.decidir(grupos_det(baldes_h, probs_h, melhor["d"]), len(seq_h), melhor["regra"])
        escolha = {k: melhor[k] for k in ("q", "d", "pi", "A", "regra")}
        escolha["metricas_treino"] = melhor["metricas"]
    masc_h = ex.mascaras(seq_h)
    saida = {"braco": braco, "fold": fold, "participante": h, "indices_h": i_h, "detectado_h": det,
             "tempo_h": tempo, "fp_lateral_h": float(det[masc_h["lateral"]].mean()), "teto_treino": teto,
             "escolha": escolha, "n_combinacoes": n_comb, "n_distintas": len(vistos),
             "segundos": time.time() - t0}
    if SEM_ARQUIVO != "teste":
        os.makedirs(os.path.dirname(arq), exist_ok=True)
        pickle.dump(saida, open(arq, "wb"))
    return saida


def rodar_oficial(fold):
    """HMM-REAL oficial (Viterbi), pelo mesmo caminho do braco oficial."""
    arq = os.path.join(PASTA, "cache", f"HMM-REAL_{fold}.pkl")
    if os.path.exists(arq) and not FORCAR:
        return pickle.load(open(arq, "rb"))
    r = base._rodar_hmm_fold(SEQ, fold, "HMM-REAL", base.INTENSIDADES_TODAS)
    r["braco"] = "HMM-REAL"
    if SEM_ARQUIVO != "teste":
        os.makedirs(os.path.dirname(arq), exist_ok=True)
        pickle.dump(r, open(arq, "wb"))
    return r


def tarefa(args):
    return rodar_oficial(args[1]) if args[0] == "HMM-REAL" else rodar_braco(args)


# ---------------- analise ----------------
def passo_deteccao(s, tempo):
    return int(round(tempo / (ex.EPOCAS_POR_JANELA * s["duracao_epoca_s"]))) - 1


def carregadas(seqs, c, masc):
    """Deteccoes (alvo e lateral) cujo Rayleigh proprio nao era significativo."""
    saida = {}
    for nome, m in (("alvo_estimulo", masc["alvo_estimulo"]), ("lateral", masc["lateral"]), ("alvo_esp", masc["alvo_esp"])):
        n = n_nunca = n_agora = 0
        for i in np.where(m & c["detectado"])[0]:
            k = passo_deteccao(seqs[i], c["tempo_s"][i])
            p = np.exp(-seqs[i]["z"][: k + 1])
            n += 1
            n_agora += int(p[k] > ALFA_CARREGADA)
            n_nunca += int(np.all(p > ALFA_CARREGADA))
        saida[nome] = {"detectadas": n, "p_no_instante_nao_signif": n_agora, "nunca_signif_ate_detectar": n_nunca}
    return saida


def fmt_escolha(e):
    if e is None:
        return "inviavel"
    par = f"rho={e['pi'][1]:g}" if e.get("rho") is not None else f"pi={e['pi'][1]:g}, A01={e['A'][0][1]:g}, A10={e['A'][1][0]:g}"
    return f"q={e['q']:g}, d={e['d']:g}, {par}, {el.txt_regra(e['regra'])}"


def carregar_cache(braco, fold):
    return pickle.load(open(os.path.join(PASTA, "cache", f"{braco}_{fold}.pkl"), "rb"))


def main_misto(args):
    """Bracos MISTOS: grupo = 8 alvos + 8 laterais da mesma gravacao (16 sequencias, metade ausente)."""
    global SEQ, FORCAR, SEM_ARQUIVO, MISTO
    FORCAR = args.refazer
    SEM_ARQUIVO = "teste" if args.teste else "completo"
    MISTO = True
    assert ex.SINAL == {"combinacao": "canal", "canais": [0], "rejeicao_fator": None}
    t0 = time.time()
    SEQ, _ = ex.carregar_sequencias()
    cont, trunc = checar_grupos(SEQ)
    print(f"Grupos mistos: {len(agrupar(SEQ))} de 16 ({cont}); truncados: {len(trunc)}", flush=True)
    n_seq, masc = len(SEQ), ex.mascaras(SEQ)
    participantes = sorted({s["participante"] for s in SEQ})
    folds = [int(f) for f in args.teste.split(",")] if args.teste else list(range(len(participantes)))
    tarefas = [(b, f) for b in BRACOS_MISTO for f in folds]
    saidas = []
    ctx = mp.get_context("fork")
    with ctx.Pool(min(N_PROCESSOS, len(tarefas))) as pool:
        for k, r in enumerate(pool.imap_unordered(tarefa, tarefas), 1):
            saidas.append(r)
            print(f"[{k}/{len(tarefas)}] {r['braco']} {r['participante']}: {r['segundos']:.0f}s "
                  f"(decorrido {time.time()-t0:.0f}s) FP lat h-o {r['fp_lateral_h']:.3f}", flush=True)
    if args.teste:
        for r in sorted(saidas, key=lambda r: (r["braco"], r["fold"])):
            m = ex.mascaras([SEQ[i] for i in r["indices_h"]])
            d = r["detectado_h"]
            print(r["braco"], r["participante"], int(d[m["alvo_estimulo"]].sum()), int(d[m["lateral"]].sum()),
                  int(d[m["alvo_esp"]].sum()), fmt_escolha(r["escolha"]))
        return

    ref = ex.calcular_referencia(SEQ, masc)
    bracos = {"bruto_referencia": {"detectado": ref["detectado"], "tempo_s": ref["tempo_s"]}}
    # bracos oficiais e nao mistos vem do cache da rodada principal (nao a alteram)
    bracos["HMM-REAL"] = el.juntar([carregar_cache("HMM-REAL", f) for f in folds], n_seq)
    for b in ("HMM-ACOPLADO", "ESTATICO-ACOPLADO"):
        bracos[b] = el.juntar([carregar_cache(b, f) for f in folds], n_seq)
    for b in BRACOS_MISTO:
        bracos[b] = el.juntar([r for r in saidas if r["braco"] == b], n_seq)
    nomes_tab = ["bruto_referencia", "HMM-REAL", "HMM-ACOPLADO", "HMM-ACOPLADO-MISTO", "ESTATICO-ACOPLADO", "ESTATICO-ACOPLADO-MISTO"]

    def contagens(c):
        return [int(c["detectado"][masc[k]].sum()) for k in ("alvo_estimulo", "lateral", "alvo_esp")], ex.metricas(masc, c["detectado"], c["tempo_s"])

    def linha_principal(nome, c):
        n, m = contagens(c)
        tc = tempo_censurado(SEQ, masc, c).mean()
        return (f"| {nome} | {pct(m['deteccao'])} ({n[0]}/{int(masc['alvo_estimulo'].sum())}) | "
                f"{pct(m['fp_lateral'])} ({n[1]}/{int(masc['lateral'].sum())}) | "
                f"{pct(m['fp_alvo_esp'])} ({n[2]}/{int(masc['alvo_esp'].sum())}) | "
                f"{el.fmt_t(m['tempo_medio_s']).replace('.', ',')} / {el.fmt_t(m['tempo_mediano_s']).replace('.', ',')} | "
                f"{f'{tc:.1f}'.replace('.', ',')} |")

    pares = [(b, "bruto_referencia") for b in BRACOS_MISTO] + [(b, "HMM-REAL") for b in BRACOS_MISTO]
    pares += [("HMM-ACOPLADO-MISTO", "HMM-ACOPLADO"), ("ESTATICO-ACOPLADO-MISTO", "ESTATICO-ACOPLADO"),
              ("HMM-ACOPLADO-MISTO", "ESTATICO-ACOPLADO-MISTO")]
    par_dados = {f"{a} vs {b}": pareado(SEQ, masc, bracos[a], bracos[b]) for a, b in pares}

    cond = el.INTENSIDADES
    inten = ["| Braco | " + " | ".join(cond) + " |", "|---|" + "---|" * len(cond)]
    dados_i = {}
    for nome in nomes_tab:
        cel = []
        for cd in cond:
            r = ex.resumo(SEQ, bracos[nome], lambda s, cd=cd: s["condicao"] == cd)
            dados_i[f"{cd}/{nome}"] = r
            cel.append(f"{pct(r['deteccao'])} ({r['deteccao_detectados']}/{r['deteccao_total']}) / "
                       f"{pct(r['fp_lateral'])} ({r['fp_lateral_detectados']}/{r['fp_lateral_total']})")
        inten.append(f"| {nome} | " + " | ".join(cel) + " |")

    folds_md = ["| Held-out | Braco | Teto FP lat | Escolha (treino) | Det. treino | FP lat treino | FP lat held-out |",
                "|---|---|---|---|---|---|---|"]
    for r in sorted(saidas, key=lambda r: (r["fold"], r["braco"])):
        e = r["escolha"]
        mt = e["metricas_treino"] if e else None
        folds_md.append(f"| {r['participante']} | {r['braco']} | {pct(r['teto_treino'])} | {fmt_escolha(e)} | "
                        f"{pct(mt['deteccao']) if mt else '-'} | {pct(mt['fp_lateral']) if mt else '-'} | {pct(r['fp_lateral_h'])} |")
    qs = {b: {q: sum(1 for r in saidas if r["braco"] == b and r["escolha"] and r["escolha"]["q"] == q) for q in GRADE_Q}
          for b in BRACOS_MISTO}

    carr = {n: carregadas(SEQ, bracos[n], masc) for n in nomes_tab}
    carr_md = ["| Braco | Alvos detectados | p proprio > 0,05 no instante | nunca p <= 0,05 ate detectar | FP lateral detectados | laterais nunca signif. | ESP detectados | ESP nunca signif. |",
               "|---|---|---|---|---|---|---|---|"]
    for n, v in carr.items():
        a, l, e = v["alvo_estimulo"], v["lateral"], v["alvo_esp"]
        carr_md.append(f"| {n} | {a['detectadas']} | {a['p_no_instante_nao_signif']} ({pct(a['p_no_instante_nao_signif']/max(a['detectadas'],1))}) | "
                       f"{a['nunca_signif_ate_detectar']} ({pct(a['nunca_signif_ate_detectar']/max(a['detectadas'],1))}) | "
                       f"{l['detectadas']} | {l['nunca_signif_ate_detectar']} | {e['detectadas']} | {e['nunca_signif_ate_detectar']} |")

    # separacao: nos grupos mistos de estimulo, fracao de alvos vs laterais detectados na mesma gravacao
    sep = {}
    for b in ("HMM-ACOPLADO", "HMM-ACOPLADO-MISTO", "ESTATICO-ACOPLADO-MISTO"):
        det = bracos[b]["detectado"]
        a_tot = l_tot = a_det = l_det = 0
        for (p_, c_, _), idx in agrupar_gravacoes(SEQ).items():
            if c_ == "ESP":
                continue
            for i in idx:
                if SEQ[i]["tipo"] == "alvo":
                    a_tot += 1; a_det += int(det[i])
                else:
                    l_tot += 1; l_det += int(det[i])
        sep[b] = {"alvos": [a_det, a_tot], "laterais": [l_det, l_tot]}
    sep_md = ["| Braco | Alvos detectados (gravacoes com estimulo) | Laterais detectadas (mesmas gravacoes) |", "|---|---|---|"]
    for b, v in sep.items():
        sep_md.append(f"| {b} | {pct(v['alvos'][0]/v['alvos'][1])} ({v['alvos'][0]}/{v['alvos'][1]}) | "
                      f"{pct(v['laterais'][0]/v['laterais'][1])} ({v['laterais'][0]}/{v['laterais'][1]}) |")

    tempo = time.time() - t0
    md = [
        "# Exploratorio: grupos MISTOS (8 alvos + 8 laterais da mesma gravacao)\n",
        "## AVISO METODOLOGICO\n",
        "Como no acoplamento puro, esta exploracao quebra a independencia entre sequencias: o estado oculto e da gravacao "
        "(participante x condicao) e as 16 sequencias (8 alvos estimulados + 8 laterais sem estimulo; no ESP, 8 alvos ESP + 8 laterais ESP) "
        "sao observadas juntas. Aqui metade do grupo e verdadeiramente ausente (caso de resposta parcial). "
        "Presente = cada uma das 16 responde com probabilidade q. Mesmas grades, mesma busca e mesmo teto de FP lateral por fold "
        "(FP lateral de treino medido nas laterais dentro dos grupos mistos <= FP do bruto_referencia no treino). "
        f"Grupos: {len(agrupar(SEQ))} gravacoes de 16 sequencias. Os testes pareados tratam as sequencias como independentes (p-valores otimistas). "
        "Nao e estimativa clinica validada (11 participantes).\n",
        "## Resultado principal (LOSO)\n",
        "| Braco | Deteccao | FP lateral | FP ESP | Tempo medio / mediano (s) | Tempo medio censurado (s) |",
        "|---|---|---|---|---|---|",
        *[linha_principal(n, bracos[n]) for n in nomes_tab],
        "\n## Testes pareados (A vs B; McNemar so_A-so_B; Wilcoxon de tempo nos detectados por ambos; Wilcoxon do tempo censurado)\n",
        "| A vs B | McNemar alvos | McNemar laterais | McNemar ESP | Tempo (ambos detectaram) | Tempo censurado |",
        "|---|---|---|---|---|---|",
        *[linha_pareada(k, v) for k, v in par_dados.items()],
        "\n## Separacao dentro da gravacao (gravacoes com estimulo, 30-70 dB)\n", *sep_md,
        "\n## Deteccoes carregadas\n", *carr_md,
        "\n## Por intensidade (deteccao / FP lateral)\n", *inten,
        "\n## Valores de q escolhidos (numero de folds)\n",
        *[f"- {b}: " + ", ".join(f"q={q:g}: {n}" for q, n in v.items()) for b, v in qs.items()],
        "\n## Escolhas por fold\n", *folds_md,
        f"\nTempo de execucao: {tempo:.0f} s.",
    ]
    with open(os.path.join(PASTA, "tabelas_misto.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    out = {"aviso": "exploratorio; grupos mistos; quebra independencia; LOSO N=11; nao e estimativa clinica",
           "pooled": {n: ex.metricas(masc, bracos[n]["detectado"], bracos[n]["tempo_s"]) | {"tempo_censurado_medio_s": float(tempo_censurado(SEQ, masc, bracos[n]).mean())} for n in nomes_tab},
           "pareados": par_dados, "por_intensidade": dados_i, "carregadas": carr, "separacao": sep, "q_escolhidos": {b: {str(k): v for k, v in d.items()} for b, d in qs.items()},
           "folds": [{k: v for k, v in r.items() if k not in ("indices_h", "detectado_h", "tempo_h")} for r in sorted(saidas, key=lambda r: (r["fold"], r["braco"]))],
           "tempo_execucao_s": tempo}
    with open(os.path.join(PASTA, "resultados_misto.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("\n".join(md))


def agrupar_gravacoes(seqs):
    g = {}
    for i, s in enumerate(seqs):
        g.setdefault((s["participante"], s["condicao"], "g"), []).append(i)
    return g


def main():
    global SEQ, FORCAR, SEM_ARQUIVO
    ap = argparse.ArgumentParser()
    ap.add_argument("--teste", default=None, help="lista de folds (ex.: 0,1): so imprime, nao grava")
    ap.add_argument("--refazer", action="store_true", help="ignora o cache em pickle")
    ap.add_argument("--misto", action="store_true", help="grupos mistos: 8 alvos + 8 laterais da mesma gravacao")
    args = ap.parse_args()
    if args.misto:
        return main_misto(args)
    FORCAR = args.refazer
    SEM_ARQUIVO = "teste" if args.teste else "completo"
    assert ex.SINAL == {"combinacao": "canal", "canais": [0], "rejeicao_fator": None}
    t0 = time.time()
    SEQ, _ = ex.carregar_sequencias()
    cont, trunc = checar_grupos(SEQ)
    print(f"Grupos: {cont}; grupos truncados: {len(trunc)}", flush=True)
    n_seq, masc = len(SEQ), ex.mascaras(SEQ)
    participantes = sorted({s["participante"] for s in SEQ})
    folds = [int(f) for f in args.teste.split(",")] if args.teste else list(range(len(participantes)))

    tarefas = [(b, f) for b in ("HMM-REAL",) + BRACOS for f in folds]
    saidas = []
    ctx = mp.get_context("fork")
    with ctx.Pool(min(N_PROCESSOS, len(tarefas))) as pool:
        for k, r in enumerate(pool.imap_unordered(tarefa, tarefas), 1):
            saidas.append(r)
            print(f"[{k}/{len(tarefas)}] {r['braco'] if 'braco' in r else r['modo']} {r['participante']}: "
                  f"{r.get('segundos', 0):.0f}s (decorrido {time.time()-t0:.0f}s) FP lat h-o {r['fp_lateral_h']:.3f}", flush=True)

    ref = ex.calcular_referencia(SEQ, masc)
    if args.teste and not MISTO:
        for r in sorted(saidas, key=lambda r: (r["braco"], r["fold"])):
            m = ex.mascaras([SEQ[i] for i in r["indices_h"]])
            d = r["detectado_h"]
            print(r["braco"], r["participante"], int(d[m["alvo_estimulo"]].sum()), int(d[m["lateral"]].sum()),
                  int(d[m["alvo_esp"]].sum()), fmt_escolha(r.get("escolha")) if r["braco"] != "HMM-REAL" else "",
                  r.get("n_combinacoes"), r.get("n_distintas"))
        return

    bracos = {"bruto_referencia": {"detectado": ref["detectado"], "tempo_s": ref["tempo_s"]}}
    for nome in ("HMM-REAL",) + BRACOS:
        rs = [r for r in saidas if r["braco"] == nome]
        bracos[nome] = el.juntar(rs, n_seq)

    # ---- sanidade ----
    def contagens(c):
        m = ex.metricas(masc, c["detectado"], c["tempo_s"])
        return [int(c["detectado"][masc[k]].sum()) for k in ("alvo_estimulo", "lateral", "alvo_esp")], m
    cb, mb = contagens(bracos["bruto_referencia"])
    ch, mh = contagens(bracos["HMM-REAL"])
    print("sanidade bruto_ref", cb, mb["tempo_medio_s"], mb["tempo_mediano_s"])
    print("sanidade HMM-REAL", ch, mh["tempo_medio_s"], mh["tempo_mediano_s"])
    ok_san = (cb == [246, 45, 3] and ch == [238, 37, 6] and round(mb["tempo_medio_s"], 1) == 132.9
              and round(mb["tempo_mediano_s"], 1) == 95.0 and round(mh["tempo_medio_s"], 1) == 124.1
              and round(mh["tempo_mediano_s"], 1) == 80.0)
    print("SANIDADE:", "OK" if ok_san else "FALHOU", flush=True)
    if not ok_san:
        raise SystemExit("sanidade falhou; nada gravado")

    def linha_principal(nome, c):
        n, m = contagens(c)
        tc = tempo_censurado(SEQ, masc, c).mean()
        return (f"| {nome} | {pct(m['deteccao'])} ({n[0]}/{int(masc['alvo_estimulo'].sum())}) | "
                f"{pct(m['fp_lateral'])} ({n[1]}/{int(masc['lateral'].sum())}) | "
                f"{pct(m['fp_alvo_esp'])} ({n[2]}/{int(masc['alvo_esp'].sum())}) | "
                f"{el.fmt_t(m['tempo_medio_s']).replace('.', ',')} / {el.fmt_t(m['tempo_mediano_s']).replace('.', ',')} | "
                f"{f'{tc:.1f}'.replace('.', ',')} |")

    pares = [(n, "bruto_referencia") for n in bracos if n != "bruto_referencia"]
    pares += [(n, "HMM-REAL") for n in BRACOS]
    pares += [("HMM-ACOPLADO", "ESTATICO-ACOPLADO"), ("HMM-ACOPLADO", "HMM-INDIVIDUAL")]
    par_dados = {f"{a} vs {b}": pareado(SEQ, masc, bracos[a], bracos[b]) for a, b in pares}

    cond = el.INTENSIDADES
    inten = ["| Braco | " + " | ".join(cond) + " |", "|---|" + "---|" * len(cond)]
    dados_i = {}
    for nome, c in bracos.items():
        cel = []
        for cd in cond:
            r = ex.resumo(SEQ, c, lambda s, cd=cd: s["condicao"] == cd)
            dados_i[f"{cd}/{nome}"] = r
            cel.append(f"{pct(r['deteccao'])} ({r['deteccao_detectados']}/{r['deteccao_total']}) / "
                       f"{pct(r['fp_lateral'])}")
        inten.append(f"| {nome} | " + " | ".join(cel) + " |")

    folds_md = ["| Held-out | Braco | Teto FP lat | Escolha (treino) | Det. treino | FP lat treino | FP lat held-out |",
                "|---|---|---|---|---|---|---|"]
    for r in sorted(saidas, key=lambda r: (r["fold"], (("HMM-REAL",) + BRACOS).index(r["braco"]))):
        if r["braco"] == "HMM-REAL":
            e = r["escolha"]
            txt = "inviavel" if e is None else f"pi={e['pi'][1]:g}, A01={e['A'][0][1]:g}, A10={e['A'][1][0]:g}, {el.txt_regra(e['regra'])}"
        else:
            e = r["escolha"]
            txt = fmt_escolha(e)
        mt = e["metricas_treino"] if e else None
        folds_md.append(f"| {r['participante']} | {r['braco']} | {pct(r['teto_treino'])} | {txt} | "
                        f"{pct(mt['deteccao']) if mt else '-'} | {pct(mt['fp_lateral']) if mt else '-'} | {pct(r['fp_lateral_h'])} |")

    carr = {n: carregadas(SEQ, bracos[n], masc) for n in ("bruto_referencia", "HMM-REAL") + BRACOS}
    carr_md = ["| Braco | Alvos detectados | p proprio > 0,05 no instante | nunca p <= 0,05 ate detectar | FP lateral detectados | laterais nunca signif. | ESP detectados | ESP nunca signif. |",
               "|---|---|---|---|---|---|---|---|"]
    for n, v in carr.items():
        a, l, e = v["alvo_estimulo"], v["lateral"], v["alvo_esp"]
        carr_md.append(f"| {n} | {a['detectadas']} | {a['p_no_instante_nao_signif']} ({pct(a['p_no_instante_nao_signif']/max(a['detectadas'],1))}) | "
                       f"{a['nunca_signif_ate_detectar']} ({pct(a['nunca_signif_ate_detectar']/max(a['detectadas'],1))}) | "
                       f"{l['detectadas']} | {l['nunca_signif_ate_detectar']} | {e['detectadas']} | {e['nunca_signif_ate_detectar']} |")

    # contribuicao de cada fator
    def det_pct(n):
        return contagens(bracos[n])[1]["deteccao"]
    def fp_pct(n):
        return contagens(bracos[n])[1]["fp_lateral"]

    tempo = time.time() - t0
    tempos_fold = {b: sum(r["segundos"] for r in saidas if r["braco"] == b and "segundos" in r) for b in ("HMM-REAL",) + BRACOS}
    md = [
        "# Exploratorio: HMM acoplado entre as 8 frequencias da gravacao\n",
        "## AVISO METODOLOGICO\n",
        "Esta exploracao **quebra a independencia entre sequencias** da mesma gravacao (regra oficial: cada participante x "
        "condicao x frequencia e uma sequencia independente). As 8 frequencias estimuladas simultaneamente sao fortemente "
        "correlacionadas (variancia das medias por gravacao de -log p = 17,6 vs 6,08 esperado sob independencia; ex. 60 dB: "
        "um participante detecta 8/8, outro 0/8). O estado oculto e do GRUPO (participante, condicao, tipo) e as 8 "
        "frequencias sao observadas juntas. E operacionalmente legitimo (no exame as 8 portadoras sao apresentadas juntas), "
        "mas as deteccoes por frequencia deixam de ser independentes e o resultado nao e comparavel unidade a unidade com os "
        "bracos por sequencia; os testes pareados tratam as 440/528/88 sequencias como se fossem independentes e, portanto, "
        "tem p-valores otimistas para qualquer braco acoplado. Nao e estimativa clinica validada (11 participantes).\n",
        "## Desenho\n",
        f"Grupos confirmados: alvos de estimulo {cont['alvo_estimulo']} grupos de {N_FREQ}, alvos ESP {cont['alvo_esp']}, "
        f"laterais {cont['lateral']}; grupos com comprimentos diferentes (truncados ao minimo): {len(trunc)}. "
        "Alvos e laterais nunca se misturam, de modo que o FP lateral usa o mesmo modelo. Passo oficial de 10 epocas, Z cumulativo "
        "oficial. Emissoes por fold como o HMM-REAL (g0 Gamma MLE nos alvos ESP do treino; g1 marginal hierarquica). "
        f"Grade: (pi, A01, A10) oficiais (|GRADE_PI|={len(GRADE_PI)}, |A01|={len(GRADE_A01)}, |A10|={len(GRADE_A10)}) x q in {list(GRADE_Q)} x "
        f"d in {list(GRADE_D)} x regras oficiais; ESTATICO: rho in GRADE_PI (filtro com A de linhas iguais = sem memoria). "
        "Escolha por fold: maior deteccao de treino com FP lateral de treino <= FP do bruto_referencia no treino (melhor_geral). "
        "Combinacoes com indicadores de deteccao identicos sao avaliadas uma vez (equivalente exato, o desempate fica com a primeira). "
        "Tempo censurado = media nos alvos de estimulo, nao detectado = duracao da gravacao.\n",
        "## Resultado principal (LOSO, fora da amostra)\n",
        "| Braco | Deteccao | FP lateral | FP ESP | Tempo medio / mediano (s) | Tempo medio censurado (s) |",
        "|---|---|---|---|---|---|",
        *[linha_principal(n, c) for n, c in bracos.items()],
        "\n## Testes pareados (A vs B; McNemar so_A-so_B; Wilcoxon de tempo nos detectados por ambos: n, A mais rapido/mais lento/igual, dif media A-B; Wilcoxon do tempo censurado)\n",
        "| A vs B | McNemar alvos | McNemar laterais | McNemar ESP | Tempo (ambos detectaram) | Tempo censurado |",
        "|---|---|---|---|---|---|",
        *[linha_pareada(k, v) for k, v in par_dados.items()],
        "\n## Contribuicao do Markov e do acoplamento\n",
        f"- Acoplado com Markov: {pct(det_pct('HMM-ACOPLADO'))} de deteccao, FP lateral {pct(fp_pct('HMM-ACOPLADO'))}.",
        f"- Sem Markov (estatico-acoplado): {pct(det_pct('ESTATICO-ACOPLADO'))}, FP lateral {pct(fp_pct('ESTATICO-ACOPLADO'))}. "
        "Diferenca para o acoplado = contribuicao da memoria temporal.",
        f"- Sem acoplamento (individual filtrado): {pct(det_pct('HMM-INDIVIDUAL'))}, FP lateral {pct(fp_pct('HMM-INDIVIDUAL'))}. "
        "Diferenca para o acoplado = contribuicao do acoplamento entre frequencias.",
        "\n## Deteccoes \"carregadas\" (indicio de inferencia pelo grupo)\n",
        "Carregada = deteccao de uma frequencia cujo Rayleigh proprio (p = exp(-Z), alfa 0,05) nao era significativo: "
        "(a) no passo da deteccao; (b) em nenhum passo ate a deteccao.\n",
        *carr_md,
        "\n## Por intensidade (deteccao / FP lateral)\n", *inten,
        "\n## Escolhas por fold\n", *folds_md,
        f"\nTempo de execucao: {tempo:.0f} s (soma de CPU por braco: "
        + ", ".join(f"{b} {s:.0f} s" for b, s in tempos_fold.items()) + ").",
    ]
    os.makedirs(PASTA, exist_ok=True)
    with open(os.path.join(PASTA, "tabelas.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    out = {
        "aviso": "exploratorio; quebra a independencia entre sequencias da mesma gravacao; LOSO, N=11; nao e estimativa clinica validada",
        "grupos": cont, "grupos_truncados": trunc,
        "pooled": {n: ex.metricas(masc, c["detectado"], c["tempo_s"]) | {"tempo_censurado_medio_s": float(tempo_censurado(SEQ, masc, c).mean())}
                   for n, c in bracos.items()},
        "pareados": par_dados, "por_intensidade": dados_i, "carregadas": carr,
        "folds": [{k: v for k, v in r.items() if k not in ("indices_h", "detectado_h", "tempo_h", "ausente", "hiper")}
                  for r in sorted(saidas, key=lambda r: (r["fold"], r["braco"]))],
        "tempo_execucao_s": tempo,
    }
    with open(os.path.join(PASTA, "resultados.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    nomes = list(bracos)
    with open(os.path.join(PASTA, "por_sequencia.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["participante", "condicao", "tipo", "frequencia_hz"] + [f"{n}_{k}" for n in nomes for k in ("detectado", "tempo_s")])
        for i, s in enumerate(SEQ):
            w.writerow([s["participante"], s["condicao"], s["tipo"], s["frequencia_hz"]]
                       + [v for n in nomes for v in (int(bracos[n]["detectado"][i]), bracos[n]["tempo_s"][i])])
    print("\n".join(md))


if __name__ == "__main__":
    main()
