"""Exploratorio: detectores com HARMONICOS (2f, 3f) alem da frequencia de modulacao f.

Base metodologica: protocolo_deteccao_qsample.m / q_sample.m do usuario
("q-sample uniform scores", Rayleigh modificado). Para um alvo f, Y = coeficientes
FFT em q bins harmonicos x N epocas; os |Y| de todos os q*N valores sao
ordenados em conjunto (posto R = 1..qN) e cada coeficiente vira R * exp(i*theta).
Para cada harmonico h: S_h = soma_n R_hn e^{i theta_hn}; estatistica
T = soma_h 2 |S_h|^2 / (N E[R^2]), E[R^2] = (qN+1)(2qN+1)/6, ~ chi2 com 2q g.l. sob H0.

Estatisticas (todas convertidas em p-valor e Z = -ln p, acumuladas a cada 10 epocas):
  ray_f, ray_2f, ray_3f  Rayleigh em f, 2f, 3f
  qs2, qs3               q-sample em (f, 2f) e (f, 2f, 3f) (bins corrigidos)
  qs3_orig               q-sample com os bins do MATLAB original (f, 2f+1, 3f+2):
                         o MATLAB indexa de 1 em 1 (bin M = (M-1) Hz) e usa
                         xfft([M M*2 M*3]), que cai em f, 2f+1, 3f+2 Hz
  fisher2, fisher3       2*soma(Z) ~ chi2 com 2k g.l. (Rayleigh em f,2f / f,2f,3f)
Laterais: mesma construcao em torno de cada lateral (seus proprios 2x e 3x).

Sem HMM e sem parametros ajustados, exceto o alfa do item (c) (in-sample).

Execucao (da raiz do repositorio):
    .venv/bin/python src/rayleigh_hmm/explorar_harmonicos.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import time
from multiprocessing import Pool

import numpy as np
from scipy import stats

import dados
import experimento as ex

# ============================================================
# Configuracao
# ============================================================
PASTA_SAIDA = os.path.join(ex.PASTA_RESULTADOS, "exploratorio_harmonicos")
PROCESSOS = 4
ALFA = 0.05
PASSO = ex.EPOCAS_POR_JANELA
ESTATISTICAS = ["ray_f", "ray_2f", "ray_3f", "qs2", "qs3", "qs3_orig", "fisher2", "fisher3"]
# bins (em Hz) dos q-samples: (multiplicador, deslocamento) sobre f
BINS_QS = {"qs2": [(1, 0), (2, 0)], "qs3": [(1, 0), (2, 0), (3, 0)],
           "qs3_orig": [(1, 0), (2, 1), (3, 2)]}
# Validacao Monte Carlo da nula do q-sample
MC_QS = (2, 3)
MC_N = (10, 30, 100, 300)
MC_RUNS = 40000
MC_TOLERANCIA = 0.005  # se |taxa de rejeicao - 0,05| exceder, usa tabela Monte Carlo
MC_RUNS_TABELA = 100000  # execucoes por (q, N) na tabela de fallback
SEMENTE = 12345
GRADE_ALFA_FP = np.logspace(-4, np.log10(0.2), 60)
NOME_ESTAT = {"ray_f": "Rayleigh f", "ray_2f": "Rayleigh 2f", "ray_3f": "Rayleigh 3f",
              "qs2": "q-sample (f,2f)", "qs3": "q-sample (f,2f,3f)",
              "qs3_orig": "q-sample MATLAB orig. (f,2f+1,3f+2)",
              "fisher2": "Fisher (f,2f)", "fisher3": "Fisher (f,2f,3f)"}


# ============================================================
# 1) q-sample: estatistica e nula
# ============================================================
def estatistica_qs(coef):
    """T do q-sample. coef: (n_epocas, n_freqs, q) complexos -> T (n_freqs,)."""
    n, nf, q = coef.shape
    y = np.moveaxis(coef, 0, 2)  # (nf, q, N)
    modulo = np.abs(y)
    postos = np.argsort(np.argsort(modulo.reshape(nf, -1), axis=1), axis=1) + 1.0
    postos = postos.reshape(nf, q, n)
    soma = (postos * y / (modulo + dados.EPS)).sum(axis=2)  # S_h (nf, q)
    e_r2 = (q * n + 1) * (2 * q * n + 1) / 6.0
    return (2.0 * np.abs(soma) ** 2).sum(axis=1) / (n * e_r2)


def simular_T(q, n, execucoes, rng, lote=2000):
    """T sob H0 (ruido gaussiano complexo), em lotes."""
    saida = []
    for ini in range(0, execucoes, lote):
        m = min(lote, execucoes - ini)
        y = rng.standard_normal((m, q, n)) + 1j * rng.standard_normal((m, q, n))
        saida.append(estatistica_qs(y.transpose(2, 0, 1)))
    return np.concatenate(saida)


def _tarefa_validacao(args):
    q, n, execucoes, semente = args
    t = simular_T(q, n, execucoes, np.random.default_rng(semente))
    p = stats.chi2.sf(t, 2 * q)
    return {"q": q, "N": n, "execucoes": execucoes,
            "rej_005": float((p <= 0.05).mean()), "rej_001": float((p <= 0.01).mean()),
            "ks_p": float(stats.kstest(p, "uniform").pvalue)}


def _tarefa_tabela(args):
    q, n, execucoes, semente = args
    return (q, n), np.sort(simular_T(q, n, execucoes, np.random.default_rng(semente)))


def z_do_qs(t, q, n, tabelas):
    """Z = -ln p de T (chi2 assintotico, ou tabela Monte Carlo se fornecida)."""
    if tabelas is None:
        return -stats.chi2.logsf(t, 2 * q)
    nulo = tabelas[(q, n)]
    maiores = len(nulo) - np.searchsorted(nulo, t, side="left")  # #{T_nulo >= t}
    return -np.log((1.0 + maiores) / (len(nulo) + 1.0))


# ============================================================
# 2) Estatisticas por arquivo (paralelo)
# ============================================================
def indices_bins(freqs_fft, fs, frequencias):
    """Indices da grade da FFT; erro se fora da grade ou >= Fs/2."""
    idx = np.array([int(np.argmin(np.abs(freqs_fft - f))) for f in frequencias])
    if np.max(np.abs(freqs_fft[idx] - frequencias)) > 1e-6:
        raise ValueError("frequencia fora da grade da FFT")
    if np.any(frequencias >= fs / 2):
        raise ValueError(f"frequencia >= Fs/2 (Fs = {fs})")
    return idx


def _tarefa_arquivo(caminho):
    """Para um arquivo: Z de Rayleigh (f,2f,3f) e T dos q-samples, por tipo."""
    bruto = dados.carregar_x(caminho)
    sinal = dados.combinar_canais(bruto["x"], ex.SINAL["combinacao"], ex.SINAL["canais"])
    fs = bruto["fs"]
    espectro = np.fft.rfft(sinal, axis=1)
    freqs_fft = np.fft.rfftfreq(sinal.shape[1], d=1.0 / fs)
    n_janelas = sinal.shape[0] // PASSO
    saida = {}
    for tipo, base in (("alvo", bruto["freq_estim"]), ("lateral", bruto["bins_m"])):
        item = {}
        for mult in (1, 2, 3):
            coef = espectro[:, indices_bins(freqs_fft, fs, mult * base)]
            item[f"ray_{mult}f" if mult > 1 else "ray_f"] = dados.rayleigh_z_acumulado(
                dados.janelar(coef, PASSO))[0]
        for nome, bins in BINS_QS.items():
            coef = np.stack([espectro[:, indices_bins(freqs_fft, fs, m * base + d)] for m, d in bins], axis=2)
            item[nome] = np.stack([estatistica_qs(coef[: PASSO * (k + 1)]) for k in range(n_janelas)])
        saida[tipo] = item
    return saida


# ============================================================
# 3) Avaliacao
# ============================================================
def montar_z(sequencias, tabelas, pool):
    """Z cumulativo (n_passos,) por sequencia e estatistica, na ordem de carregar_sequencias."""
    arquivos = [c for c, _, _ in dados.listar_arquivos(ex.PASTA_DADOS)]
    resultados = pool.map(_tarefa_arquivo, arquivos)
    qs_q = {"qs2": 2, "qs3": 3, "qs3_orig": 3}
    z = {nome: [] for nome in ESTATISTICAS}
    for res in resultados:
        n_passos = res["alvo"]["ray_f"].shape[0]
        if n_passos < ex.MINIMO_AVALIACOES:
            continue
        for tipo in ("alvo", "lateral"):
            r = res[tipo]
            n_freq = r["ray_f"].shape[1]
            for i in range(n_freq):
                z["ray_f"].append(r["ray_f"][:, i])
                z["ray_2f"].append(r["ray_2f"][:, i])
                z["ray_3f"].append(r["ray_3f"][:, i])
                for nome, q in qs_q.items():
                    z[nome].append(np.array([z_do_qs(r[nome][k, i], q, PASSO * (k + 1), tabelas)
                                             for k in range(n_passos)]))
                for nome, comp in (("fisher2", ("ray_f", "ray_2f")), ("fisher3", ("ray_f", "ray_2f", "ray_3f"))):
                    soma = 2.0 * sum(r[c][:, i] for c in comp)
                    z[nome].append(-stats.chi2.logsf(soma, 2 * len(comp)))
    for nome in ESTATISTICAS:
        if len(z[nome]) != len(sequencias):
            raise RuntimeError("numero de sequencias difere de carregar_sequencias")
    diff = max(float(np.max(np.abs(a - s["z"]))) for a, s in zip(z["ray_f"], sequencias))
    assert diff < 1e-9, f"ray_f difere do seq['z']: {diff}"
    return z, diff


def preparar_grupos(sequencias, z_est):
    return [(idx, dur, np.stack([z_est[i] for i in idx])) for idx, dur in ex.indices_por_comprimento(sequencias)]


def detectar_sequencial(sequencias, grupos, alfa, regra):
    grupos_det = [(idx, *ex.indicadores(np.exp(-z) <= alfa), dur) for idx, dur, z in grupos]
    det, tempo = ex.decidir(grupos_det, len(sequencias), regra)
    return det, tempo


def final_unico(z_est, alfa):
    return np.array([np.exp(-z[-1]) <= alfa for z in z_est])


def taxas(masc, det):
    return {"deteccao": int(det[masc["alvo_estimulo"]].sum()), "fp_lateral": int(det[masc["lateral"]].sum()),
            "fp_alvo_esp": int(det[masc["alvo_esp"]].sum())}


def por_intensidade(sequencias, masc, det):
    """{condicao: {deteccao: (k, n), fp_lateral: (k, n)}} + ESP."""
    saida = {}
    for cond in sorted({s["condicao"] for s in sequencias}, key=ex.ordem_condicao):
        sel = np.array([s["condicao"] == cond for s in sequencias])
        if cond == "ESP":
            saida[cond] = {"fp_alvo_esp": (int(det[sel & masc["alvo_esp"]].sum()), int((sel & masc["alvo_esp"]).sum())),
                           "fp_lateral": (int(det[sel & masc["lateral"]].sum()), int((sel & masc["lateral"]).sum()))}
        else:
            saida[cond] = {"deteccao": (int(det[sel & masc["alvo_estimulo"]].sum()), int((sel & masc["alvo_estimulo"]).sum())),
                           "fp_lateral": (int(det[sel & masc["lateral"]].sum()), int((sel & masc["lateral"]).sum()))}
    return saida


def tempos_resumo(masc, det, tempo):
    t = tempo[masc["alvo_estimulo"] & det]
    return (float(t.mean()), float(np.median(t))) if t.size else (None, None)


def comparar(sequencias, masc, a, b):
    """McNemar (alvos, laterais, ESP) e Wilcoxon do tempo; a = estatistica, b = ray_f."""
    sel = {"alvos": masc["alvo_estimulo"], "laterais": masc["lateral"], "alvo_esp": masc["alvo_esp"]}
    saida = {}
    for nome, m in sel.items():
        r = ex.mcnemar(sequencias, a["detectado"], b["detectado"], m)
        saida[nome] = {"so_estat": r["so_bruto"], "so_ray_f": r["so_hmm"], "p_valor": r["p_valor"]}
    w = ex.wilcoxon_tempo(masc, a, b)
    saida["tempo"] = {"n_pares": w["n_pares"], "mediana_estat_s": w["mediana_bruto_s"],
                      "mediana_ray_f_s": w["mediana_hmm_s"], "p_valor": w["p_valor"]}
    return saida


# ============================================================
# 4) Formatacao
# ============================================================
def pct(k, n):
    return f"{100.0 * k / n:.1f}%".replace(".", ",")


def cel(k, n):
    return f"{pct(k, n)} ({k}/{n})"


def num(x, casas=1):
    return "—" if x is None else f"{x:.{casas}f}".replace(".", ",")


def fp(p):
    return "—" if p is None else (f"{p:.3f}".replace(".", ",") if p >= 0.001 else f"{p:.1e}".replace(".", ","))


def tabela_geral(res, chaves, com_tempo, extra=None):
    cab = "| Estatística | Detecção | FP lateral | FP ESP |" + (" Tempo médio / mediano (s) |" if com_tempo else "")
    cab2 = "|---|---:|---:|---:|" + ("---:|" if com_tempo else "")
    linhas = [cab, cab2]
    for k in chaves:
        r = res[k]
        t = r["taxas"]
        nome = NOME_ESTAT[k] + (f" (α = {r['alfa']:.2g})" if extra == "alfa" else "")
        linha = (f"| {nome} | {cel(t['deteccao'], 440)} | {cel(t['fp_lateral'], 528)} | {cel(t['fp_alvo_esp'], 88)} |")
        if com_tempo:
            linha += f" {num(r['tempo_medio_s'])} / {num(r['tempo_mediano_s'])} |"
        linhas.append(linha)
    return "\n".join(linhas)


def tabela_intensidade(res, chaves, campo, conds):
    linhas = ["| Estatística | " + " | ".join(conds) + " |", "|---|" + "---:|" * len(conds)]
    for k in chaves:
        pi = res[k]["por_intensidade"]
        cels = []
        for c in conds:
            v = pi[c].get(campo)
            cels.append(pct(*v) if v else "—")
        linhas.append(f"| {NOME_ESTAT[k]} | " + " | ".join(cels) + " |")
    return "\n".join(linhas)


def tabela_comparacao(comp, chaves):
    linhas = ["| Estatística | Alvos (só estat. / só Rayleigh f; p) | Laterais (idem) | ESP (idem) | Tempo (n pares; mediana estat. / ray_f s; p) |",
              "|---|---|---|---|---|"]
    for k in chaves:
        c = comp[k]
        f = lambda g: f"{g['so_estat']} / {g['so_ray_f']}; p = {fp(g['p_valor'])}"
        t = c["tempo"]
        linhas.append(f"| {NOME_ESTAT[k]} | {f(c['alvos'])} | {f(c['laterais'])} | {f(c['alvo_esp'])} | "
                      f"{t['n_pares']}; {num(t['mediana_estat_s'])} / {num(t['mediana_ray_f_s'])}; p = {fp(t['p_valor'])} |")
    return "\n".join(linhas)


# ============================================================
# 5) Fluxo principal
# ============================================================
def main():
    t0 = time.time()
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    sequencias, _ = ex.carregar_sequencias()
    masc = ex.mascaras(sequencias)
    assert (masc["alvo_estimulo"].sum(), masc["lateral"].sum(), masc["alvo_esp"].sum()) == (440, 528, 88)
    conds = sorted({s["condicao"] for s in sequencias if s["condicao"] != "ESP"}, key=ex.ordem_condicao)

    with Pool(PROCESSOS) as pool:
        # --- 1) validacao da nula assintotica do q-sample ---
        tarefas = [(q, n, MC_RUNS, SEMENTE + 100 * q + n) for q in MC_QS for n in MC_N]
        validacao = pool.map(_tarefa_validacao, tarefas)
        desvio = max(abs(v["rej_005"] - 0.05) for v in validacao)
        usar_mc = desvio > MC_TOLERANCIA
        print(f"Validacao nula: desvio max em alfa=0,05 = {100 * desvio:.2f} pontos -> "
              f"{'tabela Monte Carlo' if usar_mc else 'chi2 assintotico'}", flush=True)
        tabelas = None
        if usar_mc:
            n_passos_max = max(s["n_janelas"] for s in sequencias)
            tarefas = [(q, PASSO * (k + 1), MC_RUNS_TABELA, SEMENTE + 7 * q + k)
                       for q in MC_QS for k in range(n_passos_max)]
            tabelas = dict(pool.map(_tarefa_tabela, tarefas))
        # --- 2) estatisticas ---
        z, diff = montar_z(sequencias, tabelas, pool)
    print(f"ray_f confere com seq['z'] (dif max {diff:.2e}); {time.time() - t0:.0f} s", flush=True)

    # KS dos p-valores dos alvos ESP no ultimo passo
    ks = {}
    for nome in ESTATISTICAS:
        p = np.array([np.exp(-z[nome][i][-1]) for i in np.where(masc["alvo_esp"])[0]])
        ks[nome] = {"ks_p_valor": float(stats.kstest(p, "uniform").pvalue), "n": int(p.size)}

    grupos = {nome: preparar_grupos(sequencias, z[nome]) for nome in ESTATISTICAS}
    regra = ex.REFERENCIA_BRUTO["regra"]

    # (a) teste final unico
    res_a, res_b, res_c = {}, {}, {}
    for nome in ESTATISTICAS:
        det = final_unico(z[nome], ALFA)
        res_a[nome] = {"taxas": taxas(masc, det), "por_intensidade": por_intensidade(sequencias, masc, det)}
    # (b) regra sequencial de referencia
    for nome in ESTATISTICAS:
        det, tempo = detectar_sequencial(sequencias, grupos[nome], ALFA, regra)
        tm, tmed = tempos_resumo(masc, det, tempo)
        res_b[nome] = {"alfa": ALFA, "taxas": taxas(masc, det), "tempo_medio_s": tm, "tempo_mediano_s": tmed,
                       "por_intensidade": por_intensidade(sequencias, masc, det), "detectado": det, "tempo_s": tempo}
    rb = res_b["ray_f"]["taxas"]
    print("ray_f (b):", rb, res_b["ray_f"]["tempo_medio_s"], res_b["ray_f"]["tempo_mediano_s"], flush=True)
    assert (rb["deteccao"], rb["fp_lateral"], rb["fp_alvo_esp"]) == (246, 45, 3), "ray_f nao reproduz a referencia"
    teto = rb["fp_lateral"]
    # (c) FP lateral casado (alfa maior com FP lateral <= teto)
    for nome in ESTATISTICAS:
        escolhido = None
        for alfa in GRADE_ALFA_FP:  # crescente
            det, tempo = detectar_sequencial(sequencias, grupos[nome], float(alfa), regra)
            if int(det[masc["lateral"]].sum()) <= teto:
                escolhido = (float(alfa), det, tempo)
        if escolhido is None:
            res_c[nome] = None
            continue
        alfa, det, tempo = escolhido
        tm, tmed = tempos_resumo(masc, det, tempo)
        res_c[nome] = {"alfa": alfa, "taxas": taxas(masc, det), "tempo_medio_s": tm, "tempo_mediano_s": tmed,
                       "por_intensidade": por_intensidade(sequencias, masc, det), "detectado": det, "tempo_s": tempo}
    chaves_c = [k for k in ESTATISTICAS if res_c[k]]

    comp_b = {k: comparar(sequencias, masc, res_b[k], res_b["ray_f"]) for k in ESTATISTICAS if k != "ray_f"}
    comp_c = {k: comparar(sequencias, masc, res_c[k], res_c["ray_f"]) for k in chaves_c if k != "ray_f"}
    comp_orig = {"b": ex.mcnemar(sequencias, res_b["qs3"]["detectado"], res_b["qs3_orig"]["detectado"]),
                 "b_lateral": ex.mcnemar(sequencias, res_b["qs3"]["detectado"], res_b["qs3_orig"]["detectado"], masc["lateral"])}

    escrever_saidas(sequencias, masc, conds, validacao, usar_mc, ks, res_a, res_b, res_c, chaves_c, comp_b, comp_c,
                    comp_orig, z, teto, time.time() - t0)
    print(f"Pronto em {time.time() - t0:.0f} s -> {PASTA_SAIDA}")


def escrever_saidas(sequencias, masc, conds, validacao, usar_mc, ks, res_a, res_b, res_c, chaves_c, comp_b, comp_c,
                    comp_orig, z, teto, duracao):
    todas = ESTATISTICAS
    md = ["# Exploratório: detectores com harmônicos (2f, 3f)", "",
          "Sinal: canal FC, sem rejeição de épocas. 11 participantes × (ESP + 30–70 dB) × 8 frequências; "
          "440 alvos com estímulo, 528 laterais, 88 alvos ESP. Z = −ln p cumulativo a cada 10 épocas. "
          "Sem HMM. Exploratório, 11 participantes: não é estimativa clínica validada.", "",
          "## Estatísticas", "",
          "- `ray_f`: Rayleigh em f (igual ao `z` do projeto; conferido numericamente). `ray_2f`, `ray_3f`: Rayleigh em 2f e 3f isolados.",
          "- `qs2`, `qs3`: q-sample *uniform scores* (Rayleigh modificado do MATLAB do usuário): postos dos |Y| "
          "ordenados em conjunto sobre os q·N coeficientes, cada coeficiente vira posto·e^{iθ}; "
          "T = Σ_h 2|S_h|²/(N·E[R²]), E[R²] = (qN+1)(2qN+1)/6, ~ χ² com 2q g.l. sob H0. Bins corrigidos: f, 2f, 3f.",
          "- `qs3_orig`: como `qs3`, mas com os bins do MATLAB original `xfft([M M*2 M*3],:)`. Em MATLAB o bin M é (M−1) Hz; "
          "para f = 81 Hz (M = 82) isso toma f, 2f+1 e 3f+2 Hz (81, 163, 245 Hz), e não 162 e 243 Hz.",
          "- `fisher2`, `fisher3`: 2·ΣZ ~ χ² com 2k g.l. (Rayleigh em f,2f / f,2f,3f), tratando os harmônicos como independentes.",
          "- Laterais: mesma construção em torno de cada lateral (seus próprios 2× e 3×).", ""]

    md += ["## Validação da nula do q-sample (Monte Carlo)", "",
           f"Ruído gaussiano complexo, {MC_RUNS} execuções por (q, N); p-valor assintótico χ²(2q).", "",
           "| q | N | Rejeição em α = 0,05 | Rejeição em α = 0,01 | KS p-valores (uniforme) |", "|---:|---:|---:|---:|---:|"]
    for v in validacao:
        md.append(f"| {v['q']} | {v['N']} | {100 * v['rej_005']:.2f}% | {100 * v['rej_001']:.2f}% | {fp(v['ks_p'])} |".replace(".", ","))
    desvio = max(abs(v["rej_005"] - 0.05) for v in validacao)
    md += ["", f"Desvio máximo em α = 0,05: {100 * desvio:.2f} pontos percentuais (tolerância {100 * MC_TOLERANCIA:.1f}). "
           + (f"**Aproximação rejeitada: os p-valores do q-sample usam tabela Monte Carlo por (q, N) ({MC_RUNS_TABELA} execuções cada, p = (1 + #{{T0 ≥ T}})/(M + 1), piso de Z = {np.log(MC_RUNS_TABELA + 1):.1f}).**"
              if usar_mc else "Aproximação χ² mantida."), "",
           "KS dos p-valores dos 88 alvos ESP no último passo (H0 verdadeira; uniforme):", "",
           "| Estatística | KS p-valor |", "|---|---:|"]
    md += [f"| {NOME_ESTAT[k]} | {fp(ks[k]['ks_p_valor'])} |" for k in todas]

    def bloco(titulo, res, chaves, com_tempo, extra=None, intens=True):
        out = ["", f"## {titulo}", "", tabela_geral(res, chaves, com_tempo, extra)]
        if intens:
            out += ["", "Detecção por intensidade:", "", tabela_intensidade(res, chaves, "deteccao", conds),
                    "", "FP lateral por intensidade:", "", tabela_intensidade(res, chaves, "fp_lateral", conds + ["ESP"])]
        return out

    md += bloco("(a) Teste final único (todas as épocas, α = 0,05)", res_a, todas, False)
    md += bloco("(b) Regra sequencial de referência (α = 0,05, 3 consecutivas, passo de 10 épocas)", res_b, todas, True)
    md += bloco(f"(c) FP lateral casado (maior α na grade com FP lateral ≤ {teto}/528 = {pct(teto, 528)}; in-sample, 1 parâmetro)",
                res_c, chaves_c, True, extra="alfa")
    md += ["", "## Há sinal no harmônico?", "",
           "Teste final único (α = 0,05) em 2f e 3f isolados. Se não houvesse resposta no harmônico, "
           "a detecção nos alvos ficaria próxima do FP.", "",
           "| Estatística | Detecção alvos | FP lateral | FP ESP |", "|---|---:|---:|---:|"]
    for k in ("ray_f", "ray_2f", "ray_3f"):
        t = res_a[k]["taxas"]
        md.append(f"| {NOME_ESTAT[k]} | {cel(t['deteccao'], 440)} | {cel(t['fp_lateral'], 528)} | {cel(t['fp_alvo_esp'], 88)} |")
    md += ["", "Detecção nos alvos por intensidade:", "", tabela_intensidade(res_a, ("ray_f", "ray_2f", "ray_3f"), "deteccao", conds),
           "", "FP lateral por intensidade:", "", tabela_intensidade(res_a, ("ray_f", "ray_2f", "ray_3f"), "fp_lateral", conds + ["ESP"]),
           "", "Ressalva (intermodulação): 2× uma lateral (ex.: 164 Hz) coincide com a soma de dois alvos (81 + 83 Hz). "
           "O 2º harmônico das laterais pode, portanto, conter resposta real (produtos de distorção), "
           "o que eleva o FP lateral dos detectores com harmônicos sem ser falso positivo no sentido estrito."]

    md += ["", "## McNemar e Wilcoxon contra Rayleigh f", "",
           "McNemar exato (binomial) pareado; contagens = sequências detectadas só pela estatística / só por Rayleigh f. "
           "Wilcoxon no tempo de exame dos alvos detectados pelos dois.", "",
           "### (b) α = 0,05, 3 consecutivas", "", tabela_comparacao(comp_b, [k for k in todas if k != "ray_f"]),
           "", "### (c) FP lateral casado", "", tabela_comparacao(comp_c, [k for k in chaves_c if k != "ray_f"])]

    a3, a3o = res_a["qs3"]["taxas"], res_a["qs3_orig"]["taxas"]
    b3, b3o = res_b["qs3"], res_b["qs3_orig"]
    md += ["", "## Bins corrigidos × indexação original do MATLAB", "",
           "| Variante | (a) detecção | (a) FP lateral | (b) detecção | (b) FP lateral | (b) FP ESP | (c) detecção | (c) FP lateral | (c) α |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ("qs3", "qs3_orig"):
        ta, tb, rc = res_a[k]["taxas"], res_b[k]["taxas"], res_c[k]
        tc = rc["taxas"] if rc else None
        md.append(f"| {NOME_ESTAT[k]} | {cel(ta['deteccao'], 440)} | {cel(ta['fp_lateral'], 528)} | {cel(tb['deteccao'], 440)} | "
                  f"{cel(tb['fp_lateral'], 528)} | {cel(tb['fp_alvo_esp'], 88)} | "
                  f"{cel(tc['deteccao'], 440) if tc else '—'} | {cel(tc['fp_lateral'], 528) if tc else '—'} | {fp(rc['alfa']) if rc else '—'} |")
    md += ["", f"McNemar qs3 × qs3_orig em (b): alvos só qs3 = {comp_orig['b']['so_bruto']}, só orig = {comp_orig['b']['so_hmm']}, "
           f"p = {fp(comp_orig['b']['p_valor'])}; laterais só qs3 = {comp_orig['b_lateral']['so_bruto']}, "
           f"só orig = {comp_orig['b_lateral']['so_hmm']}, p = {fp(comp_orig['b_lateral']['p_valor'])}."]

    md += ["", "## Ressalvas", "",
           "- (c) escolhe α olhando o FP lateral dos mesmos dados avaliados: in-sample, otimista. Não há LOSO neste script.",
           "- Os p-valores de Fisher assumem harmônicos independentes (não verdade em geral); a calibração aparece no KS dos ESP.",
           "- Os alvos ESP (88) dão pouca resolução para checar calibração; só 11 participantes; SNR e resposta não são dB acústico.",
           "- Épocas de 1 s (resolução de 1 Hz): bins de f, 2f, 3f são checados contra a grade da FFT; erro se fora da grade ou ≥ Fs/2.",
           f"- Tempo de execução: {duracao:.0f} s."]
    with open(os.path.join(PASTA_SAIDA, "tabelas.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    def limpo(r):
        return None if r is None else {k: v for k, v in r.items() if k not in ("detectado", "tempo_s")}

    with open(os.path.join(PASTA_SAIDA, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump({"validacao_nula": validacao, "usou_tabela_mc": usar_mc, "ks_esp": ks,
                   "teste_final": res_a, "sequencial_referencia": {k: limpo(v) for k, v in res_b.items()},
                   "fp_casado": {k: limpo(v) for k, v in res_c.items()},
                   "mcnemar_wilcoxon_b": comp_b, "mcnemar_wilcoxon_c": comp_c, "bins_orig_vs_corrigido": comp_orig},
                  f, indent=1, ensure_ascii=False, default=str)

    # Z cumulativos para HMM posterior (preenchidos com NaN ate o maior comprimento)
    guardar = ["ray_f", "ray_2f", "ray_3f", "qs2", "qs3"]
    comprimentos = np.array([len(s["z"]) for s in sequencias])
    matriz = {k: np.full((len(sequencias), comprimentos.max()), np.nan) for k in guardar}
    for k in guardar:
        for i, zi in enumerate(z[k]):
            matriz[k][i, : len(zi)] = zi
    np.savez(os.path.join(PASTA_SAIDA, "z_harmonicos.npz"), comprimentos=comprimentos,
             participante=np.array([s["participante"] for s in sequencias]),
             condicao=np.array([s["condicao"] for s in sequencias]),
             tipo=np.array([s["tipo"] for s in sequencias]),
             frequencia_hz=np.array([s["frequencia_hz"] for s in sequencias]), **matriz)


if __name__ == "__main__":
    main()
