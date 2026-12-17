"""Simulação completa: votos -> comitê -> estratégias E1-E4 -> carteira -> Walk-Forward -> métricas -> relatório.

Uso (o menu do ícone chama assim):
    python rodar_simulacao.py                  # só os modelos que têm votos reais (hoje: ARIMA)
    python rodar_simulacao.py --demonstracao   # ARIMA real + modelos que faltam com votos ALEATÓRIOS

Saídas em resultados/:
    relatorio_<modo>.html    (abrir no navegador)
    analise_por_acao_<modo>.html   (escolhe a ação numa lista e vê só ela, com cada modelo)
    acoes/<AÇÃO>.csv         (dia a dia: fechamento, votos, decisão do comitê, patrimônio de cada estratégia)
    resumo_<modo>.csv, por_ano_<modo>.csv, por_grupo_<modo>.csv, k_walkforward_<modo>.csv
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).parent
sys.path.insert(0, str(RAIZ / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from homero.carteira import Mercado, exposicao_fixa, simular_continuo, walk_forward_e4  # noqa: E402
from homero.dados import (ACOES, GRUPOS, UNIVERSO, ajustar_por_eventos, calendario_b3, ler_cdi,  # noqa: E402
                          ler_cotahist_pasta, ler_eventos, montar_painel)
from homero.metricas import acerto_cobertura, resumo_retornos  # noqa: E402
from homero.motor import ATIVAS, ConfigMotor  # noqa: E402
from homero.sinais import comite_em_lote, ler_votos, painel_votos, votos_demonstracao  # noqa: E402

from homero.graficos import NOMES, grafico_patrimonio  # noqa: E402
from homero import controles, ingenuos, interface, relatorio_acoes, resultados_anuais, testes  # noqa: E402


def carregar_mercado():
    cache = RAIZ / "dados" / "processados" / "painel_ajustado.pkl"
    eventos = RAIZ / "dados" / "eventos.csv"
    if cache.exists() and cache.stat().st_mtime > eventos.stat().st_mtime:
        ab, fe = pd.read_pickle(cache)
    else:
        print("Lendo COTAHIST e aplicando eventos (só quando os eventos mudam)...")
        bruto = ler_cotahist_pasta(RAIZ / "dados" / "brutos", ACOES)
        p = ajustar_por_eventos(montar_painel(bruto, calendario_b3(bruto)), ler_eventos(eventos))
        ab, fe = p["abertura"], p["fechamento"]
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle((ab, fe), cache)
    cdi = ler_cdi(RAIZ / "dados" / "brutos" / "cdi.csv", fe.index)
    return Mercado(abertura=ab, fechamento=fe, cdi=cdi, grupos=GRUPOS)


def fmt(df: pd.DataFrame, dec=2) -> str:
    return df.to_html(float_format=lambda x: f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", "."),
                      border=0, classes="t", na_rep="–")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demonstracao", action="store_true", help="completa os modelos que faltam com votos aleatórios")
    a = ap.parse_args()
    cfg_yaml = yaml.safe_load(open(RAIZ / "config" / "parametros.yaml", encoding="utf-8"))
    anos_teste = cfg_yaml["periodo"]["teste"]
    modelos = cfg_yaml["comite"]["modelos"]
    custo = cfg_yaml["custos"]["por_ordem"]
    grade_k = cfg_yaml["e4"]["k_grade"]

    m = carregar_mercado()
    cal = m.fechamento.index
    votos = ler_votos(RAIZ / "dados" / "sinais", modelos)
    reais = sorted(votos.modelo.unique()) if len(votos) else []
    if not reais:
        sys.exit("Nenhum voto em dados/sinais/votos_*.csv. Rode o ARIMA (opção 6) primeiro.")
    paineis = painel_votos(votos, cal, UNIVERSO)
    faltam = [x for x in modelos if x not in reais]
    if a.demonstracao and faltam:
        paineis.update(votos_demonstracao(cal, UNIVERSO, faltam))
    usados = list(paineis)
    n_mod = len(usados)
    tau = cfg_yaml["comite"]["tau"] if n_mod != 3 else cfg_yaml["comite"]["tau_tres_modelos"]
    modo = "demonstracao" if (a.demonstracao and faltam) else "+".join(reais)
    print(f"Modelos no comitê: {usados}  (reais: {reais}; simulados: {faltam if a.demonstracao else []})  tau = {tau}")

    decisao, H, n = comite_em_lote(paineis, tau, min_maioria=3 if n_mod >= 4 else 2)
    m.unanime = ((H == 0) & (n == len(paineis))).reindex(m.fechamento.index).fillna(False)   # E5
    cfg = ConfigMotor(capital=1.0, custo=custo, execucao="abertura_seguinte")
    cfg0 = ConfigMotor(capital=1.0, custo=0.0, execucao="abertura_seguinte")

    print("Simulando BH, E1-E3 e E5-E9 (líquido e bruto) e E4/E10 com Walk-Forward...")
    res, bruto = {}, {}
    for e in ("BH", "E1", "E2", "E3", "E5", "E6", "E7", "E8", "E9"):
        res[e] = simular_continuo(anos_teste, e, decisao, m, cfg)
        bruto[e] = simular_continuo(anos_teste, e, decisao, m, cfg0)["retornos"]
    # E4: o k de cada ano vem do Walk-Forward (calibração ano a ano); a carteira roda contínua com esses k
    _, tab_k = walk_forward_e4(anos_teste, 2018, decisao, m, cfg, grade_k)
    k_por_ano = dict(zip(tab_k["ano"], tab_k["k_escolhido"]))
    res["E4"] = simular_continuo(anos_teste, "E4", decisao, m, cfg, k_por_ano=k_por_ano)
    _, tab_k0 = walk_forward_e4(anos_teste, 2018, decisao, m, cfg0, grade_k)
    bruto["E4"] = simular_continuo(anos_teste, "E4", decisao, m, cfg0,
                                   k_por_ano=dict(zip(tab_k0["ano"], tab_k0["k_escolhido"])))["retornos"]
    # E10 usa o mesmo k da E4 (não é calibrada de novo, para não escolher parâmetro olhando o resultado)
    res["E10"] = simular_continuo(anos_teste, "E10", decisao, m, cfg, k_por_ano=k_por_ano)
    bruto["E10"] = simular_continuo(anos_teste, "E10", decisao, m, cfg0,
                                    k_por_ano=dict(zip(tab_k0["ano"], tab_k0["k_escolhido"])))["retornos"]
    # custo alternativo (corretora sem corretagem + ordem no leilão de abertura): só as tarifas da B3
    custo_alt = float(cfg_yaml["custos"].get("alternativo", 0.0003))
    cfg_alt = ConfigMotor(capital=1.0, custo=custo_alt, execucao="abertura_seguinte")
    res_alt = {e: simular_continuo(anos_teste, e, decisao, m, cfg_alt, k_por_ano=k_por_ano if e in ("E4", "E10") else None)
               for e in ATIVAS + ("BH",)}
    # sensibilidade (especificação 4.8): slippage de 0,10% e 0,20% e modos de execução
    emol = custo - 0.0005
    cenarios_sens = {"custo 0,03% (sem slippage)": res_alt}
    for nome_s, cfg_s in ((f"custo {str(round(100 * (emol + s), 2)).replace('.', ',')}% (slippage {str(100 * s).replace('.', ',')}%)",
                           ConfigMotor(capital=1.0, custo=emol + s, execucao="abertura_seguinte"))
                          for s in cfg_yaml["custos"].get("slippage_sensibilidade", [0.001, 0.002])):
        cenarios_sens[nome_s] = {e: simular_continuo(anos_teste, e, decisao, m, cfg_s, k_por_ano=k_por_ano if e in ("E4", "E10") else None)
                                 for e in ATIVAS + ("BH",)}
    for nome_s, ex in (("execução no fechamento seguinte (pessimista)", "fechamento_seguinte"),
                       ("execução no mesmo fechamento (otimista, irrealizável)", "mesmo_fechamento")):
        cfg_s = ConfigMotor(capital=1.0, custo=custo, execucao=ex)
        cenarios_sens[nome_s] = {e: simular_continuo(anos_teste, e, decisao, m, cfg_s, k_por_ano=k_por_ano if e in ("E4", "E10") else None)
                                 for e in ATIVAS + ("BH",)}
    sens = {}
    for nome_s, R_ in [("base: custo 0,08%, abertura seguinte", res)] + list(cenarios_sens.items()):
        sens[(nome_s, "retorno %")] = {NOMES[e]: 100 * (R_[e]["patrimonio"].iloc[-1] / R_[e]["capital"] - 1) for e in ATIVAS + ("BH",)}
        sens[(nome_s, "Sharpe")] = {NOMES[e]: resumo_retornos(R_[e]["retornos"], m.cdi)["sharpe"] for e in ATIVAS + ("BH",)}
    tab_sens = pd.DataFrame(sens)
    tab_sens.index.name = "estratégia"
    liq_alt = {e: 100 * (r["patrimonio"].iloc[-1] / r["capital"] - 1) for e, r in res_alt.items()}
    # testes estatísticos: H2 (Sharpe x Buy and Hold, Ledoit-Wolf) com os dois custos; H1 (McNemar, P-T)
    h2 = {}
    for nome_c, R_ in (("0,08%", res), ("0,03%", res_alt)):
        linhas_h2 = {e: testes.sharpe_diff(R_[e]["retornos"], R_["BH"]["retornos"], m.cdi) for e in ATIVAS}
        t2 = pd.DataFrame(linhas_h2).T
        t2["p Holm (10 estratégias)"] = testes.holm(t2["p_unilateral"])
        h2[nome_c] = t2
    tab_h2 = pd.concat({f"custo {k}": v[["sharpe_estrategia", "sharpe_bh", "diferenca", "ep", "p_unilateral",
                                         "p Holm (10 estratégias)"]] for k, v in h2.items()}, axis=1)
    tab_h2.index = [NOMES[e] for e in tab_h2.index]
    tab_h2.index.name = "estratégia"
    # H2 também por bootstrap estudentizado em blocos circulares (Ledoit e Wolf, 2008, seção 3.2)
    print("H2 por bootstrap em blocos (Ledoit-Wolf): 10 estratégias x 2 custos x 3 tamanhos de bloco...")
    blocos = (5, 10, 20)
    h2b = {}
    for nome_c, R_ in (("0,08%", res), ("0,03%", res_alt)):
        t = pd.DataFrame({e: {f"p boot (bloco {b})": testes.sharpe_diff_bootstrap(R_[e]["retornos"], R_["BH"]["retornos"],
                                                                                    m.cdi, bloco=b)["p_unilateral_boot"]
                              for b in blocos} for e in ATIVAS}).T
        t["p Holm (bloco 10)"] = testes.holm(t["p boot (bloco 10)"])
        h2b[nome_c] = t
    tab_h2b = pd.concat({f"custo {k}": v for k, v in h2b.items()}, axis=1)
    tab_h2b.index = [NOMES[e] for e in tab_h2b.index]
    tab_h2b.index.name = "estratégia"
    # preditores ingênuos (sem modelo): referência para o acerto e para a E1
    print("Preditores ingênuos e H1 com bootstrap por dia...")
    ing = ingenuos.todos(m.fechamento[UNIVERSO])
    tab_h1 = testes.teste_h1(decisao, paineis, m.fechamento, anos_teste, ingenuos=ing)
    tab_acertos = tab_h1.attrs["acertos"]
    linhas_ing = {"E1 com o comitê": (res["E1"], bruto["E1"])}
    for nome_i, painel_i in ing.items():
        d_i = painel_i.reindex_like(decisao)
        linhas_ing[f"E1 com {nome_i.lower()}"] = (simular_continuo(anos_teste, "E1", d_i, m, cfg),
                                                    simular_continuo(anos_teste, "E1", d_i, m, cfg0)["retornos"])
    tab_ing = {}
    for nome_i, (r_i, b_i) in linhas_ing.items():
        s_i, sb_i = resumo_retornos(r_i["retornos"], m.cdi), resumo_retornos(b_i, m.cdi)
        lw = testes.sharpe_diff(res["E1"]["retornos"], r_i["retornos"], m.cdi)
        tab_ing[nome_i] = {"retorno bruto %": sb_i["retorno_total_%"], "retorno líquido %": s_i["retorno_total_%"],
                           "Sharpe bruto": sb_i["sharpe"], "Sharpe líquido": s_i["sharpe"], "ordens": r_i["ordens"],
                           "custos (% do capital inicial)": 100 * r_i["custo"] / r_i["capital"],
                           "dias posicionado %": 100 * r_i["exposicao"],
                           "p: E1 do comitê tem Sharpe maior": np.nan if nome_i == "E1 com o comitê" else lw["p_unilateral"]}
    tab_ing = pd.DataFrame(tab_ing).T
    tab_ing.index.name = "estratégia"
    # controles: veto aleatório e exposição equivalente
    cc = cfg_yaml.get("controles", {})
    print(f"Controles: {cc.get('sorteios', 20)} sorteios de veto aleatório para cada estratégia (alguns minutos)...")
    tab_ctrl = controles.rodar(anos_teste, decisao, paineis, m, cfg, k_por_ano, list(ATIVAS), res,
                               n_sorteios=int(cc.get("sorteios", 20)), semente=int(cc.get("semente", 20261101)),
                               extra={"E1": int(cc.get("sorteios_principal", 200))},
                               ret_bh=res["BH"]["retornos"],
                               progresso=lambda i, n: print(f"  sorteio {i}/{n}", end="\r", flush=True))
    tab_ctrl.index = [NOMES[e] for e in tab_ctrl.index]
    tab_ctrl.index.name = "estratégia"
    print()
    cdi_r = m.cdi.reindex(res["BH"]["retornos"].index)
    series = {e: res[e]["retornos"] for e in ATIVAS + ("BH",)}
    series["CDI"] = cdi_r
    w = res["E1"]["exposicao"]
    series["FIXA"] = exposicao_fixa(res["BH"]["retornos"], m.cdi, w)

    # ---- tabelas
    linhas = []
    for e, r in series.items():
        s = resumo_retornos(r, m.cdi)
        b = resumo_retornos(bruto[e], m.cdi) if e in bruto else s
        linhas.append({"estratégia": NOMES[e], "retorno bruto %": b["retorno_total_%"],
                       "retorno líquido %": s["retorno_total_%"],
                       f"líquido com custo de {str(round(100 * custo_alt, 3)).replace('.', ',')}% %": liq_alt.get(e, s["retorno_total_%"] if e in ("CDI", "FIXA") else np.nan),
                       "a.a. líquido %": s["retorno_anual_%"],
                       "Sharpe líquido": s["sharpe"], "MDD %": s["mdd_%"], "CVaR 95% diário %": s["cvar95_%"],
                       "ordens": res[e]["ordens"] if e in res else 0,
                       "custos pagos (% do capital inicial)": 100 * res[e]["custo"] / res[e]["capital"] if e in res else 0,
                       "dias posicionado %": 100 * res[e]["exposicao"] if e in res else (100 * w if e == "FIXA" else 0)})
    resumo = pd.DataFrame(linhas).set_index("estratégia")

    por_ano = pd.DataFrame({NOMES[e]: r.groupby(r.index.year).apply(lambda x: 100 * ((1 + x).prod() - 1))
                            for e, r in series.items()})
    por_ano.index.name = "ano"
    sem2020 = {NOMES[e]: resumo_retornos(r[r.index.year != 2020], m.cdi)["sharpe"] for e, r in series.items()}
    por_grupo = pd.DataFrame({g: {NOMES[e]: resumo_retornos(res[e]["retornos_grupo"][g], m.cdi)["sharpe"]
                                  for e in ATIVAS + ("BH",)} for g in GRUPOS}).T
    teste = (decisao.index.year >= min(anos_teste))
    dec_t, fe_t = decisao[teste], m.fechamento[teste]
    acc = {"Comitê": acerto_cobertura(dec_t, fe_t)}
    for mod in usados:
        um, _, _ = comite_em_lote({mod: paineis[mod]}, 0.9)
        acc[mod + (" (simulado)" if mod in faltam else "")] = acerto_cobertura(um[teste], fe_t)
    acerto = pd.DataFrame(acc).T
    H_t = H[teste]
    dist_H = pd.Series({"0,00 (unanimidade)": np.isclose(H_t, 0).sum().sum(),
                        "0,81 (maioria 3–1)": np.isclose(H_t, 0.811, atol=0.01).sum().sum(),
                        "0,92 (maioria 2–1)": np.isclose(H_t, 0.918, atol=0.01).sum().sum(),
                        "1,00 (empate)": np.isclose(H_t, 1.0).sum().sum(),
                        "1,50 (dispersão 2–1–1)": np.isclose(H_t, 1.5, atol=0.01).sum().sum(),
                        "1,58 (dispersão 1–1–1)": np.isclose(H_t, 1.585, atol=0.01).sum().sum()})
    dist_H = (100 * dist_H / max(1, int(np.isfinite(H_t.to_numpy()).sum()))).to_frame("% dos dias-ação")

    out = RAIZ / "resultados"; out.mkdir(exist_ok=True)
    resumo.to_csv(out / f"resumo_{modo}.csv"); por_ano.to_csv(out / f"por_ano_{modo}.csv")
    por_grupo.to_csv(out / f"por_grupo_{modo}.csv"); tab_k.to_csv(out / f"k_walkforward_{modo}.csv", index=False)

    print("Calculando os resultados por ano (carteira, 3 portfólios aleatórios e cada ação) e os custos...")
    cap_rel = float(cfg_yaml.get("capital_relatorio", 1_000_000))
    R, C, ports, S = resultados_anuais.gerar(anos_teste, decisao, m, cfg, cfg0, k_por_ano, UNIVERSO,
                                          cfg_yaml.get("portfolios", {}), cap_rel)
    R.to_csv(out / f"anual_retornos_{modo}.csv", index=False)
    C.to_csv(out / f"anual_custos_{modo}.csv", index=False)
    pd.Series({k: ", ".join(v) for k, v in ports.items()}).to_csv(out / f"portfolios_{modo}.csv", header=["acoes"])
    cdi_anual = m.cdi.groupby(m.cdi.index.year).apply(lambda x: 100 * ((1 + x).prod() - 1))
    arq_anual = out / f"resultados_anuais_{modo}.html"
    arq_anual.write_text(resultados_anuais.html(R, C, ports, modo, cdi_anual, cap_rel), encoding="utf-8")
    for nome, acoes in ports.items():
        print(f"  {nome}: {', '.join(acoes)}")
    # interface web: dados desta variante + página com todas as variantes já simuladas
    real = np.sign(m.fechamento.shift(-1) - m.fechamento)
    def _stats(p, comite=False):
        p = p[p.index.year.isin(anos_teste)]
        r = real.reindex(index=p.index, columns=p.columns)
        val = p.notna().to_numpy() & r.notna().to_numpy()
        pv, rv = p.to_numpy()[val], r.to_numpy()[val]
        sem_veto = pv != 9
        return {"acerto": 100 * float((pv[sem_veto] == rv[sem_veto]).mean()) if sem_veto.any() else None,
                "alta": 100 * float((pv == 1).mean()), "estavel": 100 * float((pv == 0).mean()),
                "baixa": 100 * float((pv == -1).mean()), "veto": 100 * float((pv == 9).mean()) if comite else None}
    resumo_mod = {mod: _stats(paineis[mod]) for mod in usados}
    resumo_mod["Comitê (τ = " + str(tau).replace(".", ",") + ")"] = _stats(decisao, comite=True)
    rotulo = "Votos originais das quatro técnicas"
    descricao = (f"Comitê {'+'.join(usados)}, τ = {str(tau).replace('.', ',')}; votos intactos de cada técnica; "
                 "execução na abertura do pregão seguinte; custo 0,08% por ordem. "
                 "E5 a E10 acrescentadas após os primeiros resultados; E6 a E10 = E1, E5, E2, E3 e E4 segurando a posição no veto. E2 investe 50% do patrimônio da fatia ao comprar; E3 só vende após 2 dias seguidos de baixa ou veto; E5 completa a posição até 100% da fatia com 4 de 4 votos em alta e até 50% com 3 de 4")
    pasta_int = out / "interface"
    interface.exportar(pasta_int, modo, rotulo, descricao, R, C, ports, S, m.cdi, anos_teste, resumo_mod,
                       controles=tab_ctrl, custo_alt=liq_alt, h2=h2, h1=tab_h1, sens=tab_sens,
                       h2b=h2b, ingenua=tab_ing)
    arq_int = interface.montar(pasta_int)
    # cópia para o site do GitHub Pages (pasta docs/ do repositório): suba com o GitHub Desktop
    docs = RAIZ / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "index.html").write_text(arq_int.read_text(encoding="utf-8"), encoding="utf-8")
    (docs / ".nojekyll").touch()

    print("Montando a análise por ação (cada ação sozinha, com os modelos)...")
    arq_acoes = relatorio_acoes.gerar(m, GRUPOS, decisao, paineis, anos_teste, cfg, cfg0, k_por_ano, modo,
                                      faltam if a.demonstracao else [], out, f"relatorio_{modo}.html")
    grafico = grafico_patrimonio(series, f"Patrimônio da carteira agregada, {min(anos_teste)}–{max(anos_teste)}, líquido de custos")
    aviso = ""
    if modo == "demonstracao":
        aviso = (f"<div class='aviso'><b>DEMONSTRAÇÃO.</b> Os votos de {', '.join(faltam)} são ALEATÓRIOS "
                 "(não usam preços). Os números servem só para mostrar a estrutura: veto, cobertura, giro. "
                 "Não têm significado como resultado.</div>")
    elif n_mod == 1:
        aviso = (f"<div class='nota'>Comitê com um único modelo ({usados[0]}): a entropia é sempre 0, "
                 "então não há veto e a decisão é o próprio voto do modelo. É o controle \"modelo isolado\" "
                 "da especificação (seção 4.11).</div>")
    css = """body{font-family:system-ui,Segoe UI,sans-serif;max-width:1050px;margin:24px auto;padding:0 16px;
    color:#0b0b0b;background:#fcfcfb}h1{font-size:22px}h2{font-size:17px;margin-top:28px}h3{font-size:15px;margin-top:20px}
    .t{border-collapse:collapse;font-size:13px;margin:8px 0}.t th,.t td{padding:5px 10px;border-bottom:1px solid #ecebe8;
    text-align:right}.t th:first-child,.t td:first-child{text-align:left}.t thead th{color:#52514e;font-weight:600}
    .aviso{background:#fdecea;border-left:4px solid #e34948;padding:10px 14px;margin:12px 0}
    .nota{background:#eef4fc;border-left:4px solid #2a78d6;padding:10px 14px;margin:12px 0}
    .meta{color:#52514e;font-size:13px}img{max-width:100%}"""
    html = f"""<!doctype html><html lang="pt-br"><head><meta charset="utf-8"><title>Simulador Homero — {modo}</title>
<style>{css}</style></head><body>
<h1>Simulador Homero — relatório ({modo})</h1>
<p class="meta">Gerado em {datetime.now():%d/%m/%Y %H:%M} · {len(UNIVERSO)} ações em 5 grupos · teste {min(anos_teste)}–{max(anos_teste)} ·
execução na abertura do pregão seguinte · custo {100*custo:.2f}% por ordem · τ = {tau} · modelos: {', '.join(usados)}</p>
{aviso}
<p style="font-size:15px"><a href="{arq_acoes.name}"><b>→ Análise ação por ação</b></a> (escolha a ação e veja só ela, com cada modelo)</p>
<p style="font-size:15px"><a href="{arq_anual.name}"><b>→ Resultados por ano e custos</b></a> (carteira total, 3 portfólios aleatórios e cada ação; acumulado e anualizado)</p>
<h2>1. Resumo da carteira agregada (fora da amostra)</h2>{fmt(resumo)}
<p class="meta">Métrica principal (seção 4.10): Sharpe líquido da E1 contra o do Buy and Hold. A exposição fixa mistura Buy and Hold e CDI
com a mesma fração de dias posicionados da E1 ({100*w:.0f}%): separa o efeito de \"escolher os dias\" do efeito de \"estar menos exposto\".</p>
{grafico}
<h2>2. Retorno líquido por ano (%)</h2>{fmt(por_ano)}
<h2>3. Sharpe líquido sem 2020</h2>{fmt(pd.Series(sem2020).to_frame("Sharpe sem 2020"))}
<h2>4. Sharpe líquido por grupo setorial</h2>{fmt(por_grupo)}
<h2>5. Acerto de direção e cobertura</h2>{fmt(acerto, 1)}
<p class="meta">Acerto só nos dias em que o comitê opera (vetos não contam). Cobertura = dias operados ÷ dias com voto.</p>
<h2>6. Distribuição da entropia diária do comitê</h2>{fmt(dist_H, 1)}
<h2>7. Walk-Forward: k escolhido para a E4 em cada ano</h2>{fmt(tab_k.set_index('ano'), 3)}
<h2>8. Controles: o comitê agrega valor?</h2>{fmt(tab_ctrl, 1)}
<p class="meta"><b>Veto aleatório</b>: mesmo comitê (maioria dos votos), mas os dias vetados são sorteados, na mesma proporção
de cada ação ({cc.get('sorteios', 20)} sorteios). "Sorteios iguais ou melhores" perto de 0% indica que o filtro de entropia
escolhe os dias melhor que o acaso; perto de 50%, que não agrega nada. <b>Exposição equivalente</b>: carteira sem sinal
com a mesma fração média investida em ações (o resto no CDI). Valores positivos em "real menos exposição" indicam
mérito do sinal além do efeito de ter mais ou menos dinheiro no CDI.</p>
<h2>9. Sensibilidade: custos e momento da execução</h2>{fmt(tab_sens, 2)}
<p class="meta">Base = 0,08% por ordem (tarifas 0,03% + slippage 0,05%) e execução na abertura seguinte. Sensibilidade do
slippage (0,10% e 0,20%) prevista na especificação; 0,03% = corretora sem corretagem e ordem no leilão de abertura.
"Mesmo fechamento" usa o preço do próprio dia do sinal: é um limite otimista, não realizável na prática.</p>
<h2>10. H2: o Sharpe líquido supera o do Buy and Hold? (Ledoit e Wolf, 2008)</h2>{fmt(tab_h2, 3)}
<p class="meta">Sharpe anualizado do excesso sobre o CDI; diferença = estratégia − Buy and Hold; EP pelo método delta com
covariância HAC (Newey-West); p unilateral para H1: Sharpe da estratégia maior. Holm corrige para as 10 estratégias
(E5 a E10 foram criadas depois dos primeiros resultados). A hipótese principal do projeto é a linha da E1.</p>
<h3>10b. H2 por bootstrap estudentizado em blocos circulares (p unilateral)</h3>{fmt(tab_h2b, 4)}
<p class="meta">Versão recomendada por Ledoit e Wolf (2008, seção 3.2): 4.999 reamostras de blocos de 5, 10 e 20 pregões
consecutivos, que preservam a dependência no tempo. A conclusão não deve depender do tamanho do bloco.</p>
<h2>11. H1: o comitê acerta mais que cada modelo e que os preditores ingênuos?</h2>{fmt(tab_h1, 3)}
<p class="meta">Só nos dias em que o comitê operou (sem veto). "p McNemar" supõe dias-ação independentes (otimista);
"p bootstrap por dia" reamostra blocos de 10 pregões com todas as ações de cada dia juntas (4.999 reamostras): não supõe
independência entre ações nem entre dias seguidos. Diferença = acerto do comitê − acerto do outro, em pontos percentuais.
Pesaran-Timmermann do comitê (alta x baixa): acerto {tab_h1.attrs['pt']['acerto_%']:.2f}%,
p usual = {tab_h1.attrs['pt']['p']:.4f}; excesso sobre o acaso {100*tab_h1.attrs['pt_dias']['estat']:.2f} p.p.,
p por dia = {tab_h1.attrs['pt_dias']['p_boot']:.4f}.</p>
<h3>11b. Acerto de cada fonte sozinha, em todos os dias em que votou</h3>{fmt(tab_acertos, 3)}
<p class="meta">Preditores ingênuos: <b>sempre alta</b>; <b>persistência</b> (repete a direção do dia); <b>maioria 12 meses</b>
(a direção mais frequente nos últimos 252 pregões). "Excesso sobre o acaso" = acerto − acerto esperado se previsão e
realização fossem independentes (Pesaran-Timmermann), com p por bootstrap de dias.</p>
<h2>12. A E1 com sinais ingênuos no lugar do comitê</h2>{fmt(tab_ing, 3)}
<p class="meta">Mesma estratégia, mesmos custos e execução; só o sinal muda. O p compara o Sharpe líquido da E1 do comitê
com o da linha (Ledoit-Wolf, unilateral): p pequeno indica que o comitê é melhor que o sinal ingênuo.</p>
</body></html>"""
    tab_ctrl.to_csv(out / f"controles_{modo}.csv")
    tab_h2.to_csv(out / f"teste_H2_{modo}.csv")
    tab_h2b.to_csv(out / f"teste_H2_bootstrap_{modo}.csv")
    tab_acertos.to_csv(out / f"acertos_e_ingenuos_{modo}.csv")
    tab_ing.to_csv(out / f"E1_com_sinais_ingenuos_{modo}.csv")
    tab_h1.to_csv(out / f"teste_H1_{modo}.csv")
    tab_sens.to_csv(out / f"sensibilidade_{modo}.csv")
    arq = out / f"relatorio_{modo}.html"
    arq.write_text(html, encoding="utf-8")
    pd.set_option("display.width", 160)
    print("\n" + resumo.round(2).to_string())
    print(f"\nRelatório: {arq}")
    print(f"Resultados por ano e custos: {arq_anual}")
    print(f"Interface web (todas as variantes): {arq_int}")
    print(f"Análise por ação: {arq_acoes}  (dados dia a dia de cada ação em resultados/acoes/)")
    try:
        import os
        if os.name == "nt":
            os.startfile(arq)  # abre no navegador
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    main()
