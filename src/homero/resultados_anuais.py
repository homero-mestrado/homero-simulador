"""Resultados por ano: cada ação, os portfólios aleatórios e a carteira total; custos em destaque.

Pedidos da reunião de 25/11/2026:
  - 3 portfólios de 10 ações sorteadas entre as 47 (semente fixa, em config/parametros.yaml);
  - resultado de cada ano, acumulado do período e média anualizada;
  - custos descontados: ordens, valor pago, % do patrimônio, retorno bruto x líquido.

Todas as simulações são contínuas (nada é vendido na virada do ano; ver carteira.simular_continuo).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .carteira import simular_continuo

ESTRATEGIAS = ("E1", "E2", "E3", "E4", "BH")


def sortear_portfolios(universo: list, n: int = 3, tamanho: int = 10, semente: int = 2026) -> dict:
    """n sorteios independentes de `tamanho` ações (sem repetição dentro de cada portfólio)."""
    rng = np.random.default_rng(semente)
    univ = sorted(universo)
    return {f"Portfólio {i + 1}": sorted(rng.choice(univ, size=tamanho, replace=False).tolist()) for i in range(n)}


def por_ano(patrimonio: pd.Series, capital: float) -> pd.Series:
    """Retorno % de cada ano: patrimônio em 31/12 contra o de 31/12 do ano anterior (ou o capital inicial)."""
    fim = patrimonio.groupby(patrimonio.index.year).last()
    ini = fim.shift(1)
    ini.iloc[0] = capital
    return 100 * (fim / ini - 1)


def resumo_periodo(anual_pct: pd.Series) -> dict:
    fator = float(np.prod(1 + anual_pct.to_numpy() / 100))
    n = len(anual_pct)
    return {"acumulado": 100 * (fator - 1), "anualizado": 100 * (fator ** (1 / n) - 1) if n else np.nan}


def _uma(anos, e, decisao, m, cfg, cfg0, grupos, capital, k):
    kk = k if e == "E4" else None
    liq = simular_continuo(anos, e, decisao, m, cfg, grupos=grupos, capital=capital, k_por_ano=kk)
    bru = simular_continuo(anos, e, decisao, m, cfg0, grupos=grupos, capital=capital, k_por_ano=kk)
    return liq, bru


def tabela_alvo(nome: str, tipo: str, anos, decisao, m, cfg, cfg0, grupos, capital, k,
                series: dict | None = None) -> tuple[list, list]:
    """Linhas anuais (retornos) e de custos de um alvo (ação, portfólio ou carteira) em cada estratégia.
    Se `series` for um dict, guarda nele o patrimônio líquido (base 100) de cada estratégia."""
    ret, cus = [], []
    for e in ESTRATEGIAS:
        liq, bru = _uma(anos, e, decisao, m, cfg, cfg0, grupos, capital, k)
        a_liq, a_bru = por_ano(liq["patrimonio"], capital), por_ano(bru["patrimonio"], capital)
        if series is not None:
            series.setdefault(nome, {})[e] = 100 * liq["patrimonio"] / capital
        det = liq["detalhe"].groupby("ano").agg(ordens=("ordens", "sum"), custo=("custo", "sum"))
        ini = liq["patrimonio"].groupby(liq["patrimonio"].index.year).last().shift(1).fillna(capital)
        for ano in anos:
            ret.append({"tipo": tipo, "alvo": nome, "estrategia": e, "ano": ano,
                        "liquido_%": a_liq.get(ano, np.nan), "bruto_%": a_bru.get(ano, np.nan)})
            o = det.loc[ano] if ano in det.index else {"ordens": 0, "custo": 0.0}
            cus.append({"tipo": tipo, "alvo": nome, "estrategia": e, "ano": ano, "ordens": int(o["ordens"]),
                        "custo_R$": float(o["custo"]), "custo_%_patrimonio": 100 * float(o["custo"]) / float(ini.get(ano, capital)),
                        "bruto_%": a_bru.get(ano, np.nan), "liquido_%": a_liq.get(ano, np.nan)})
        rl, rb = resumo_periodo(a_liq), resumo_periodo(a_bru)
        for rot, chave in (("Acumulado", "acumulado"), ("Anualizado", "anualizado")):
            ret.append({"tipo": tipo, "alvo": nome, "estrategia": e, "ano": rot,
                        "liquido_%": rl[chave], "bruto_%": rb[chave]})
        cus.append({"tipo": tipo, "alvo": nome, "estrategia": e, "ano": "Total", "ordens": int(liq["ordens"]),
                    "custo_R$": liq["custo"], "custo_%_patrimonio": 100 * liq["custo"] / capital,
                    "bruto_%": rb["acumulado"], "liquido_%": rl["acumulado"]})
    return ret, cus


def gerar(anos, decisao, m, cfg, cfg0, k_por_ano, universo, cfg_port: dict, capital: float = 1_000_000.0):
    """Tudo junto. Retorna (retornos por ano, custos por ano, composição dos portfólios, patrimônio base 100)."""
    ports = sortear_portfolios(universo, cfg_port.get("quantidade", 3), cfg_port.get("acoes", 10),
                               cfg_port.get("semente", 2026))
    R, C, S = [], [], {}
    r, c = tabela_alvo("Carteira total (47 ações)", "carteira", anos, decisao, m, cfg, cfg0, None, capital, k_por_ano, S)
    R += r; C += c
    for nome, acoes in ports.items():
        r, c = tabela_alvo(nome, "portfolio", anos, decisao, m, cfg, cfg0, {nome: acoes}, capital, k_por_ano, S)
        R += r; C += c
    for a in universo:
        r, c = tabela_alvo(a, "acao", anos, decisao, m, cfg, cfg0, {a: [a]}, capital, k_por_ano, S)
        R += r; C += c
    return pd.DataFrame(R), pd.DataFrame(C), ports, S


NOMES_E = {"E1": "E1 · Estrita", "E2": "E2 · Restrição de caixa", "E3": "E3 · Ampliada",
           "E4": "E4 · Realização de lucro", "BH": "Buy and Hold"}


def _fmt(x, dec=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def _tabela(df: pd.DataFrame, dec=2, classe_ult=2) -> str:
    cab = "".join(f"<th>{c}</th>" for c in [df.index.name or ""] + list(df.columns))
    linhas = []
    for idx, row in df.iterrows():
        cel = []
        for j, v in enumerate(row):
            cls = " class='res'" if j >= len(row) - classe_ult else ""
            neg = " neg" if isinstance(v, (int, float)) and not np.isnan(v) and v < 0 else ""
            cel.append(f"<td class='{neg.strip()}'{cls}>{_fmt(v, dec) if isinstance(v, (int, float, np.floating)) else v}</td>")
        linhas.append(f"<tr><td>{idx}</td>{''.join(cel)}</tr>")
    return f"<table class='t'><thead><tr>{cab}</tr></thead><tbody>{''.join(linhas)}</tbody></table>"


def _matriz(R: pd.DataFrame, alvo: str, col: str) -> pd.DataFrame:
    d = R[R.alvo == alvo].pivot(index="estrategia", columns="ano", values=col)
    cols = [c for c in d.columns if not isinstance(c, str)] + ["Acumulado", "Anualizado"]
    d = d[cols].reindex(list(ESTRATEGIAS))
    d.index = [NOMES_E[e] for e in d.index]
    d.index.name = "estratégia"
    d.columns = [str(c) for c in d.columns]
    return d


def html(R: pd.DataFrame, C: pd.DataFrame, ports: dict, modo: str, cdi_anual: pd.Series, capital: float) -> str:
    anos = sorted(a for a in R.ano.unique() if not isinstance(a, str))
    alvos = ["Carteira total (47 ações)"] + list(ports)
    partes = []
    # CDI de referência
    cdi = pd.DataFrame([[cdi_anual.get(a, np.nan) for a in anos] + [resumo_periodo(cdi_anual.reindex(anos))["acumulado"],
                                                                     resumo_periodo(cdi_anual.reindex(anos))["anualizado"]]],
                       columns=[str(a) for a in anos] + ["Acumulado", "Anualizado"], index=["CDI"])
    cdi.index.name = "referência"
    partes.append("<h2>Retorno por ano (líquido de custos, %)</h2><p class='meta'>Patrimônio em 31/12 contra o de "
                  "31/12 do ano anterior. Nada é vendido na virada do ano. Acumulado = todo o período; "
                  "anualizado = média geométrica por ano.</p>" + _tabela(cdi))
    for alvo in alvos:
        comp = f" <span class='meta'>({', '.join(ports[alvo])})</span>" if alvo in ports else ""
        partes.append(f"<h3>{alvo}{comp}</h3>" + _tabela(_matriz(R, alvo, "liquido_%")))
    partes.append("<h2>Retorno bruto por ano (sem custos, %)</h2>")
    for alvo in alvos:
        partes.append(f"<h3>{alvo}</h3>" + _tabela(_matriz(R, alvo, "bruto_%")))
    # custos
    partes.append(f"<h2>Custos descontados</h2><p class='meta'>0,08% por ordem (emolumentos 0,03% + slippage 0,05%) "
                  f"sobre o valor negociado; capital inicial de R$ {_fmt(capital, 0)}. % do patrimônio = custo do "
                  "ano / patrimônio no início do ano.</p>")
    for alvo in alvos:
        c = C[C.alvo == alvo]
        linhas = []
        for e in ESTRATEGIAS:
            ce = c[c.estrategia == e].set_index("ano")
            tot = ce.loc["Total"]
            linhas.append({"estratégia": NOMES_E[e], "ordens": _fmt(float(tot["ordens"]), 0), "custo total (R$)": tot["custo_R$"],
                           "custo (% do capital inicial)": tot["custo_%_patrimonio"],
                           "retorno bruto %": tot["bruto_%"], "retorno líquido %": tot["liquido_%"],
                           "perda para os custos (p.p.)": tot["bruto_%"] - tot["liquido_%"]})
        t = pd.DataFrame(linhas).set_index("estratégia")
        anual = c[c.ano != "Total"].pivot(index="estrategia", columns="ano", values="custo_R$").reindex(list(ESTRATEGIAS))
        anual.index = [NOMES_E[e] for e in anual.index]
        anual.index.name = "custo por ano (R$)"
        anual.columns = [str(x) for x in anual.columns]
        ordens = c[c.ano != "Total"].pivot(index="estrategia", columns="ano", values="ordens").reindex(list(ESTRATEGIAS))
        ordens.index = [NOMES_E[e] for e in ordens.index]
        ordens.index.name = "ordens por ano"
        ordens.columns = [str(x) for x in ordens.columns]
        partes.append(f"<h3>{alvo}</h3>" + _tabela(t, 2, 1) + _tabela(anual, 0, 0) + _tabela(ordens.astype(float), 0, 0))
    # ações
    acoes = sorted(R[R.tipo == "acao"].alvo.unique())
    opts = "".join(f"<option value='{e}'>{NOMES_E[e]}</option>" for e in ESTRATEGIAS)
    blocos = []
    for e in ESTRATEGIAS:
        d = R[(R.tipo == "acao") & (R.estrategia == e)].pivot(index="alvo", columns="ano", values="liquido_%")
        d = d[[a for a in anos] + ["Acumulado", "Anualizado"]].reindex(acoes)
        d.columns = [str(x) for x in d.columns]
        d.index.name = "ação"
        blocos.append(f"<div class='est' data-e='{e}' style='display:{'block' if e == 'E1' else 'none'}'>{_tabela(d)}</div>")
    partes.append("<h2>Cada ação sozinha (líquido, %)</h2><p class='meta'>Todo o capital numa ação, com o voto do "
                  f"comitê dela. Estratégia: <select id='sel'>{opts}</select></p>" + "".join(blocos) +
                  "<script>document.getElementById('sel').onchange=function(){document.querySelectorAll('.est')"
                  ".forEach(function(d){d.style.display=d.dataset.e===this.value?'block':'none'},this)}</script>")
    css = """body{font-family:system-ui,Segoe UI,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#0b0b0b;
    background:#fcfcfb}h1{font-size:22px}h2{font-size:17px;margin-top:30px}h3{font-size:14px;margin:18px 0 4px}
    .t{border-collapse:collapse;font-size:12.5px;margin:6px 0 10px;font-variant-numeric:tabular-nums}
    .t th,.t td{padding:4px 9px;border-bottom:1px solid #ecebe8;text-align:right}
    .t th:first-child,.t td:first-child{text-align:left}.t thead th{color:#52514e;font-weight:600}
    td.res{background:#f4f3ef;font-weight:600}td.neg{color:#b3261e}.meta{color:#52514e;font-size:12.5px;font-weight:400}"""
    comp = "".join(f"<li><b>{k}</b>: {', '.join(v)}</li>" for k, v in ports.items())
    return (f"<!DOCTYPE html><html lang='pt-BR'><head><meta charset='utf-8'><title>Resultados anuais · {modo}</title>"
            f"<style>{css}</style></head><body><h1>Resultados por ano · comitê {modo}</h1>"
            f"<p class='meta'>Portfólios aleatórios (semente fixa):</p><ul class='meta'>{comp}</ul>{''.join(partes)}</body></html>")
