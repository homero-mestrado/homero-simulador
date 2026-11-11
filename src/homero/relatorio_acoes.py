"""Página de análise AÇÃO POR AÇÃO: escolhe a ação numa lista e vê só ela.

Para a ação escolhida, com todo o capital nela (ano a ano, como na carteira):
  1. as estratégias E1-E4 com o comitê, o Buy and Hold e o CDI (bruto, líquido, Sharpe, MDD, ordens);
  2. o gráfico do patrimônio (passe o mouse: valores do dia e fechamento);
  3. a faixa de votos dia a dia de cada modelo e a decisão do comitê;
  4. cada modelo sozinho: acerto, cobertura e o resultado da E1 usando só o voto dele;
  5. o retorno por ano.
Também grava resultados/acoes/<AÇÃO>.csv com tudo dia a dia (abre no Excel).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .carteira import Mercado, rodar_acao
from .graficos import GRAFICO_CSS, GRAFICO_JS, NOMES, dados_grafico
from .metricas import acerto_cobertura, resumo_retornos
from .sinais import CODIGO_VETO, comite_em_lote

_LETRA = {1: "A", 0: "E", -1: "B", CODIGO_VETO: "V"}


def _fmt(df: pd.DataFrame, dec=2) -> str:
    return df.to_html(float_format=lambda x: f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", "."),
                      border=0, classes="t", na_rep="–")


def _codigos(s: pd.Series) -> str:
    return "".join("." if pd.isna(v) else _LETRA.get(int(v), ".") for v in s.to_numpy())


def gerar(m: Mercado, grupos: dict, decisao: pd.DataFrame, paineis: dict, anos: list, cfg, cfg0,
          k_por_ano: dict, modo: str, simulados: list, saida: Path, link_principal: str) -> Path:
    pasta_csv = saida / "acoes"
    pasta_csv.mkdir(parents=True, exist_ok=True)
    dias = m.fechamento.index[m.fechamento.index.year.isin(anos)]
    teste = decisao.index.year >= min(anos)
    dec_mod = {mod: comite_em_lote({mod: p}, 0.9)[0] for mod, p in paineis.items()}
    acoes = {}
    lista = []
    for g, membros in grupos.items():
        for a in membros:
            f = m.fechamento.loc[dias, a] if a in m.fechamento else pd.Series(dtype=float)
            if f.notna().sum() == 0:
                continue
            lista.append({"acao": a, "grupo": g})
            acoes[a] = _uma_acao(a, g, m, decisao, paineis, dec_mod, anos, dias, teste, cfg, cfg0,
                                 k_por_ano, simulados, pasta_csv)
    html = PAGINA.replace("__CSS__", GRAFICO_CSS + CSS).replace("__JS__", GRAFICO_JS) \
        .replace("__LINK__", link_principal).replace("__MODO__", modo) \
        .replace("__LISTA__", json.dumps(lista, ensure_ascii=False)) \
        .replace("__DADOS__", json.dumps(acoes, ensure_ascii=False, separators=(",", ":"))) \
        .replace("__MODELOS__", json.dumps([mm + (" (simulado)" if mm in simulados else "") for mm in paineis],
                                           ensure_ascii=False))
    arq = saida / f"analise_por_acao_{modo}.html"
    arq.write_text(html, encoding="utf-8")
    return arq


def _uma_acao(a, g, m, decisao, paineis, dec_mod, anos, dias, teste, cfg, cfg0, k_por_ano, simulados, pasta_csv):
    # só os anos em que a ação negociou (uma ação que saiu da bolsa não aparece com anos só de CDI)
    f_all = m.fechamento.loc[dias, a]
    anos = [y for y in anos if f_all[f_all.index.year == y].notna().any()]
    dias = dias[dias.year.isin(anos)]
    teste = teste & m.fechamento.index.year.isin(anos)
    res, bruto = {}, {}
    for e in ("BH", "E1", "E2", "E3", "E4"):
        k = k_por_ano if e == "E4" else None
        res[e] = rodar_acao(a, anos, e, decisao, m, cfg, k)
        bruto[e] = rodar_acao(a, anos, e, decisao, m, cfg0, k)["retornos"]
    series = {e: res[e]["retornos"] for e in ("E1", "E2", "E3", "E4", "BH")}
    series["CDI"] = m.cdi.reindex(series["BH"].index)

    linhas = []
    for e, r in series.items():
        s = resumo_retornos(r, m.cdi)
        b = resumo_retornos(bruto[e], m.cdi) if e in bruto else s
        linhas.append({"estratégia": NOMES[e], "retorno bruto %": b["retorno_total_%"],
                       "retorno líquido %": s["retorno_total_%"], "Sharpe líquido": s["sharpe"],
                       "MDD %": s["mdd_%"], "ordens": res[e]["ordens"] if e in res else 0,
                       "dias posicionado %": 100 * res[e]["exposicao"] if e in res else 0})
    t_estr = pd.DataFrame(linhas).set_index("estratégia")

    fe_t = m.fechamento.loc[teste, [a]]
    mod_linhas = []
    for nome, dec in [("Comitê", decisao)] + [(mm + (" (simulado)" if mm in simulados else ""), dec_mod[mm])
                                              for mm in paineis]:
        ac = acerto_cobertura(dec.loc[teste, [a]], fe_t)
        e1 = rodar_acao(a, anos, "E1", dec, m, cfg)
        mod_linhas.append({"decisão por": nome, "acerto %": ac.get("acerto_%"), "cobertura %": ac.get("cobertura_%"),
                           "dias operados": ac.get("dias_operados"),
                           "E1 líquido %": resumo_retornos(e1["retornos"], m.cdi)["retorno_total_%"],
                           "E1 ordens": e1["ordens"]})
    t_mod = pd.DataFrame(mod_linhas).set_index("decisão por")

    por_ano = pd.DataFrame({NOMES[e]: r.groupby(r.index.year).apply(lambda x: 100 * ((1 + x).prod() - 1))
                            for e, r in series.items()})
    por_ano.index.name = "ano"

    fech = m.fechamento.loc[dias, a]
    dg = dados_grafico(series, f"{a}: patrimônio com todo o capital na ação, líquido de custos",
                       extra=("Fechamento ajustado (R$)", fech))
    votos = {mm: _codigos(paineis[mm].reindex(dias)[a]) if a in paineis[mm] else "." * len(dias) for mm in paineis}
    votos["Comitê"] = _codigos(decisao.reindex(dias)[a])

    # CSV dia a dia
    df = pd.DataFrame({"fechamento_ajustado": fech}, index=dias)
    for mm in paineis:
        df[f"voto_{mm}"] = paineis[mm].reindex(dias)[a] if a in paineis[mm] else np.nan
    df["decisao_comite"] = decisao.reindex(dias)[a].replace({CODIGO_VETO: "veto"})
    for e in ("E1", "E2", "E3", "E4", "BH"):
        df[f"patrimonio_{e}"] = res[e]["patrimonio"].reindex(dias)
    df.index.name = "data"
    df.to_csv(pasta_csv / f"{a}.csv", sep=";", decimal=",")

    neg = fech.dropna()
    info = (f"Grupo {g} · {len(neg)} pregões com negócio no período · "
            f"de {neg.index[0]:%d/%m/%Y} a {neg.index[-1]:%d/%m/%Y}")
    if neg.index[-1] < dias[-1] - pd.Timedelta(days=10):
        info += " · <b>saiu da bolsa</b>: do último pregão até o fim do ano o dinheiro fica no CDI"
    return {"info": info, "estr": _fmt(t_estr), "mod": _fmt(t_mod, 1), "ano": _fmt(por_ano),
            "graf": dg, "votos": votos}


CSS = """body{font-family:system-ui,Segoe UI,sans-serif;max-width:1050px;margin:24px auto;padding:0 16px;
color:#0b0b0b;background:#fcfcfb}h1{font-size:22px}h2{font-size:17px;margin-top:28px}
.t{border-collapse:collapse;font-size:13px;margin:8px 0}.t th,.t td{padding:5px 10px;border-bottom:1px solid #ecebe8;
text-align:right}.t th:first-child,.t td:first-child{text-align:left}.t thead th{color:#52514e;font-weight:600}
.meta{color:#52514e;font-size:13px}.barra{display:flex;gap:8px;align-items:center;flex-wrap:wrap;position:sticky;top:0;
background:#fcfcfb;padding:10px 0;border-bottom:1px solid #ecebe8;z-index:10}
.barra select{font-size:16px;padding:6px 10px;border-radius:8px;border:1px solid #c9c8c3;background:#fff}
.barra button{font-size:15px;padding:6px 12px;border-radius:8px;border:1px solid #c9c8c3;background:#fff;cursor:pointer}
.barra button:hover{background:#ecebe8}.info{font-size:14px;color:#3d4555;margin:10px 0}
.faixa{position:relative}.faixa svg{width:100%;height:auto;display:block}
.leg-v{display:flex;gap:16px;font-size:13px;color:#52514e;flex-wrap:wrap;margin:4px 0 0}
.leg-v i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px;vertical-align:-2px}
.faixa-tip{font-size:13px;color:#0b0b0b;min-height:20px;margin-top:4px}
"""

PAGINA = r"""<!doctype html><html lang="pt-br"><head><meta charset="utf-8"><title>Análise por ação — __MODO__</title>
<style>__CSS__</style></head><body>
<h1>Análise por ação</h1>
<p class="meta"><a href="__LINK__">← voltar ao relatório da carteira</a> · modelos: <span id="mods"></span>.
Cada ação é simulada sozinha, com todo o capital, ano a ano (mesmas regras da carteira: abertura do pregão seguinte, custo por ordem, caixa no CDI).</p>
<div class="barra"><button id="ant" title="ação anterior">◀</button><select id="sel"></select>
<button id="prox" title="próxima ação">▶</button></div>
<div class="info" id="info"></div>
<h2>1. Estratégias com o comitê</h2><div id="estr"></div>
<div class="graf" id="graf"></div>
<h2>2. Votos dia a dia</h2>
<p class="meta">Cada coluna fina é um dia; passe o mouse para ver os votos do dia. O voto do dia t vale para o pregão t+1.</p>
<div class="faixa"><svg id="faixa" viewBox="0 0 1000 150"></svg></div>
<div class="faixa-tip" id="ftip">&nbsp;</div>
<div class="leg-v"><span><i style="background:#2a78d6"></i>alta</span><span><i style="background:#eb6834"></i>baixa</span>
<span><i style="background:#b9b7b0"></i>estável</span><span><i style="background:#3d4555"></i>veto (comitê)</span>
<span><i style="background:#fff;border:1px solid #d9d8d3"></i>sem voto</span></div>
<h2>3. Cada modelo sozinho nesta ação</h2><div id="mod"></div>
<p class="meta">Acerto só nos dias em que a decisão operou. “E1 líquido” = a estratégia Estrita usando só aquela decisão.</p>
<h2>4. Retorno líquido por ano (%)</h2><div id="ano"></div>
<p class="meta">Os dados dia a dia desta ação estão em resultados/acoes/<span id="arq"></span>.csv (abre no Excel).</p>
<script>__JS__</script>
<script>
const LISTA = __LISTA__, DADOS = __DADOS__, MODELOS = __MODELOS__;
document.getElementById('mods').textContent = MODELOS.join(', ');
const sel = document.getElementById('sel');
let grupo = null, og = null;
LISTA.forEach(x => { if (x.grupo !== grupo){ grupo = x.grupo; og = document.createElement('optgroup'); og.label = grupo; sel.appendChild(og); }
  const o = document.createElement('option'); o.value = x.acao; o.textContent = x.acao; og.appendChild(o); });
const COR = {A: '#2a78d6', B: '#eb6834', E: '#b9b7b0', V: '#3d4555', '.': '#ffffff'};
const NOME = {A: 'alta', B: 'baixa', E: 'estável', V: 'veto', '.': 'sem voto'};
function faixa(d){
  const svg = document.getElementById('faixa'), NS = 'http://www.w3.org/2000/svg';
  svg.replaceChildren();
  const linhas = Object.keys(d.votos), W = 1000, ml = 56, mr = 120, alt = 26, gap = 8, top0 = 6;
  svg.setAttribute('viewBox', `0 0 ${W} ${top0 + linhas.length * (alt + gap) + 4}`);
  const n = d.graf.datas.length, larg = (W - ml - mr) / Math.max(1, n - 1);
  const X = i => ml + i * larg;
  linhas.forEach((nome, k) => {
    const y = top0 + k * (alt + gap), s = d.votos[nome];
    const t = document.createElementNS(NS, 'text');
    t.setAttribute('x', ml - 8); t.setAttribute('y', y + alt / 2 + 4); t.setAttribute('text-anchor', 'end');
    t.setAttribute('font-size', 12); t.setAttribute('fill', '#3d4555'); t.textContent = nome.replace(' (simulado)', '*');
    svg.appendChild(t);
    let ini = 0;
    for (let i = 1; i <= n; i++){
      if (i === n || s[i] !== s[ini]){
        if (s[ini] !== '.'){
          const r = document.createElementNS(NS, 'rect');
          r.setAttribute('x', X(ini) - larg / 2); r.setAttribute('y', y); r.setAttribute('width', (i - ini) * larg);
          r.setAttribute('height', alt); r.setAttribute('fill', COR[s[ini]]); svg.appendChild(r);
        }
        ini = i;
      }
    }
    const b = document.createElementNS(NS, 'rect');
    b.setAttribute('x', ml - larg / 2); b.setAttribute('y', y); b.setAttribute('width', W - ml - mr + larg);
    b.setAttribute('height', alt); b.setAttribute('fill', 'none'); b.setAttribute('stroke', '#d9d8d3'); svg.appendChild(b);
  });
  const cursor = document.createElementNS(NS, 'line');
  cursor.setAttribute('stroke', '#0b0b0b'); cursor.setAttribute('stroke-width', 1); cursor.setAttribute('y1', 0);
  cursor.setAttribute('y2', 1000); cursor.style.display = 'none'; svg.appendChild(cursor);
  const tip = document.getElementById('ftip');
  svg.onmousemove = ev => {
    const r = svg.getBoundingClientRect(), x = (ev.clientX - r.left) * W / r.width;
    const i = Math.round((x - ml) / larg);
    if (i < 0 || i >= n){ tip.innerHTML = '&nbsp;'; cursor.style.display = 'none'; return; }
    cursor.setAttribute('x1', X(i)); cursor.setAttribute('x2', X(i)); cursor.style.display = '';
    const dt = d.graf.datas[i];
    tip.innerHTML = `<b>${dt.slice(8)}/${dt.slice(5, 7)}/${dt.slice(0, 4)}</b> · ` +
      linhas.map(nm => `${nm}: <b style="color:${d.votos[nm][i] === '.' ? '#9a9893' : COR[d.votos[nm][i]]}">${NOME[d.votos[nm][i]]}</b>`).join(' · ');
  };
  svg.onmouseleave = () => { tip.innerHTML = '&nbsp;'; cursor.style.display = 'none'; };
}
function mostrar(a){
  const d = DADOS[a];
  sel.value = a;
  document.getElementById('info').innerHTML = d.info;
  document.getElementById('estr').innerHTML = d.estr;
  document.getElementById('mod').innerHTML = d.mod;
  document.getElementById('ano').innerHTML = d.ano;
  document.getElementById('arq').textContent = a;
  criarGrafico(document.getElementById('graf'), d.graf);
  faixa(d);
  try { history.replaceState(null, '', '#' + a); } catch (e) {}
}
sel.onchange = () => mostrar(sel.value);
const passo = k => { const i = LISTA.findIndex(x => x.acao === sel.value); mostrar(LISTA[(i + k + LISTA.length) % LISTA.length].acao); };
document.getElementById('ant').onclick = () => passo(-1);
document.getElementById('prox').onclick = () => passo(1);
const h = decodeURIComponent(location.hash.slice(1));
mostrar(DADOS[h] ? h : LISTA[0].acao);
</script></body></html>"""
