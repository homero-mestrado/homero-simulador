"""Interface web para o grupo explorar os resultados já calculados (uma página HTML, sem servidor).

Cada simulação grava resultados/interface/dados_<modo>.json; `montar()` junta todos os JSON numa única
página resultados/interface/index.html, que abre em qualquer navegador (inclusive sem internet) e pode
ser publicada como link. Para incluir uma variante nova, basta rodar a simulação dela e montar de novo.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .graficos import CORES, GRAFICO_CSS, GRAFICO_JS, NOMES

ESTRATEGIAS = ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "BH")


def _r(x, d=2):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


H1_COLS = ["dias-ação", "acerto comitê %", "acerto do outro %", "só comitê acerta (b)", "só o outro acerta (c)",
           "p McNemar", "diferença (p.p.)", "IC95% inf", "IC95% sup", "p bootstrap por dia"]


def exportar(pasta: Path, modo: str, rotulo: str, descricao: str, R: pd.DataFrame, C: pd.DataFrame, ports: dict,
             S: dict, cdi: pd.Series, anos: list, resumo_modelos: dict, controles: pd.DataFrame | None = None,
             custo_alt: dict | None = None, h2: dict | None = None, h1: pd.DataFrame | None = None,
             sens: pd.DataFrame | None = None, h2b: dict | None = None, ingenua: pd.DataFrame | None = None) -> Path:
    """Grava os dados de uma simulação (uma variante) para a interface."""
    semanas = None
    alvos = {}
    cdi_dia = cdi.reindex(next(iter(next(iter(S.values())).values())).index).fillna(0.0)
    cdi_pat = 100 * (1 + cdi_dia).cumprod()
    for nome, por_e in S.items():
        if nome.startswith("__bruto__"):
            continue
        df = pd.DataFrame(por_e)
        df["CDI"] = cdi_pat
        w = df.resample("W-FRI").last().dropna(how="all")
        if semanas is None:
            semanas = [d.strftime("%Y-%m-%d") for d in w.index]
        r = R[R.alvo == nome]
        c = C[C.alvo == nome]
        tipo = r.tipo.iloc[0]
        alvos[nome] = {
            "tipo": tipo,
            "acoes": ports.get(nome, []),
            "serie": {k: [_r(v) for v in w[k].to_numpy()] for k in list(por_e) + ["CDI"]},
            "serie_b": ({k: [_r(x) for x in v.resample("W-FRI").last().reindex(w.index).to_numpy()]
                         for k, v in S["__bruto__" + nome].items()} if ("__bruto__" + nome) in S else {}),
            "anual": {e: {str(a): [_r(l), _r(b)] for a, l, b in r[r.estrategia == e][["ano", "liquido_%", "bruto_%"]].itertuples(index=False)}
                      for e in ESTRATEGIAS},
            "custos": {e: {str(a): [int(o), _r(cr, 0), _r(cp, 3)] for a, o, cr, cp in
                           c[c.estrategia == e][["ano", "ordens", "custo_R$", "custo_%_patrimonio"]].itertuples(index=False)}
                       for e in ESTRATEGIAS},
        }
    cdi_anual = cdi.groupby(cdi.index.year).apply(lambda x: 100 * ((1 + x).prod() - 1))
    dados = {"modo": modo, "rotulo": rotulo, "descricao": descricao, "gerado": datetime.now().strftime("%d/%m/%Y %H:%M"),
             "anos": [str(a) for a in anos], "semanas": semanas, "portfolios": ports,
             "cdi": {str(a): _r(cdi_anual.get(a)) for a in anos}, "modelos": resumo_modelos, "alvos": alvos,
             "controles": ([[i] + [_r(x, 1) for x in row] for i, row in controles.iterrows()] if controles is not None else []),
             "custo_alt": {k: _r(v) for k, v in (custo_alt or {}).items()},
             "h2": {c: {e: [_r(r["sharpe_estrategia"], 3), _r(r["sharpe_bh"], 3), _r(r["diferenca"], 3), _r(r["ep"], 3),
                            _r(r["p_unilateral"], 4), _r(r["p Holm (10 estratégias)"], 4)] for e, r in t.iterrows()}
                    for c, t in (h2 or {}).items()},
             "h2b": {c: {e: _r(t.loc[e, "p boot (bloco 10)"], 4) for e in t.index} for c, t in (h2b or {}).items()},
             "h1": ([[i, row["tipo"]] + [_r(row[c], 4) for c in H1_COLS] for i, row in h1.iterrows()] if h1 is not None else []),
             "pt": ({k: _r(v, 4) for k, v in h1.attrs.get("pt", {}).items()} if h1 is not None else {}),
             "pt_dias": ({k: _r(v, 5) for k, v in h1.attrs.get("pt_dias", {}).items()} if h1 is not None else {}),
             "acertos": ([[i] + [_r(x, 4) for x in row] for i, row in h1.attrs["acertos"].iterrows()]
                         if h1 is not None and "acertos" in h1.attrs else []),
             "ingenua": ([[i] + [_r(x, 4) for x in row] for i, row in ingenua.iterrows()] if ingenua is not None else []),
             "sens": ({"cenarios": list(dict.fromkeys(c for c, _ in sens.columns)),
                       "linhas": [[i] + [_r(x, 2) for x in row] for i, row in sens.iterrows()]} if sens is not None else {})}
    pasta.mkdir(parents=True, exist_ok=True)
    arq = pasta / f"dados_{modo}.json"
    arq.write_text(json.dumps(dados, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return arq


def montar(pasta: Path) -> Path:
    """Junta todos os dados_*.json da pasta numa página index.html autossuficiente."""
    # a variante com faixa de ±0,5% foi descartada (07/12/2026: as técnicas não podem ser alteradas)
    variantes = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(pasta.glob("dados_*.json"))
                 if "faixa" not in f.name]
    meta = {"nomes": NOMES, "cores": CORES}  # E6-E10: seguram no veto
    html = PAGINA.replace("/*CSS_GRAFICO*/", GRAFICO_CSS).replace("/*JS_GRAFICO*/", GRAFICO_JS)
    html = html.replace("/*DADOS*/", "const VARIANTES = " + json.dumps(variantes, ensure_ascii=False, separators=(",", ":"))
                        + ";\nconst META = " + json.dumps(meta, ensure_ascii=False) + ";")
    arq = pasta / "index.html"
    arq.write_text(html, encoding="utf-8")
    return arq


PAGINA = r"""<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Simulador Homero · resultados</title>
<meta name="claude:search" content="Painel interativo de resultados de um simulador de estratégias de investimento em ações da B3, de 2019 a 2024. Escolha a variante, a carteira, um portfólio aleatório ou uma ação e a estratégia, e veja o gráfico do patrimônio, o retorno de cada ano, os custos descontados, o ranking das ações e o desempenho dos modelos de previsão. Parecido com um relatório de backtest.">
<style>
:root{--tx:#0b0b0b;--tx2:#52514e;--tx3:#7a7975;--bd:#ecebe8;--bg:#fcfcfb;--cd:#ffffff;--ac:#2a78d6;--neg:#b3261e}
*{box-sizing:border-box}body{font-family:system-ui,"Segoe UI",sans-serif;margin:0;color:var(--tx);background:var(--bg)}
header{padding:20px 28px 8px;max-width:1240px;margin:0 auto}h1{font-size:21px;margin:0 0 4px}
.sub{color:var(--tx2);font-size:13px;margin:0}
main{max-width:1240px;margin:0 auto;padding:0 28px 40px}
.filtros{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end;padding:14px 0;border-bottom:1px solid var(--bd);
 position:sticky;top:0;background:var(--bg);z-index:10}
.filtros label{display:flex;flex-direction:column;font-size:11.5px;color:var(--tx2);gap:4px;font-weight:600;
 text-transform:uppercase;letter-spacing:.03em}
select{font:inherit;font-size:14px;padding:6px 8px;border:1px solid #d6d5d1;border-radius:6px;background:#fff;min-width:150px}
.seg{display:inline-flex;border:1px solid #d6d5d1;border-radius:6px;overflow:hidden}
.seg button{font:inherit;font-size:13px;border:0;background:#fff;padding:6px 11px;cursor:pointer;color:var(--tx2)}
.seg button+button{border-left:1px solid #d6d5d1}.seg button.on{background:var(--tx);color:#fff}
.desc{font-size:12.5px;color:var(--tx2);margin:10px 0 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:18px 0}
.kpi{background:var(--cd);border:1px solid var(--bd);border-radius:10px;padding:12px 14px}
.kpi .r{font-size:11.5px;color:var(--tx2);text-transform:uppercase;letter-spacing:.03em;font-weight:600}
.kpi .v{font-size:24px;font-weight:650;margin-top:4px;font-variant-numeric:tabular-nums}
.kpi .n{font-size:12px;color:var(--tx3);margin-top:2px}
.card{background:var(--cd);border:1px solid var(--bd);border-radius:10px;padding:14px 16px;margin:14px 0}
.card h2{font-size:15px;margin:0 0 6px}.card .meta{color:var(--tx2);font-size:12.5px;margin:2px 0 8px}
table{border-collapse:collapse;font-size:12.8px;font-variant-numeric:tabular-nums;width:100%}
th,td{padding:5px 9px;border-bottom:1px solid var(--bd);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}thead th{color:var(--tx2);font-weight:600;font-size:12px}
td.s{background:#f4f3ef;font-weight:650}td.neg{color:var(--neg)}tr.cdi td{color:var(--tx2);font-style:italic}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px;vertical-align:baseline}
.comp{font-size:12.5px;color:var(--tx2)}.chips span{display:inline-block;border:1px solid var(--bd);border-radius:20px;
 padding:2px 9px;margin:2px 3px 2px 0;font-size:12px;background:#fff;cursor:pointer}.chips span:hover{border-color:var(--ac)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:900px){.grid2{grid-template-columns:1fr}}
.rank td:first-child{cursor:pointer;color:var(--ac)}.rank td:first-child:hover{text-decoration:underline}
.scroll{max-height:420px;overflow:auto}
footer{color:var(--tx3);font-size:12px;max-width:1240px;margin:0 auto;padding:0 28px 30px}
/*CSS_GRAFICO*/
</style></head><body>
<header><h1>Simulador Homero · comitê de previsores na B3</h1>
<p class="sub">Mestrado PPGMC/UESC · resultados já calculados, 2019–2024 · com ou sem custos (botão "Custos") · sem venda na virada do ano · <a href="#metodologia">como foi feito</a></p></header>
<main>
<div class="filtros">
 <label>Variante<select id="fVar"></select></label>
 <label>O que analisar<select id="fTipo"><option value="carteira">Carteira total</option><option value="portfolio">Portfólios aleatórios</option><option value="acao">Ação</option></select></label>
 <label id="lAlvo">Qual<select id="fAlvo"></select></label>
 <label>Estratégia em destaque<select id="fEst"></select></label>
 <label>Custos<span class="seg" id="fBase"><button data-v="0" class="on">Com custos (líquido)</button><button data-v="1">Sem custos (bruto)</button></span></label>
</div>
<p class="desc" id="desc"></p>
<div id="comp" class="comp"></div>
<div class="kpis" id="kpis"></div>
<div class="card"><div id="graf"></div></div>
<div class="card"><h2>Retorno por ano (%)</h2><p class="meta" id="mAnual"></p><div id="tAnual"></div></div>
<div class="card"><h2>Custos descontados</h2><p class="meta">0,08% por ordem sobre o valor negociado (emolumentos 0,03% + slippage 0,05%), capital inicial de R$ 1.000.000. A coluna "perda" é a diferença entre o retorno bruto e o líquido no período.</p><div id="tCustos"></div><div class="grid2" style="margin-top:10px"><div><p class="meta"><b>Custo por ano (R$)</b></p><div id="tCustoAno"></div></div><div><p class="meta"><b>Ordens por ano</b></p><div id="tOrdAno"></div></div></div></div>
<div class="card"><h2>Controles: o comitê agrega valor? (carteira total)</h2><p class="meta"><b>Veto aleatório</b>: o mesmo comitê, mas os dias vetados são sorteados na mesma proporção de cada ação. "Sorteios iguais ou melhores" perto de 0% indica que o filtro de entropia escolhe os dias melhor que o acaso; perto de 50%, que não agrega nada. <b>Exposição equivalente</b>: carteira sem sinal com a mesma fração média investida em ações (o resto no CDI). <b>Custo de 0,03%</b>: corretora sem corretagem e ordem no leilão de abertura (só as tarifas da B3).</p><div style="overflow-x:auto"><div id="tCtrl"></div></div></div>
<div class="card"><h2>Sensibilidade: custos e momento da execução (carteira total)</h2><p class="meta">Retorno acumulado 2019–2024 e Sharpe (excesso sobre o CDI) em cada cenário. Base = 0,08% por ordem e execução na abertura do pregão seguinte. "Mesmo fechamento" usa o preço do próprio dia do sinal: limite otimista, não realizável.</p><div style="overflow-x:auto"><div id="tSens"></div></div></div>
<div class="card"><h2>Testes estatísticos (carteira total)</h2><p class="meta"><b>H2, hipótese principal</b>: o Sharpe líquido da estratégia supera o do Buy and Hold? Ledoit e Wolf (2008): diferença de Sharpe (excesso sobre o CDI, anualizado) com erro-padrão HAC. p unilateral (método delta com HAC), p por <i>bootstrap</i> estudentizado em blocos de 10 pregões (versão recomendada pelos autores) e p corrigido por Holm para as 10 estratégias (E5 a E10 foram criadas depois dos primeiros resultados). A hipótese do projeto é a linha da E1, avaliada sozinha.</p><div style="overflow-x:auto"><div id="tH2"></div></div><p class="meta" style="margin-top:12px"><b>H1</b>: o comitê acerta a direção mais que cada técnica sozinha e que preditores ingênuos (sem modelo)? Só nos dias em que o comitê operou. "p McNemar" supõe dias-ação independentes e é otimista; "p por dia" reamostra blocos de 10 pregões com todas as ações de cada dia juntas e não supõe independência.</p><div style="overflow-x:auto"><div id="tH1"></div></div><p class="meta" id="mPT"></p><p class="meta" style="margin-top:12px"><b>Acerto de cada fonte sozinha</b>, em todos os dias em que votou. Ingênuos: <b>sempre alta</b>; <b>persistência</b> (repete a direção do dia); <b>maioria 12 meses</b> (direção mais frequente nos últimos 252 pregões). "Acima do acaso" = acerto − acerto esperado se previsão e realização fossem independentes (Pesaran-Timmermann), com p por dia.</p><div style="overflow-x:auto"><div id="tAc"></div></div><p class="meta" style="margin-top:12px"><b>A E1 com sinais ingênuos</b> no lugar do comitê (mesmos custos e execução). p: o Sharpe líquido da E1 do comitê é maior que o da linha?</p><div style="overflow-x:auto"><div id="tIng"></div></div></div>
<div class="card"><h2>Ranking das ações</h2><p class="meta" id="mRank"></p><div class="scroll"><div id="tRank"></div></div></div>
<div class="card"><h2>Os modelos nesta variante</h2><div id="tMod"></div></div>
<div class="card" id="metodologia"><h2>Como foi feito</h2>
<p class="meta"><b>Pergunta de pesquisa.</b> Um comitê de quatro técnicas de previsão, com filtro de entropia de Shannon, supera o Buy and Hold em retorno ajustado ao risco, líquido dos custos da B3?</p>
<p class="meta"><b>Universo e período.</b> 47 ações de cinco índices setoriais da B3 (IEE, IFNC, IMOB, ICON e INDX), da lista de Queiroz e Torres (2024); a lista de referência tem 50, e PETR4, VALE3 e CSAN3 ainda não entraram. Teste fora da amostra de 2019 a 2024; 2018 só calibra o k da E4. Preços do COTAHIST (B3), abertura e fechamento ajustados por desdobramentos, bonificações e cisões; <b>sem dividendos</b> (retorno de preço). CDI diário do Banco Central (SGS 12).</p>
<p class="meta"><b>Técnicas (votos usados como saem dos códigos do grupo).</b> <b>ARIMA</b>: versão automática do grupo; a ordem (p, d, q) é escolhida em 12 meses de treino antes de cada trimestre e o modelo prevê um passo à frente reajustado a cada dia; voto = direção entre a previsão de amanhã e a de hoje (regra do código do grupo). <b>CMTD1 e CMTD2</b>: cadeias de Markov de 1ª e 2ª ordem (três estados, 2ª ordem pelo modelo de Ching com pesos λ por simplex), reproduzidas em Python a partir do código PHP do grupo, janela deslizante de 12 meses. <b>LSTM</b>: código do grupo (lstm_meses.py), treino de 12 meses, retreino a cada 30 pregões, look_back 5; como o rótulo do código prevê o movimento de t+1 para t+2, o voto emitido em t entra no comitê em t+1.</p>
<p class="meta"><b>Comitê.</b> Entropia H = −Σ p·log₂ p dos quatro votos. Se H > 0,9, veto (fica no CDI); senão, vale a direção com 3 ou 4 votos. Empate 2 × 2 ou votos dispersos = veto.</p>
<p class="meta"><b>Execução e carteira.</b> Decisão no fechamento, ordem na abertura do pregão seguinte, custo de 0,08% por ordem (tarifas da B3 0,03% + slippage 0,05%). Cinco grupos com o mesmo capital, partes iguais dentro do grupo, cada ação comprada ou no CDI. Nada é vendido na virada do ano. Ação que sai da bolsa é vendida no último fechamento; o dinheiro rende CDI até 31/12 e é repartido entre as ações restantes do grupo.</p>
<div style="overflow-x:auto"><table><thead><tr><th>Estratégia</th><th>Alta</th><th>Estável</th><th>Baixa</th><th>Veto</th><th>Origem</th></tr></thead><tbody>
<tr><td>E1 · Estrita</td><td>compra (se fora)</td><td>nada</td><td>vende</td><td>vende</td><td>projeto original</td></tr>
<tr><td>E2 · Restrição de caixa (50%)</td><td>compra 50% da fatia (se fora)</td><td>nada</td><td>vende</td><td>vende</td><td>redefinida após os primeiros resultados</td></tr>
<tr><td>E3 · Ampliada (venda confirmada)</td><td>compra (se fora)</td><td>compra (se fora)</td><td>vende após 2 dias seguidos de baixa ou veto</td><td>idem</td><td>redefinida após os primeiros resultados</td></tr>
<tr><td>E4 · Realização de lucro</td><td>compra (se fora)</td><td>compra (se fora)</td><td>vende</td><td>vende; também alvo e stop de k·σ₂₀ (k por Walk-Forward)</td><td>projeto original</td></tr>
<tr><td>E5 · Proporcional à concordância</td><td>4 de 4 votos: 100% da fatia; 3 de 4: 50%</td><td>nada</td><td>vende</td><td>vende</td><td>acrescentada após os primeiros resultados</td></tr>
<tr><td>E6 a E10</td><td colspan="3">as mesmas regras de E1, E5, E2, E3 e E4, respectivamente</td><td><b>segura a posição</b></td><td>acrescentadas após os primeiros resultados</td></tr>
<tr><td>Buy and Hold</td><td colspan="4">compra tudo no início de 2019 (abertura do 2º pregão) e mantém até o fim de 2024</td><td>referência</td></tr>
</tbody></table></div>
<p class="meta" style="margin-top:10px"><b>Limitações a considerar.</b> (1) Sem dividendos: o Buy and Hold e as estratégias ficam em desvantagem frente ao CDI. (2) Oito das dez "saídas da bolsa" foram, na verdade, troca de código ou incorporação (BTOW3, LAME3, LAME4, IGTA3, CESP6, SULA11, BRML3 e TRPL4 seguiram como outra ação); o simulador as trata como saída. (3) As regras de E2 e E3 e as estratégias E5 a E10 foram definidas depois de ver os primeiros resultados; por isso os testes usam correção para várias comparações. (4) Um único período (2019–2024, com pandemia e Selic alta). (5) Imposto de renda não modelado.</p></div>
</main>
<footer id="rod"></footer>
<script>
/*DADOS*/
/*JS_GRAFICO*/
const $ = id => document.getElementById(id);
const E = ["E1","E2","E3","E4","E5","E6","E7","E8","E9","E10","BH"];
const st = {v:0, tipo:"carteira", alvo:null, e:"E1", base:0};
const fmt = (x, d=2) => x == null ? "–" : x.toLocaleString("pt-BR", {minimumFractionDigits:d, maximumFractionDigits:d});
const cls = x => x != null && x < 0 ? "neg" : "";
const V = () => VARIANTES[st.v];
function alvosDoTipo(t){ return Object.keys(V().alvos).filter(k => V().alvos[k].tipo === t).sort(); }
function init(){
  $("fVar").innerHTML = VARIANTES.map((v,i) => `<option value="${i}">${v.rotulo}</option>`).join("");
  if (VARIANTES.length < 2) $("fVar").closest("label").style.display = "none";
  $("fEst").innerHTML = E.map(e => `<option value="${e}">${META.nomes[e]}</option>`).join("");
  $("fVar").onchange = e => { st.v = +e.target.value; preencherAlvo(); desenhar(); };
  $("fTipo").onchange = e => { st.tipo = e.target.value; preencherAlvo(); desenhar(); };
  $("fAlvo").onchange = e => { st.alvo = e.target.value; desenhar(); };
  $("fEst").onchange = e => { st.e = e.target.value; desenhar(); };
  $("fBase").querySelectorAll("button").forEach(b => b.onclick = () => {
    st.base = +b.dataset.v; $("fBase").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b)); desenhar(); });
  preencherAlvo(); desenhar();
}
function preencherAlvo(){
  const l = alvosDoTipo(st.tipo);
  $("fAlvo").innerHTML = l.map(a => `<option>${a}</option>`).join("");
  if (!l.includes(st.alvo)) st.alvo = l[0];
  $("fAlvo").value = st.alvo; $("lAlvo").style.display = st.tipo === "carteira" ? "none" : "";
}
function irPara(tipo, alvo){ st.tipo = tipo; $("fTipo").value = tipo; st.alvo = alvo; preencherAlvo(); desenhar(); window.scrollTo({top:0, behavior:"smooth"}); }
function tabela(cab, linhas){ return `<table><thead><tr>${cab.map(c=>`<th>${c}</th>`).join("")}</tr></thead><tbody>${linhas.join("")}</tbody></table>`; }
function desenhar(){
  const v = V(), A = v.alvos[st.alvo], anos = v.anos, b = st.base;
  $("desc").textContent = v.descricao + " · gerado em " + v.gerado;
  $("comp").innerHTML = A.acoes.length ? `<p class="chips">Ações sorteadas: ${A.acoes.map(a=>`<span onclick="irPara('acao','${a}')">${a}</span>`).join("")}</p>` : "";
  // KPIs
  const an = A.anual[st.e], cu = A.custos[st.e].Total, bh = A.anual.BH;
  const cdiAc = anos.reduce((f,a)=>f*(1+v.cdi[a]/100),1)*100-100;
  $("kpis").innerHTML = [
    ["Retorno " + (b ? "bruto" : "líquido") + " · " + st.e, fmt(an.Acumulado[b]) + "%", "anualizado " + fmt(an.Anualizado[b]) + "% a.a."],
    ["Buy and Hold", fmt(bh.Acumulado[b]) + "%", "anualizado " + fmt(bh.Anualizado[b]) + "% a.a."],
    ["CDI no período", fmt(cdiAc) + "%", "referência sem risco"],
    ["Custos pagos · " + st.e, "R$ " + fmt(cu[1], 0), fmt(cu[2]) + "% do capital inicial"],
    ["Ordens · " + st.e, fmt(cu[0], 0), "compra ou venda executada"],
    ["Perda para os custos", fmt(an.Acumulado[1] - an.Acumulado[0]) + " p.p.", "bruto " + fmt(an.Acumulado[1]) + "% → líquido " + fmt(an.Acumulado[0]) + "%"],
  ].map(k => `<div class="kpi"><div class="r">${k[0]}</div><div class="v">${k[1]}</div><div class="n">${k[2]}</div></div>`).join("");
  // gráfico
  const ids = E.concat(["CDI"]);
  const SR = (b && A.serie_b && Object.keys(A.serie_b).length) ? Object.assign({CDI: A.serie.CDI}, A.serie_b) : A.serie;
  criarGrafico($("graf"), {titulo: `Patrimônio ${b ? "bruto, sem custos" : "líquido de custos"} (base 100) · ${st.alvo}`, datas: v.semanas,
    series: ids.filter(k => SR[k]).map(k => ({id:k, nome:META.nomes[k]||k, cor:META.cores[k]||"#52514e",
      traco: k==="CDI" ? "6 4" : (["E6","E7","E8","E9","E10"].includes(k) ? "8 3" : ""), larg: k===st.e ? 2.8 : (k==="BH" ? 2.2 : 1.4), v: SR[k]})),
    nota: "Linha mais grossa: a estratégia em destaque. Pontos semanais (sexta-feira)."});
  // anual
  $("mAnual").textContent = (b ? "Bruto (sem custos)" : "Líquido de custos") + ". Patrimônio em 31/12 contra o de 31/12 do ano anterior; acumulado = todo o período; anualizado = média geométrica por ano.";
  const cab = ["estratégia"].concat(anos, ["Acumulado","Anualizado"]);
  const lin = E.map(e => `<tr><td><span class="dot" style="background:${META.cores[e]}"></span>${META.nomes[e]}</td>` +
    anos.concat(["Acumulado","Anualizado"]).map((a,i) => { const x = A.anual[e][a] ? A.anual[e][a][b] : null;
      return `<td class="${cls(x)} ${i>=anos.length?"s":""}">${fmt(x)}</td>`; }).join("") + "</tr>");
  const cdiL = `<tr class="cdi"><td>CDI</td>${anos.map(a=>`<td>${fmt(v.cdi[a])}</td>`).join("")}<td class="s">${fmt(cdiAc)}</td><td class="s">${fmt((Math.pow(1+cdiAc/100,1/anos.length)-1)*100)}</td></tr>`;
  $("tAnual").innerHTML = tabela(cab, lin.concat([cdiL]));
  // custos
  $("tCustos").innerHTML = tabela(["estratégia","ordens","custo total (R$)","% do capital inicial","bruto %","líquido %","perda (p.p.)"],
    E.map(e => { const c = A.custos[e].Total, a = A.anual[e].Acumulado;
      return `<tr><td><span class="dot" style="background:${META.cores[e]}"></span>${META.nomes[e]}</td><td>${fmt(c[0],0)}</td><td>${fmt(c[1],0)}</td><td>${fmt(c[2])}</td><td class="${cls(a[1])}">${fmt(a[1])}</td><td class="${cls(a[0])}">${fmt(a[0])}</td><td class="s">${fmt(a[1]-a[0])}</td></tr>`; }));
  $("tCustoAno").innerHTML = tabela(["estratégia"].concat(anos), E.map(e => `<tr><td>${e}</td>${anos.map(a=>`<td>${fmt(A.custos[e][a][1],0)}</td>`).join("")}</tr>`));
  $("tOrdAno").innerHTML = tabela(["estratégia"].concat(anos), E.map(e => `<tr><td>${e}</td>${anos.map(a=>`<td>${fmt(A.custos[e][a][0],0)}</td>`).join("")}</tr>`));
  // ranking
  const acoes = alvosDoTipo("acao").map(a => ({a, x: v.alvos[a].anual[st.e].Acumulado[b], bh: v.alvos[a].anual.BH.Acumulado[b],
    c: v.alvos[a].custos[st.e].Total[0]})).sort((p,q) => q.x - p.x);
  $("mRank").textContent = `Cada ação sozinha, todo o capital nela, estratégia ${META.nomes[st.e]} (${b ? "bruto" : "líquido"}). Clique numa ação para abri-la.`;
  $("tRank").innerHTML = `<table class="rank"><thead><tr><th>ação</th><th>${st.e} acumulado %</th><th>Buy and Hold %</th><th>diferença (p.p.)</th><th>ordens</th></tr></thead><tbody>` +
    acoes.map(r => `<tr><td onclick="irPara('acao','${r.a}')">${r.a}</td><td class="${cls(r.x)}">${fmt(r.x)}</td><td class="${cls(r.bh)}">${fmt(r.bh)}</td><td class="${cls(r.x-r.bh)}">${fmt(r.x-r.bh)}</td><td>${fmt(r.c,0)}</td></tr>`).join("") + "</tbody></table>";
  // controles
  if (v.controles && v.controles.length) {
    $("tCtrl").innerHTML = tabela(["estratégia","líquido real %","com custo de 0,03% %","veto aleatório: média %","faixa 5%–95%","sorteios iguais ou melhores","fração investida %","exposição equivalente %","real − exposição (p.p.)"],
      v.controles.map(r => { const k = E.find(e => META.nomes[e] === r[0]); const ca = k && v.custo_alt ? v.custo_alt[k] : null;
        return `<tr><td>${r[0]}</td><td class="${cls(r[1])}">${fmt(r[1],1)}</td><td>${fmt(ca,1)}</td><td>${fmt(r[2],1)}</td><td>${fmt(r[3],1)} a ${fmt(r[4],1)}</td><td class="s">${fmt(r[5],0)}%</td><td>${fmt(r[6],1)}</td><td>${fmt(r[7],1)}</td><td class="${cls(r[8])} s">${fmt(r[8],1)}</td></tr>`; }));
  } else { $("tCtrl").innerHTML = "<p class='meta'>Sem controles nesta variante.</p>"; }
  // sensibilidade
  if (v.sens && v.sens.cenarios) {
    const cs = v.sens.cenarios;
    $("tSens").innerHTML = `<table><thead><tr><th rowspan="2">estratégia</th>${cs.map(c => `<th colspan="2" style="text-align:center">${c}</th>`).join("")}</tr><tr>${cs.map(() => "<th>retorno %</th><th>Sharpe</th>").join("")}</tr></thead><tbody>` +
      v.sens.linhas.map(r => `<tr><td>${r[0]}</td>${r.slice(1).map((x,i) => `<td class="${cls(x)}${i % 2 ? "" : ""}">${fmt(x,2)}</td>`).join("")}</tr>`).join("") + "</tbody></table>";
  }
  // testes
  if (v.h2 && Object.keys(v.h2).length) {
    const cs = Object.keys(v.h2);
    const pv = x => x == null ? "–" : (x < 0.0001 ? "< 0,0001" : fmt(x,4));
    $("tH2").innerHTML = tabela(["estratégia"].concat(cs.flatMap(c => [`Sharpe (custo ${c})`, "Buy and Hold", "diferença", "p", "p bootstrap", "p Holm"])),
      E.filter(e => e !== "BH").map(e => `<tr><td>${META.nomes[e]}</td>` + cs.map(c => { const r = v.h2[c][e] || [];
        const pb = v.h2b && v.h2b[c] ? v.h2b[c][e] : null;
        return `<td class="${cls(r[0])}">${fmt(r[0],2)}</td><td>${fmt(r[1],2)}</td><td class="${cls(r[2])}">${fmt(r[2],2)}</td><td>${fmt(r[4],3)}</td><td>${pb == null ? "–" : fmt(pb,3)}</td><td class="s">${fmt(r[5],3)}</td>`; }).join("") + "</tr>"));
    $("tH1").innerHTML = tabela(["comparado com","tipo","dias-ação","acerto do comitê %","acerto do outro %","diferença (p.p.)","IC 95%","p McNemar","p por dia"],
      v.h1.map(r => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${fmt(r[2],0)}</td><td>${fmt(r[3],2)}</td><td>${fmt(r[4],2)}</td><td class="${cls(r[8])}">${fmt(r[8],2)}</td><td>[${fmt(r[9],2)}; ${fmt(r[10],2)}]</td><td>${pv(r[7])}</td><td class="s">${pv(r[11])}</td></tr>`));
    $("mPT").textContent = v.pt && v.pt["acerto_%"] != null ? `Pesaran-Timmermann do comitê (alta x baixa): acerto ${fmt(v.pt["acerto_%"],2)}%, p usual ${pv(v.pt.p)}` + (v.pt_dias && v.pt_dias.estat != null ? `; excesso sobre o acaso ${fmt(100*v.pt_dias.estat,2)} p.p., p por dia ${pv(v.pt_dias.p_boot)}.` : ".") : "";
    if (v.acertos && v.acertos.length) $("tAc").innerHTML = tabela(["fonte","dias-ação","cobertura %","acerto %","votos de alta %","acima do acaso (p.p.)","p usual","p por dia"],
      v.acertos.map(r => `<tr><td>${r[0]}</td><td>${fmt(r[1],0)}</td><td>${fmt(r[2],1)}</td><td>${fmt(r[3],2)}</td><td>${fmt(r[4],1)}</td><td class="${cls(r[5])}">${fmt(r[5],2)}</td><td>${pv(r[6])}</td><td class="s">${pv(r[7])}</td></tr>`));
    if (v.ingenua && v.ingenua.length) $("tIng").innerHTML = tabela(["estratégia","retorno bruto %","retorno líquido %","Sharpe bruto","Sharpe líquido","ordens","custos (% do capital)","dias posicionado %","p"],
      v.ingenua.map(r => `<tr><td>${r[0]}</td><td class="${cls(r[1])}">${fmt(r[1],1)}</td><td class="${cls(r[2])}">${fmt(r[2],1)}</td><td class="${cls(r[3])}">${fmt(r[3],2)}</td><td class="${cls(r[4])}">${fmt(r[4],2)}</td><td>${fmt(r[5],0)}</td><td>${fmt(r[6],1)}</td><td>${fmt(r[7],1)}</td><td class="s">${pv(r[8])}</td></tr>`));
  }
  // modelos
  const M = v.modelos;
  $("tMod").innerHTML = tabela(["modelo","acerto de direção %","alta %","estável %","baixa %","veto %"],
    Object.keys(M).map(k => `<tr><td>${k}</td>${["acerto","alta","estavel","baixa","veto"].map(c=>`<td>${fmt(M[k][c],1)}</td>`).join("")}</tr>`)) +
    `<p class="meta" style="margin-top:8px">2019–2024, todos os dias-ação com voto. Acerto: o voto (alta, estável ou baixa) igual à direção real do fechamento seguinte. No comitê, o acerto conta só os dias sem veto.</p>`;
  $("rod").textContent = "Gerado pelo simulador (rodar_simulacao.py) · dados: COTAHIST/B3 ajustado por eventos, CDI do Banco Central.";
}
init();
</script></body></html>
"""
