"""Simulação completa: votos -> comitê -> estratégias E1-E4 -> carteira -> Walk-Forward -> métricas -> relatório.

Uso (o menu do ícone chama assim):
    python rodar_simulacao.py                  # só os modelos que têm votos reais (hoje: ARIMA)
    python rodar_simulacao.py --demonstracao   # ARIMA real + modelos que faltam com votos ALEATÓRIOS

Saídas em resultados/:
    relatorio_<modo>.html    (abrir no navegador)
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

from homero.carteira import Mercado, exposicao_fixa, rodar_estrategia, walk_forward_e4  # noqa: E402
from homero.dados import (ACOES, GRUPOS, UNIVERSO, ajustar_por_eventos, calendario_b3, ler_cdi,  # noqa: E402
                          ler_cotahist_pasta, ler_eventos, montar_painel)
from homero.metricas import acerto_cobertura, resumo_retornos  # noqa: E402
from homero.motor import ConfigMotor  # noqa: E402
from homero.sinais import comite_em_lote, ler_votos, painel_votos, votos_demonstracao  # noqa: E402

NOMES = {"E1": "E1 · Estrita", "E2": "E2 · Restrição de caixa", "E3": "E3 · Ampliada",
         "E4": "E4 · Realização de lucro", "BH": "Buy and Hold", "CDI": "CDI", "FIXA": "Exposição fixa (controle)"}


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


CORES = {"E1": "#2a78d6", "E2": "#eb6834", "E3": "#1baf7a", "E4": "#eda100",
         "BH": "#52514e", "CDI": "#9a9893", "FIXA": "#9a9893"}
TRACOS = {"CDI": "6 4", "FIXA": "2 3"}


def grafico_patrimonio(series: dict, titulo: str) -> str:
    """Gráfico INTERATIVO do patrimônio (base 100), em SVG + JavaScript embutidos no HTML (funciona sem internet).

    Passar o mouse: linha vertical com o valor de todas as estratégias no dia.
    Passar o mouse numa linha ou na legenda: destaca a linha e traz para a frente.
    Clicar na legenda: esconde/mostra a linha (o eixo se reajusta).
    """
    import json
    pat = {k: 100 * (1 + r.fillna(0)).cumprod() for k, r in series.items()}
    idx = next(iter(pat.values())).index
    dados = {"titulo": titulo, "datas": [d.strftime("%Y-%m-%d") for d in idx], "series": [
        {"id": k, "nome": NOMES.get(k, k), "cor": CORES.get(k, "#52514e"), "traco": TRACOS.get(k, ""),
         "larg": 2.4 if k in ("E1", "BH") else 1.8, "v": [round(float(x), 2) for x in p.reindex(idx).to_numpy()]}
        for k, p in pat.items()]}
    nota = ""
    if all(k in pat for k in ("E1", "E2", "E3")):
        dif = max(float((pat[a] - pat[b]).abs().max()) for a, b in (("E1", "E2"), ("E1", "E3"), ("E2", "E3")))
        if dif < 3:
            nota = (f"<p class='meta'>E1, E2 e E3 quase coincidem (diferença máxima de {str(round(dif, 1)).replace(".", ",")} pontos), por isso "
                    "uma linha cobre as outras. Passe o mouse na legenda para destacar cada uma, ou clique para esconder.</p>")
    return (GRAFICO_HTML.replace("__DADOS__", json.dumps(dados, ensure_ascii=False)) + nota)


GRAFICO_HTML = r"""
<div class="graf">
  <div class="graf-tit"></div>
  <div class="graf-leg"></div>
  <div class="graf-area"><svg class="graf-svg" viewBox="0 0 1000 470" role="img"></svg><div class="graf-tip"></div></div>
  <p class="meta">Passe o mouse no gráfico para ver os valores do dia. Passe o mouse numa linha ou na legenda para destacá-la;
  clique na legenda para esconder ou mostrar (o eixo se reajusta).</p>
</div>
<style>
.graf{margin:16px 0}.graf-tit{font-size:15px;font-weight:600;margin-bottom:6px}
.graf-leg{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:13px;margin-bottom:4px}
.graf-leg button{all:unset;cursor:pointer;display:flex;align-items:center;gap:6px;padding:3px 6px;border-radius:6px;color:#0b0b0b}
.graf-leg button:hover{background:#ecebe8}.graf-leg button.off{color:#9a9893;text-decoration:line-through}
.graf-leg i{display:inline-block;width:18px;height:0;border-top:3px solid}
.graf-area{position:relative}.graf-svg{width:100%;height:auto;display:block;font-family:inherit}
.graf-tip{position:absolute;pointer-events:none;background:#fff;border:1px solid #d9d8d3;border-radius:8px;
 padding:8px 10px;font-size:12.5px;box-shadow:0 2px 8px rgba(0,0,0,.08);display:none;white-space:nowrap}
.graf-tip b{display:block;margin-bottom:4px}.graf-tip .l{display:flex;justify-content:space-between;gap:16px}
.graf-tip .l span:first-child{display:flex;align-items:center;gap:6px}.graf-tip .f{font-weight:700}
.graf-tip i{display:inline-block;width:10px;height:3px}
</style>
<script>
(function(){
const D = __DADOS__;
const raiz = document.currentScript.previousElementSibling.previousElementSibling;
const svg = raiz.querySelector('svg'), tip = raiz.querySelector('.graf-tip'), leg = raiz.querySelector('.graf-leg');
raiz.querySelector('.graf-tit').textContent = D.titulo;
const NS = 'http://www.w3.org/2000/svg', W = 1000, H = 470, ml = 56, mr = 120, mt = 14, mb = 34;
const n = D.datas.length, vis = {}, el = {};
let foco = null;
D.series.forEach(s => vis[s.id] = true);
const mk = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const X = i => ml + i / (n - 1) * (W - ml - mr);
const fmt = v => v.toFixed(1).replace('.', ',');
const gGrade = mk('g', {}, svg), gLinhas = mk('g', {}, svg), gRot = mk('g', {}, svg), gHover = mk('g', {}, svg);
let Y = null, lo = 0, hi = 1;

function escala(){
  const vs = D.series.filter(s => vis[s.id]).flatMap(s => s.v);
  lo = Math.min(100, ...vs); hi = Math.max(100, ...vs);
  const pad = (hi - lo) * 0.05; lo -= pad; hi += pad;
  Y = v => mt + (hi - v) / (hi - lo) * (H - mt - mb);
}
function passo(r){ const p = Math.pow(10, Math.floor(Math.log10(r / 5))); return [1, 2, 5, 10].map(m => m * p).find(s => r / s <= 7); }
function grade(){
  gGrade.replaceChildren();
  const st = passo(hi - lo);
  for (let v = Math.ceil(lo / st) * st; v <= hi; v += st){
    mk('line', {x1: ml, x2: W - mr, y1: Y(v), y2: Y(v), stroke: v === 100 ? '#c9c8c3' : '#ecebe8', 'stroke-width': 1}, gGrade);
    mk('text', {x: ml - 8, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 12, fill: '#52514e'}, gGrade).textContent = v;
  }
  let ano = '';
  D.datas.forEach((d, i) => { if (d.slice(0, 4) !== ano){ ano = d.slice(0, 4);
    mk('line', {x1: X(i), x2: X(i), y1: H - mb, y2: H - mb + 5, stroke: '#c9c8c3'}, gGrade);
    mk('text', {x: X(i), y: H - mb + 20, 'text-anchor': 'middle', 'font-size': 12, fill: '#52514e'}, gGrade).textContent = ano; } });
  mk('line', {x1: ml, x2: W - mr, y1: H - mb, y2: H - mb, stroke: '#c9c8c3'}, gGrade);
  const yl = mk('text', {x: 14, y: (mt + H - mb) / 2, 'text-anchor': 'middle', 'font-size': 12, fill: '#52514e',
    transform: `rotate(-90 14 ${(mt + H - mb) / 2})`}, gGrade); yl.textContent = 'Patrimônio (início = 100)';
}
function linhas(){
  gLinhas.replaceChildren();
  D.series.forEach(s => {
    const g = mk('g', {}, gLinhas); el[s.id] = g;
    if (!vis[s.id]) return;
    const d = s.v.map((v, i) => (i ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(v).toFixed(1)).join('');
    mk('path', {d, fill: 'none', stroke: s.cor, 'stroke-width': s.larg, 'stroke-dasharray': s.traco,
      'stroke-linejoin': 'round', class: 'lin'}, g);
    const hit = mk('path', {d, fill: 'none', stroke: 'transparent', 'stroke-width': 12}, g);
    hit.addEventListener('mouseenter', () => focar(s.id)); hit.addEventListener('mouseleave', () => focar(null));
  });
}
function rotulos(){
  gRot.replaceChildren();
  const fins = D.series.filter(s => vis[s.id]).map(s => ({s, y: Y(s.v[n - 1])})).sort((a, b) => a.y - b.y);
  let ult = -1e9; fins.forEach(f => { f.yt = Math.max(f.y, ult + 15); ult = f.yt; });
  fins.forEach(f => {
    const t = mk('text', {x: W - mr + 8, y: f.yt + 4, 'font-size': 12, fill: '#52514e', 'data-id': f.s.id}, gRot);
    t.textContent = f.s.nome.split(' ·')[0].replace('Exposição fixa (controle)', 'Exp. fixa') + '  ' + fmt(f.s.v[n - 1]);
  });
}
function focar(id){
  foco = id;
  D.series.forEach(s => {
    const g = el[s.id]; if (!g) return;
    g.style.opacity = (id && id !== s.id) ? 0.15 : 1;
    const p = g.querySelector('.lin'); if (p) p.setAttribute('stroke-width', id === s.id ? s.larg + 1.2 : s.larg);
  });
  if (id && el[id]) gLinhas.appendChild(el[id]);            // traz para a frente
  gRot.querySelectorAll('text').forEach(t => t.style.opacity = (id && t.dataset.id !== id) ? 0.3 : 1);
  leg.querySelectorAll('button').forEach(b => b.style.fontWeight = b.dataset.id === id ? 700 : 400);
}
function desenhar(){ escala(); grade(); linhas(); rotulos(); focar(foco); }
D.series.forEach(s => {
  const b = document.createElement('button'); b.dataset.id = s.id;
  b.innerHTML = `<i style="border-top:3px ${s.traco ? 'dashed' : 'solid'} ${s.cor}"></i>${s.nome}`;
  b.addEventListener('mouseenter', () => vis[s.id] && focar(s.id)); b.addEventListener('mouseleave', () => focar(null));
  b.addEventListener('click', () => { vis[s.id] = !vis[s.id]; b.classList.toggle('off', !vis[s.id]); if (!vis[s.id]) foco = null; desenhar(); });
  leg.appendChild(b);
});
svg.addEventListener('mousemove', ev => {
  const r = svg.getBoundingClientRect(), x = (ev.clientX - r.left) * W / r.width;
  if (x < ml || x > W - mr){ esconder(); return; }
  const i = Math.round((x - ml) / (W - ml - mr) * (n - 1));
  gHover.replaceChildren();
  mk('line', {x1: X(i), x2: X(i), y1: mt, y2: H - mb, stroke: '#9a9893', 'stroke-dasharray': '3 3'}, gHover);
  const vs = D.series.filter(s => vis[s.id]).sort((a, b) => b.v[i] - a.v[i]);
  vs.forEach(s => mk('circle', {cx: X(i), cy: Y(s.v[i]), r: s.id === foco ? 5 : 3.5, fill: s.cor, stroke: '#fff', 'stroke-width': 1.5}, gHover));
  const d = D.datas[i];
  tip.innerHTML = `<b>${d.slice(8)}/${d.slice(5, 7)}/${d.slice(0, 4)}</b>` + vs.map(s =>
    `<div class="l ${s.id === foco ? 'f' : ''}"><span><i style="background:${s.cor}"></i>${s.nome}</span><span>${fmt(s.v[i])}</span></div>`).join('');
  tip.style.display = 'block';
  const px = X(i) / W * r.width, tw = tip.offsetWidth;
  tip.style.left = (px + 14 + tw > r.width ? px - 14 - tw : px + 14) + 'px';
  tip.style.top = '10px';
});
function esconder(){ gHover.replaceChildren(); tip.style.display = 'none'; }
svg.addEventListener('mouseleave', esconder);
desenhar();
})();
</script>
"""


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

    decisao, H, n = comite_em_lote(paineis, tau)
    cfg = ConfigMotor(capital=1.0, custo=custo, execucao="abertura_seguinte")
    cfg0 = ConfigMotor(capital=1.0, custo=0.0, execucao="abertura_seguinte")

    print("Simulando BH, E1, E2, E3 (líquido e bruto) e E4 com Walk-Forward...")
    res, bruto = {}, {}
    for e in ("BH", "E1", "E2", "E3"):
        res[e] = rodar_estrategia(anos_teste, e, decisao, m, cfg)
        bruto[e] = rodar_estrategia(anos_teste, e, decisao, m, cfg0)["retornos"]
    res["E4"], tab_k = walk_forward_e4(anos_teste, 2018, decisao, m, cfg, grade_k)
    bruto["E4"] = walk_forward_e4(anos_teste, 2018, decisao, m, cfg0, grade_k)[0]["retornos"]
    cdi_r = m.cdi.reindex(res["BH"]["retornos"].index)
    series = {e: res[e]["retornos"] for e in ("E1", "E2", "E3", "E4", "BH")}
    series["CDI"] = cdi_r
    w = res["E1"]["exposicao"]
    series["FIXA"] = exposicao_fixa(res["BH"]["retornos"], m.cdi, w)

    # ---- tabelas
    linhas = []
    for e, r in series.items():
        s = resumo_retornos(r, m.cdi)
        b = resumo_retornos(bruto[e], m.cdi) if e in bruto else s
        linhas.append({"estratégia": NOMES[e], "retorno bruto %": b["retorno_total_%"],
                       "retorno líquido %": s["retorno_total_%"], "a.a. líquido %": s["retorno_anual_%"],
                       "Sharpe líquido": s["sharpe"], "MDD %": s["mdd_%"], "CVaR 95% diário %": s["cvar95_%"],
                       "ordens": res[e]["ordens"] if e in res else 0,
                       "dias posicionado %": 100 * res[e]["exposicao"] if e in res else (100 * w if e == "FIXA" else 0)})
    resumo = pd.DataFrame(linhas).set_index("estratégia")

    por_ano = pd.DataFrame({NOMES[e]: r.groupby(r.index.year).apply(lambda x: 100 * ((1 + x).prod() - 1))
                            for e, r in series.items()})
    por_ano.index.name = "ano"
    sem2020 = {NOMES[e]: resumo_retornos(r[r.index.year != 2020], m.cdi)["sharpe"] for e, r in series.items()}
    por_grupo = pd.DataFrame({g: {NOMES[e]: resumo_retornos(res[e]["retornos_grupo"][g], m.cdi)["sharpe"]
                                  for e in ("E1", "E2", "E3", "E4", "BH")} for g in GRUPOS}).T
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
                        "1,50 (dispersão)": np.isclose(H_t, 1.5, atol=0.01).sum().sum()})
    dist_H = (100 * dist_H / max(1, int(np.isfinite(H_t.to_numpy()).sum()))).to_frame("% dos dias-ação")

    out = RAIZ / "resultados"; out.mkdir(exist_ok=True)
    resumo.to_csv(out / f"resumo_{modo}.csv"); por_ano.to_csv(out / f"por_ano_{modo}.csv")
    por_grupo.to_csv(out / f"por_grupo_{modo}.csv"); tab_k.to_csv(out / f"k_walkforward_{modo}.csv", index=False)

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
    color:#0b0b0b;background:#fcfcfb}h1{font-size:22px}h2{font-size:17px;margin-top:28px}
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
</body></html>"""
    arq = out / f"relatorio_{modo}.html"
    arq.write_text(html, encoding="utf-8")
    pd.set_option("display.width", 160)
    print("\n" + resumo.round(2).to_string())
    print(f"\nRelatório: {arq}")
    try:
        import os
        if os.name == "nt":
            os.startfile(arq)  # abre no navegador
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    main()
