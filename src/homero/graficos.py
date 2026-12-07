"""Gráficos interativos do relatório (SVG + JavaScript embutidos no HTML; funcionam sem internet).

- grafico_patrimonio(series, titulo): patrimônio (base 100) de cada estratégia, para a página principal.
- GRAFICO_CSS / GRAFICO_JS: o mesmo gráfico como função `criarGrafico(raiz, dados)`, reaproveitada
  pela página de análise por ação (que redesenha ao trocar a ação).

Passar o mouse: linha vertical com o valor de todas as estratégias no dia.
Passar o mouse numa linha ou na legenda: destaca a linha e traz para a frente.
Clicar na legenda: esconde/mostra a linha (o eixo se reajusta).
"""
from __future__ import annotations

import json

import pandas as pd

NOMES = {"E1": "E1 · Estrita", "E2": "E2 · Restrição de caixa (50%)", "E3": "E3 · Ampliada (venda confirmada)",
         "E4": "E4 · Realização de lucro",
         "E1M": "E1M · Estrita, segura no veto", "E2M": "E2M · Restrição de caixa (50%), segura no veto",
         "E3M": "E3M · Ampliada (venda confirmada), segura no veto", "E4M": "E4M · Realização de lucro, segura no veto",
         "E5": "E5 · Proporcional à concordância", "E5M": "E5M · Proporcional à concordância, segura no veto",
         "BH": "Buy and Hold", "CDI": "CDI", "FIXA": "Exposição fixa (controle)"}
# versão M: mesma cor da estratégia de origem, tom mais escuro e traço interrompido
CORES = {"E1": "#2a78d6", "E2": "#eb6834", "E3": "#1baf7a", "E4": "#eda100",
         "E1M": "#174f94", "E2M": "#a8431b", "E3M": "#0f7350", "E4M": "#9c6a00",
         "E5": "#8a5cd1", "E5M": "#5b3a99",
         "BH": "#52514e", "CDI": "#9a9893", "FIXA": "#9a9893"}
TRACOS = {"CDI": "6 4", "FIXA": "2 3", "E1M": "8 3", "E2M": "8 3", "E3M": "8 3", "E4M": "8 3", "E5M": "8 3"}


def dados_grafico(series: dict, titulo: str, extra: tuple | None = None) -> dict:
    """series: {id: retornos diários}. extra: (nome, pd.Series) mostrado só na caixa do mouse."""
    pat = {k: 100 * (1 + r.fillna(0)).cumprod() for k, r in series.items()}
    idx = next(iter(pat.values())).index
    d = {"titulo": titulo, "datas": [x.strftime("%Y-%m-%d") for x in idx], "series": [
        {"id": k, "nome": NOMES.get(k, k), "cor": CORES.get(k, "#52514e"), "traco": TRACOS.get(k, ""),
         "larg": 2.4 if k in ("E1", "BH") else 1.8, "v": [round(float(x), 2) for x in p.reindex(idx).to_numpy()]}
        for k, p in pat.items()]}
    if extra is not None:
        nome, s = extra
        d["extra"] = {"nome": nome, "v": [None if pd.isna(x) else round(float(x), 2) for x in s.reindex(idx).to_numpy()]}
    nota = ""
    if all(k in pat for k in ("E1", "E2", "E3")):
        dif = max(float((pat[a] - pat[b]).abs().max()) for a, b in (("E1", "E2"), ("E1", "E3"), ("E2", "E3")))
        if dif < 3:
            nota = (f"E1, E2 e E3 quase coincidem (diferença máxima de {str(round(dif, 1)).replace('.', ',')} pontos), "
                    "por isso uma linha cobre as outras. Passe o mouse na legenda para destacar cada uma, ou clique para esconder.")
    d["nota"] = nota
    return d


def grafico_patrimonio(series: dict, titulo: str) -> str:
    dados = dados_grafico(series, titulo)
    return (f"<style>{GRAFICO_CSS}</style><div class='graf' id='graf-principal'></div>"
            f"<script>{GRAFICO_JS}\ncriarGrafico(document.getElementById('graf-principal'), "
            f"{json.dumps(dados, ensure_ascii=False)});</script>")


GRAFICO_CSS = r"""
.graf{margin:16px 0}.graf-tit{font-size:15px;font-weight:600;margin-bottom:6px}
.graf-leg{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:13px;margin-bottom:4px}
.graf-leg button{all:unset;cursor:pointer;display:flex;align-items:center;gap:6px;padding:3px 6px;border-radius:6px;color:#0b0b0b}
.graf-leg button:hover{background:#ecebe8}.graf-leg button.off{color:#9a9893;text-decoration:line-through}
.graf-leg i{display:inline-block;width:18px;height:0;border-top:3px solid}
.graf-area{position:relative}.graf-svg{width:100%;height:auto;display:block;font-family:inherit}
.graf-tip{position:absolute;pointer-events:none;background:#fff;border:1px solid #d9d8d3;border-radius:8px;
 padding:8px 10px;font-size:12.5px;box-shadow:0 2px 8px rgba(0,0,0,.08);display:none;white-space:nowrap;z-index:5}
.graf-tip b{display:block;margin-bottom:4px}.graf-tip .l{display:flex;justify-content:space-between;gap:16px}
.graf-tip .l span:first-child{display:flex;align-items:center;gap:6px}.graf-tip .f{font-weight:700}
.graf-tip i{display:inline-block;width:10px;height:3px}.graf-tip .x{color:#52514e;border-top:1px solid #ecebe8;margin-top:4px;padding-top:4px}
.graf .meta{color:#52514e;font-size:13px}
"""

GRAFICO_JS = r"""
function criarGrafico(raiz, D){
raiz.innerHTML = '<div class="graf-tit"></div><div class="graf-leg"></div>' +
  '<div class="graf-area"><svg class="graf-svg" viewBox="0 0 1000 470" role="img"></svg><div class="graf-tip"></div></div>' +
  '<p class="meta">Passe o mouse no gráfico para ver os valores do dia. Passe o mouse numa linha ou na legenda para destacá-la; ' +
  'clique na legenda para esconder ou mostrar (o eixo se reajusta).</p>' + (D.nota ? '<p class="meta">' + D.nota + '</p>' : '');
const svg = raiz.querySelector('svg'), tip = raiz.querySelector('.graf-tip'), leg = raiz.querySelector('.graf-leg');
raiz.querySelector('.graf-tit').textContent = D.titulo;
const NS = 'http://www.w3.org/2000/svg', W = 1000, H = 470, ml = 56, mr = 120, mt = 14, mb = 34;
const n = D.datas.length, vis = {}, el = {};
let foco = null;
D.series.forEach(s => vis[s.id] = true);
const mk = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const X = i => ml + i / Math.max(1, n - 1) * (W - ml - mr);
const fmt = v => v.toFixed(1).replace('.', ',');
const gGrade = mk('g', {}, svg), gLinhas = mk('g', {}, svg), gRot = mk('g', {}, svg), gHover = mk('g', {}, svg);
let Y = null, lo = 0, hi = 1;
function escala(){
  const vs = D.series.filter(s => vis[s.id]).flatMap(s => s.v);
  lo = Math.min(100, ...vs); hi = Math.max(100, ...vs);
  const pad = (hi - lo) * 0.05 || 1; lo -= pad; hi += pad;
  Y = v => mt + (hi - v) / (hi - lo) * (H - mt - mb);
}
function passo(r){ const p = Math.pow(10, Math.floor(Math.log10(r / 5))); return [1, 2, 5, 10].map(m => m * p).find(s => r / s <= 7); }
function grade(){
  gGrade.replaceChildren();
  const st = passo(hi - lo);
  for (let v = Math.ceil(lo / st) * st; v <= hi; v += st){
    mk('line', {x1: ml, x2: W - mr, y1: Y(v), y2: Y(v), stroke: Math.abs(v - 100) < 1e-9 ? '#c9c8c3' : '#ecebe8', 'stroke-width': 1}, gGrade);
    mk('text', {x: ml - 8, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 12, fill: '#52514e'}, gGrade).textContent = Math.round(v * 100) / 100;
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
  if (id && el[id]) gLinhas.appendChild(el[id]);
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
  let extra = '';
  if (D.extra && D.extra.v[i] !== null) extra = `<div class="l x"><span>${D.extra.nome}</span><span>${D.extra.v[i].toFixed(2).replace('.', ',')}</span></div>`;
  if (D.rodape) extra += D.rodape(i);
  tip.innerHTML = `<b>${d.slice(8)}/${d.slice(5, 7)}/${d.slice(0, 4)}</b>` + vs.map(s =>
    `<div class="l ${s.id === foco ? 'f' : ''}"><span><i style="background:${s.cor}"></i>${s.nome}</span><span>${fmt(s.v[i])}</span></div>`).join('') + extra;
  tip.style.display = 'block';
  const px = X(i) / W * r.width, tw = tip.offsetWidth;
  tip.style.left = (px + 14 + tw > r.width ? px - 14 - tw : px + 14) + 'px';
  tip.style.top = '10px';
});
function esconder(){ gHover.replaceChildren(); tip.style.display = 'none'; }
svg.addEventListener('mouseleave', esconder);
desenhar();
}
"""
