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
import base64
import io
import subprocess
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


def grafico_patrimonio(series: dict, titulo: str) -> str:
    """Linha do patrimônio (base 100). Estratégias coloridas; controles em cinza. Retorna PNG em base64."""
    try:
        import matplotlib
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "matplotlib"])
        import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cores = {"E1": "#2a78d6", "E2": "#eb6834", "E3": "#1baf7a", "E4": "#eda100",
             "BH": "#52514e", "CDI": "#9a9893", "FIXA": "#9a9893"}
    estilos = {"CDI": (0, (4, 3)), "FIXA": (0, (1, 2))}
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=130)
    fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
    finais = {}
    for nome, r in series.items():
        p = 100 * (1 + r.fillna(0)).cumprod()
        ax.plot(p.index, p.values, color=cores.get(nome, "#52514e"), lw=2 if nome in ("E1", "BH") else 1.4,
                linestyle=estilos.get(nome, "-"), label=NOMES.get(nome, nome))
        finais[nome] = (p.index[-1], float(p.iloc[-1]))
    # rótulos diretos só para E1 (métrica principal), Buy and Hold e CDI; afastados para não se sobreporem
    alvo = sorted([(v[1], k) for k, v in finais.items() if k in ("E1", "BH", "CDI")])
    lo, hi = ax.get_ylim(); gap = 0.045 * (hi - lo); ult = -1e9
    for y, k in alvo:
        y_txt = max(y, ult + gap); ult = y_txt
        ax.annotate(f"{NOMES[k].split(' ·')[0]}  {y:.0f}", (finais[k][0], y), xytext=(finais[k][0], y_txt),
                    textcoords="data", xycoords="data", va="center", fontsize=8, color="#52514e",
                    annotation_clip=False)
    ax.set_xlim(right=ax.get_xlim()[1] + 0.09 * (ax.get_xlim()[1] - ax.get_xlim()[0]))
    ax.axhline(100, color="#d9d8d3", lw=1)
    ax.set_title(titulo, loc="left", fontsize=11, color="#0b0b0b")
    ax.set_ylabel("Patrimônio (início = 100)", color="#52514e")
    ax.grid(axis="y", color="#ecebe8", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c8c3")
    ax.tick_params(colors="#52514e", labelsize=8)
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor=fig.get_facecolor()); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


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

    png = grafico_patrimonio(series, f"Patrimônio da carteira agregada, {min(anos_teste)}–{max(anos_teste)}, líquido de custos")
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
<img src="data:image/png;base64,{png}" alt="Patrimônio acumulado">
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
