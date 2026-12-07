"""Gera os votos do ARIMA (versão automática do grupo) para as ações e trimestres pedidos.

Uso (o menu do ícone já chama assim):
    python gerar_votos_arima.py --piloto            # 2 ações x 2018 (mede tempo e valida)
    python gerar_votos_arima.py                     # as 47 ações, 2018-2024
    python gerar_votos_arima.py --acoes PETR4 VALE3 --anos 2018 2019
    python gerar_votos_arima.py --treino-meses 6    # janela antiga (6 meses), em pasta separada

Regras (config/parametros.yaml e especificação):
  - preços de fechamento AJUSTADOS pelos eventos confirmados (dados/eventos.csv);
  - treino = 12 meses antes do início do trimestre (25/11/2026: todas as técnicas com 12 meses;
    a rodada antiga de 6 meses fica em dados/sinais/arima/ e votos_ARIMA_6m.csv); ordem (p,d,q) escolhida só com o treino;
  - a cada pregão, reajusta com todos os fechamentos até t e prevê t+1;
  - voto = a TENDÊNCIA PREVISTA, exatamente como o código do grupo a define
    (arima_auto/core/metrics.py, linhas 55-57: direção de forecasts[i-1] para forecasts[i], limiar 0):
        voto emitido em t = sinal(previsão[t+1] - previsão[t])
    A previsão[t] foi feita em t-1, então o voto usa só dados até t. O 1º dia de cada trimestre
    não tem previsão anterior do mesmo modelo: fica sem voto (como no código do grupo).

Retomável: cada (ação, trimestre) vira um arquivo em dados/sinais/arima/<AÇÃO>/<ANO>T<n>.csv.
Se o computador desligar, rode de novo: o que já foi feito é pulado.
No fim, junta tudo em dados/sinais/votos_ARIMA.csv (formato do contrato de entrada).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")       # 1 thread por processo: o paralelismo é entre tarefas
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

RAIZ = Path(__file__).parent
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "adaptadores" / "arima"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SINAIS = RAIZ / "dados" / "sinais"
SAIDA = SINAIS / "arima_12m"        # trocada em main() conforme --treino-meses
MESES = 12


def pastas(meses: int):
    """Pasta dos arquivos por trimestre e arquivo final de votos para a janela pedida."""
    if meses == 6:
        return SINAIS / "arima", SINAIS / "votos_ARIMA_6m.csv"      # rodada antiga, preservada
    if meses == 12:
        return SINAIS / "arima_12m", SINAIS / "votos_ARIMA.csv"     # a oficial
    return SINAIS / f"arima_{meses}m", SINAIS / f"votos_ARIMA_{meses}m.csv"
PAINEL = RAIZ / "dados" / "processados" / "fechamento_ajustado.pkl"


def preparar_painel() -> pd.DataFrame:
    """Fechamentos ajustados (data x ação). Reaproveita o arquivo se os eventos não mudaram."""
    from homero.dados import ACOES, ajustar_por_eventos, calendario_b3, ler_cotahist_pasta, ler_eventos, montar_painel
    eventos_csv = RAIZ / "dados" / "eventos.csv"
    if PAINEL.exists() and PAINEL.stat().st_mtime > eventos_csv.stat().st_mtime:
        return pd.read_pickle(PAINEL)
    print("Lendo COTAHIST e aplicando os eventos confirmados (só na primeira vez)...")
    bruto = ler_cotahist_pasta(RAIZ / "dados" / "brutos", ACOES)
    painel = montar_painel(bruto, calendario_b3(bruto))
    fech = ajustar_por_eventos(painel, ler_eventos(eventos_csv))["fechamento"]
    PAINEL.parent.mkdir(parents=True, exist_ok=True)
    fech.to_pickle(PAINEL)
    return fech


def _limites(ano: int, tri: int, meses: int = 12):
    ini = pd.Timestamp(ano, 3 * (tri - 1) + 1, 1)
    fim = ini + pd.offsets.QuarterEnd(0)
    treino_fim = ini - pd.Timedelta(days=1)
    treino_ini = treino_fim - pd.DateOffset(months=meses)
    return treino_ini, treino_fim, ini, fim


def tarefa(acao: str, ano: int, tri: int, serie: pd.Series, meses: int = 12, saida: str | None = None) -> dict:
    """Uma (ação, trimestre): escolhe a ordem no treino e gera as previsões diárias do trimestre."""
    from arima_grupo import escolher_ordem, prever_um_passo
    arq = (Path(saida) if saida else SAIDA) / acao / f"{ano}T{tri}.csv"
    t0 = time.time()
    treino_ini, treino_fim, ini, fim = _limites(ano, tri, meses)
    s = serie.dropna()
    treino = s.loc[treino_ini:treino_fim]
    teste = s.loc[ini:fim]
    if len(treino) < 30 or len(teste) < 1:
        arq.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=["data", "acao", "modelo", "voto", "previsao", "fechamento", "ordem", "camada"]).to_csv(arq, index=False)
        return {"acao": acao, "tri": f"{ano}T{tri}", "n": 0, "seg": 0.0, "obs": "sem dados suficientes"}
    ordem, camada = escolher_ordem(treino.to_numpy(float))
    hist = pd.concat([treino, teste])
    x = hist.to_numpy(float)
    n_tr = len(treino)
    linhas = []
    for i in range(len(teste)):
        base = x[: n_tr + i]                       # tudo até a véspera do dia previsto
        prev = prever_um_passo(base, ordem)
        data_emissao = hist.index[n_tr + i - 1]    # o voto é emitido após o fechamento deste dia
        fech_t = base[-1]
        voto = None                                # calculado na junção (_voto_do_grupo), a partir das previsões
        linhas.append({"data": data_emissao.date(), "acao": acao, "modelo": "ARIMA", "voto": voto,
                       "previsao": round(prev, 6), "fechamento": round(fech_t, 6),
                       "ordem": f"{ordem[0]}{ordem[1]}{ordem[2]}", "camada": camada})
    arq.parent.mkdir(parents=True, exist_ok=True)
    tmp = arq.with_suffix(".tmp")
    pd.DataFrame(linhas).to_csv(tmp, index=False)
    tmp.replace(arq)                               # grava de forma atômica: nunca fica arquivo pela metade
    return {"acao": acao, "tri": f"{ano}T{tri}", "n": len(linhas), "seg": time.time() - t0,
            "obs": f"ordem {ordem} camada {camada}"}


def _voto_do_grupo(p: pd.DataFrame, faixa: float = 0.0) -> pd.DataFrame:
    """Recalcula o voto de um trimestre a partir das previsões salvas: sinal(previsão[t+1] - previsão[t]).

    Feito na junção para valer também para arquivos gerados antes desta regra (sem rodar 5 h de novo).
    """
    p = p.copy()
    ant, atual = p["previsao"].shift(1), p["previsao"]
    variacao = (atual - ant) / ant.where(ant != 0)           # get_trend_direction: (atual - anterior) / anterior
    if faixa > 0:                                            # variante: variação prevista de até ±faixa = estável
        p["voto"] = np.where(variacao > faixa, 1, np.where(variacao < -faixa, -1, 0))
        p["voto"] = p["voto"].where(ant != 0, 0)
    else:
        p["voto"] = np.sign(variacao).where(ant != 0, 0)     # anterior = 0 -> 'lateral', como no grupo
    p.loc[ant.isna(), "voto"] = np.nan                       # 1º dia do trimestre: sem previsão anterior
    return p.dropna(subset=["voto"]).astype({"voto": int})


def juntar(meses: int = 12, faixa: float = 0.0) -> pd.DataFrame:
    pasta, destino = pastas(meses)
    if faixa > 0:                                            # variante com faixa: só reconverte as previsões
        destino = SINAIS / f"faixa_{100 * faixa:g}" / "votos_ARIMA.csv"
        destino.parent.mkdir(parents=True, exist_ok=True)
    partes = [pd.read_csv(f) for f in sorted(pasta.glob("*/*.csv"))]
    partes = [_voto_do_grupo(p, faixa) for p in partes if len(p)]
    if not partes:
        return pd.DataFrame()
    v = pd.concat(partes, ignore_index=True).sort_values(["acao", "data"])
    v = v.drop_duplicates(["acao", "data"], keep="last")
    v[["data", "acao", "modelo", "voto", "previsao"]].to_csv(destino, index=False)
    return v


def acerto(v: pd.DataFrame, fech: pd.DataFrame) -> pd.DataFrame:
    """Acerto de direção: sinal(previsão - fech[t]) vs sinal(fech[t+1] - fech[t])."""
    out = []
    for acao, g in v.groupby("acao"):
        s = fech[acao].dropna()
        prox = s.shift(-1)
        d = pd.to_datetime(g["data"])
        real = np.sign(prox.reindex(d).to_numpy() - s.reindex(d).to_numpy())
        ok = ~np.isnan(real)
        out.append({"acao": acao, "dias": int(ok.sum()),
                    "acerto_%": round(100 * float((g["voto"].to_numpy()[ok] == real[ok]).mean()), 1),
                    "alta_%": round(100 * float((g["voto"] == 1).mean()), 1),
                    "estavel_%": round(100 * float((g["voto"] == 0).mean()), 1),
                    "baixa_%": round(100 * float((g["voto"] == -1).mean()), 1)})
    return pd.DataFrame(out).set_index("acao")


def main():
    from homero.dados import UNIVERSO as ACOES      # as 47 ações do grupo (VALE3, CSAN3, PETR4 só se pedidas)
    ap = argparse.ArgumentParser()
    ap.add_argument("--piloto", action="store_true", help="2 ações x 2018, para medir tempo e validar")
    ap.add_argument("--acoes", nargs="*", default=None)
    ap.add_argument("--anos", nargs="*", type=int, default=list(range(2018, 2025)))
    ap.add_argument("--treino-meses", type=int, default=12, help="janela de treino (padrão 12)")
    ap.add_argument("--faixa", type=float, default=0.0,
                    help="só reconverte as previsões já salvas com faixa de estabilidade (ex. 0.005 = ±0,5%%)")
    ap.add_argument("--processos", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    if a.faixa > 0:                                          # não roda o ARIMA de novo: usa as previsões salvas
        v = juntar(a.treino_meses, a.faixa)
        dist = v.voto.value_counts(normalize=True).reindex([1, 0, -1]).fillna(0) * 100
        print(f"Votos com faixa ±{100 * a.faixa:g}% em dados/sinais/faixa_{100 * a.faixa:g}/votos_ARIMA.csv "
              f"({len(v)} linhas): alta {dist[1]:.1f}% | estável {dist[0]:.1f}% | baixa {dist[-1]:.1f}%")
        return
    acoes = ["PETR4", "WEGE3"] if a.piloto else (a.acoes or ACOES)
    anos = [2018] if a.piloto else a.anos

    pasta, destino = pastas(a.treino_meses)
    if a.treino_meses != 6 and (SINAIS / "arima").exists() and not pastas(6)[1].exists():
        juntar(6)                                   # guarda a rodada antiga antes de votos_ARIMA.csv ser trocado
        print("Rodada antiga (6 meses) preservada em dados/sinais/votos_ARIMA_6m.csv")
    fech = preparar_painel()
    tarefas = [(ac, ano, tri) for ac in acoes for ano in anos for tri in (1, 2, 3, 4)
               if not (pasta / ac / f"{ano}T{tri}.csv").exists()]
    total = len(acoes) * len(anos) * 4
    print(f"\n{total} tarefas (ação x trimestre); já feitas: {total - len(tarefas)}; faltam: {len(tarefas)}")
    print(f"Janela de treino: {a.treino_meses} meses -> {pasta.relative_to(RAIZ)}")
    print(f"Usando {a.processos} processos. Pode minimizar esta janela; NÃO feche.\n")
    t0 = time.time()
    feitas = 0
    with ProcessPoolExecutor(max_workers=a.processos) as ex:
        futs = {ex.submit(tarefa, ac, ano, tri, fech[ac], a.treino_meses, str(pasta)): (ac, ano, tri) for ac, ano, tri in tarefas}
        for f in as_completed(futs):
            feitas += 1
            try:
                r = f.result()
                msg = f"{r['acao']:7s} {r['tri']}  {r['n']:3d} votos  {r['seg']:6.1f}s  {r['obs']}"
            except Exception as e:  # noqa: BLE001
                ac, ano, tri = futs[f]
                msg = f"{ac:7s} {ano}T{tri}  ERRO: {e}"
            dec = time.time() - t0
            resta = dec / feitas * (len(tarefas) - feitas)
            print(f"[{feitas:4d}/{len(tarefas)}] {msg}   | decorrido {dec/60:5.1f} min, faltam ~{resta/3600:4.1f} h", flush=True)

    v = juntar(a.treino_meses)
    if v.empty:
        print("Nenhum voto gerado.")
        return
    print(f"\nVotos gravados em {destino.relative_to(RAIZ)} ({len(v)} linhas).")
    ac = acerto(v[v.acao.isin(acoes)], fech)
    print("\nAcerto de direção (sem o filtro do comitê; referência do TCC do Nascimento: 46,9%):")
    print(ac.to_string())
    print(f"\nMédia: {ac['acerto_%'].mean():.1f}%")
    if a.piloto:
        n_tarefas = len(ACOES) * 7 * 4
        seg = (time.time() - t0) / max(1, len(tarefas))
        print(f"\nTEMPO: {seg:.0f} s por tarefa com {a.processos} processos em paralelo."
              f" Estimativa para as 47 ações x 2018-2024 ({n_tarefas} tarefas): ~{seg * n_tarefas / 3600:.1f} h")


if __name__ == "__main__":
    main()
