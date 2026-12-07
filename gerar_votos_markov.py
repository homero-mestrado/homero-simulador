"""Gera os votos do Markov de 1ª ordem (CMTD1) e de 2ª ordem (CMTD2), reproduzindo o ic_markov do grupo.

Uso (o menu do ícone já chama assim):
    python gerar_votos_markov.py                      # as 47 ações, 2018-2024, janela de 12 meses
    python gerar_votos_markov.py --acoes GGBR4 --anos 2019
    python gerar_votos_markov.py --janela-meses 6
    python gerar_votos_markov.py --precos brutos      # sem ajuste por eventos (igual ao banco do grupo)

Como no uso da tela "Segunda ordem" do ic_markov, cada ANO é uma consulta separada:
  início = 01/01/ANO, final = 31/12/ANO, período = 12 meses. A janela de treino começa com os
  pregões dos 12 meses anteriores e desliza um pregão por vez (sai o mais antigo, entra o do dia).
  O voto emitido no pregão t (após o fechamento) é a previsão para t+1, usando só dados até t.

Saídas (contrato de entrada do simulador):
    dados/sinais/votos_CMTD1.csv   e   dados/sinais/votos_CMTD2.csv     (data, acao, modelo, voto)
Detalhe para auditoria (probabilidades e λ de cada dia): dados/sinais/markov/<AÇÃO>/<ANO>.csv
Retomável: o que já foi feito é pulado.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

RAIZ = Path(__file__).parent
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "adaptadores" / "markov"))

import pandas as pd  # noqa: E402

SAIDA = RAIZ / "dados" / "sinais" / "markov"


def carregar_precos(tipo: str) -> pd.DataFrame:
    """Fechamentos (data x ação). 'ajustados' reaproveita o arquivo do ARIMA; 'brutos' lê o COTAHIST."""
    from homero.dados import ACOES, ajustar_por_eventos, calendario_b3, ler_cotahist_pasta, ler_eventos, montar_painel
    cache = RAIZ / "dados" / "processados" / f"fechamento_{'ajustado' if tipo == 'ajustados' else 'bruto'}.pkl"
    eventos_csv = RAIZ / "dados" / "eventos.csv"
    if cache.exists() and (tipo == "brutos" or cache.stat().st_mtime > eventos_csv.stat().st_mtime):
        return pd.read_pickle(cache)
    print("Lendo COTAHIST (só na primeira vez)...")
    bruto = ler_cotahist_pasta(RAIZ / "dados" / "brutos", ACOES)
    painel = montar_painel(bruto, calendario_b3(bruto))
    if tipo == "ajustados":
        painel = ajustar_por_eventos(painel, ler_eventos(eventos_csv))
    fech = painel["fechamento"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    fech.to_pickle(cache)
    return fech


def tarefa(acao: str, ano: int, serie: pd.Series, meses: int, pasta: str, faixa: float = 0.0) -> dict:
    from markov_grupo import prever_dia
    arq = Path(pasta) / acao / f"{ano}.csv"
    t0 = time.time()
    s = serie.dropna()                                    # o banco do grupo só tem dias com negócio
    inicio = pd.Timestamp(ano, 1, 1)
    # MainController: início do treino = (início + 1 dia) - período; fim do treino = início (inclusive)
    treino = s.loc[inicio + pd.Timedelta(days=1) - pd.DateOffset(months=meses): inicio]
    teste = s.loc[inicio + pd.Timedelta(days=1): pd.Timestamp(ano, 12, 31)]
    arq.parent.mkdir(parents=True, exist_ok=True)
    if len(treino) < 3 or len(teste) == 0:
        pd.DataFrame(columns=["data", "acao", "voto_cmtd1", "voto_cmtd2"]).to_csv(arq, index=False)
        return {"acao": acao, "ano": ano, "n": 0, "seg": 0.0, "obs": "sem dados suficientes"}
    janela = list(treino.to_numpy(float))
    datas = list(treino.index)
    linhas = []
    sem_solucao = 0
    for dia, preco in teste.items():
        r = prever_dia(janela, faixa)                            # previsão para `dia`, emitida no último dia da janela
        sem_solucao += r["nota"] != "ok"
        linhas.append({"data": datas[-1].date(), "acao": acao, "dia_previsto": dia.date(), **r})
        janela = janela[1:] + [float(preco)]              # array_shift + array_push
        datas = datas[1:] + [dia]
    tmp = arq.with_suffix(".tmp")
    pd.DataFrame(linhas).to_csv(tmp, index=False)
    tmp.replace(arq)
    obs = f"janela de {len(treino)} pregões" + (f"; {sem_solucao} dias sem solução no simplex" if sem_solucao else "")
    return {"acao": acao, "ano": ano, "n": len(linhas), "seg": time.time() - t0, "obs": obs}


def juntar(pasta: Path, base: Path | None = None) -> pd.DataFrame:
    partes = [pd.read_csv(f) for f in sorted(pasta.glob("*/*.csv"))]
    partes = [p for p in partes if len(p)]
    if not partes:
        return pd.DataFrame()
    d = pd.concat(partes, ignore_index=True).sort_values(["acao", "data"])
    for modelo, col in (("CMTD1", "voto_cmtd1"), ("CMTD2", "voto_cmtd2")):
        v = d[["data", "acao"]].assign(modelo=modelo, voto=d[col].astype(int))
        v.to_csv((base or RAIZ / "dados" / "sinais") / f"votos_{modelo}.csv", index=False)
    return d


def main():
    from homero.dados import UNIVERSO
    ap = argparse.ArgumentParser()
    ap.add_argument("--acoes", nargs="*", default=None)
    ap.add_argument("--anos", nargs="*", type=int, default=list(range(2018, 2025)))
    ap.add_argument("--janela-meses", type=int, default=12)
    ap.add_argument("--precos", choices=["ajustados", "brutos"], default="ajustados")
    ap.add_argument("--faixa", type=float, default=0.0, help="faixa de estabilidade, ex. 0.005 = ±0,5%% (0 = original)")
    ap.add_argument("--processos", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    acoes = a.acoes or UNIVERSO
    pasta = SAIDA if (a.janela_meses == 12 and a.precos == "ajustados") else \
        SAIDA.parent / f"markov_{a.janela_meses}m_{a.precos}"
    base = None
    if a.faixa > 0:                                  # variante com faixa: pasta própria, com os seus votos_*.csv
        base = SAIDA.parent / f"faixa_{100 * a.faixa:g}"
        pasta = base / "markov"
    fech = carregar_precos(a.precos)
    tarefas = [(ac, ano) for ac in acoes for ano in a.anos if not (pasta / ac / f"{ano}.csv").exists()]
    total = len(acoes) * len(a.anos)
    print(f"\nMarkov 1ª e 2ª ordem | janela {a.janela_meses} meses | preços {a.precos}"
          + (f" | estável = variação até ±{100 * a.faixa:g}%" if a.faixa > 0 else ""))
    print(f"{total} tarefas (ação x ano); já feitas: {total - len(tarefas)}; faltam: {len(tarefas)}\n")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.processos) as ex:
        futs = {ex.submit(tarefa, ac, ano, fech[ac], a.janela_meses, str(pasta), a.faixa): (ac, ano) for ac, ano in tarefas}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
                msg = f"{r['acao']:7s} {r['ano']}  {r['n']:3d} votos  {r['seg']:5.1f}s  {r['obs']}"
            except Exception as e:  # noqa: BLE001
                ac, ano = futs[f]
                msg = f"{ac:7s} {ano}  ERRO: {e}"
            print(f"[{k:4d}/{len(tarefas)}] {msg}   | {(time.time() - t0) / 60:4.1f} min", flush=True)
    if pasta != SAIDA and base is None:
        print(f"\nResultados em {pasta} (variante: não substitui os votos principais).")
        return
    d = juntar(pasta, base)
    if d.empty:
        print("Nenhum voto gerado.")
        return
    print(f"\nVotos gravados em {(base or SAIDA.parent).relative_to(RAIZ)}/votos_CMTD1.csv e votos_CMTD2.csv ({len(d)} linhas cada).")
    for col, nome in (("voto_cmtd1", "1ª ordem"), ("voto_cmtd2", "2ª ordem")):
        dist = d[col].value_counts(normalize=True).reindex([1, 0, -1]).fillna(0) * 100
        print(f"  {nome}: alta {dist[1]:.1f}% | estável {dist[0]:.1f}% | baixa {dist[-1]:.1f}%")
    print(f"  1ª e 2ª ordem iguais em {100 * (d.voto_cmtd1 == d.voto_cmtd2).mean():.1f}% dos dias")


if __name__ == "__main__":
    main()
