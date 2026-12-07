"""Gera os votos da LSTM (lstm_meses.py do grupo) para as ações e anos pedidos.

Uso (o menu do ícone já chama assim):
    python gerar_votos_lstm.py --piloto                 # 1 ação x 1 ano (mede o tempo neste computador)
    python gerar_votos_lstm.py                          # as 47 ações, 2018-2024
    python gerar_votos_lstm.py --acoes WEGE3 --anos 2021

Regras (config/parametros.yaml, seção votos_lstm; detalhes em adaptadores/lstm/lstm_grupo.py):
  - treino de 12 meses (o ano anterior inteiro), modelo novo a cada bloco de 30 pregões,
    último bloco incompleto também previsto, look_back = 5, preços ajustados por eventos;
  - semente 12345 e modo determinístico: rodar de novo dá os mesmos votos neste computador.

Alinhamento das datas (decidido em 06/12/2026: manter o rótulo do grupo e alinhar):
  a rede vê os fechamentos até o dia t e o rótulo previsto é a direção de t+1 para t+2.
  No simulador, o voto com data d é a previsão do movimento de d para d+1. Por isso o voto
  emitido em t entra com data d = t+1. Não há uso de informação futura: em d = t+1 a previsão
  já existia desde o fechamento de t.

Retomável: cada (ação, ano) vira dados/sinais/lstm/<AÇÃO>/<ANO>.csv (com probabilidades e datas).
No fim, junta tudo em dados/sinais/votos_LSTM.csv.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")        # esconde avisos do TensorFlow
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")       # resultados iguais entre execuções na CPU
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")       # CPU (o notebook não tem GPU NVIDIA)

RAIZ = Path(__file__).parent
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "adaptadores" / "lstm"))

import pandas as pd  # noqa: E402

SINAIS = RAIZ / "dados" / "sinais"
SAIDA = SINAIS / "lstm"


def pasta_sinais(faixa: float) -> Path:
    """Faixa 0 = versão oficial (dados/sinais); faixa > 0 = variante em dados/sinais/faixa_<x>/."""
    return SINAIS if faixa <= 0 else SINAIS / f"faixa_{100 * faixa:g}"
SEED = 12345
_TF_PRONTO = False


def _preparar_tf(threads: int):
    """Uma vez por processo: threads e determinismo (como lstm_runtime.configure_runtime)."""
    global _TF_PRONTO
    if _TF_PRONTO:
        return
    import tensorflow as tf
    if threads:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    _TF_PRONTO = True


def carregar_precos() -> pd.DataFrame:
    """Fechamentos ajustados (os mesmos do ARIMA e do Markov)."""
    from gerar_votos_markov import carregar_precos as cp
    return cp("ajustados")


def tarefa(acao: str, ano: int, serie: pd.Series, cfg: dict, pasta: str, threads: int) -> dict:
    _preparar_tf(threads)
    import tensorflow as tf
    from lstm_grupo import CLASSE_PARA_VOTO, prever_ano
    tf.keras.utils.set_random_seed(SEED)          # mesma semente em cada (ação, ano): resultado não depende da ordem
    arq = Path(pasta) / acao / f"{ano}.csv"
    t0 = time.time()
    s = serie.dropna()
    treino = s.loc[pd.Timestamp(ano - 1, 1, 1): pd.Timestamp(ano - 1, 12, 31)]
    val = s.loc[pd.Timestamp(ano, 1, 1): pd.Timestamp(ano, 12, 31)]
    arq.parent.mkdir(parents=True, exist_ok=True)
    colunas = ["data", "acao", "voto", "data_emissao", "classe", "p_queda", "p_estavel", "p_alta", "bloco"]
    if len(treino) <= cfg["look_back"] + 10 or len(val) == 0:
        pd.DataFrame(columns=colunas).to_csv(arq, index=False)
        return {"acao": acao, "ano": ano, "n": 0, "seg": 0.0, "obs": "sem dados suficientes"}
    prev = prever_ano(treino.to_numpy(float), val.to_numpy(float), look_back=cfg["look_back"],
                      dias_bloco=cfg["dias_bloco"], epocas_bloco=cfg["epocas_bloco"],
                      ultimo_bloco_parcial=cfg["ultimo_bloco_parcial"], faixa=cfg.get("faixa", 0.0))
    datas = list(treino.index) + list(val.index)
    linhas = [{"data": datas[r["alvo"]].date(), "acao": acao, "voto": CLASSE_PARA_VOTO[r["classe"]],
               "data_emissao": datas[r["fim_janela"]].date(), "classe": r["classe"],
               "p_queda": round(r["p0"], 4), "p_estavel": round(r["p1"], 4), "p_alta": round(r["p2"], 4),
               "bloco": r["bloco"]} for r in prev]
    tmp = arq.with_suffix(".tmp")
    pd.DataFrame(linhas, columns=colunas).to_csv(tmp, index=False)
    tmp.replace(arq)
    blocos = 1 + max((r["bloco"] for r in prev), default=-1)
    return {"acao": acao, "ano": ano, "n": len(linhas), "seg": time.time() - t0,
            "obs": f"treino {len(treino)} pregões, {blocos} blocos"}


def juntar(pasta: Path = SAIDA, destino: Path | None = None) -> pd.DataFrame:
    partes = [pd.read_csv(f) for f in sorted(pasta.glob("*/*.csv"))]
    partes = [p for p in partes if len(p)]
    if not partes:
        return pd.DataFrame()
    d = pd.concat(partes, ignore_index=True).sort_values(["acao", "data"])
    d = d.drop_duplicates(["acao", "data"], keep="last")
    d.assign(modelo="LSTM")[["data", "acao", "modelo", "voto"]].to_csv(
        destino or (SINAIS / "votos_LSTM.csv"), index=False)
    return d


def acerto(d: pd.DataFrame, fech: pd.DataFrame) -> pd.DataFrame:
    """Acerto de direção do voto com data d contra o movimento real de d para d+1."""
    import numpy as np
    out = []
    for acao, g in d.groupby("acao"):
        s = fech[acao].dropna()
        dd = pd.to_datetime(g["data"])
        real = np.sign(s.shift(-1).reindex(dd).to_numpy() - s.reindex(dd).to_numpy())
        ok = ~np.isnan(real)
        v = g["voto"].to_numpy()
        out.append({"acao": acao, "dias": int(ok.sum()), "acerto_%": round(100 * float((v[ok] == real[ok]).mean()), 1),
                    "alta_%": round(100 * float((v == 1).mean()), 1), "estavel_%": round(100 * float((v == 0).mean()), 1),
                    "baixa_%": round(100 * float((v == -1).mean()), 1)})
    return pd.DataFrame(out).set_index("acao")


def ler_cfg() -> dict:
    import yaml
    c = yaml.safe_load(open(RAIZ / "config" / "parametros.yaml", encoding="utf-8")).get("votos_lstm", {})
    return {"look_back": int(c.get("look_back", 5)), "dias_bloco": int(c.get("dias_bloco", 30)),
            "epocas_bloco": int(c.get("epocas_bloco", 10)),
            "ultimo_bloco_parcial": bool(c.get("ultimo_bloco_parcial", True))}


def main():
    from homero.dados import UNIVERSO
    ap = argparse.ArgumentParser()
    ap.add_argument("--piloto", action="store_true", help="WEGE3 x 2021, para medir o tempo")
    ap.add_argument("--acoes", nargs="*", default=None)
    ap.add_argument("--anos", nargs="*", type=int, default=list(range(2018, 2025)))
    ap.add_argument("--faixa", type=float, default=0.0, help="faixa de estabilidade, ex. 0.005 = ±0,5%% (0 = original)")
    ap.add_argument("--processos", type=int, default=max(1, ((os.cpu_count() or 2) - 1) // 2))
    a = ap.parse_args()
    acoes = ["WEGE3"] if a.piloto else (a.acoes or UNIVERSO)
    anos = [2021] if a.piloto else a.anos
    cfg = ler_cfg()
    cfg["faixa"] = a.faixa
    base = pasta_sinais(a.faixa)
    pasta = base / "lstm"
    threads = max(1, ((os.cpu_count() or 2) - 1) // a.processos)
    fech = carregar_precos()
    tarefas = [(ac, ano) for ac in acoes for ano in anos if not (pasta / ac / f"{ano}.csv").exists()]
    total = len(acoes) * len(anos)
    print(f"\nLSTM | look_back {cfg['look_back']} | treino 12 meses | blocos de {cfg['dias_bloco']} pregões"
          f" | até {cfg['epocas_bloco']} épocas por bloco | CPU"
          + (f" | estável = variação até ±{100 * a.faixa:g}%" if a.faixa > 0 else ""))
    print(f"{total} tarefas (ação x ano); já feitas: {total - len(tarefas)}; faltam: {len(tarefas)}")
    print(f"Usando {a.processos} processo(s) com {threads} thread(s) cada. Pode minimizar; NÃO feche.\n")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.processos) as ex:
        futs = {ex.submit(tarefa, ac, ano, fech[ac], cfg, str(pasta), threads): (ac, ano) for ac, ano in tarefas}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
                msg = f"{r['acao']:7s} {r['ano']}  {r['n']:3d} votos  {r['seg']:6.1f}s  {r['obs']}"
            except Exception as e:  # noqa: BLE001
                ac, ano = futs[f]
                msg = f"{ac:7s} {ano}  ERRO: {e}"
            dec = time.time() - t0
            print(f"[{k:4d}/{len(tarefas)}] {msg}   | decorrido {dec / 60:5.1f} min, "
                  f"faltam ~{dec / k * (len(tarefas) - k) / 3600:4.1f} h", flush=True)
    d = juntar(pasta, base / "votos_LSTM.csv")
    if d.empty:
        print("Nenhum voto gerado.")
        return
    print(f"\nVotos gravados em {(base / 'votos_LSTM.csv').relative_to(RAIZ)} ({len(d)} linhas).")
    ac = acerto(d[d.acao.isin(acoes)], fech)
    print("\nAcerto de direção (sem o filtro do comitê):")
    print(ac.to_string())
    print(f"\nMédia: {ac['acerto_%'].mean():.1f}%")
    if a.piloto and tarefas:
        seg = time.time() - t0
        n = len(UNIVERSO) * 7
        print(f"\nTEMPO: {seg:.0f} s para 1 ação x 1 ano. Estimativa para 47 ações x 2018-2024 ({n} tarefas)"
              f" com {a.processos} processo(s): ~{seg * n / a.processos / 3600:.1f} h")


if __name__ == "__main__":
    main()
