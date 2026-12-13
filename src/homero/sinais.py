"""Módulo 2 — Sinais: lê os votos dos modelos (contrato de entrada) e aplica o comitê em lote.

Contrato de entrada: um CSV por modelo em dados/sinais/votos_<MODELO>.csv com as colunas
    data, acao, modelo, voto        (voto ∈ {1, 0, -1}; emitido após o fechamento de `data`)

Qualquer modelo — Python, PHP, R — entra no comitê só por gravar esse arquivo.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .comite import TAU_PADRAO

CODIGO_VETO = 9          # na matriz de decisões: 1, 0, -1, 9 (veto) ou NaN (sem nenhum voto)


def ler_votos(pasta="dados/sinais", modelos: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Junta os votos_*.csv da pasta. Retorna data, acao, modelo, voto."""
    arquivos = sorted(Path(pasta).glob("votos_*.csv"))
    partes = []
    for a in arquivos:
        nome = a.stem[len("votos_"):]
        df = pd.read_csv(a, usecols=["data", "acao", "modelo", "voto"], parse_dates=["data"])
        # Só vale o arquivo votos_<MODELO>.csv do próprio modelo. Variantes guardadas para comparação
        # (ex.: votos_ARIMA_6m.csv, com modelo = ARIMA) ficam de fora e não se misturam com a oficial.
        partes.append(df[df.modelo == nome])
    if not partes:
        return pd.DataFrame(columns=["data", "acao", "modelo", "voto"])
    v = pd.concat(partes, ignore_index=True)
    if modelos is not None:
        v = v[v.modelo.isin(list(modelos))]
    v["voto"] = v["voto"].astype(int)
    if not v["voto"].isin([-1, 0, 1]).all():
        raise ValueError("Há votos fora de {-1, 0, 1}")
    return v


def painel_votos(votos: pd.DataFrame, calendario: pd.DatetimeIndex, acoes: Iterable[str]) -> dict[str, pd.DataFrame]:
    """modelo -> DataFrame (data x ação) com o voto, NaN quando o modelo não votou."""
    acoes = list(acoes)
    out = {}
    for m, g in votos.groupby("modelo"):
        p = g.pivot_table(index="data", columns="acao", values="voto", aggfunc="last")
        out[m] = p.reindex(index=calendario, columns=acoes)
    return out


def votos_demonstracao(calendario: pd.DatetimeIndex, acoes: Iterable[str], modelos: Iterable[str],
                       semente: int = 20261109, p_estavel: float = 0.05) -> dict[str, pd.DataFrame]:
    """Votos ALEATÓRIOS para os modelos que ainda não existem. Só para demonstrar a estrutura.

    Cada dia: alta ou baixa com probabilidade (1 - p_estavel)/2 cada; estável com p_estavel.
    Não usam nenhuma informação de preço: o acerto esperado é ~50%.
    """
    rng = np.random.default_rng(semente)
    acoes = list(acoes)
    out = {}
    for m in modelos:
        x = rng.choice([1, 0, -1], size=(len(calendario), len(acoes)),
                       p=[(1 - p_estavel) / 2, p_estavel, (1 - p_estavel) / 2])
        out[f"{m}"] = pd.DataFrame(x, index=calendario, columns=acoes).astype(float)
    return out


def comite_em_lote(paineis: dict[str, pd.DataFrame], tau: float = TAU_PADRAO, min_maioria: int | None = None):
    """Aplica o comitê a todos os dias e ações de uma vez.

    Retorna (decisao, H, n_votos): DataFrames data x ação.
    decisao ∈ {1, 0, -1}, 9 = veto, NaN = nenhum modelo votou.
    Mesma regra de comite.decidir: H = -Σ p log2 p sobre os votos válidos; veto se H > tau;
    senão, a direção com mais votos.
    min_maioria: votos mínimos na direção vencedora (especificação: "3 ou 4 votos" com 4 modelos).
    Só faz diferença nos dias em que falta voto de algum modelo (ex.: 1 voto só no último pregão).
    """
    modelos = list(paineis)
    base = paineis[modelos[0]]
    cubo = np.stack([paineis[m].reindex_like(base).to_numpy(float) for m in modelos])   # modelo x data x ação
    n = np.sum(~np.isnan(cubo), axis=0)
    cont = {v: np.sum(cubo == v, axis=0) for v in (1, 0, -1)}
    with np.errstate(divide="ignore", invalid="ignore"):
        H = np.zeros(n.shape)
        for v in (1, 0, -1):
            p = np.where(n > 0, cont[v] / n, 0.0)
            H -= np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0.0)
    pilha = np.stack([cont[1], cont[0], cont[-1]])
    dirs = np.array([1, 0, -1])
    venc = dirs[np.argmax(pilha, axis=0)]
    dec = np.where(H > tau + 1e-12, CODIGO_VETO, venc).astype(float)
    if min_maioria is not None:
        dec[np.max(pilha, axis=0) < min_maioria] = CODIGO_VETO
    dec[n == 0] = np.nan
    H[n == 0] = np.nan
    mk = lambda a: pd.DataFrame(a, index=base.index, columns=base.columns)  # noqa: E731
    return mk(dec), mk(H), mk(n)
