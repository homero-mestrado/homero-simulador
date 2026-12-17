"""Preditores ingênuos (17/12/2026): referências sem modelo para o acerto do comitê e das técnicas.

Cada um produz, para cada ação e pregão t, um "voto" em {1, 0, -1} sobre a direção de t para t+1,
usando só informação até o fechamento de t (mesma convenção dos votos das técnicas):

  - Sempre alta     : +1 em todo pregão com preço. Acerta a fração de dias de alta.
  - Persistência    : repete a direção do próprio dia, sinal(F_t - F_{t-1}) (momento de 1 dia).
                      F_{t-1} é o último fechamento com negócio antes de t.
  - Maioria 12 meses: a direção mais frequente nos últimos 252 pregões com negócio, até t
                      (classe majoritária). Empate: +1, depois -1, depois 0.

Nenhum deles mexe nos votos das técnicas. Servem para responder: "acertar X% é muito ou pouco?".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

JANELA_MAIORIA = 252


def direcao_realizada(fechamento: pd.DataFrame) -> pd.DataFrame:
    """Direção de t para t+1 (o que um voto com data t tenta prever). NaN se não houver t+1 com negócio."""
    return np.sign(fechamento.shift(-1) - fechamento)


def sempre_alta(fechamento: pd.DataFrame) -> pd.DataFrame:
    return fechamento.notna().astype(float).where(fechamento.notna())


def persistencia(fechamento: pd.DataFrame) -> pd.DataFrame:
    anterior = fechamento.ffill().shift(1)
    return np.sign(fechamento - anterior).where(fechamento.notna() & anterior.notna())


def maioria(fechamento: pd.DataFrame, janela: int = JANELA_MAIORIA) -> pd.DataFrame:
    d = persistencia(fechamento)                     # direção de cada dia (t-1 -> t), conhecida em t
    out = pd.DataFrame(np.nan, index=d.index, columns=d.columns)
    for a in d.columns:
        s = d[a].dropna()
        if s.empty:
            continue
        cont = {v: (s == v).astype(float).rolling(janela, min_periods=60).sum() for v in (1.0, -1.0, 0.0)}
        c = pd.DataFrame(cont).dropna()
        if c.empty:
            continue
        voto = c.idxmax(axis=1)                        # idxmax devolve a 1ª coluna no empate (+1, -1, 0)
        out.loc[voto.index, a] = voto.astype(float)
    return out


def todos(fechamento: pd.DataFrame) -> dict:
    return {"Sempre alta": sempre_alta(fechamento),
            "Persistência": persistencia(fechamento),
            "Maioria 12 meses": maioria(fechamento)}
