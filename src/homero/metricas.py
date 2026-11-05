"""Módulo 8 — Métricas de desempenho e de previsão (seção 4.10)."""
from __future__ import annotations

import numpy as np
import pandas as pd

DIAS_ANO = 252


def resumo_retornos(r: pd.Series, cdi: pd.Series) -> dict:
    """Métricas de uma série de retornos diários (já líquidos de custo, se for o caso).

    Sharpe = média(r - CDI) / desvio(r - CDI) x √252  (excesso sobre o CDI, anualizado)
    MDD    = maior queda do pico ao vale do patrimônio acumulado
    CVaR95 = média dos 5% piores retornos diários (em %, positivo = perda)
    """
    r = r.dropna()
    c = cdi.reindex(r.index).fillna(0.0)
    if len(r) < 2:
        return {}
    excesso = r - c
    patrimonio = (1 + r).cumprod()
    pico = patrimonio.cummax()
    anos = len(r) / DIAS_ANO
    total = patrimonio.iloc[-1] - 1
    q = r.quantile(0.05)
    dp = excesso.std(ddof=1)
    return {
        "retorno_total_%": 100 * total,
        "retorno_anual_%": 100 * ((1 + total) ** (1 / anos) - 1) if anos > 0 else np.nan,
        "vol_anual_%": 100 * r.std(ddof=1) * np.sqrt(DIAS_ANO),
        "sharpe": excesso.mean() / dp * np.sqrt(DIAS_ANO) if dp > 0 else np.nan,
        "mdd_%": 100 * float((1 - patrimonio / pico).max()),
        "cvar95_%": -100 * float(r[r <= q].mean()),
        "dias": len(r),
    }


def acerto_cobertura(decisao: pd.DataFrame, fechamento: pd.DataFrame) -> dict:
    """Acerto do comitê só nos dias em que operou (decisão 1, 0 ou -1), e a cobertura.

    Real = sinal(fech[t+1] - fech[t]) no próximo pregão com negócio da ação.
    Vetos (9) não contam como erro nem acerto; dias sem voto (NaN) ficam fora.
    """
    acertos = dias_op = dias_validos = 0
    for acao in decisao.columns:
        s = fechamento[acao].dropna()
        if s.empty:
            continue
        real = np.sign(s.shift(-1) - s)
        d = decisao[acao].reindex(s.index)
        ok = d.notna() & real.notna()
        dias_validos += int(ok.sum())
        op = ok & (d != 9)
        dias_op += int(op.sum())
        acertos += int((d[op] == real[op]).sum())
    return {"acerto_%": 100 * acertos / dias_op if dias_op else np.nan,
            "cobertura_%": 100 * dias_op / dias_validos if dias_validos else np.nan,
            "dias_operados": dias_op}
