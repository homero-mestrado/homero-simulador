"""Testes estatísticos das hipóteses (seção 4.11 do projeto; implementados em 13/12/2026).

H2 (principal): o Sharpe líquido da estratégia supera o do Buy and Hold.
    Ledoit e Wolf (2008), método delta com variância HAC (Newey-West), sobre os retornos diários em
    excesso ao CDI das duas carteiras nos mesmos dias. Com várias estratégias, os p-valores são
    corrigidos por Holm (as estratégias E5 a E10 foram criadas depois dos primeiros resultados).
H1: o comitê acerta mais que cada modelo isolado.
    McNemar nos dias em que o comitê operou (b = só o comitê acerta; c = só o modelo acerta),
    binomial exato se b + c < 25; e Pesaran-Timmermann (acerto de direção acima do acaso).
    Observação: os dias-ação não são independentes (as ações se movem juntas), então os p-valores
    de H1 são otimistas; a especificação prevê agrupar por dia como refinamento.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

DIAS_ANO = 252


def _hac(Y: np.ndarray, lags: int | None = None) -> np.ndarray:
    """Matriz de covariância de longo prazo (Newey-West, kernel de Bartlett) das colunas de Y."""
    T = len(Y)
    Y = Y - Y.mean(axis=0)
    if lags is None:
        lags = int(np.floor(4 * (T / 100) ** (2 / 9)))
    S = Y.T @ Y / T
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = Y[l:].T @ Y[:-l] / T
        S += w * (G + G.T)
    return S


def sharpe_diff(r1: pd.Series, r2: pd.Series, cdi: pd.Series) -> dict:
    """Ledoit-Wolf (2008): H0 Sharpe1 = Sharpe2. Retorna Sharpes anualizados, diferença, EP e p-valor."""
    df = pd.concat([r1, r2], axis=1).dropna()
    c = cdi.reindex(df.index).fillna(0.0).to_numpy()
    x1, x2 = df.iloc[:, 0].to_numpy() - c, df.iloc[:, 1].to_numpy() - c
    T = len(x1)
    m1, m2 = x1.mean(), x2.mean()
    g1, g2 = (x1 ** 2).mean(), (x2 ** 2).mean()
    s1, s2 = np.sqrt(g1 - m1 ** 2), np.sqrt(g2 - m2 ** 2)
    delta = m1 / s1 - m2 / s2
    grad = np.array([g1 / s1 ** 3, -g2 / s2 ** 3, -m1 / (2 * s1 ** 3), m2 / (2 * s2 ** 3)])
    Y = np.column_stack([x1, x2, x1 ** 2, x2 ** 2])
    Psi = _hac(Y)
    ep = float(np.sqrt(grad @ Psi @ grad / T))
    z = delta / ep if ep > 0 else np.nan
    return {"sharpe_estrategia": m1 / s1 * np.sqrt(DIAS_ANO), "sharpe_bh": m2 / s2 * np.sqrt(DIAS_ANO),
            "diferenca": delta * np.sqrt(DIAS_ANO), "ep": ep * np.sqrt(DIAS_ANO),
            "p_bilateral": float(2 * stats.norm.sf(abs(z))), "p_unilateral": float(stats.norm.sf(z)), "dias": T}


def holm(pvals: pd.Series) -> pd.Series:
    """Correção de Holm-Bonferroni para várias comparações."""
    p = pvals.dropna().sort_values()
    m = len(p)
    adj, acc = {}, 0.0
    for i, (k, v) in enumerate(p.items()):
        acc = max(acc, min(1.0, (m - i) * v))
        adj[k] = acc
    return pd.Series(adj).reindex(pvals.index)


def mcnemar(acerto_a: np.ndarray, acerto_b: np.ndarray) -> dict:
    """McNemar pareado. b = só A acerta; c = só B acerta."""
    b = int(np.sum(acerto_a & ~acerto_b))
    c = int(np.sum(~acerto_a & acerto_b))
    if b + c == 0:
        return {"b": b, "c": c, "p": np.nan, "metodo": "—"}
    if b + c < 25:
        p = float(stats.binomtest(b, b + c, 0.5).pvalue)
        return {"b": b, "c": c, "p": p, "metodo": "binomial exato"}
    chi2 = (b - c) ** 2 / (b + c)
    return {"b": b, "c": c, "p": float(stats.chi2.sf(chi2, 1)), "metodo": "qui-quadrado"}


def pesaran_timmermann(prev: np.ndarray, real: np.ndarray) -> dict:
    """Teste de Pesaran-Timmermann (1992) para acerto de direção (alta x não alta) acima do acaso."""
    y, x = (real > 0).astype(float), (prev > 0).astype(float)
    n = len(y)
    if n < 10:
        return {"acerto_%": np.nan, "estatistica": np.nan, "p": np.nan}
    P = np.mean(y == x)
    py, px = y.mean(), x.mean()
    Pstar = py * px + (1 - py) * (1 - px)
    vP = Pstar * (1 - Pstar) / n
    vPs = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
           + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    d = vP - vPs
    est = (P - Pstar) / np.sqrt(d) if d > 0 else np.nan
    return {"acerto_%": 100 * P, "estatistica": float(est), "p": float(stats.norm.sf(est)) if d > 0 else np.nan}


def teste_h1(decisao: pd.DataFrame, paineis: dict, fechamento: pd.DataFrame, anos) -> pd.DataFrame:
    """Comitê x cada modelo, só nos dias em que o comitê operou (alta/baixa/estável, sem veto)."""
    T = decisao.index.year.isin(anos)
    dec = decisao[T]
    real = np.sign(fechamento.shift(-1) - fechamento).reindex_like(dec)
    op = dec.notna() & (dec != 9) & real.notna()
    linhas = []
    acerto_c = (dec == real).to_numpy()[op.to_numpy()]
    for mod, p in paineis.items():
        pm = p.reindex_like(dec)
        msk = (op & pm.notna()).to_numpy()
        a_c = (dec == real).to_numpy()[msk]
        a_m = (pm == real).to_numpy()[msk]
        mc = mcnemar(a_c, a_m)
        linhas.append({"modelo": mod, "dias": int(msk.sum()), "acerto comitê %": 100 * a_c.mean(),
                       "acerto modelo %": 100 * a_m.mean(), "só comitê acerta (b)": mc["b"],
                       "só modelo acerta (c)": mc["c"], "p McNemar": mc["p"]})
    t = pd.DataFrame(linhas).set_index("modelo")
    dir_ok = op & dec.isin([1, -1]) & real.isin([1, -1])
    pt = pesaran_timmermann(dec.to_numpy()[dir_ok.to_numpy()], real.to_numpy()[dir_ok.to_numpy()])
    t.attrs["pt"] = pt
    t.attrs["acerto_comite_todos_%"] = 100 * float(acerto_c.mean())
    return t
