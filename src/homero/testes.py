"""Testes estatísticos das hipóteses (seção 4.11 do projeto; implementados em 13/12/2026).

H2 (principal): o Sharpe líquido da estratégia supera o do Buy and Hold.
    Ledoit e Wolf (2008), método delta com variância HAC (Newey-West), sobre os retornos diários em
    excesso ao CDI das duas carteiras nos mesmos dias. Com várias estratégias, os p-valores são
    corrigidos por Holm (as estratégias E5 a E10 foram criadas depois dos primeiros resultados).
H1: o comitê acerta mais que cada modelo isolado.
    McNemar nos dias em que o comitê operou (b = só o comitê acerta; c = só o modelo acerta),
    binomial exato se b + c < 25; e Pesaran-Timmermann (acerto de direção acima do acaso).
    Observação: os dias-ação não são independentes (as ações se movem juntas), então os p-valores
    usuais de H1 são otimistas.

Refinamentos (17/12/2026):
  - H2 também por bootstrap estudentizado em blocos circulares, como recomendam Ledoit e Wolf (2008,
    seção 3.2): preserva a dependência temporal e corrige o excesso de rejeição da versão assintótica.
  - H1 também por bootstrap de DIAS em blocos (todas as ações de um dia entram ou saem juntas, e blocos
    de dias seguidos preservam a dependência no tempo): p-valores que não supõem dias-ação independentes.
  - Comparação com preditores ingênuos (ingenuos.py): sempre alta, persistência, maioria 12 meses.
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


def _f_grad(m1, m2, g1, g2):
    s1, s2 = np.sqrt(g1 - m1 ** 2), np.sqrt(g2 - m2 ** 2)
    f = m1 / s1 - m2 / s2
    grad = np.stack([g1 / s1 ** 3, -g2 / s2 ** 3, -m1 / (2 * s1 ** 3), m2 / (2 * s2 ** 3)], axis=-1)
    return f, grad


def sharpe_diff_bootstrap(r1: pd.Series, r2: pd.Series, cdi: pd.Series, bloco: int = 5, n_boot: int = 4999,
                          semente: int = 20261217) -> dict:
    """Ledoit-Wolf (2008), seção 3.2: bootstrap estudentizado em blocos circulares para H0 Sharpe1 = Sharpe2.

    Erro-padrão original: HAC (Newey-West). Em cada reamostra, o erro-padrão vem das somas dos blocos
    (Psi* = média de zeta_j zeta_j', zeta_j = soma centrada do bloco / raiz(b)), como no artigo.
    p bilateral = (#{|d* - d|/ep* >= |d|/ep} + 1)/(B + 1);  p unilateral (H1: Sharpe1 > Sharpe2) idem sem módulo.
    """
    df = pd.concat([r1, r2], axis=1).dropna()
    c = cdi.reindex(df.index).fillna(0.0).to_numpy()
    x1, x2 = df.iloc[:, 0].to_numpy() - c, df.iloc[:, 1].to_numpy() - c
    Y = np.column_stack([x1, x2, x1 ** 2, x2 ** 2])
    T = len(Y)
    v = Y.mean(axis=0)
    d, g = _f_grad(*v)
    ep = float(np.sqrt(g @ _hac(Y) @ g / T))
    if not ep > 0:                                    # séries idênticas: diferença nula, nada a testar
        return {"diferenca": 0.0, "ep_hac": 0.0, "bloco": bloco, "reamostras": n_boot,
                "p_bilateral_boot": 1.0, "p_unilateral_boot": 1.0}
    t0 = d / ep
    n_bl = T // bloco
    Tb = n_bl * bloco
    rng = np.random.default_rng(semente)
    cont_bi = cont_uni = 0
    feitos = 0
    while feitos < n_boot:
        nb = min(1000, n_boot - feitos)
        ini = rng.integers(0, T, size=(nb, n_bl))
        idx = (ini[:, :, None] + np.arange(bloco)) % T                     # (nb, n_bl, bloco)
        Ys = Y[idx]                                                        # (nb, n_bl, bloco, 4)
        vs = Ys.reshape(nb, Tb, 4).mean(axis=1)
        z = (Ys - vs[:, None, None, :]).sum(axis=2) / np.sqrt(bloco)       # (nb, n_bl, 4)
        Psi = np.einsum("nli,nlj->nij", z, z) / n_bl
        ds, gs = _f_grad(vs[:, 0], vs[:, 1], vs[:, 2], vs[:, 3])
        eps = np.sqrt(np.einsum("ni,nij,nj->n", gs, Psi, gs) / Tb)
        ts = (ds - d) / eps
        cont_bi += int(np.sum(np.abs(ts) >= abs(t0)))
        cont_uni += int(np.sum(ts >= t0))
        feitos += nb
    return {"diferenca": d * np.sqrt(DIAS_ANO), "ep_hac": ep * np.sqrt(DIAS_ANO), "bloco": bloco, "reamostras": n_boot,
            "p_bilateral_boot": (cont_bi + 1) / (n_boot + 1), "p_unilateral_boot": (cont_uni + 1) / (n_boot + 1)}


def _bootstrap_dias(cont: np.ndarray, estat, n_boot: int = 4999, bloco: int = 10, semente: int = 20261217) -> dict:
    """Bootstrap de dias em blocos circulares. cont: (dias, k) contagens por dia; estat: função das somas.

    Teste unilateral de H0: estat = 0 contra estat > 0 pela distribuição centrada (estat* - estat).
    """
    D = len(cont)
    s0 = float(estat(cont.sum(axis=0)))
    n_bl = int(np.ceil(D / bloco))
    rng = np.random.default_rng(semente)
    ini = rng.integers(0, D, size=(n_boot, n_bl))
    idx = ((ini[:, :, None] + np.arange(bloco)) % D).reshape(n_boot, -1)[:, :D]
    somas = cont[idx].sum(axis=1)                                          # (n_boot, k)
    sb = np.array([estat(x) for x in somas])
    p = (np.sum(sb - s0 >= s0) + 1) / (n_boot + 1)
    lo, hi = np.percentile(sb, [2.5, 97.5])
    return {"estat": s0, "p_boot": float(p), "ic95_inf": float(lo), "ic95_sup": float(hi)}


def _dif_acerto(s):            # s = (b, c, n): diferença de acerto entre A e B nos dias comuns
    return (s[0] - s[1]) / s[2] if s[2] > 0 else np.nan


def _pt_excesso(s):            # s = (n11, n10, n01, n00), y = alta real, x = alta prevista: P - P*
    n = s.sum()
    P = (s[0] + s[3]) / n
    py, px = (s[0] + s[2]) / n, (s[0] + s[1]) / n
    return P - (py * px + (1 - py) * (1 - px))


def mcnemar_por_dia(acerto_a: np.ndarray, acerto_b: np.ndarray, msk: np.ndarray, **kw) -> dict:
    """Matrizes (dias x ações). Diferença de acerto A - B nos dias-ação de msk, bootstrap de dias."""
    b = (acerto_a & ~acerto_b & msk).sum(axis=1)
    c = (~acerto_a & acerto_b & msk).sum(axis=1)
    n = msk.sum(axis=1)
    cont = np.column_stack([b, c, n]).astype(float)
    cont = cont[n > 0]
    r = _bootstrap_dias(cont, _dif_acerto, **kw)
    r["dias"] = int(len(cont))
    return r


def pt_por_dia(prev: np.ndarray, real: np.ndarray, msk: np.ndarray, **kw) -> dict:
    """Excesso de acerto sobre o acaso (P - P*, Pesaran-Timmermann) com bootstrap de dias."""
    y, x = real > 0, prev > 0
    cont = np.column_stack([(y & x & msk).sum(1), (~y & x & msk).sum(1),
                            (y & ~x & msk).sum(1), (~y & ~x & msk).sum(1)]).astype(float)
    cont = cont[cont.sum(axis=1) > 0]
    return _bootstrap_dias(cont, _pt_excesso, **kw)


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


def teste_h1(decisao: pd.DataFrame, paineis: dict, fechamento: pd.DataFrame, anos, ingenuos: dict | None = None,
             n_boot: int = 4999, bloco_dias: int = 10) -> pd.DataFrame:
    """Comitê x cada modelo e x cada preditor ingênuo, só nos dias em que o comitê operou (sem veto).

    Colunas: acertos, b e c, p McNemar (supõe dias-ação independentes) e, com bootstrap de dias em blocos,
    a diferença de acerto (pontos percentuais), seu IC 95% e o p unilateral (comitê acerta mais).
    attrs: 'pt' (P-T usual), 'pt_dias' (P-T por bootstrap de dias), 'acertos' (cada fonte em todos os
    dias em que votou: acerto, cobertura e P-T por dia).
    """
    T = decisao.index.year.isin(anos)
    dec = decisao[T]
    real = np.sign(fechamento.shift(-1) - fechamento).reindex_like(dec)
    op = dec.notna() & (dec != 9) & real.notna()
    R = real.to_numpy()
    acerto_c_mat = (dec == real).to_numpy()
    fontes = {**paineis, **(ingenuos or {})}
    linhas = []
    for nome, p in fontes.items():
        pm = p.reindex_like(dec)
        mskm = (op & pm.notna()).to_numpy()
        a_m_mat = (pm == real).to_numpy()
        a_c, a_m = acerto_c_mat[mskm], a_m_mat[mskm]
        mc = mcnemar(a_c, a_m)
        bd = mcnemar_por_dia(acerto_c_mat, a_m_mat, mskm, n_boot=n_boot, bloco=bloco_dias)
        linhas.append({"comparado com": nome, "tipo": "técnica" if nome in paineis else "ingênuo",
                       "dias-ação": int(mskm.sum()), "acerto comitê %": 100 * a_c.mean(),
                       "acerto do outro %": 100 * a_m.mean(), "só comitê acerta (b)": mc["b"],
                       "só o outro acerta (c)": mc["c"], "p McNemar": mc["p"],
                       "diferença (p.p.)": 100 * bd["estat"], "IC95% inf": 100 * bd["ic95_inf"],
                       "IC95% sup": 100 * bd["ic95_sup"], "p bootstrap por dia": bd["p_boot"]})
    t = pd.DataFrame(linhas).set_index("comparado com")
    dir_ok = (op & dec.isin([1, -1]) & real.isin([1, -1])).to_numpy()
    D = dec.to_numpy()
    t.attrs["pt"] = pesaran_timmermann(D[dir_ok], R[dir_ok])
    t.attrs["pt_dias"] = pt_por_dia(np.nan_to_num(D), np.nan_to_num(R), dir_ok, n_boot=n_boot, bloco=bloco_dias)
    t.attrs["acerto_comite_todos_%"] = 100 * float(acerto_c_mat[op.to_numpy()].mean())
    # cada fonte sozinha, em todos os dias em que votou (sem o filtro do comitê)
    base = real.notna()
    ac = []
    for nome, p in {"Comitê (dias sem veto)": dec.where(dec != 9), **fontes}.items():
        pm = p.reindex_like(dec)
        msk = (base & pm.notna()).to_numpy()
        a = (pm == real).to_numpy()[msk]
        dd = (msk & pm.isin([1, -1]).to_numpy() & real.isin([1, -1]).to_numpy())
        P = pm.to_numpy()
        pt = pesaran_timmermann(P[dd], R[dd])
        ptd = pt_por_dia(np.nan_to_num(P), np.nan_to_num(R), dd, n_boot=n_boot, bloco=bloco_dias)
        ac.append({"fonte": nome, "dias-ação": int(msk.sum()), "cobertura %": 100 * msk.sum() / base.to_numpy().sum(),
                   "acerto %": 100 * a.mean(), "% votos de alta": 100 * float((pm.to_numpy()[msk] == 1).mean()),
                   "excesso sobre o acaso (p.p.)": 100 * ptd["estat"], "p P-T usual": pt["p"],
                   "p P-T por dia": ptd["p_boot"]})
    t.attrs["acertos"] = pd.DataFrame(ac).set_index("fonte")
    return t
