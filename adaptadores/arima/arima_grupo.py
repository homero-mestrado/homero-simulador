"""Núcleo do ARIMA automático do grupo (arima-stock-tool / arima_auto), reproduzido sem MongoDB.

Fonte: projeto-arima.zip -> arima-stock-tool-main/arima_auto/core/forecasting.py (Nascimento, 2025).
Mantido IGUAL ao original no que define o modelo:
  - grade p ∈ 0..5, d ∈ 0..2, q ∈ 0..5 (p = q = 0 descartado);
  - modelo "aprovado" = convergiu + estacionário (ADF p<0,05 e KPSS p>0,05 após diferenciar)
    + coeficientes significativos (regra do último coeficiente ou ≥70%) + raízes fora do círculo
    unitário + resíduos ruído branco (Ljung-Box com correção);
  - escolhe o aprovado de menor AIC; se nenhum, fallback em camadas (igual ao original);
  - previsão 1 passo à frente reajustando o modelo a cada dia com todos os dados até a véspera.
Mudanças (só de infraestrutura): dados vêm do painel ajustado do simulador; o paralelismo é
por (ação, trimestre) em vez de por ordem; nada é gravado em logs/.
"""
from __future__ import annotations

import warnings
from itertools import product

import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

ALFA = 0.05
LIMIAR_SIGNIF = 0.7
GRADE = [o for o in product(range(6), range(3), range(6)) if not (o[0] == 0 and o[2] == 0)]


def _estacionaria(x: np.ndarray, d: int) -> bool:
    try:
        y = (x[d:] - x[:-d]) if d > 0 else x         # = Series.diff(d) do original (ver nota no fim)
        if len(y) < 10:
            return False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_p = adfuller(y)[1]
            kpss_p = kpss(y, regression="c", nlags="auto")[1]
        return bool(adf_p < ALFA and kpss_p > ALFA)
    except Exception:  # noqa: BLE001
        return False


def _coef_significativos(fit) -> bool:
    try:
        pv = fit.pvalues
        nomes = list(fit.model.param_names)
        ar = [n for n in nomes if n.startswith("ar.")]
        ma = [n for n in nomes if n.startswith("ma.")]
        todos = ar + ma
        if not todos:
            return True
        pv = dict(zip(nomes, np.asarray(pv)))
        ultimo_ok = True
        if ar and pv[max(ar, key=lambda s: int(s.split(".")[-1][1:]))] >= ALFA:
            ultimo_ok = False
        if ma and ultimo_ok and pv[max(ma, key=lambda s: int(s.split(".")[-1][1:]))] >= ALFA:
            ultimo_ok = False
        frac = sum(pv[n] < ALFA for n in todos) / len(todos)
        return bool(frac >= LIMIAR_SIGNIF or ultimo_ok)
    except Exception:  # noqa: BLE001
        return False


def _raizes_estaveis(fit) -> bool:
    try:
        for r in (getattr(fit, "arroots", None), getattr(fit, "maroots", None)):
            if r is not None and len(r) and np.any(np.abs(r) <= 1.0):
                return False
        return True
    except Exception:  # noqa: BLE001
        return False


def _ruido_branco(resid: np.ndarray) -> bool:
    try:
        resid = resid[~np.isnan(resid)]
        if len(resid) < 20:
            return False
        max_lags = min(20, len(resid) // 4)
        lags = [10, 15, max_lags] if max_lags >= 15 else [max_lags]
        for lag in lags:
            if lag < len(resid) // 2:
                p = acorr_ljungbox(resid, lags=[lag], return_df=True)["lb_pvalue"].iloc[0]
                if p < ALFA / np.sqrt(len(lags)):
                    return False
        return True
    except Exception:  # noqa: BLE001
        return False


def avaliar(x: np.ndarray, ordem) -> dict:
    d = {"ordem": ordem, "converged": False, "stationary": False, "coef": False, "roots": False,
         "white": False, "aic": np.inf, "success": False}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ARIMA(x, order=ordem).fit()
        d["converged"] = bool(fit.mle_retvals.get("converged", False) and np.isfinite(fit.aic))
        if not d["converged"]:
            return d
        d["aic"] = float(fit.aic)
        d["stationary"] = _estacionaria(x, ordem[1])
        d["coef"] = _coef_significativos(fit)
        d["roots"] = _raizes_estaveis(fit)
        d["white"] = _ruido_branco(np.asarray(fit.resid))
        d["success"] = all(d[k] for k in ("converged", "stationary", "coef", "roots", "white"))
    except Exception:  # noqa: BLE001
        pass
    return d


def escolher_ordem(x: np.ndarray):
    """Retorna (ordem, camada): camada 0 = aprovado em todos os critérios; 1-4 = fallbacks do original."""
    res = [avaliar(x, o) for o in GRADE]
    ok = [r for r in res if r["success"]]
    if ok:
        return min(ok, key=lambda r: r["aic"])["ordem"], 0
    conv = [r for r in res if r["converged"]]
    if conv:
        for camada, crit in enumerate([["stationary", "coef", "roots"], ["stationary", "coef"], ["stationary"], []], 1):
            f = [r for r in conv if all(r[c] for c in crit)]
            if f:
                return min(f, key=lambda r: r["aic"])["ordem"], camada
    for o in [(1, 1, 1), (0, 1, 1), (1, 1, 0), (2, 1, 1), (1, 1, 2), (0, 1, 0)]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ARIMA(x, order=o).fit()
            if fit.mle_retvals.get("converged", False) and np.isfinite(fit.aic):
                return o, 5
        except Exception:  # noqa: BLE001
            continue
    return (1, 1, 1), 6


def prever_um_passo(x: np.ndarray, ordem) -> float:
    """Previsão do próximo valor; se o ajuste falhar, persistência (último preço), como no original."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(ARIMA(x, order=ordem).fit().forecast(1)[0])
    except Exception:  # noqa: BLE001
        return float(x[-1])

# Nota: o original usa Series.diff(d), que para d = 2 calcula x[t] - x[t-2] (defasagem 2), e não a
# segunda diferença. Mantemos a MESMA escolha para reproduzir o critério de estacionariedade do grupo.
