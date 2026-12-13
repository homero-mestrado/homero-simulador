"""Testes estatísticos e regra de maioria mínima do comitê (13/12/2026)."""
import numpy as np
import pandas as pd

from homero.sinais import comite_em_lote
from homero.testes import holm, mcnemar, sharpe_diff


def test_sharpe_igual_da_diferenca_zero():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=600)
    r = pd.Series(rng.normal(0.0005, 0.01, 600), index=idx)
    t = sharpe_diff(r, r, pd.Series(0.0, index=idx))
    assert abs(t["diferenca"]) < 1e-12


def test_sharpe_maior_e_detectado():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2015-01-01", periods=3000)
    a = pd.Series(rng.normal(0.0010, 0.01, 3000), index=idx)
    b = pd.Series(rng.normal(-0.0005, 0.01, 3000), index=idx)
    t = sharpe_diff(a, b, pd.Series(0.0, index=idx))
    assert t["diferenca"] > 0 and t["p_unilateral"] < 0.01


def test_holm_e_mcnemar():
    adj = holm(pd.Series({"a": 0.01, "b": 0.04, "c": 0.03}))
    assert np.isclose(adj["a"], 0.03) and np.isclose(adj["c"], 0.06) and np.isclose(adj["b"], 0.06)
    assert mcnemar(np.array([True] * 30 + [False] * 5), np.array([False] * 30 + [True] * 5))["p"] < 0.001


def test_maioria_minima_de_tres():
    idx = pd.to_datetime(["2020-01-02"])
    um_voto = {"A": pd.DataFrame({"X": [1.0]}, index=idx), "B": pd.DataFrame({"X": [np.nan]}, index=idx)}
    assert comite_em_lote(um_voto, 0.9)[0].iloc[0, 0] == 1            # sem a regra: decide com 1 voto
    assert comite_em_lote(um_voto, 0.9, min_maioria=3)[0].iloc[0, 0] == 9  # com a regra: veto
