import itertools

import numpy as np
import pandas as pd
import pytest

from homero.carteira import Mercado, exposicao_fixa, rodar_estrategia
from homero.comite import decidir
from homero.metricas import acerto_cobertura, resumo_retornos
from homero.motor import ConfigMotor
from homero.sinais import CODIGO_VETO, comite_em_lote


def test_comite_em_lote_igual_ao_comite_unitario():
    """Todas as combinações de 4 votos: o comitê vetorizado decide igual a comite.decidir."""
    combos = list(itertools.product([1, 0, -1], repeat=4))
    idx = pd.RangeIndex(len(combos))
    paineis = {f"M{i}": pd.DataFrame({"X": [c[i] for c in combos]}, index=idx, dtype=float) for i in range(4)}
    dec, H, _ = comite_em_lote(paineis, 0.9)
    for j, c in enumerate(combos):
        h, d = decidir(c, 0.9)
        assert H.iloc[j, 0] == pytest.approx(h)
        assert dec.iloc[j, 0] == (CODIGO_VETO if d is None else d)


def test_voto_ausente_e_sem_voto():
    idx = pd.RangeIndex(2)
    p = {"A": pd.DataFrame({"X": [1, np.nan]}, index=idx), "B": pd.DataFrame({"X": [np.nan, np.nan]}, index=idx)}
    dec, H, n = comite_em_lote(p, 0.9)
    assert dec.iloc[0, 0] == 1 and n.iloc[0, 0] == 1       # só um modelo votou: vale o voto dele
    assert np.isnan(dec.iloc[1, 0])                        # ninguém votou: sem sinal


def _mercado(precos: dict, anos=(2020,)):
    idx = pd.bdate_range(f"{anos[0]}-01-01", f"{anos[-1]}-12-31")
    fe = pd.DataFrame({a: np.resize(np.asarray(v, float), len(idx)) for a, v in precos.items()}, index=idx)
    cdi = pd.Series(0.0004, index=idx)
    return Mercado(abertura=fe.copy(), fechamento=fe, cdi=cdi, grupos={"G": list(precos)})


def test_tudo_vetado_rende_cdi():
    m = _mercado({"A": np.linspace(10, 20, 300), "B": np.linspace(20, 10, 300)})
    veto = pd.DataFrame(CODIGO_VETO, index=m.fechamento.index, columns=["A", "B"], dtype=float)
    r = rodar_estrategia([2020], "E1", veto, m, ConfigMotor(capital=1.0))["retornos"]
    assert (1 + r).prod() == pytest.approx((1 + m.cdi).prod(), rel=1e-9)


def test_buy_and_hold_sem_custo_e_media_das_acoes():
    """B&H sem custo: compra na abertura do 2º pregão e vende no último fechamento, pesos iguais."""
    m = _mercado({"A": np.linspace(10, 20, 300), "B": np.linspace(20, 15, 300)})
    sem = pd.DataFrame(np.nan, index=m.fechamento.index, columns=["A", "B"])
    r = rodar_estrategia([2020], "BH", sem, m, ConfigMotor(capital=1.0, custo=0.0))["retornos"]
    f = m.fechamento
    esperado = 0.5 * (f["A"].iloc[-1] / f["A"].iloc[1]) * (1 + m.cdi.iloc[0]) + \
        0.5 * (f["B"].iloc[-1] / f["B"].iloc[1]) * (1 + m.cdi.iloc[0])
    assert (1 + r).prod() == pytest.approx(esperado, rel=1e-9)


def test_sharpe_invariante_a_exposicao():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=500)
    cdi = pd.Series(0.0003, index=idx)
    r = pd.Series(rng.normal(0.0006, 0.015, 500), index=idx)
    s1 = resumo_retornos(r, cdi)["sharpe"]
    s2 = resumo_retornos(exposicao_fixa(r, cdi, 0.3), cdi)["sharpe"]
    assert s1 == pytest.approx(s2, rel=1e-9)


def test_acerto_ignora_vetos():
    idx = pd.bdate_range("2020-01-01", periods=5)
    fe = pd.DataFrame({"A": [10, 11, 12, 11, 12]}, index=idx, dtype=float)
    dec = pd.DataFrame({"A": [1, CODIGO_VETO, 1, 1, np.nan]}, index=idx, dtype=float)
    a = acerto_cobertura(dec, fe)
    assert a["dias_operados"] == 3 and a["acerto_%"] == pytest.approx(100 * 2 / 3)
    assert a["cobertura_%"] == pytest.approx(75.0)


def test_acao_sozinha_tudo_vetado_rende_cdi():
    from homero.carteira import rodar_acao
    m = _mercado({"A": np.linspace(10, 20, 300)})
    veto = pd.DataFrame(CODIGO_VETO, index=m.fechamento.index, columns=["A"], dtype=float)
    r = rodar_acao("A", [2020], "E1", veto, m, ConfigMotor(capital=1.0))
    assert (1 + r["retornos"]).prod() == pytest.approx((1 + m.cdi).prod(), rel=1e-9)
    assert r["ordens"] == 0
