import numpy as np
import pandas as pd
import pytest

from homero.conferencia import degraus


def _series(n=200, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    preco = 20 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    return pd.Series(preco, index=idx)


def test_series_iguais_sem_alerta():
    s = _series()
    assert degraus(s, s * 1.0001).empty


def test_bonificacao_esquecida_e_detectada():
    ref = _series()                       # referência já ajustada (contínua)
    nossa = ref.copy()
    nossa.iloc[:120] *= 1.10              # esquecemos uma bonificação de 10% com data ex no pregão 120
    d = degraus(nossa, ref)
    assert len(d) == 1
    assert d.loc[0, "data"] == ref.index[120].date()
    assert d.loc[0, "fator_sugerido"] == pytest.approx(1.10, abs=0.002)


def test_um_dia_ruim_nao_alerta():
    ref = _series()
    nossa = ref.copy()
    nossa.iloc[80] *= 1.20                # erro isolado de um dia (não é evento)
    assert degraus(nossa, ref).empty
