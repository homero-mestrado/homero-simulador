"""LSTM: rótulos, sequências, cobertura do ano e alinhamento das datas; e leitura dos votos."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "adaptadores" / "lstm"))
from lstm_grupo import CLASSE_PARA_VOTO, create_sequences, rotulos  # noqa: E402

from homero.sinais import ler_votos  # noqa: E402


def test_rotulos_como_no_original():
    c = np.array([10, 11, 11, 9, 9.5])
    assert rotulos(c).tolist() == [2, 1, 0, 2, 1]          # último = 1 (np.where com NaN), como no grupo


def test_sequencia_rotulo_pula_um_dia():
    c = np.arange(10, dtype=float)
    X, y = create_sequences(c, np.arange(10), 5)
    assert X[0].tolist() == [0, 1, 2, 3, 4] and y[0] == 5  # janela termina em t=4; rótulo do dia 5 (5 -> 6)


def test_mapa_de_votos():
    assert CLASSE_PARA_VOTO == {2: 1, 1: 0, 0: -1}


def test_prever_ano_cobre_todos_os_dias_e_alinha():
    pytest.importorskip("tensorflow")
    import tensorflow as tf
    from lstm_grupo import prever_ano
    tf.keras.utils.set_random_seed(1)
    rng = np.random.default_rng(0)
    tr, va = 10 + rng.normal(0, 1, 60).cumsum() * 0.1, 10 + rng.normal(0, 1, 47).cumsum() * 0.1
    r = prever_ano(tr, va, look_back=5, dias_bloco=20, epocas_bloco=1)
    assert len(r) == len(va)                                 # inclui o bloco incompleto (20 + 20 + 7)
    assert [x["bloco"] for x in r][-1] == 2
    assert r[0]["fim_janela"] == len(tr) - 1 and r[0]["alvo"] == len(tr)   # voto do 1º dia do ano vem do último do treino


def test_ler_votos_ignora_variantes(tmp_path):
    base = pd.DataFrame({"data": ["2019-01-02"], "acao": ["PETR4"], "modelo": ["ARIMA"], "voto": [1]})
    base.to_csv(tmp_path / "votos_ARIMA.csv", index=False)
    base.assign(voto=-1).to_csv(tmp_path / "votos_ARIMA_6m.csv", index=False)
    v = ler_votos(tmp_path)
    assert len(v) == 1 and v.voto.iloc[0] == 1
