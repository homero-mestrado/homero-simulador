import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).parents[1]
sys.path.insert(0, str(RAIZ / "adaptadores" / "markov"))
sys.path.insert(0, str(RAIZ))

import markov_grupo as mg  # noqa: E402
from simplex_uestla import EQ, GOE, resolver  # noqa: E402


def test_estados_primeiro_dia_e_estavel():
    # alta, baixa, igual -> [2 (fixo), 1, 3, 2]
    assert mg.estados_da_janela([10, 11, 10, 10]) == [2, 1, 3, 2]


def test_matriz_q1_soma_diagonal_do_ultimo_dia_e_linhas_somam_1():
    st = mg.estados_da_janela([10, 11, 12, 11, 12, 13])     # [2, 1, 1, 3, 1, 1]
    cont = [st.count(1), st.count(2), st.count(3)]
    q1 = mg.matriz_q1(st, cont)
    # transições: 2->1, 1->1, 1->3, 3->1, 1->1 e +1 em (1,1) pelo último dia
    assert q1[0] == pytest.approx([3 / 4, 0, 1 / 4])
    assert q1[1] == pytest.approx([1, 0, 0])
    assert q1[2] == pytest.approx([1, 0, 0])


def test_matriz_q2_pula_um_dia_e_soma_penultimo_e_ultimo():
    st = [2, 1, 1, 3, 1, 1]
    q2 = mg.matriz_q2(st)
    # pares (i, i+2): 2->1, 1->3, 1->1, 3->1 ; +1 em (1,1) penúltimo ; +1 em (1,1) último
    assert q2[0] == pytest.approx([3 / 4, 0, 1 / 4])
    assert q2[1] == pytest.approx([1, 0, 0])
    assert q2[2] == pytest.approx([1, 0, 0])


def test_empate_vai_para_o_indice_maior():
    assert mg._argmax_maior_indice([0.5, 0.0, 0.5]) == 2        # empate alta x baixa -> baixa
    assert mg._argmax_maior_indice([0.4, 0.4, 0.2]) == 1


def test_simplex_igual_a_biblioteca_php_do_grupo():
    """Casos gravados rodando a biblioteca PHP uestla/Simplex-Calculator (a do ic_markov)."""
    dados = json.loads((Path(__file__).parent / "casos_simplex_php.json").read_text())
    for caso, esperado in zip(dados["casos"], dados["php"]):
        restr = []
        for a1, a2, b in caso:
            restr.append(({"x1": a1, "x2": a2, "x3": 1}, GOE, b))
            restr.append(({"x1": -a1, "x2": -a2, "x3": 1}, GOE, -b))
        restr.append(({"x1": 1, "x2": 1, "x3": 0}, EQ, 1))
        r = resolver({"x1": 0, "x2": 0, "x3": -1}, restr)
        assert ",".join(str(v) for v in r.values()) == esperado, caso


def test_voto_do_arima_segue_a_tendencia_prevista_do_grupo():
    from gerar_votos_arima import _voto_do_grupo
    p = pd.DataFrame({"data": range(5), "acao": "X", "modelo": "ARIMA",
                      "previsao": [10.0, 10.5, 10.5, 10.2, -3.0]})
    v = _voto_do_grupo(p)["voto"].tolist()
    # 1º dia sem voto; sobe -> 1; igual -> 0; desce -> -1; desce para negativo -> -1
    assert v == [1, 0, -1, -1]
    # previsão anterior negativa inverte o sinal, como (atual - anterior) / anterior no metrics.py
    q = pd.DataFrame({"previsao": [-2.0, -1.0]})
    assert _voto_do_grupo(q)["voto"].tolist() == [-1]
    z = pd.DataFrame({"previsao": [0.0, 5.0]})
    assert _voto_do_grupo(z)["voto"].tolist() == [0]                # anterior = 0 -> lateral


def test_previsao_de_um_dia_tem_votos_validos():
    rng = np.random.default_rng(3)
    precos = list(20 + np.cumsum(rng.normal(0, 0.3, 250)))
    r = mg.prever_dia(precos)
    assert r["voto_cmtd1"] in (1, 0, -1) and r["voto_cmtd2"] in (1, 0, -1)
    assert r["lambda1"] + r["lambda2"] == pytest.approx(1.0)
