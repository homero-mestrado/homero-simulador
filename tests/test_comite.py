import pytest

from homero.comite import ALTA, BAIXA, ESTAVEL, VETO, decidir, entropia


@pytest.mark.parametrize("votos, h_esperado", [
    ((1, 1, 1, 1), 0.00),     # unanimidade
    ((1, 1, 1, -1), 0.81),    # maioria 3 de 4
    ((1, 1, 0, 0), 1.00),     # empate 2-2
    ((1, 1, 0, -1), 1.50),    # dispersão
])
def test_quatro_padroes_de_entropia(votos, h_esperado):
    assert entropia(votos) == pytest.approx(h_esperado, abs=0.005)


def test_maioria_decide():
    assert decidir((1, 1, 1, 0)) == (pytest.approx(0.811, abs=1e-3), ALTA)
    assert decidir((-1, -1, 0, -1))[1] == BAIXA
    assert decidir((0, 0, 0, 1))[1] == ESTAVEL


def test_empate_e_dispersao_sao_veto():
    assert decidir((1, -1, 1, -1))[1] is VETO
    assert decidir((1, 1, 0, 0))[1] is VETO
    assert decidir((1, -1, 0, 1))[1] is VETO


def test_mesmo_escore_entropias_diferentes():
    # (1,1,1,-1) e (1,1,0,0) têm escore médio 0,5, mas só o primeiro opera
    assert decidir((1, 1, 1, -1))[1] == ALTA
    assert decidir((1, 1, 0, 0))[1] is VETO


def test_unanimidade_como_sensibilidade():
    assert decidir((1, 1, 1, 0), tau=0.5)[1] is VETO
    assert decidir((1, 1, 1, 1), tau=0.5)[1] == ALTA


def test_comite_de_tres_modelos_maioria_2_de_3():
    # plano B sem um modelo: (2,1) tem H = 0,918 > 0,9 -> precisa de tau maior (ex.: 0,92)
    assert entropia((1, 1, -1)) == pytest.approx(0.918, abs=1e-3)
    assert decidir((1, 1, -1), tau=0.92)[1] == ALTA


def test_voto_invalido():
    with pytest.raises(ValueError):
        decidir((1, 2, 0, 0))
