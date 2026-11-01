"""O motor precisa reproduzir a tabela de resultados esperados (seção 5.3) dos cenários A, B e C."""
import pytest

from homero.cenarios import GABARITO, rodar

CASOS = [(cen, modo, est) for (cen, modo), linha in GABARITO.items() for est in linha]


@pytest.mark.parametrize("cenario, modo, estrategia", CASOS)
def test_cenario(cenario, modo, estrategia):
    bruto, liquido, custo, ordens, mdd = GABARITO[(cenario, modo)][estrategia]
    obt, _ = rodar(cenario, modo, estrategia)
    assert obt[0] == pytest.approx(bruto, abs=0.006)
    assert obt[1] == pytest.approx(liquido, abs=0.006)
    assert obt[2] == pytest.approx(custo, abs=0.011)
    assert obt[3] == ordens
    assert obt[4] == pytest.approx(mdd, abs=0.006)


def test_execucao_no_mesmo_fechamento_infla_resultado():
    """Lição 4: E1 no cenário A cai de +12,3% (mesmo fechamento) para -1,3% (pregão seguinte)."""
    antigo, _ = rodar("A", "antigo", "E1")
    atual, _ = rodar("A", "atual", "E1")
    assert antigo[1] > 12 and atual[1] < 0
