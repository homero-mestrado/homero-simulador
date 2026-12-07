"""Simulação contínua: sem venda na virada do ano; ação que sai da bolsa é repartida no ano seguinte."""
import numpy as np
import pandas as pd

from homero.carteira import Mercado, simular_continuo
from homero.motor import ConfigMotor


def _mercado():
    dias = pd.bdate_range("2019-01-01", "2021-12-31")
    f = pd.DataFrame({"A": np.linspace(10, 20, len(dias)), "B": 10.0, "C": 10.0}, index=dias)
    f.loc["2020-06-30":, "C"] = np.nan                    # C sai da bolsa em jun/2020
    cdi = pd.Series(0.0, index=dias)
    return Mercado(abertura=f.copy(), fechamento=f, cdi=cdi, grupos={"g": ["A", "B", "C"]})


def test_bh_compra_uma_vez_e_vende_no_fim():
    m = _mercado()
    dec = pd.DataFrame(np.nan, index=m.fechamento.index, columns=["A", "B", "C"])
    r = simular_continuo([2019, 2020, 2021], "BH", dec, m, ConfigMotor(custo=0.0), capital=300.0)
    d = r["detalhe"]
    # A e B: 1 compra (2019) + 1 compra do repasse de C (2021) + 1 venda no fim = 3; C: compra + venda = 2
    assert d.groupby("acao").ordens.sum().to_dict() == {"A": 3, "B": 3, "C": 2}
    assert d[(d.acao == "C") & (d.ano == 2020)].saiu_da_bolsa.item()
    # sem custo: A 100 -> 200; B fica 100; os 100 de C viram 50 em B (parada) e 50 em A comprados a ~16,7
    # no início de 2021 (-> ~60). Total ~ 200 + 100 + 50 + 60 = 410
    assert 405 < r["patrimonio"].iloc[-1] < 412


def test_posicao_atravessa_o_ano():
    m = _mercado()
    dec = pd.DataFrame(1.0, index=m.fechamento.index, columns=["A", "B", "C"])     # sempre alta
    r = simular_continuo([2019, 2020, 2021], "E1", dec, m, ConfigMotor(custo=0.0), grupos={"g": ["A"]}, capital=100.0)
    assert r["ordens"] == 2                                # compra no início, vende só no fim de 2021
