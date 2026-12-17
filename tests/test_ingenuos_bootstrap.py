"""Preditores ingênuos e testes por bootstrap (17/12/2026)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from homero import ingenuos, testes  # noqa: E402


def _fech():
    idx = pd.bdate_range("2020-01-01", periods=6)
    return pd.DataFrame({"A": [10, 11, 11, 10, np.nan, 12.0]}, index=idx)


def test_persistencia_repete_a_direcao_do_dia_e_pula_dia_sem_negocio():
    p = ingenuos.persistencia(_fech())["A"].tolist()
    assert np.isnan(p[0])                       # sem dia anterior
    assert p[1:4] == [1.0, 0.0, -1.0]
    assert np.isnan(p[4])                       # sem negócio: sem voto
    assert p[5] == 1.0                          # 12 contra o último fechamento com negócio (10)


def test_sempre_alta_so_nos_dias_com_preco():
    s = ingenuos.sempre_alta(_fech())["A"]
    assert s.dropna().eq(1).all() and s.isna().sum() == 1


def test_direcao_realizada_e_a_de_t_para_t_mais_1():
    r = ingenuos.direcao_realizada(_fech())["A"].tolist()
    assert r[:3] == [1.0, 0.0, -1.0]


def test_maioria_usa_so_o_passado():
    idx = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(0)
    f = pd.DataFrame({"A": 100 * np.exp(np.cumsum(0.001 + 0.01 * rng.standard_normal(400)))}, index=idx)
    m1 = ingenuos.maioria(f)
    f2 = f.copy()
    f2.iloc[300:] = f2.iloc[300:] * 0.5          # mudar o futuro não pode mudar o voto do passado
    m2 = ingenuos.maioria(f2)
    pd.testing.assert_frame_equal(m1.iloc[:300], m2.iloc[:300])


def test_bootstrap_sharpe_iguais_nao_rejeita_e_diferentes_rejeitam():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2019-01-01", periods=1500)
    cdi = pd.Series(0.0002, index=idx)
    base = pd.Series(0.0003 + 0.01 * rng.standard_normal(1500), index=idx)
    assert testes.sharpe_diff_bootstrap(base, base, cdi, n_boot=99)["p_bilateral_boot"] == 1.0
    # tamanho do teste: sob H0 (mesma distribuição), rejeitar a 5% deve ser raro. Conferido em 17/12/2026 com
    # 300 simulações: 3,3% de rejeição (assintótico: 4,7%). Aqui, um caso fixo com p alto:
    outra = pd.Series(0.0003 + 0.01 * np.random.default_rng(7).standard_normal(1500), index=idx)
    r = testes.sharpe_diff_bootstrap(outra, base, cdi, n_boot=499)
    assert r["p_bilateral_boot"] > 0.05
    melhor = base + 0.002                         # mesmo risco, mais retorno: Sharpe bem maior
    r2 = testes.sharpe_diff_bootstrap(melhor, base, cdi, n_boot=499)
    assert r2["p_unilateral_boot"] < 0.01


def test_bootstrap_por_dia_e_mais_conservador_quando_as_acoes_andam_juntas():
    rng = np.random.default_rng(2)
    D, N = 300, 40
    # num mesmo dia, as 40 ações têm o MESMO resultado (correlação perfeita): só há 300 observações de fato
    dia_a = rng.random(D) < 0.53
    dia_b = rng.random(D) < 0.50
    A = np.repeat(dia_a[:, None], N, axis=1)
    B = np.repeat(dia_b[:, None], N, axis=1)
    msk = np.ones((D, N), bool)
    p_usual = testes.mcnemar(A.ravel(), B.ravel())["p"]
    p_dia = testes.mcnemar_por_dia(A, B, msk, n_boot=999)["p_boot"]
    assert p_dia > p_usual


def test_pt_excesso_zero_sem_relacao_e_positivo_com_acerto():
    s_ind = np.array([25.0, 25.0, 25.0, 25.0])  # previsão independente da realização
    assert abs(testes._pt_excesso(s_ind)) < 1e-12
    s_bom = np.array([40.0, 10.0, 10.0, 40.0])
    assert testes._pt_excesso(s_bom) > 0.2
