"""Cenários hipotéticos A, B e C (seção 5.3) e os resultados esperados (gabarito).

Votos na ordem (ARIMA, CMTD1, CMTD2, HMM).
Gabarito: (bruto %, líquido %, custo p.p., nº de ordens, MDD %).
"""
from __future__ import annotations

from dataclasses import replace

from .comite import decidir
from .motor import ConfigMotor, simular_fatia

CENARIOS = {
    "A": [
        (20.00, (1, 1, 1, 1)), (20.40, (1, 1, 1, 0)), (20.90, (1, 1, 0, 1)), (21.10, (0, 0, 0, 0)),
        (21.00, (0, 0, 0, 1)), (21.05, (1, -1, 0, 1)), (20.40, (-1, -1, -1, 0)), (20.10, (0, 0, 0, 0)),
        (20.30, (1, 1, 1, 1)), (20.90, (1, 1, 1, 1)), (21.50, (1, 1, 0, 1)), (21.30, (1, -1, 1, -1)),
        (21.90, (1, 1, 1, 1)), (22.40, (0, 0, 1, 0)), (22.35, (0, 0, 0, 0)), (22.00, (-1, -1, -1, -1)),
        (21.20, (-1, 0, -1, -1)), (21.30, (0, 0, 0, 0)), (21.70, (1, 1, 1, 1)), (22.10, (1, 1, 0, 1)),
    ],
    "B": [
        (30.00, (1, 1, 1, 1)), (30.60, (1, 1, 1, 1)), (31.20, (1, 1, 1, 0)), (31.30, (1, 0, 1, -1)),
        (29.80, (-1, 0, -1, 1)), (28.50, (-1, -1, 0, -1)), (28.90, (0, 0, 0, -1)), (28.40, (-1, 0, 0, 1)),
        (29.60, (1, 1, 0, 1)), (30.20, (1, 1, 1, 1)),
    ],
    "C": [
        (15.00, (1, 1, 0, 1)), (15.15, (0, 0, 0, 0)), (14.95, (-1, -1, 0, -1)), (15.10, (0, 0, 0, 1)),
        (15.20, (1, 1, 1, 1)), (14.98, (-1, -1, -1, -1)), (15.05, (0, 0, 0, 0)), (15.18, (1, 1, 1, 0)),
        (15.00, (-1, 0, -1, -1)), (15.08, (0, 0, 0, 0)), (15.12, (1, 1, 1, 1)), (15.05, (0, 0, 0, 0)),
    ],
}

# modo -> configuração do motor
MODOS = {
    "antigo": ConfigMotor(execucao="mesmo_fechamento", e4_regra="antiga"),
    "atual": ConfigMotor(execucao="abertura_seguinte", e4_regra="alvo_stop", sigma_fixo=0.015, k=1.5),
}

_I = None  # "igual a" — resolvido abaixo
GABARITO = {
    ("A", "antigo"): {"BH": (10.50, 10.32, 0.18, 2, 5.36), "E1": (12.98, 12.26, 0.72, 8, 1.94),
                      "E2": (13.25, 12.52, 0.73, 10, 1.87), "E3": (16.25, 15.51, 0.74, 8, 1.94),
                      "E4": (10.00, 8.43, 1.57, 18, 1.80)},
    ("A", "atual"): {"BH": (8.33, 8.16, 0.17, 2, 5.36), "E1": (-0.83, -1.30, 0.48, 6, 5.51),
                     "E2": (-0.83, -1.30, 0.48, 6, 5.51), "E3": (3.98, 3.32, 0.66, 8, 5.58),
                     "E4": (5.46, 4.45, 1.01, 12, 5.58)},
    ("B", "antigo"): {"BH": (0.67, 0.51, 0.16, 2, 9.27), "E1": (6.45, 6.11, 0.34, 4, 0.08),
                      "E2": (6.37, 6.03, 0.34, 6, 0.16), "E3": (4.61, 4.11, 0.50, 6, 1.97),
                      "E4": (2.59, 1.94, 0.65, 8, 1.97)},
    ("B", "atual"): {"BH": (-1.31, -1.47, 0.16, 2, 9.27), "E1": (-2.61, -2.77, 0.16, 2, 4.87),
                     "E2": "E1", "E3": (1.50, 1.18, 0.32, 4, 4.94), "E4": "E3"},
    ("C", "antigo"): {"BH": (0.33, 0.17, 0.16, 2, 1.45), "E1": (-3.39, -4.01, 0.62, 8, 4.88),
                      "E2": "E1", "E3": (-1.65, -2.28, 0.63, 8, 3.17), "E4": (2.82, 2.00, 0.82, 10, 0.16)},
    ("C", "atual"): {"BH": (-0.66, -0.82, 0.16, 2, 1.45), "E1": (0.67, 0.19, 0.48, 6, 1.40),
                     "E2": (0.67, 0.19, 0.48, 8, 1.40), "E3": (-2.42, -3.04, 0.62, 8, 3.04), "E4": "E3"},
}
for _chave, _linha in GABARITO.items():
    for _e, _v in list(_linha.items()):
        if isinstance(_v, str):
            _linha[_e] = _linha[_v]


def rodar(cenario: str, modo: str, estrategia: str, tau: float = 0.9):
    """Retorna (bruto %, líquido %, custo p.p., ordens, MDD %) no mesmo formato do gabarito."""
    dados = CENARIOS[cenario]
    precos = [p for p, _ in dados]
    decisoes = [decidir(v, tau)[1] for _, v in dados]
    cfg = MODOS[modo]
    # os cenários verificam as regras da tabela 4.5: E2 e E3 nas versões antigas (E2v1, E3v1)
    est = {"E2": "E2v1", "E3": "E3v1"}.get(estrategia, estrategia)
    liq = simular_fatia(precos, decisoes, est, cfg)
    bru = simular_fatia(precos, decisoes, est, replace(cfg, custo=0.0))
    r_b, r_l = 100 * bru.retorno, 100 * liq.retorno
    return (r_b, r_l, r_b - r_l, liq.n_ordens, 100 * liq.mdd), liq
