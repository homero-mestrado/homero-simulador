"""Comitê de previsores: votos -> entropia de Shannon -> decisão ou veto.

Cada modelo vota 1 (alta), 0 (estabilidade) ou -1 (baixa) para o pregão seguinte.
O comitê calcula H = -Σ p_i log2 p_i sobre a distribuição dos votos e:
  - se H > tau  -> VETO (fica fora, no CDI);
  - senão       -> a direção com mais votos (com 4 votos e tau = 0,9, isso é a maioria de 3 de 4).

Valores possíveis de H com 4 votos:
  (4)       -> 0,00   unanimidade
  (3,1)     -> 0,81   maioria
  (2,2)     -> 1,00   empate  -> sempre veto com tau = 0,9
  (2,1,1)   -> 1,50   dispersão -> veto
"""
from __future__ import annotations

from collections import Counter
from math import log2
from typing import Optional, Sequence

ALTA, ESTAVEL, BAIXA = 1, 0, -1
VETO = None  # decisão "não operar"

TAU_PADRAO = 0.9


def entropia(votos: Sequence[int]) -> float:
    """Entropia de Shannon (bits) da distribuição dos votos. Ignora votos ausentes (None/NaN)."""
    validos = [int(v) for v in votos if v is not None and v == v]
    n = len(validos)
    if n == 0:
        raise ValueError("Nenhum voto válido")
    h = 0.0
    for contagem in Counter(validos).values():
        p = contagem / n
        h -= p * log2(p)  # 0·log 0 = 0: direções sem voto nem entram no somatório
    return h


def decidir(votos: Sequence[int], tau: float = TAU_PADRAO) -> tuple[float, Optional[int]]:
    """Retorna (H, decisão). decisão ∈ {1, 0, -1} ou None (veto)."""
    validos = [int(v) for v in votos if v is not None and v == v]
    for v in validos:
        if v not in (ALTA, ESTAVEL, BAIXA):
            raise ValueError(f"Voto inválido: {v}")
    h = entropia(validos)
    if h > tau + 1e-12:
        return h, VETO
    direcao, _ = Counter(validos).most_common(1)[0]
    return h, direcao
