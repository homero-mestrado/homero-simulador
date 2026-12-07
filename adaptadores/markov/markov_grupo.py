"""Reprodução fiel, em Python, da previsão de 1ª e 2ª ordem do ic_markov do grupo.

Origem: controllers/MainController.php, actionSegundaordem (linhas 1128-1823), e as funções de
models/ConsultaModel.php que ela chama. Só a previsão de TRÊS ESTADOS é reproduzida:
    $t1_max -> 1ª ordem (CMTD1)        $t_max -> 2ª ordem (CMTD2)
Nada de heurísticas, intervalos de preço, "clientes" ou percentuais de acerto.

Passo a passo, para cada dia a prever (janela de treino com N fechamentos, deslizando 1 dia por vez):
  1. Estado de cada dia da janela: 1 = alta, 2 = estável, 3 = baixa, comparando com o fechamento
     anterior (getThreeState). O 1º dia da janela é sempre 2 (linha 1225).
  2. Q1 (transitionMatrix): conta as transições dia i -> dia i+1, soma 1 na diagonal do estado do
     último dia e divide cada linha pelo número de dias naquele estado.
  3. Q2 (transitionMatrixSegundaOrdem): conta dia i -> dia i+2, soma 1 na diagonal do penúltimo e
     do último dia e divide cada linha pela sua soma.
  4. X = proporção de dias em cada estado. Pesos (λ1, λ2) pelo simplex do grupo (linhas 1302-1500):
     minimizar w com |X - (λ1·X·Q1 + λ2·X·Q2)| <= w em cada estado, λ1 + λ2 = 1, valores truncados
     em 2 casas (floor(·100)/100), como no PHP.
  5. 1ª ordem: linha de Q1 do estado do último dia (predictVector).
     2ª ordem: λ1·(linha de Q1 do último dia) + λ2·(linha de Q2 do penúltimo dia) (predictVectorSegundaOrdem).
  6. Estado previsto = maior probabilidade; empate vai para o índice MAIOR (laço com >=).
     Índice 0 = alta -> voto +1; 1 = estável -> 0; 2 = baixa -> -1.
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from simplex_uestla import EQ, GOE, resolver  # noqa: E402

VOTO_DO_INDICE = {0: 1, 1: 0, 2: -1}


def estado_tres(preco: float, anterior: float, faixa: float = 0.0) -> int:
    """getThreeState: 1 = alta, 3 = baixa, 2 = igual.

    faixa = 0 é o original. Com faixa > 0 (ex.: 0,005), variação de até ±faixa conta como estável.
    """
    if faixa > 0:
        r = preco / anterior - 1
        return 1 if r > faixa else (3 if r < -faixa else 2)
    if preco > anterior:
        return 1
    if preco < anterior:
        return 3
    return 2


def estados_da_janela(precos: list[float], faixa: float = 0.0) -> list[int]:
    st = [2]                                            # $cursor_by_price[0]["t_state"] = 2
    for i in range(1, len(precos)):
        st.append(estado_tres(precos[i], precos[i - 1], faixa))
    return st


def matriz_q1(st: list[int], contagem: list[int]) -> list[list[float]]:
    m = [[0.0] * 3 for _ in range(3)]
    for i in range(len(st) - 1):
        m[st[i] - 1][st[i + 1] - 1] += 1
    m[st[-1] - 1][st[-1] - 1] += 1
    for i in range(3):
        for j in range(3):
            m[i][j] = 0.0 if contagem[i] == 0 else m[i][j] / contagem[i]
    return m


def matriz_q2(st: list[int]) -> list[list[float]]:
    m = [[0.0] * 3 for _ in range(3)]
    for i in range(len(st) - 2):
        m[st[i] - 1][st[i + 2] - 1] += 1
    m[st[-2] - 1][st[-2] - 1] += 1
    m[st[-1] - 1][st[-1] - 1] += 1
    for i in range(3):
        soma = 0.0
        for j in range(3):                               # array_sum soma na ordem
            soma += m[i][j]
        if soma > 0:
            for j in range(3):
                m[i][j] /= soma
    return m


def vetor_vezes_matriz(v: list[float], m: list[list[float]]) -> list[float]:
    out = []
    for j in range(3):
        s = 0.0
        for k in range(3):
            s += v[k] * m[k][j]
        out.append(s)
    return out


def _trunc2(x: float) -> float:
    return math.floor(x * 100) / 100


def pesos_lambda(xq1: list[float], xq2: list[float], x: list[float]) -> tuple[float, float, str]:
    """λ1, λ2 pelo simplex do grupo. Devolve também uma etiqueta do que aconteceu."""
    restr = []
    for k in range(3):
        a1, a2, b = _trunc2(xq1[k]), _trunc2(xq2[k]), _trunc2(x[k])
        restr.append(({"x1": a1, "x2": a2, "x3": 1}, GOE, b))
        restr.append(({"x1": -a1, "x2": -a2, "x3": 1}, GOE, -b))
    restr.append(({"x1": 1, "x2": 1, "x3": 0}, EQ, 1))
    sol = resolver({"x1": 0, "x2": 0, "x3": -1}, restr)
    if not isinstance(sol, dict):
        # No PHP 7, implode/explode de uma solução vazia dá λ1 = λ2 = 0 (só avisos). Registrado no detalhe.
        return 0.0, 0.0, "sem_solucao"
    l1 = float(sol["x1"].numerator) / float(sol["x1"].denominator)   # como "a/b" -> $a/$b no PHP
    l2 = float(sol["x2"].numerator) / float(sol["x2"].denominator)
    return l1, l2, "ok"


def _argmax_maior_indice(v: list[float]) -> int:
    k = 0
    for i in range(1, 3):
        if v[i] >= v[k]:
            k = i
    return k


def prever_dia(precos: list[float], faixa: float = 0.0) -> dict:
    """Recebe a janela de treino (fechamentos em ordem) e devolve as previsões do dia seguinte."""
    st = estados_da_janela(precos, faixa)
    cont = [0, 0, 0]
    for s in st:
        cont[s - 1] += 1
    q1 = matriz_q1(st, cont)
    q2 = matriz_q2(st)
    total = cont[0] + cont[1] + cont[2]
    x = [c / total for c in cont]
    l1, l2, nota = pesos_lambda(vetor_vezes_matriz(x, q1), vetor_vezes_matriz(x, q2), x)
    v1 = list(q1[st[-1] - 1])                                        # predictVector
    q1l = [[l1 * q1[i][j] for j in range(3)] for i in range(3)]       # scalarMultiply
    q2l = [[l2 * q2[i][j] for j in range(3)] for i in range(3)]
    v2 = [q1l[st[-1] - 1][j] + q2l[st[-2] - 1][j] for j in range(3)]  # predictVectorSegundaOrdem
    i1, i2 = _argmax_maior_indice(v1), _argmax_maior_indice(v2)
    return {"voto_cmtd1": VOTO_DO_INDICE[i1], "voto_cmtd2": VOTO_DO_INDICE[i2],
            "lambda1": l1, "lambda2": l2, "nota": nota,
            "p1_alta": v1[0], "p1_estavel": v1[1], "p1_baixa": v1[2],
            "p2_alta": v2[0], "p2_estavel": v2[1], "p2_baixa": v2[2]}
