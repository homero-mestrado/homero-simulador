"""Conferência dos ajustes: compara a nossa série ajustada com uma série de referência (ex.: Yahoo).

Ideia: se as duas séries tiverem os mesmos eventos, a razão nossa/referência é constante no tempo
(no máximo um ruído pequeno de arredondamento). Um DEGRAU persistente na razão indica um evento
que está numa série e não na outra — por exemplo, uma bonificação de 10% que esquecemos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def degraus(nossa: pd.Series, referencia: pd.Series, janela: int = 5, limite: float = 0.015) -> pd.DataFrame:
    """Datas em que a razão nossa/referência muda de nível de forma persistente.

    nossa, referencia : fechamentos (mesma ação) indexados por data
    janela            : pregões de cada lado usados na mediana (robusta a um dia ruim)
    limite            : variação mínima do nível para alertar (0,015 = 1,5%)

    Retorna: data, salto (%), fator_sugerido (quanto falta dividir os preços ANTERIORES).
    """
    juntos = pd.concat({"n": nossa, "r": referencia}, axis=1).dropna()
    juntos = juntos[(juntos.n > 0) & (juntos.r > 0)]
    if len(juntos) < 2 * janela + 1:
        return pd.DataFrame(columns=["data", "salto_pct", "fator_sugerido"])
    lr = np.log(juntos.n / juntos.r).to_numpy()
    n = len(lr)
    passo = np.full(n, 0.0)
    for t in range(janela, n - janela + 1):
        passo[t] = np.median(lr[t:t + janela]) - np.median(lr[t - janela:t])
    achados = []
    t = janela
    while t <= n - janela:
        if abs(passo[t]) > limite:
            # pega o ponto de maior degrau num bloco de dias vizinhos acima do limite
            fim = t
            while fim + 1 <= n - janela and abs(passo[fim + 1]) > limite:
                fim += 1
            # a mediana marca um bloco de dias; a data exata é a maior variação diária da razão nele
            dif = np.abs(lr[t:fim + 1] - lr[t - 1:fim])
            m = t + int(np.argmax(dif))
            # razão caiu depois da data => nossos preços ANTERIORES estão altos demais => falta dividir
            achados.append({"data": juntos.index[m].date(),
                            "salto_pct": round(100 * (np.exp(passo[m]) - 1), 2),
                            "fator_sugerido": round(float(np.exp(-passo[m])), 4)})
            t = fim + 1
        else:
            t += 1
    return pd.DataFrame(achados)
