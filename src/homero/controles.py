"""Controles (08/12/2026): o comitê agrega valor ou o resultado viria de qualquer jeito?

1. Veto aleatório: o mesmo comitê (maioria dos votos), mas o veto cai em dias SORTEADOS, na mesma
   proporção de dias vetados de cada ação. Se o filtro de entropia não agrega nada, o resultado real
   fica no meio da distribuição dos sorteios.
2. Exposição equivalente: para cada estratégia, uma carteira sem sinal nenhum com a MESMA fração média
   investida em ações (o resto no CDI), rebalanceada todo dia. Separa o mérito do sinal do simples
   efeito de ter mais ou menos dinheiro no CDI.

Nenhum dos dois mexe nos votos das técnicas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .carteira import exposicao_fixa, simular_continuo
from .sinais import CODIGO_VETO


def decisao_sem_veto(paineis: dict, semente: int = 0) -> pd.DataFrame:
    """A direção mais votada em todos os dias, sem veto. Empate (ex.: 2 x 2) é desfeito por sorteio,
    para o controle não pender para nenhuma direção."""
    modelos = list(paineis)
    base = paineis[modelos[0]]
    cubo = np.stack([paineis[k].reindex_like(base).to_numpy(float) for k in modelos])
    n = np.sum(~np.isnan(cubo), axis=0)
    cont = np.stack([np.sum(cubo == v, axis=0) for v in (1, 0, -1)]).astype(float)
    cont += np.random.default_rng(semente).random(cont.shape) * 0.5          # só desempata
    dec = np.array([1, 0, -1])[np.argmax(cont, axis=0)].astype(float)
    dec[n == 0] = np.nan
    return pd.DataFrame(dec, index=base.index, columns=base.columns)


def veto_aleatorio(dec_real: pd.DataFrame, dec_sem_veto: pd.DataFrame, semente: int) -> pd.DataFrame:
    """Sorteia os dias vetados de cada ação com a mesma taxa de veto do comitê real."""
    rng = np.random.default_rng(semente)
    real = dec_real.to_numpy(float)
    base = dec_sem_veto.reindex_like(dec_real).to_numpy(float).copy()
    valido = ~np.isnan(real)
    taxa = np.where(valido.sum(0) > 0, ((real == CODIGO_VETO) & valido).sum(0) / np.maximum(valido.sum(0), 1), 0.0)
    sorteio = rng.random(real.shape) < taxa[None, :]
    base[sorteio & valido] = CODIGO_VETO
    base[~valido] = np.nan
    return pd.DataFrame(base, index=dec_real.index, columns=dec_real.columns)


def _acum(r: dict) -> float:
    return 100 * (r["patrimonio"].iloc[-1] / r["capital"] - 1)


def rodar(anos, dec_real, paineis, m, cfg, k_por_ano, estrategias, res_real: dict, n_sorteios: int = 20,
          semente: int = 2026, ret_bh: pd.Series | None = None, progresso=None,
          extra: dict | None = None) -> pd.DataFrame:
    """Tabela por estratégia: real, veto aleatório (média, faixa 5%-95%, % de sorteios >= real) e
    exposição equivalente."""
    sorteados = {e: [] for e in estrategias}
    extra = extra or {}
    for i in range(max([n_sorteios] + list(extra.values()))):
        dec_aleat = veto_aleatorio(dec_real, decisao_sem_veto(paineis, semente + 1000 + i), semente + i)
        for e in estrategias:
            if i >= max(n_sorteios, extra.get(e, 0)):
                continue
            k = k_por_ano if e in ("E4", "E10") else None
            sorteados[e].append(_acum(simular_continuo(anos, e, dec_aleat, m, cfg, k_por_ano=k)))
        if progresso:
            progresso(i + 1, max([n_sorteios] + list(extra.values())))
    linhas = []
    for e in estrategias:
        real = _acum(res_real[e])
        s = np.array(sorteados[e])
        w = float(res_real[e]["fracao_investida"].mean())
        ctrl = exposicao_fixa(ret_bh, m.cdi, w)
        ctrl_acum = 100 * (float(np.prod(1 + ctrl.to_numpy())) - 1)
        linhas.append({"estrategia": e, "real_%": real,
                       "veto_aleatorio_media_%": float(s.mean()), "veto_aleatorio_p5_%": float(np.percentile(s, 5)),
                       "veto_aleatorio_p95_%": float(np.percentile(s, 95)),
                       "sorteios_iguais_ou_melhores_%": 100 * float((s >= real).mean()), "sorteios": len(s),
                       "fracao_media_investida_%": 100 * w, "exposicao_equivalente_%": ctrl_acum,
                       "real_menos_exposicao_pp": real - ctrl_acum})
    return pd.DataFrame(linhas).set_index("estrategia")
