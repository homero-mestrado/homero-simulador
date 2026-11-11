"""Módulos 5 e 6 — Carteira por grupos setoriais e Walk-Forward anual.

Regras (config/parametros.yaml; decisões de 02/11/2026):
  - 5 grupos com o mesmo capital; dentro do grupo, pesos iguais entre as ações vivas (fatias independentes).
  - Rebalanceamento no 1º pregão de cada ano de teste: cada fatia recomeça EM CAIXA com
    capital = patrimônio do grupo / nº de ações vivas. (Simplificação a validar com a orientadora.)
  - Ação que sai da bolsa: posição liquidada no último fechamento, fatia fica no CDI até o fim do ano;
    no ano seguinte não é mais "viva" e o dinheiro é repartido entre as restantes.
  - Dia sem negócio numa ação: sem sinal e sem ordem; a fatia é marcada pelo último preço.
  - Walk-Forward: o k da E4 de cada ano de teste é o de maior Sharpe líquido nos anos anteriores
    (janela crescente a partir de 2018).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .comite import VETO
from .metricas import resumo_retornos
from .motor import SEM_SINAL, ConfigMotor, simular_fatia
from .sinais import CODIGO_VETO


@dataclass
class Mercado:
    abertura: pd.DataFrame       # data x ação (ajustado)
    fechamento: pd.DataFrame     # data x ação (ajustado)
    cdi: pd.Series               # taxa por pregão (fração)
    grupos: dict                 # grupo -> lista de ações


def _decisoes_motor(col: pd.Series) -> list:
    out = []
    for v in col.to_numpy():
        if np.isnan(v):
            out.append(SEM_SINAL)
        elif v == CODIGO_VETO:
            out.append(VETO)
        else:
            out.append(int(v))
    return out


def simular_fatia_ano(acao: str, dias: pd.DatetimeIndex, capital: float, estrategia: str,
                      decisao: pd.DataFrame, m: Mercado, cfg: ConfigMotor):
    """Uma fatia num ano. Retorna (patrimônio diário no calendário do ano, nº de ordens, dias posicionado)."""
    f = m.fechamento.loc[dias, acao]
    negociou = f.notna()
    if not negociou.any():
        return None
    dn = dias[negociou.to_numpy()]
    # CDI dos dias sem negócio vai para o próximo pregão com negócio (o caixa rende igual)
    fator_cdi = (1 + m.cdi.loc[dias]).to_numpy()
    grupo = np.cumsum(negociou.to_numpy()[::-1])[::-1]          # dias sem negócio "pertencem" ao próximo com negócio
    cdi_neg = pd.Series(fator_cdi).groupby(grupo).prod().sort_index(ascending=False).to_numpy() - 1
    cdi_neg = cdi_neg[: len(dn)]
    dec = _decisoes_motor(decisao.loc[dn, acao]) if acao in decisao else [SEM_SINAL] * len(dn)
    res = simular_fatia(m.fechamento.loc[dn, acao].to_numpy(), dec, estrategia,
                        replace(cfg, capital=capital),
                        abertura=m.abertura.loc[dn, acao].fillna(m.fechamento.loc[dn, acao]).to_numpy(),
                        cdi_diario=cdi_neg)
    patr = pd.Series(res.patrimonio, index=dn).reindex(dias)
    # antes do 1º negócio: caixa rendendo CDI; depois do último (saída da bolsa): caixa rendendo CDI
    ini = dias.get_loc(dn[0])
    if ini > 0:
        patr.iloc[:ini] = capital * np.cumprod(fator_cdi[:ini])
    fim = dias.get_loc(dn[-1])
    if fim < len(dias) - 1:
        patr.iloc[fim + 1:] = patr.iloc[fim] * np.cumprod(fator_cdi[fim + 1:])
    patr = patr.ffill()
    return patr, res.n_ordens, res.dias_posicionado


def vivas_no_ano(acoes: Iterable[str], dias: pd.DatetimeIndex, m: Mercado) -> list:
    """Ações com negócio em algum dia do ano (as que já saíram antes do ano ficam de fora)."""
    f = m.fechamento.loc[dias]
    return [a for a in acoes if a in f and f[a].notna().any()]


def simular_ano(ano: int, estrategia: str, decisao: pd.DataFrame, m: Mercado, cfg: ConfigMotor,
                capital: float) -> dict:
    """Carteira inteira num ano. Retorna patrimônio diário total e por grupo, ordens e exposição."""
    dias = m.fechamento.index[m.fechamento.index.year == ano]
    cap_grupo = capital / len(m.grupos)
    por_grupo, ordens, pos, fatias = {}, 0, 0, 0
    for g, acoes in m.grupos.items():
        vivas = vivas_no_ano(acoes, dias, m)
        if not vivas:
            por_grupo[g] = pd.Series(cap_grupo, index=dias)
            continue
        cap = cap_grupo / len(vivas)
        soma = pd.Series(0.0, index=dias)
        for a in vivas:
            r = simular_fatia_ano(a, dias, cap, estrategia, decisao, m, cfg)
            if r is None:
                continue
            patr, n_ord, dpos = r
            soma = soma.add(patr, fill_value=0.0)
            ordens += n_ord
            pos += dpos
            fatias += 1
        por_grupo[g] = soma
    total = sum(por_grupo.values())
    return {"total": total, "grupos": por_grupo, "ordens": ordens,
            "exposicao": pos / (fatias * len(dias)) if fatias else 0.0}


def retornos_de(patrimonio_por_ano: list, capital: float) -> pd.Series:
    """Encadeia os anos (cada um começa com o patrimônio final do anterior) em retornos diários."""
    partes = []
    for p in patrimonio_por_ano:
        r = p.pct_change()
        r.iloc[0] = p.iloc[0] / capital - 1           # 1º dia do ano vs capital de abertura
        partes.append(r)
    return pd.concat(partes)


def rodar_estrategia(anos: list, estrategia: str, decisao: pd.DataFrame, m: Mercado, cfg: ConfigMotor,
                     capital: float = 1_000_000.0) -> dict:
    """Roda a carteira em vários anos, encadeando o patrimônio."""
    cap = capital
    anuais, grupos, ordens, expo = [], {g: [] for g in m.grupos}, 0, []
    caps = []
    for ano in anos:
        r = simular_ano(ano, estrategia, decisao, m, cfg, cap)
        caps.append(cap)
        anuais.append(r["total"])
        for g in m.grupos:
            grupos[g].append((r["grupos"][g], cap / len(m.grupos)))
        ordens += r["ordens"]
        expo.append(r["exposicao"])
        cap = float(r["total"].iloc[-1])
    ret = pd.concat([_ret_ano(p, c) for p, c in zip(anuais, caps)])
    ret_g = {g: pd.concat([_ret_ano(p, c) for p, c in lst]) for g, lst in grupos.items()}
    return {"retornos": ret, "retornos_grupo": ret_g, "ordens": ordens,
            "exposicao": float(np.mean(expo)) if expo else 0.0}


def _ret_ano(p: pd.Series, capital: float) -> pd.Series:
    r = p.pct_change()
    r.iloc[0] = p.iloc[0] / capital - 1
    return r


def walk_forward_e4(anos_teste: list, ano_ini_calib: int, decisao: pd.DataFrame, m: Mercado,
                    cfg: ConfigMotor, grade_k=(1.0, 1.5, 2.0), capital: float = 1_000_000.0):
    """Para cada ano de teste, escolhe k pelo maior Sharpe líquido nos anos [ano_ini_calib, ano-1].

    Retorna (resultado E4 encadeado nos anos de teste, tabela de estabilidade do k).
    O desempenho de cada k em cada ano é calculado uma vez e reaproveitado.
    """
    todos = list(range(ano_ini_calib, max(anos_teste) + 1))
    cache = {}
    for k in grade_k:
        cfg_k = replace(cfg, k=k)
        for ano in todos:
            cache[(k, ano)] = simular_ano(ano, "E4", decisao, m, cfg_k, capital)
    escolhas = []
    anuais, caps, ordens, expo = [], [], 0, []
    grupos = {g: [] for g in m.grupos}
    cap = capital
    for ano in anos_teste:
        calib = [a for a in todos if a < ano]
        sharpes = {}
        for k in grade_k:
            r = pd.concat([_ret_ano(cache[(k, a)]["total"], capital) for a in calib])
            sharpes[k] = resumo_retornos(r, m.cdi).get("sharpe", np.nan)
        k_star = max(sharpes, key=lambda k: (np.nan_to_num(sharpes[k], nan=-9e9), -k))
        escolhas.append({"ano": ano, "k_escolhido": k_star, **{f"sharpe_calib_k={k}": round(s, 3) for k, s in sharpes.items()}})
        res = simular_ano(ano, "E4", decisao, m, replace(cfg, k=k_star), cap)
        anuais.append(res["total"]); caps.append(cap)
        for g in m.grupos:
            grupos[g].append((res["grupos"][g], cap / len(m.grupos)))
        ordens += res["ordens"]; expo.append(res["exposicao"])
        cap = float(res["total"].iloc[-1])
    ret = pd.concat([_ret_ano(p, c) for p, c in zip(anuais, caps)])
    ret_g = {g: pd.concat([_ret_ano(p, c) for p, c in lst]) for g, lst in grupos.items()}
    return ({"retornos": ret, "retornos_grupo": ret_g, "ordens": ordens, "exposicao": float(np.mean(expo))},
            pd.DataFrame(escolhas))


def rodar_acao(acao: str, anos: list, estrategia: str, decisao: pd.DataFrame, m: Mercado, cfg: ConfigMotor,
               k_por_ano: dict | None = None, capital: float = 1.0) -> dict:
    """Uma ação sozinha, com todo o capital, ano a ano (o patrimônio passa de um ano para o outro).

    Mesmas regras da carteira: cada ano recomeça em caixa; ano em que a ação não negocia fica no CDI.
    k_por_ano: k da E4 em cada ano (o mesmo escolhido pelo Walk-Forward da carteira).
    """
    cap = capital
    partes, caps, ordens, pos, dias_tot = [], [], 0, 0, 0
    for ano in anos:
        dias = m.fechamento.index[m.fechamento.index.year == ano]
        c = replace(cfg, k=k_por_ano[ano]) if (k_por_ano and ano in k_por_ano) else cfg
        r = simular_fatia_ano(acao, dias, cap, estrategia, decisao, m, c)
        if r is None:
            patr = pd.Series(cap * np.cumprod((1 + m.cdi.loc[dias]).to_numpy()), index=dias)
        else:
            patr, n_ord, dpos = r
            ordens += n_ord
            pos += dpos
        dias_tot += len(dias)
        partes.append(patr)
        caps.append(cap)
        cap = float(patr.iloc[-1])
    ret = pd.concat([_ret_ano(p, c) for p, c in zip(partes, caps)])
    return {"retornos": ret, "patrimonio": pd.concat(partes), "ordens": ordens,
            "exposicao": pos / dias_tot if dias_tot else 0.0}


def exposicao_fixa(ret_bh: pd.Series, cdi: pd.Series, w: float) -> pd.Series:
    """Controle: mistura constante de w em ações (B&H) e 1-w no CDI, rebalanceada todo dia."""
    return w * ret_bh + (1 - w) * cdi.reindex(ret_bh.index).fillna(0.0)
