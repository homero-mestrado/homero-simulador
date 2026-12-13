"""Módulos 5 e 6 — Carteira por grupos setoriais e Walk-Forward anual.

A simulação OFICIAL é a contínua (simular_continuo, no fim deste arquivo): nada é vendido na virada
do ano. As funções por ano abaixo (simular_ano etc.) ficam para a calibração do k da E4 no
Walk-Forward, que avalia cada ano separadamente, e para os testes antigos.

Regras das funções por ano (decisões de 02/11/2026):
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
    unanime: pd.DataFrame | None = None   # data x ação: True se todos os modelos votaram igual (E5)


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


def _historico(m: "Mercado", acao: str, primeiro_dia, n: int = 21) -> np.ndarray:
    """Os n fechamentos com negócio antes de `primeiro_dia` (para o σ20 da E4 no começo do ano)."""
    s = m.fechamento[acao].loc[:primeiro_dia].dropna()
    return s.iloc[:-1].tail(n).to_numpy(float) if len(s) > 1 else np.zeros(0)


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
                        cdi_diario=cdi_neg, historico=_historico(m, acao, dn[0]))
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
    """Uma ação sozinha, com todo o capital, sem vender na virada do ano (simulação contínua).

    Se a ação sai da bolsa, o dinheiro fica no CDI dali em diante.
    k_por_ano: k da E4 em cada ano (o mesmo escolhido pelo Walk-Forward da carteira).
    """
    return simular_continuo(anos, estrategia, decisao, m, cfg, grupos={"acao": [acao]}, capital=capital,
                            k_por_ano=k_por_ano)


def exposicao_fixa(ret_bh: pd.Series, cdi: pd.Series, w: float) -> pd.Series:
    """Controle: mistura constante de w em ações (B&H) e 1-w no CDI, rebalanceada todo dia."""
    return w * ret_bh + (1 - w) * cdi.reindex(ret_bh.index).fillna(0.0)


# ---------------------------------------------------------------------------------------------
# Simulação CONTÍNUA (decisão de 06/12/2026): nada é vendido na virada do ano.
#   - Capital inicial: 5 grupos com o mesmo capital; dentro do grupo, partes iguais entre as ações.
#   - As posições, o caixa e a ordem pendente de cada ação passam de um ano para o outro.
#   - Ação que sai da bolsa: vendida no último fechamento; o dinheiro rende CDI até 31/12 e, no
#     1º pregão do ano seguinte, é repartido em partes iguais entre as ações restantes do grupo
#     (entra no caixa de cada uma e segue a regra da estratégia; no B&H é comprado na hora).
#   - Resultado anual = patrimônio em 31/12 contra o de 31/12 do ano anterior (marcação a mercado).
# ---------------------------------------------------------------------------------------------

def _trecho_ano(acao: str, dias: pd.DatetimeIndex, estado: dict, estrategia: str, decisao: pd.DataFrame,
                m: Mercado, cfg: ConfigMotor, final: bool):
    """Uma ação num ano, continuando do estado anterior. Retorna (patrimônio diário, estado, ordens,
    custo, dias posicionado)."""
    f = m.fechamento.loc[dias, acao]
    negociou = f.notna().to_numpy()
    fator_cdi = (1 + m.cdi.loc[dias]).to_numpy()
    if not negociou.any():                       # ano inteiro sem negócio: caixa rende CDI, posição parada
        ult = m.fechamento.loc[:dias[0], acao].dropna()
        preco = float(ult.iloc[-1]) if len(ult) else 0.0
        caixa = estado["caixa"] * np.cumprod(fator_cdi)
        patr = pd.Series(caixa + estado["qtd"] * preco, index=dias)
        est = dict(estado, caixa=float(caixa[-1]))
        return patr, est, 0, 0.0, 0, pd.Series(estado["qtd"] * preco, index=dias)
    dn = dias[negociou]
    grupo = np.cumsum(negociou[::-1])[::-1]
    cdi_neg = pd.Series(fator_cdi).groupby(grupo).prod().sort_index(ascending=False).to_numpy() - 1
    cdi_neg = cdi_neg[: len(dn)]
    dec = _decisoes_motor(decisao.loc[dn, acao]) if acao in decisao else [SEM_SINAL] * len(dn)
    res = simular_fatia(m.fechamento.loc[dn, acao].to_numpy(), dec, estrategia, cfg,
                        abertura=m.abertura.loc[dn, acao].fillna(m.fechamento.loc[dn, acao]).to_numpy(),
                        cdi_diario=cdi_neg, estado=estado, final=final, historico=_historico(m, acao, dn[0]),
                        unanime=(m.unanime.loc[dn, acao].to_numpy() if m.unanime is not None and acao in m.unanime
                                 else None))
    est = dict(res.estado_final)
    patr = pd.Series(res.patrimonio, index=dn).reindex(dias)
    inv = pd.Series(res.investido, index=dn).reindex(dias).ffill().fillna(0.0)
    fim = dias.get_loc(dn[-1])
    if fim < len(dias) - 1:                       # dias depois do último negócio (saída da bolsa)
        cresc = np.cumprod(fator_cdi[fim + 1:])
        preco = float(f.iloc[fim])
        patr.iloc[fim + 1:] = est["caixa"] * cresc + est["qtd"] * preco
        inv.iloc[fim + 1:] = est["qtd"] * preco
        est["caixa"] = float(est["caixa"] * cresc[-1])
    return patr, est, res.n_ordens, res.custo_total, res.dias_posicionado, inv


def simular_continuo(anos: list, estrategia: str, decisao: pd.DataFrame, m: Mercado, cfg: ConfigMotor,
                     grupos: dict | None = None, capital: float = 1_000_000.0,
                     k_por_ano: dict | None = None) -> dict:
    """Carteira (ou uma ação, com grupos={'g': [acao]}) em vários anos sem vender na virada.

    Retorna patrimônio diário total, por grupo e por ação, e ordens/custos/exposição por ano e ação.
    """
    grupos = grupos or m.grupos
    todos = m.fechamento.index[m.fechamento.index.year.isin(anos)]
    ultimo_negocio = {a: m.fechamento[a].loc[:todos[-1]].last_valid_index() for g in grupos for a in grupos[g]}
    estados, sobra = {}, {}
    for g, acoes in grupos.items():
        dias0 = todos[todos.year == anos[0]]
        vivas = vivas_no_ano(acoes, dias0, m)
        cap = capital / len(grupos)
        if vivas:
            for a in vivas:
                estados[a] = {"caixa": cap / len(vivas), "qtd": 0.0}
            sobra[g] = 0.0
        else:
            sobra[g] = cap                           # grupo sem ação: fica no CDI
    patr_acao = {a: [] for a in estados}
    inv_acao = {a: [] for a in estados}
    patr_sobra = {g: [] for g in grupos}
    linhas = []                                      # ano, grupo, ação, ordens, custo, dias posicionado, ...
    for i, ano in enumerate(anos):
        dias = todos[todos.year == ano]
        fator = np.cumprod((1 + m.cdi.loc[dias]).to_numpy())
        c = replace(cfg, k=k_por_ano[ano]) if (k_por_ano and ano in k_por_ano) else cfg
        ultimo_ano = i == len(anos) - 1
        for g, acoes in grupos.items():
            ativas = [a for a in acoes if a in estados]
            saindo = []
            for a in ativas:
                saiu = (not ultimo_ano) and ultimo_negocio[a] is not None and ultimo_negocio[a] <= dias[-1]
                patr, est, n_ord, custo, dpos, inv = _trecho_ano(a, dias, estados[a], estrategia, decisao, m, c,
                                                                 final=ultimo_ano or saiu)
                estados[a] = est
                patr_acao[a].append(patr)
                inv_acao[a].append(inv)
                linhas.append({"ano": ano, "grupo": g, "acao": a, "ordens": n_ord, "custo": custo,
                               "dias_posicionado": dpos, "dias": len(dias),
                               "patrimonio_fim": float(patr.iloc[-1]), "saiu_da_bolsa": saiu})
                if saiu:
                    saindo.append(a)
            patr_sobra[g].append(pd.Series(sobra[g] * fator, index=dias))
            sobra[g] = float(sobra[g] * fator[-1])
            # virada do ano: o dinheiro das ações que saíram vai, em partes iguais, para as restantes do grupo
            ficam = [a for a in ativas if a not in saindo]
            for a in saindo:
                valor = estados.pop(a)["caixa"]          # já vendida: tudo em caixa (com o CDI até 31/12)
                if ficam:
                    for b in ficam:
                        estados[b]["caixa"] += valor / len(ficam)
                else:
                    sobra[g] += valor
    por_acao = {a: pd.concat(v) for a, v in patr_acao.items() if v}
    por_acao = {a: s.reindex(todos).fillna(0.0) for a, s in por_acao.items()}
    por_grupo = {}
    for g, acoes in grupos.items():
        s = pd.concat(patr_sobra[g]).reindex(todos)
        for a in acoes:
            if a in por_acao:
                s = s.add(por_acao[a], fill_value=0.0)
        por_grupo[g] = s
    total = sum(por_grupo.values())
    investido = sum(pd.concat(v).reindex(todos).fillna(0.0) for v in inv_acao.values() if v)
    fracao_investida = (investido / total).fillna(0.0)
    det = pd.DataFrame(linhas)
    ret = total.pct_change()
    ret.iloc[0] = total.iloc[0] / capital - 1
    ret_g = {}
    for g, s in por_grupo.items():
        r = s.pct_change()
        r.iloc[0] = s.iloc[0] / (capital / len(grupos)) - 1
        ret_g[g] = r
    expo = det.dias_posicionado.sum() / det.dias.sum() if len(det) else 0.0
    return {"retornos": ret, "retornos_grupo": ret_g, "patrimonio": total, "patrimonio_grupo": por_grupo,
            "patrimonio_acao": por_acao, "detalhe": det, "ordens": int(det.ordens.sum()) if len(det) else 0,
            "custo": float(det.custo.sum()) if len(det) else 0.0, "exposicao": float(expo), "capital": capital,
            "fracao_investida": fracao_investida}
