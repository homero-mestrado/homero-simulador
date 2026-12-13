"""Motor de UMA fatia (uma ação, um compartimento de capital).

Linha do tempo de cada pregão t (execução "abertura_seguinte", a principal):
  1. ABERTURA de t: executa a ordem pendente decidida em t-1 (com custos).
  2. Caixa parado rende o CDI do dia.
  3. FECHAMENTO de t: marca o patrimônio; E4 confere alvo/stop.
  4. Após o fechamento: votos de t -> comitê -> estratégia -> ordem pendente para t+1.

Modos de execução (seção 4.8 da especificação):
  - "mesmo_fechamento"    : executa no próprio fechamento do sinal (limite OTIMISTA; viés de antecipação)
  - "abertura_seguinte"   : abertura de t+1 (PRINCIPAL)
  - "fechamento_seguinte" : fechamento de t+1 (limite PESSIMISTA)

Custo por ordem c sobre o valor negociado:
  compra com valor X -> quantidade = X·(1 - c)/P
  venda              -> caixa += quantidade·P·(1 - c)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .comite import ALTA, BAIXA, ESTAVEL, VETO

SEM_SINAL = "sem_sinal"   # dia sem voto de nenhum modelo: nenhuma ordem (diferente de veto)

# Estratégias (07/12/2026). Votos e comitê intactos; o que muda é só o que cada estratégia faz:
#   E1  Estrita: compra na alta (se fora); vende na baixa ou no veto.
#   E2  Restrição de caixa: como a E1, mas investe só e2_fracao (50%) da fatia; o resto fica no CDI.
#   E3  Ampliada: compra na alta ou estabilidade; só vende depois de e3_confirmacao (2) dias seguidos
#       de baixa ou veto.
#   E4  Realização de lucro: compra na alta ou estabilidade; vende na baixa, no veto e no alvo/stop.
#   E5  Proporcional à concordância: alta com 4 de 4 votos -> 100% da fatia investida; alta com
#       3 de 4 -> e5_fracao_maioria (50%); vende na baixa ou no veto.
#   E6 a E10 (acrescentadas depois dos primeiros resultados): a mesma regra de outra estratégia, mas no
#   VETO segura a posição (não vende nem compra): E6 = E1, E7 = E5, E8 = E2, E9 = E3, E10 = E4.
#   E2v1/E3v1: regras antigas da E2/E3 (tabela 4.5), mantidas só para os cenários de verificação.
ATIVAS = ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10")       # ordem das tabelas
SEGURA_NO_VETO = {"E6": "E1", "E7": "E5", "E8": "E2", "E9": "E3", "E10": "E4"}  # estratégia -> regra de base
ESTRATEGIAS = ("BH",) + ATIVAS + ("E2v1", "E3v1")
MODOS_EXECUCAO = ("mesmo_fechamento", "abertura_seguinte", "fechamento_seguinte")


@dataclass
class ConfigMotor:
    capital: float = 10_000.0
    custo: float = 0.0008                 # emolumentos 0,03% + slippage 0,05%
    execucao: str = "abertura_seguinte"
    k: float = 1.5                        # multiplicador do alvo/stop (E4)
    sigma_fixo: Optional[float] = None    # se None, usa σ20 dos 20 pregões anteriores à compra
    e4_regra: str = "alvo_stop"           # "alvo_stop" (atual) ou "antiga" (vende se posição > aporte)
    descartar_compra_ultimo_dia: bool = True
    liquidar_no_fim: bool = True
    e2_fracao: float = 0.5                # E2: parte da fatia que pode ser investida
    e3_confirmacao: int = 2               # E3: dias seguidos de baixa/veto para vender
    e5_fracao_maioria: float = 0.5        # E5: parte investida quando a alta é por 3 de 4 votos


@dataclass
class ResultadoFatia:
    estrategia: str
    patrimonio: np.ndarray                # patrimônio no fechamento de cada pregão
    n_ordens: int
    custo_total: float
    dias_posicionado: int
    ordens: list = field(default_factory=list)  # (dia, tipo, preço, valor, motivo)
    estado_final: dict = field(default_factory=dict)  # para continuar no próximo trecho (ano seguinte)
    investido: np.ndarray | None = None   # valor em ações no fechamento de cada pregão

    @property
    def retorno(self) -> float:
        return self.patrimonio[-1] / self.patrimonio_inicial - 1

    patrimonio_inicial: float = 10_000.0

    @property
    def mdd(self) -> float:
        serie = np.concatenate([[self.patrimonio_inicial], self.patrimonio])
        picos = np.maximum.accumulate(serie)
        return float(np.max(1 - serie / picos))


def _sigma20(fechamento: np.ndarray, t_exec: int) -> float:
    """Desvio-padrão amostral (n-1) dos retornos diários dos 20 pregões anteriores ao dia t_exec."""
    ini = max(0, t_exec - 21)
    janela = fechamento[ini:t_exec]
    r = np.diff(janela) / janela[:-1]
    if len(r) < 2:
        return float("nan")
    return float(np.std(r, ddof=1))


def _decidir_ordem(estrategia: str, decisao, qtd: float, caixa: float, patrimonio: float,
                   aporte: float, t: int, bloqueio_reentrada: int, ruins: int = 0, unanime: bool = False,
                   cfg: "ConfigMotor | None" = None):
    """Regra de cada estratégia. Retorna None, ("vende",) ou ("compra", valor).

    ruins   : dias seguidos (incluindo hoje) com baixa ou veto (E3)
    unanime : a decisão de hoje teve os 4 votos iguais (E5)
    """
    cfg = cfg or ConfigMotor()
    fora = qtd <= 1e-12
    if estrategia == "BH":
        # compra no início de cada trecho o caixa que houver: no 1º ano é tudo; nos seguintes, só o
        # dinheiro recebido de ação que saiu da bolsa (no resto do tempo o caixa do B&H é zero)
        return ("compra", caixa) if (t == 0 and caixa > 1e-9) else None

    if isinstance(decisao, str) and decisao == SEM_SINAL:
        return None

    if estrategia in SEGURA_NO_VETO:
        if decisao is VETO:
            return None                                       # técnicas divergem: segura como está
        estrategia = SEGURA_NO_VETO[estrategia]

    if estrategia == "E3":                                    # venda só confirmada
        if decisao is VETO or decisao == BAIXA:
            return ("vende",) if (not fora and ruins >= cfg.e3_confirmacao) else None
        if decisao in (ALTA, ESTAVEL) and fora:
            return ("compra", caixa)
        return None

    if decisao is VETO or decisao == BAIXA:
        return None if fora else ("vende",)

    if estrategia == "E2":
        if decisao == ALTA and fora:
            return ("compra", cfg.e2_fracao * patrimonio)     # o resto da fatia fica no CDI
        return None

    if estrategia == "E5":
        if decisao == ALTA:
            frac = 1.0 if unanime else cfg.e5_fracao_maioria
            falta = frac * patrimonio - (patrimonio - caixa)  # quanto falta investir para chegar à fração
            if falta > 0.01 * patrimonio and caixa > 1e-9:
                return ("compra", min(falta, caixa))
        return None

    if estrategia == "E1":
        if decisao == ALTA and fora:
            return ("compra", caixa)
        return None

    if estrategia == "E2v1":
        if decisao == ALTA and caixa > 1e-9:
            return ("compra", caixa)                          # todo o caixa da fatia
        if decisao == ESTAVEL and fora and patrimonio > aporte + 1e-9:
            return ("compra", patrimonio - aporte)            # só o excedente
        return None

    if estrategia in ("E3v1", "E4"):
        if t <= bloqueio_reentrada:                           # E4: reentrada só com sinal de dia posterior
            return None
        if decisao in (ALTA, ESTAVEL) and fora:
            return ("compra", caixa)
        return None

    raise ValueError(f"Estratégia desconhecida: {estrategia}")


def simular_fatia(fechamento: Sequence[float], decisoes: Sequence, estrategia: str,
                  cfg: ConfigMotor = ConfigMotor(), abertura: Optional[Sequence[float]] = None,
                  cdi_diario: Optional[Sequence[float]] = None, estado: Optional[dict] = None,
                  final: bool = True, unanime: Optional[Sequence[bool]] = None,
                  historico: Optional[Sequence[float]] = None) -> ResultadoFatia:
    """Simula uma estratégia numa fatia.

    fechamento : preços de fechamento por pregão
    decisoes   : decisão do comitê após o fechamento de cada pregão (1, 0, -1 ou None = veto)
    abertura   : preços de abertura (se None, usa o fechamento — caso dos cenários hipotéticos)
    cdi_diario : taxa do CDI por pregão (se None, caixa rende 0)
    estado     : estado no fim do trecho anterior (caixa, quantidade, ordem pendente...), para simular
                 vários anos sem vender na virada; se None, começa em caixa com cfg.capital
    final      : True no último trecho (liquida no fim, se cfg.liquidar_no_fim); False nos demais
                 (a posição e a ordem pendente do último dia passam para o trecho seguinte)
    """
    if estrategia not in ESTRATEGIAS:
        raise ValueError(estrategia)
    if cfg.execucao not in MODOS_EXECUCAO:
        raise ValueError(cfg.execucao)

    fech = np.asarray(fechamento, dtype=float)
    abre = fech if abertura is None else np.asarray(abertura, dtype=float)
    cdi = np.zeros(len(fech)) if cdi_diario is None else np.asarray(cdi_diario, dtype=float)
    n = len(fech)
    c = cfg.custo
    aporte = cfg.capital

    caixa, qtd = cfg.capital, 0.0
    p0 = alvo = stop = None
    pendente = None
    bloqueio = -1
    ruins = 0
    if estado:
        caixa, qtd = estado["caixa"], estado["qtd"]
        p0, alvo, stop, pendente = estado.get("p0"), estado.get("alvo"), estado.get("stop"), estado.get("pendente")
        ruins = estado.get("ruins", 0)
    segura_veto = estrategia in SEGURA_NO_VETO
    custo_total = 0.0
    ordens = []
    patrimonio = np.zeros(n)
    investido = np.zeros(n)
    dias_pos = 0

    def executar(ordem, preco, t, motivo=""):
        nonlocal caixa, qtd, custo_total, p0, alvo, stop
        if ordem[0] == "compra":
            valor = min(ordem[1], caixa)
            if valor <= 1e-9:
                return
            qtd += valor * (1 - c) / preco
            caixa -= valor
            custo_total += valor * c
            p0 = preco
            if estrategia in ("E4", "E10") and cfg.e4_regra == "alvo_stop":
                sig = cfg.sigma_fixo if cfg.sigma_fixo is not None else _sigma20(fech_sig, t + n_hist)
                alvo, stop = p0 * (1 + cfg.k * sig), p0 * (1 - cfg.k * sig)
            ordens.append((t, "compra", preco, valor, motivo))
        else:
            if qtd <= 1e-12:
                return
            bruto = qtd * preco
            caixa += bruto * (1 - c)
            custo_total += bruto * c
            qtd = 0.0
            p0 = alvo = stop = None
            ordens.append((t, "venda", preco, bruto, motivo))

    # fechamentos anteriores ao trecho (ex.: fim do ano anterior), só para o σ20 da E4 nos primeiros dias
    hist = np.asarray(historico, dtype=float) if historico is not None else np.zeros(0)
    fech_sig, n_hist = np.concatenate([hist, np.asarray(fech, dtype=float)]), len(hist)
    for t in range(n):
        ultimo = t == n - 1 and final
        # 1) ordem pendente
        if pendente is not None and cfg.execucao != "mesmo_fechamento":
            if not (ultimo and pendente[0] == "compra" and cfg.descartar_compra_ultimo_dia):
                preco = abre[t] if cfg.execucao == "abertura_seguinte" else fech[t]
                executar(pendente, preco, t, pendente[-1] if pendente[0] == "vende" else "")
            pendente = None

        # 2) CDI sobre o caixa
        caixa *= 1 + cdi[t]

        # 3) fechamento: regras de saída da E4
        ordem = None
        if estrategia in ("E4", "E10") and qtd > 1e-12:
            if cfg.e4_regra == "alvo_stop" and (fech[t] >= alvo or fech[t] <= stop):
                ordem = ("vende", "alvo" if fech[t] >= alvo else "stop")
                bloqueio = t
            elif cfg.e4_regra == "antiga" and qtd * fech[t] > aporte:
                ordem = ("vende", "lucro")
                bloqueio = t

        # 4) sinal do comitê -> estratégia
        d = decisoes[t]
        if d == BAIXA or (d is VETO and not segura_veto):
            ruins += 1
        elif not (d is VETO or (isinstance(d, str) and d == SEM_SINAL)):
            ruins = 0
        if ordem is None:
            patr = caixa + qtd * fech[t]
            o = _decidir_ordem(estrategia, d, qtd, caixa, patr, aporte, t, bloqueio, ruins,
                               bool(unanime[t]) if unanime is not None else False, cfg)
            if o is not None:
                ordem = o if o[0] == "compra" else ("vende", "sinal")

        if ordem is not None:
            if cfg.execucao == "mesmo_fechamento":
                executar(ordem, fech[t], t, ordem[-1] if ordem[0] == "vende" else "")
            elif not ultimo:
                pendente = ordem

        # 5) liquidação final
        if ultimo and cfg.liquidar_no_fim and qtd > 1e-12:
            executar(("vende", "fim"), fech[t], t, "fim")

        patrimonio[t] = caixa + qtd * fech[t]
        investido[t] = qtd * fech[t]
        if qtd > 1e-12:
            dias_pos += 1

    return ResultadoFatia(estrategia=estrategia, patrimonio=patrimonio, n_ordens=len(ordens),
                          custo_total=custo_total, dias_posicionado=dias_pos, ordens=ordens,
                          patrimonio_inicial=cfg.capital, investido=investido,
                          estado_final={"caixa": caixa, "qtd": qtd, "p0": p0, "alvo": alvo, "stop": stop,
                                        "pendente": pendente, "ruins": ruins})
