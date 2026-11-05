"""Módulo 1 — Dados: COTAHIST da B3, calendário único de pregões, CDI e ajuste por eventos.

Fluxo:
    bruto  = ler_cotahist_pasta("dados/brutos", ACOES)          # todos os anos, só as 50 ações
    cal    = calendario_b3(bruto)                                # pregões da B3
    painel = montar_painel(bruto, cal)                           # data x ação (abertura, fechamento...)
    saltos = candidatos_eventos(painel)                          # possíveis desdobramentos/grupamentos
    ajust  = ajustar_por_eventos(painel, ler_eventos("dados/eventos.csv"))
    cdi    = ler_cdi("dados/brutos/cdi.csv", cal)                # ou baixar_cdi(...)

Regras (seção 4.2): preços da B3 NÃO são ajustados; dia sem negócio = sem preço (NaN),
nunca preenchido com preço futuro.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Iterable, Optional
from urllib.request import urlopen

import numpy as np
import pandas as pd

# Universo do grupo: lista de web/mean_2009-2019.csv do ic_markov (47 ações, mesma da dissertação de Ndoubabe).
# VALE3, CSAN3 e PETR4 tinham sido apenas INFERIDAS na qualificação: ficam fora até a orientadora confirmar.
GRUPOS = {
    "IEE": ["CMIG4", "COCE5", "CPFE3", "CPLE6", "CESP6", "ENBR3", "ENGI11", "EQTL3", "TRPL4"],
    "IFNC": ["BBAS3", "BBDC3", "BBDC4", "CIEL3", "ITSA4", "ITUB3", "ITUB4", "PSSA3", "SANB11", "SULA11"],
    "IMOB": ["BRML3", "CYRE3", "DIRR3", "EVEN3", "EZTC3", "IGTA3", "JHSF3", "MRVE3", "MULT3", "TRIS3"],
    "ICON": ["ALPA4", "BRFS3", "BTOW3", "FLRY3", "HYPE3", "LAME3", "LAME4", "LREN3", "ODPV3", "RENT3"],
    "INDX": ["BRKM5", "CSNA3", "GGBR4", "GOAU4", "JBSS3", "MRFG3", "SMTO3", "WEGE3"],
}
A_CONFIRMAR = ["VALE3", "CSAN3", "PETR4"]
UNIVERSO = [a for lista in GRUPOS.values() for a in lista]          # 47 ações usadas na simulação
ACOES = UNIVERSO + A_CONFIRMAR                                      # lidas do COTAHIST (inclui as 3 a confirmar)

# Layout oficial do registro tipo 01 (posições 1-based, inclusivas)
_CAMPOS = {
    "data": (3, 10), "codbdi": (11, 12), "acao": (13, 24), "tpmerc": (25, 27), "especi": (40, 49),
    "abertura": (57, 69), "maxima": (70, 82), "minima": (83, 95), "media": (96, 108),
    "fechamento": (109, 121), "negocios": (148, 152), "quantidade": (153, 170), "volume": (171, 188),
    "fatcot": (211, 217), "isin": (231, 242),
}
_PRECOS = ["abertura", "maxima", "minima", "media", "fechamento"]


def _linhas(caminho: Path) -> Iterable[str]:
    if caminho.suffix.lower() == ".zip":
        with zipfile.ZipFile(caminho) as z:
            nome = [n for n in z.namelist() if n.upper().endswith(".TXT")][0]
            with z.open(nome) as f:
                yield from io.TextIOWrapper(f, encoding="latin-1")
    else:
        with open(caminho, encoding="latin-1") as f:
            yield from f


def ler_cotahist(caminho, acoes: Optional[Iterable[str]] = None, so_mercado_a_vista: bool = True) -> pd.DataFrame:
    """Lê um arquivo COTAHIST (.ZIP ou .TXT). Retorna uma linha por (data, ação), preços em R$."""
    caminho = Path(caminho)
    filtro = set(acoes) if acoes else None
    regs = []
    for linha in _linhas(caminho):
        if not linha.startswith("01"):
            continue                                     # cabeçalho (00) e rodapé (99)
        if so_mercado_a_vista and linha[24:27] != "010":
            continue                                     # 010 = mercado à vista (sem fracionário/opções)
        acao = linha[12:24].strip()
        if filtro is not None and acao not in filtro:
            continue
        regs.append({k: linha[a - 1:b] for k, (a, b) in _CAMPOS.items()})
    df = pd.DataFrame(regs)
    if df.empty:
        return df
    df["data"] = pd.to_datetime(df["data"], format="%Y%m%d")
    df["acao"] = df["acao"].str.strip()
    df["especi"] = df["especi"].str.strip()
    fat = df["fatcot"].astype(int)
    for c in _PRECOS:
        df[c] = df[c].astype(np.int64) / 100.0 / fat     # preço por ação
    df["volume"] = df["volume"].astype(np.int64) / 100.0
    for c in ("negocios", "quantidade"):
        df[c] = df[c].astype(np.int64)
    return df.drop(columns=["fatcot", "tpmerc"]).sort_values(["data", "acao"]).reset_index(drop=True)


def ler_cotahist_pasta(pasta="dados/brutos", acoes: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Lê todos os COTAHIST_A*.ZIP/TXT da pasta, em ordem de ano."""
    arquivos = sorted(Path(pasta).glob("COTAHIST_A*.*"))
    arquivos = [a for a in arquivos if a.suffix.lower() in (".zip", ".txt")]
    if not arquivos:
        raise FileNotFoundError(f"Nenhum COTAHIST_A*.ZIP em {pasta}")
    return pd.concat([ler_cotahist(a, acoes) for a in arquivos], ignore_index=True)


def calendario_b3(bruto: pd.DataFrame) -> pd.DatetimeIndex:
    """Calendário único: todo dia em que houve negócio em alguma das ações lidas."""
    return pd.DatetimeIndex(sorted(bruto["data"].unique()), name="data")


def montar_painel(bruto: pd.DataFrame, calendario: Optional[pd.DatetimeIndex] = None) -> dict[str, pd.DataFrame]:
    """Painel data x ação para cada campo. Dia sem negócio fica NaN (nunca preenchido com o futuro)."""
    cal = calendario if calendario is not None else calendario_b3(bruto)
    painel = {}
    for campo in ("abertura", "maxima", "minima", "fechamento", "volume", "negocios"):
        p = bruto.pivot_table(index="data", columns="acao", values=campo, aggfunc="last")
        painel[campo] = p.reindex(cal)
    return painel


def resumo_cobertura(painel: dict[str, pd.DataFrame], acoes: Iterable[str] = ACOES) -> pd.DataFrame:
    """Por ação: primeiro e último pregão, dias com negócio e dias sem negócio no meio."""
    f = painel["fechamento"]
    linhas = []
    for a in acoes:
        if a not in f:
            linhas.append({"acao": a, "primeiro": pd.NaT, "ultimo": pd.NaT, "dias": 0, "lacunas": 0})
            continue
        s = f[a]
        idx = s.dropna().index
        meio = s.loc[idx.min():idx.max()]
        linhas.append({"acao": a, "primeiro": idx.min().date(), "ultimo": idx.max().date(),
                       "dias": len(idx), "lacunas": int(meio.isna().sum())})
    return pd.DataFrame(linhas).set_index("acao")


# ---------------------------------------------------------------- eventos societários

_FATORES_COMUNS = [2, 3, 4, 5, 10, 1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 10, 1.1, 1.2, 1.25, 1.5]


def candidatos_eventos(painel: dict[str, pd.DataFrame], limite: float = 0.25) -> pd.DataFrame:
    """Lista saltos de preço suspeitos (|variação| > limite entre pregões com negócio).

    Não ajusta nada: é a lista para conferir com os eventos corporativos da B3.
    """
    f = painel["fechamento"]
    a = painel["abertura"]
    out = []
    for acao in f.columns:
        s = f[acao].dropna()
        razao = s.shift(1) / s                           # >1 = queda (ex.: desdobramento 1:2 -> 2)
        for data in razao.index[(razao > 1 + limite) | (razao < 1 / (1 + limite))]:
            r = razao.loc[data]
            prox = min(_FATORES_COMUNS, key=lambda x: abs(x - r) / x)
            out.append({"acao": acao, "data": data.date(), "fech_anterior": s.shift(1).loc[data],
                        "abertura": a.at[data, acao], "fechamento": s.loc[data], "razao": round(r, 4),
                        "fator_provavel": prox if abs(prox - r) / prox < 0.05 else None})
    return pd.DataFrame(out)


def ler_eventos(caminho) -> pd.DataFrame:
    """CSV com colunas: acao, data_ex (AAAA-MM-DD), fator, descricao.

    fator = quantas ações novas por ação antiga (desdobramento 1:2 -> 2; grupamento 10:1 -> 0.1;
    bonificação de 10% -> 1.1). Preços ANTERIORES à data_ex são divididos pelo fator.
    Se houver coluna `status`, só entram as linhas com status = "confirmado".
    """
    ev = pd.read_csv(caminho, parse_dates=["data_ex"])
    if "status" in ev:
        ev = ev[ev["status"].astype(str).str.strip().str.lower() == "confirmado"]
    ev = ev.dropna(subset=["fator"])
    return ev[["acao", "data_ex", "fator"]].astype({"fator": float})


def ajustar_por_eventos(painel: dict[str, pd.DataFrame], eventos: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Retorna cópia do painel com preços (e volume em quantidade implícito) ajustados para trás."""
    novo = {k: v.copy() for k, v in painel.items()}
    for _, e in eventos.iterrows():
        if e.acao not in novo["fechamento"]:
            continue
        antes = novo["fechamento"].index < e.data_ex
        for campo in ("abertura", "maxima", "minima", "fechamento"):
            novo[campo].loc[antes, e.acao] = novo[campo].loc[antes, e.acao] / e.fator
    return novo


# ---------------------------------------------------------------- CDI

URL_SGS = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.12/dados?formato=json&dataInicial={i}&dataFinal={f}"


def baixar_cdi(inicio: str = "01/01/2017", fim: str = "31/12/2024", destino="dados/brutos/cdi.csv") -> Path:
    """Baixa o CDI diário (série 12 do SGS/BCB, % ao dia) e salva em CSV. Rodar no seu computador.

    A API limita consultas a 10 anos por chamada; 2017–2024 cabe numa só.
    """
    with urlopen(URL_SGS.format(i=inicio, f=fim), timeout=60) as r:
        dados = json.load(r)
    df = pd.DataFrame(dados)
    df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
    df["cdi_pct_dia"] = df["valor"].astype(float)
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    df[["data", "cdi_pct_dia"]].to_csv(destino, index=False)
    return destino


def ler_cdi(caminho="dados/brutos/cdi.csv", calendario: Optional[pd.DatetimeIndex] = None) -> pd.Series:
    """Taxa do CDI em fração (ex.: 0,000245) por pregão da B3.

    O CDI corre em todo dia útil bancário, inclusive dias sem pregão (31/12, feriados só da B3).
    Por isso a taxa de cada pregão t acumula os dias de CDI no intervalo (pregão anterior, t]:
    o caixa parado nesses dias rende o mesmo que o CDI oficial.
    """
    df = pd.read_csv(caminho, parse_dates=["data"])
    s = (df.set_index("data")["cdi_pct_dia"] / 100.0).rename("cdi").sort_index()
    if calendario is None:
        return s
    cal = pd.DatetimeIndex(calendario)
    # cada dia de CDI vai para o primeiro pregão >= ele
    pos = cal.searchsorted(s.index, side="left")
    dentro = pos < len(cal)
    fator = (1 + s[dentro]).groupby(cal[pos[dentro]]).prod()
    taxa = (fator - 1).reindex(cal).fillna(0.0).rename("cdi")
    taxa.index.name = "data"
    return taxa
