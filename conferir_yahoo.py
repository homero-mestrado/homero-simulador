"""Confere os eventos societários comparando nossos preços ajustados com o Yahoo Finance.

Roda no seu computador (precisa de internet). Saída: resultados/conferencia_yahoo.csv

Como ler:
  - Nenhum alerta numa ação        -> nossos ajustes batem com o Yahoo.
  - Alerta com fator_sugerido 1.1  -> provável bonificação de 10% que falta no eventos.csv
    (confirme na B3 antes de incluir).
  - Ações deslistadas (LAME4, BTOW3, SULA11...) não existem no Yahoo: aparecem como "sem dados".
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    import yfinance as yf
except ImportError:
    print("Instalando o pacote yfinance (só na primeira vez)...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "yfinance"])
    import yfinance as yf

import pandas as pd  # noqa: E402

from homero.conferencia import degraus  # noqa: E402
from homero.dados import (ACOES, ajustar_por_eventos, calendario_b3, ler_cotahist_pasta,  # noqa: E402
                          ler_eventos, montar_painel)

raiz = Path(__file__).parent
print("Lendo COTAHIST e aplicando os eventos confirmados...")
bruto = ler_cotahist_pasta(raiz / "dados" / "brutos", ACOES)
painel = montar_painel(bruto, calendario_b3(bruto))
eventos = ler_eventos(raiz / "dados" / "eventos.csv")
nosso = ajustar_por_eventos(painel, eventos)["fechamento"]
print(f"{len(eventos)} eventos confirmados aplicados.\n")

linhas, sem_dados = [], []
for i, acao in enumerate(ACOES, 1):
    print(f"[{i:2d}/{len(ACOES)}] {acao:7s}", end=" ")
    try:
        h = yf.Ticker(f"{acao}.SA").history(start="2017-01-01", end="2025-01-01", auto_adjust=False)
    except Exception as e:  # noqa: BLE001
        h = pd.DataFrame()
        print(f"erro: {e}", end=" ")
    if h.empty or "Close" not in h:
        print("sem dados no Yahoo")
        sem_dados.append(acao)
        continue
    ref = h["Close"]                      # Close do Yahoo: ajustado por desdobramentos/bonificações, não por dividendos
    ref.index = pd.to_datetime(ref.index).tz_localize(None).normalize()
    d = degraus(nosso[acao].dropna(), ref)
    if d.empty:
        print("ok")
    else:
        print(f"{len(d)} alerta(s)")
        d.insert(0, "acao", acao)
        linhas.append(d)

saida = raiz / "resultados" / "conferencia_yahoo.csv"
saida.parent.mkdir(exist_ok=True)
res = pd.concat(linhas, ignore_index=True) if linhas else pd.DataFrame(columns=["acao", "data", "salto_pct", "fator_sugerido"])
res.to_csv(saida, index=False)

pd.set_option("display.width", 160)
print("\n================ RESUMO ================")
print(f"Ações sem alerta: {len(ACOES) - len(sem_dados) - res.acao.nunique()}")
print(f"Ações sem dados no Yahoo ({len(sem_dados)}): {', '.join(sem_dados) or '-'}")
print(f"Alertas ({len(res)}):")
print(res.to_string(index=False) if len(res) else "  nenhum")
print(f"\nSalvo em {saida}")
