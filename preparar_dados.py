"""Lê os COTAHIST de dados/brutos, confere a cobertura das 50 ações e lista saltos de preço suspeitos.

Saídas:
  resultados/cobertura_acoes.csv     primeiro/último pregão, dias com negócio, lacunas
  dados/eventos_candidatos.csv       saltos > 25% para conferir com os eventos corporativos da B3
  dados/brutos/cdi.csv               CDI diário (baixado do Banco Central, se ainda não existir)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd  # noqa: E402

from homero.dados import (ACOES, baixar_cdi, calendario_b3, candidatos_eventos,  # noqa: E402
                          ler_cotahist_pasta, montar_painel, resumo_cobertura)

pd.set_option("display.width", 160)
raiz = Path(__file__).parent
brutos = raiz / "dados" / "brutos"

anos = sorted(p.name[10:14] for p in brutos.glob("COTAHIST_A*.*"))
print(f"\nArquivos COTAHIST encontrados: {', '.join(anos) or 'nenhum'}")
faltam = [str(a) for a in range(2017, 2025) if str(a) not in anos]
if faltam:
    print(f"Faltam: {', '.join(faltam)}")
if not anos:
    sys.exit("Coloque os COTAHIST_A*.ZIP em dados/brutos e rode de novo.")

print("Lendo (cerca de 1 segundo por ano)...")
bruto = ler_cotahist_pasta(brutos, ACOES)
cal = calendario_b3(bruto)
painel = montar_painel(bruto, cal)
print(f"{len(cal)} pregões, de {cal[0].date()} a {cal[-1].date()}")

cob = resumo_cobertura(painel)
(raiz / "resultados").mkdir(exist_ok=True)
cob.to_csv(raiz / "resultados" / "cobertura_acoes.csv")
print("\nAções com lacunas ou que deixaram de negociar:")
fim = cal[-1].date()
alerta = cob[(cob.lacunas > 0) | (cob.ultimo != fim) | (cob.dias == 0)]
print(alerta.to_string() if len(alerta) else "  nenhuma")

cand = candidatos_eventos(painel)
cand.to_csv(raiz / "dados" / "eventos_candidatos.csv", index=False)
print(f"\nSaltos de preço > 25% para conferir ({len(cand)}):")
print(cand.to_string(index=False) if len(cand) else "  nenhum")

cdi = brutos / "cdi.csv"
if not cdi.exists():
    try:
        baixar_cdi(destino=cdi)
        print(f"\nCDI baixado do Banco Central: {cdi}")
    except Exception as e:  # sem internet, API fora do ar etc.
        print(f"\nNão consegui baixar o CDI agora ({e}). Tente de novo mais tarde.")
else:
    print(f"\nCDI já disponível: {cdi}")
