"""Mostra, para cada cenário, o resultado do simulador ao lado do gabarito (seção 5.3)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from homero.cenarios import GABARITO, rodar  # noqa: E402

print()
print("Cenário  Modo     Estr.  Bruto%  Líquido%  Custo  Ordens  MDD%    Gabarito")
print("-" * 78)
ok = 0
for (cen, modo), linha in GABARITO.items():
    for est, esp in linha.items():
        r, _ = rodar(cen, modo, est)
        bate = (abs(r[0] - esp[0]) < 0.006 and abs(r[1] - esp[1]) < 0.006
                and r[3] == esp[3] and abs(r[4] - esp[4]) < 0.006)
        ok += bate
        print(f"{cen:^7}  {modo:<7}  {est:<5}  {r[0]:6.2f}  {r[1]:8.2f}  {r[2]:5.2f}  {r[3]:6d}  {r[4]:5.2f}   "
              f"{'OK' if bate else 'DIFERENTE'}")
    print()
total = sum(len(v) for v in GABARITO.values())
print(f"Resultado: {ok} de {total} casos iguais ao gabarito.")
