"""Tradução fiel da biblioteca PHP uestla/Simplex-Calculator (a usada pelo ic_markov do grupo).

Por que traduzir em vez de usar scipy: o problema dos pesos (λ1, λ2) do Markov de 2ª ordem
costuma ter VÁRIAS soluções ótimas. Um solver diferente pode devolver outra delas e mudar
o voto. Esta tradução segue as mesmas regras de pivô, a mesma aritmética exata (frações)
e o mesmo limite de 16 passos da biblioteca original, para devolver a mesma solução.
Conferida contra a biblioteca PHP em tests/test_markov.py (casos gravados).
"""
from __future__ import annotations

from fractions import Fraction

EQ, LOE, GOE = 1, 2, 4


def F(x) -> Fraction:
    """Fraction a partir de número, como Fraction::create do PHP (floats pela representação curta)."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, float):
        return Fraction(repr(x)) if "e" not in repr(x).lower() else Fraction(x)
    return Fraction(x)


class _Row:
    __slots__ = ("var", "set", "b")

    def __init__(self, var, coeffs: dict, b):
        self.var = var
        self.set = {k: F(v) for k, v in coeffs.items()}
        self.b = F(b)


def _min(d: dict):
    m = None
    for c in d.values():
        if m is None or c < m:
            m = c
    return m


class _Table:
    def __init__(self, z: dict, z2: dict | None, z2b):
        self.z = _Row("z", z, 0)
        self.z2 = _Row("z'", z2, z2b) if z2 is not None else None
        self.rows: list[_Row] = []
        self.solution = None          # None = não definido; False = sem solução; dict = solução

    def copy(self):
        t = _Table.__new__(_Table)
        t.z = _Row(self.z.var, dict(self.z.set), self.z.b)
        t.z2 = _Row(self.z2.var, dict(self.z2.set), self.z2.b) if self.z2 is not None else None
        t.rows = [_Row(r.var, dict(r.set), r.b) for r in self.rows]
        t.solution = self.solution
        return t

    def has_helper_in_basis(self):
        return any(r.var.startswith("y") for r in self.rows)

    def is_solved(self):
        if self.z2 is not None:
            if any(c < 0 for c in self.z2.set.values()):
                return False
            if self.has_helper_in_basis() or self.z2.b != 0:
                self.solution = False
                return True
        keyval = _min(self.z.set)
        if keyval is None:
            self.solution = False
            return True
        keycol = next(k for k, v in self.z.set.items() if v is keyval)
        if keyval < 0:
            for r in self.rows:
                if r.set[keycol] > 0:
                    return False
            self.solution = False
        return True

    def key_column(self):
        zrow = self.z2 if self.has_helper_in_basis() else self.z
        keycol = keyval = None
        for var, c in zrow.set.items():
            if keyval is None or c < keyval:
                keyval, keycol = c, var
        return keycol

    def key_row(self):
        keycol = self.key_column()
        if keycol is None:
            return None
        mint = keyrow = None
        for r in self.rows:
            if r.set[keycol] > 0 and (mint is None or r.b / r.set[keycol] < mint):
                mint = r.b / r.set[keycol]
                keyrow = r
        return keyrow

    def _remove_helpers(self):
        self.z2 = None
        self.rows = [_Row(r.var, {v: c for v, c in r.set.items() if v[0] != "y"}, r.b) for r in self.rows]
        self.z = _Row(self.z.var, {v: c for v, c in self.z.set.items() if v[0] != "y"}, self.z.b)

    @staticmethod
    def _transform(z: _Row, keycol, keyrow: _Row):
        dvd = -z.set[keycol] / keyrow.set[keycol]
        return _Row(z.var, {v: dvd * keyrow.set[v] + c for v, c in z.set.items()}, dvd * keyrow.b + z.b)

    def next_step(self):
        if self.z2 is not None and not self.has_helper_in_basis():
            self._remove_helpers()
        keycol = self.key_column()
        keyrow = self.key_row()
        if keycol is None or keyrow is None:
            return self
        keyval = keyrow.set[keycol]
        newrows = {}
        for r in self.rows:
            if r.var == keyrow.var:
                var = keycol
                b = r.b / keyval
                rs = {v: c / keyval for v, c in r.set.items()}
            else:
                var = r.var
                dvd = -r.set[keycol] / keyval
                b = dvd * keyrow.b + r.b
                rs = {v: dvd * keyrow.set[v] + c for v, c in r.set.items()}
            newrows[var] = (rs, b)          # dict do PHP: chave repetida sobrescreve, mantendo a posição
        self.rows = [_Row(v, m[0], m[1]) for v, m in newrows.items()]
        self.z = self._transform(self.z, keycol, keyrow)
        if self.z2 is not None:
            self.z2 = self._transform(self.z2, keycol, keyrow)
        if self.is_solved() and self.solution is not False:
            sol = {}
            for var in self.z.set:
                if var.startswith("y"):
                    continue
                sol[var] = newrows[var][1] if var in newrows else Fraction(0)
            self.solution = dict(sorted(sol.items(), key=lambda kv: _natkey(kv[0])))
        return self


def _natkey(s):
    import re
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def resolver(objetivo: dict, restricoes: list[tuple[dict, int, object]], max_passos: int = 16):
    """Maximiza `objetivo` sujeito a `restricoes` [(coeficientes, tipo, limite)], variáveis >= 0.

    Devolve dict {variável: Fraction} só com as variáveis do objetivo, ou None/False como o PHP
    (None = não terminou em `max_passos` passos; False = sem solução).
    """
    vars_obj = list(objetivo)
    # fixRightSides
    rs = []
    for coeffs, tipo, lim in restricoes:
        coeffs = {k: F(v) for k, v in coeffs.items()}
        lim = F(lim)
        if lim < 0:
            coeffs = {k: -v for k, v in coeffs.items()}
            tipo = tipo if tipo == EQ else (LOE if tipo == GOE else GOE)
            lim = -lim
        rs.append([coeffs, tipo, lim])
    # fixNonEquations
    newfunc = {k: F(v) for k, v in objetivo.items()}
    newrestr = [[dict(c), lim] for c, _, lim in rs]
    basismap = {}
    add = len(newfunc)
    hlp = 0
    for idx, (_, tipo, _) in enumerate(rs):
        added = {}
        if tipo == EQ:
            hlp += 1
            added[f"y{hlp}"] = 1
            basismap[f"y{hlp}"] = idx
        elif tipo == LOE:
            add += 1
            added[f"x{add}"] = 1
            basismap[f"x{add}"] = idx
        else:
            hlp += 1
            add += 1
            added[f"x{add}"] = -1
            added[f"y{hlp}"] = 1
            basismap[f"y{hlp}"] = idx
        for nv, coef in added.items():
            newfunc[nv] = Fraction(0)
            for i in range(len(rs)):
                newrestr[i][0][nv] = F(coef) if i == idx else Fraction(0)
    # toTable
    zco = {v: -c for v, c in newfunc.items()}
    z2co, z2b = {}, Fraction(0)
    for coeffs, lim in newrestr:
        for var, c in coeffs.items():
            if var.startswith("y") and c == 1:
                for v, cc in coeffs.items():
                    z2co.setdefault(v, Fraction(0))
                    if not v.startswith("y"):
                        z2co[v] = z2co[v] - cc
                z2b = z2b - lim
    # z2 precisa ter as variáveis na mesma ordem de z
    if z2co:
        z2co = {v: z2co.get(v, Fraction(0)) for v in zco}
    tbl = _Table(zco, z2co if z2co else None, z2b)
    for var, idx in basismap.items():
        coeffs, lim = newrestr[idx]
        tbl.rows.append(_Row(var, {v: coeffs[v] for v in zco}, lim))
    passos = 1
    while not tbl.is_solved():
        tbl = tbl.copy().next_step()
        passos += 1
        if passos >= max_passos:
            break
    sol = tbl.solution
    if not isinstance(sol, dict):
        return sol
    return {v: sol[v] for v in vars_obj}
