import pandas as pd
import pytest

from homero.dados import ajustar_por_eventos, candidatos_eventos, ler_cotahist


def _registro(data, acao, abertura, fechamento, fatcot=1, tpmerc="010"):
    """Monta uma linha COTAHIST tipo 01 com o layout oficial (245 caracteres)."""
    linha = [" "] * 245

    def put(ini, fim, texto):
        texto = str(texto)
        linha[ini - 1:fim] = list(texto.ljust(fim - ini + 1)[: fim - ini + 1])

    def num(ini, fim, valor):
        put(ini, fim, str(valor).rjust(fim - ini + 1, "0"))

    put(1, 2, "01"); put(3, 10, data); put(11, 12, "02"); put(13, 24, acao); put(25, 27, tpmerc)
    put(40, 49, "ON      NM")
    for ini, fim, v in ((57, 69, abertura), (70, 82, fechamento), (83, 95, abertura), (96, 108, fechamento),
                        (109, 121, fechamento)):
        num(ini, fim, round(v * 100))
    num(148, 152, 10); num(153, 170, 1000); num(171, 188, 100000); num(211, 217, fatcot)
    return "".join(linha)


def test_ler_cotahist(tmp_path):
    arq = tmp_path / "COTAHIST_A2018.TXT"
    linhas = ["00COTAHIST.2018BOVESPA 20181228".ljust(245),
              _registro("20180102", "PETR4", 16.00, 16.50),
              _registro("20180102", "PETR4F", 16.00, 16.50, tpmerc="020"),   # fracionário: ignorado
              _registro("20180103", "XPTO3", 100.0, 120.0, fatcot=1000),      # cotado por lote de mil
              "99COTAHIST.2018BOVESPA 2018122800000004".ljust(245)]
    arq.write_text("\n".join(linhas), encoding="latin-1")
    df = ler_cotahist(arq)
    assert list(df.acao) == ["PETR4", "XPTO3"]
    assert df.loc[0, "fechamento"] == pytest.approx(16.50)
    assert df.loc[1, "fechamento"] == pytest.approx(0.12)


def _painel(precos):
    idx = pd.date_range("2018-01-01", periods=len(precos), freq="B")
    f = pd.DataFrame({"X": precos}, index=idx)
    return {"abertura": f.copy(), "maxima": f.copy(), "minima": f.copy(), "fechamento": f.copy()}


def test_desdobramento_detectado_e_ajustado():
    p = _painel([30.0, 30.3, 10.2, 10.1])               # desdobramento 1:3 no 3º pregão
    cand = candidatos_eventos(p)
    assert len(cand) == 1 and cand.loc[0, "fator_provavel"] == 3
    ev = pd.DataFrame({"acao": ["X"], "data_ex": [p["fechamento"].index[2]], "fator": [3.0]})
    aj = ajustar_por_eventos(p, ev)["fechamento"]["X"].tolist()
    assert aj == pytest.approx([10.0, 10.1, 10.2, 10.1])
    assert candidatos_eventos(ajustar_por_eventos(p, ev)).empty


def test_eventos_so_confirmados(tmp_path):
    from homero.dados import ler_eventos
    arq = tmp_path / "eventos.csv"
    arq.write_text("acao,data_ex,fator,tipo,status,observacao\n"
                   "A,2020-01-02,2,desdobramento,confirmado,\n"
                   "B,2020-01-02,3,desdobramento,a_confirmar,\n"
                   "C,2020-01-02,,cisao,confirmado,\n")
    ev = ler_eventos(arq)
    assert list(ev.acao) == ["A"]


def test_cdi_acumula_dias_sem_pregao(tmp_path):
    from homero.dados import ler_cdi
    arq = tmp_path / "cdi.csv"
    arq.write_text("data,cdi_pct_dia\n2020-12-30,0.01\n2020-12-31,0.01\n2021-01-04,0.01\n")
    cal = pd.DatetimeIndex(["2020-12-30", "2021-01-04"])
    s = ler_cdi(arq, cal)
    assert s.iloc[0] == pytest.approx(0.0001)
    assert s.iloc[1] == pytest.approx(1.0001 ** 2 - 1)       # 31/12 rende junto com 04/01
