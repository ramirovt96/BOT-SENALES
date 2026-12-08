"""Chequeos del motor. Correr: python tests.py"""
import numpy as np
import pandas as pd

from backtest import correr, metricas
from strategies import ESTRATEGIAS


def serie_simulada(n=1500, seed=0, drift=0.0004, vol=0.025):
    rng = np.random.default_rng(seed)
    ret = rng.normal(drift, vol, n)
    close = 100 * np.cumprod(1 + ret)
    idx = pd.bdate_range("2018-01-01", periods=n)
    rango = np.abs(rng.normal(0, vol / 2, n))
    return pd.DataFrame({"Open": close, "High": close * (1 + rango), "Low": close * (1 - rango),
                         "Close": close, "Volume": 1}, index=idx)


def test_pivote_se_confirma_con_retraso():
    from fibonacci import pivotes
    df = serie_simulada(n=300)
    p = pivotes(df, k=5)
    lag = [df.index.get_loc(c) - df.index.get_loc(f) for c, f in zip(p.index, p.fecha_pivote)]
    assert len(p) > 0 and all(x == 5 for x in lag)


def test_formato_byma():
    """Tres ruedas reales de GGAL 24HS (ene-2026) tal como las devuelve BYMA Data."""
    from data import _udf_a_df
    j = {"t": [1767322800, 1767582000, 1767668400],
         "o": [7937.359, 8063.195, 8324.547], "h": [8116.433, 8324.547, 8440.703],
         "l": [7801.843, 7985.757, 8179.351], "c": [8082.554, 8242.269, 8198.711],
         "v": [1302821, 2184557, 2227483]}
    df = _udf_a_df(j)
    assert [d.strftime("%Y-%m-%d") for d in df.index] == ["2026-01-02", "2026-01-05", "2026-01-06"]
    assert df["Close"].iloc[0] == 8082.554


def test_conversion_a_dolares_por_ccl():
    """Si el local está perfectamente arbitrado, local/CCL = ADR/ratio, y el CCL no 'contamina' la señal."""
    from data import a_dolares, brecha_vs_mercado, ccl_mercado
    adr = serie_simulada(n=400, seed=1)
    rng = np.random.default_rng(2)
    tc = pd.Series(1000 * np.cumprod(1 + rng.normal(0.002, 0.01, 400)), index=adr.index)
    local = adr.copy()
    local[["Open", "High", "Low", "Close"]] = adr[["Open", "High", "Low", "Close"]].mul(tc / 10, axis=0)
    pares = ccl_mercado({"GGAL": local}, {"GGAL": adr})
    assert np.allclose(pares["CCL"], tc)
    usd = a_dolares(local, pares["CCL"])
    assert np.allclose(usd["Close"], adr["Close"] / 10)
    assert np.allclose(brecha_vs_mercado(pares)["GGAL"], 0)


def test_feriado_en_eeuu_usa_ccl_anterior():
    from data import a_dolares
    local = serie_simulada(n=5)
    ccl = pd.Series([1000.0, 1010.0, np.nan, 1020.0, 1030.0], index=local.index).dropna()
    usd = a_dolares(local, ccl)
    assert np.isclose(usd["Close"].iloc[2], local["Close"].iloc[2] / 1010.0)


def test_historia_larga_empalma_adr_y_byma():
    from data import ccl_mercado, serie_usd_larga
    adr = serie_simulada(n=600, seed=4)
    tc = pd.Series(np.linspace(1000, 1500, 600), index=adr.index)
    local = adr.copy()
    local[["Open", "High", "Low", "Close"]] = adr[["Open", "High", "Low", "Close"]].mul(tc / 10, axis=0)
    local = local.iloc[-100:]                       # BYMA: solo los últimos 100 días
    ccl = ccl_mercado({"GGAL": local}, {"GGAL": adr})["CCL"]
    s = serie_usd_larga(local, adr, 10, ccl)
    assert len(s) == 600 and s.index.is_unique
    assert np.allclose(s["Close"], adr["Close"] / 10)


def test_detecta_precio_en_otra_escala():
    from data import corregir_escalas
    tc = pd.Series(1500.0, index=serie_simulada(n=50).index)
    adrs, locales = {}, {}
    for i, t in enumerate(["GGAL", "BMA", "YPFD", "PAMP"]):
        adrs[t] = serie_simulada(n=50, seed=i)
        r = {"GGAL": 10, "BMA": 10, "YPFD": 1, "PAMP": 25}[t]
        loc = adrs[t].copy()
        loc[["Open", "High", "Low", "Close"]] = adrs[t][["Open", "High", "Low", "Close"]].mul(tc / r, axis=0)
        locales[t] = loc
    locales["YPFD"][["Open", "High", "Low", "Close"]] /= 10       # como viene de BYMA
    f = corregir_escalas(locales, adrs)
    assert f == {"YPFD": 10}
    assert np.allclose(locales["YPFD"]["Close"], adrs["YPFD"]["Close"] * 1500)


def test_walk_forward_no_mira_el_futuro():
    """Cambiar los precios de 2023 en adelante no puede cambiar lo elegido para 2021-2023."""
    from walkforward import walk_forward
    df = serie_simulada(n=1500, seed=5)            # 2018 a ~2023
    alterado = df.copy()
    alterado.loc[alterado.index >= "2023-01-01", ["Open", "High", "Low", "Close"]] *= 0.5
    a = walk_forward("X", df).elecciones
    b = walk_forward("X", alterado).elecciones
    assert a.loc[2021:2023].equals(b.loc[2021:2023])


def test_seguimiento_evalua_aciertos():
    import seguimiento
    s = pd.Series(np.arange(100, 150, dtype=float), index=pd.bdate_range("2026-01-01", periods=50))
    papeles = [{"fecha": "2026-01-01", "ticker": "X", "accion": "COMPRAR", "precio": 100.0, "estrategia": "e"},
               {"fecha": "2026-01-01", "ticker": "Y", "accion": "AFUERA", "precio": 100.0, "estrategia": "e"}]
    reg = seguimiento.agregar([], papeles)
    reg = seguimiento.agregar(reg, papeles)        # repetir no duplica
    assert len(reg) == 2
    ev = seguimiento.evaluar(reg, {"X": s, "Y": s})
    assert ev["evaluadas"] == 2 and ev["acierto"] == 0.5   # X acierta (subió), Y no (estaba afuera y subió)
    assert ev["por_papel"]["X"]["acierto"] == 1.0


def test_brechas_detecta_desalineada_y_escala():
    import arbitraje
    idx = pd.bdate_range("2025-01-01", periods=300)
    rng = np.random.default_rng(9)
    tc = pd.Series(1500.0, index=idx)
    uni = {"A": ("A", 10, ""), "B": ("B", 5, ""), "C": ("C", 1, ""), "D": ("D", 25, "")}
    adrs, locs = {}, {}
    for i, t in enumerate(uni):
        p = pd.Series(20 + rng.normal(0, 1, 300).cumsum() * 0.1, index=idx).abs() + 5
        adrs[t] = pd.DataFrame({"Close": p})
        ruido = 1 + rng.normal(0, 0.003, 300)
        locs[t] = pd.DataFrame({"Close": p * tc / uni[t][1] * ruido})
    locs["C"] = locs["C"] / 10                              # local en otra escala
    diarias, esc = arbitraje.brechas_diarias(locs, adrs, uni)
    assert esc["C"] == 10 and abs(diarias["C"].mean()) < 0.01
    foto = {"momento": "2026-01-01T16:15", "ccl": 1500, "pares": {
        "A": {"brecha": 0.03}, "B": {"brecha": 0.0}, "C": {"brecha": 0.0}, "D": {"brecha": 0.001}}}
    res = {r["ticker"]: r for r in arbitraje.evaluar_pares(foto, diarias, [], uni)}
    assert res["A"]["desalineada"] and res["A"]["lado"] == "local cara"
    assert not res["B"]["desalineada"]


def _panel_simulado(n=900, k=6, seed=11):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    adrs = {}
    for i in range(k):
        c = 20 * np.cumprod(1 + rng.normal(0.0004 * (i - 2), 0.02, n))
        adrs[f"T{i}"] = pd.DataFrame({"Close": c}, index=idx)
    rp = pd.Series(1500 - np.arange(n) * 0.8 + rng.normal(0, 20, n), index=idx)
    return adrs, rp


def test_rotacion_no_mira_el_futuro():
    import rotacion
    adrs, rp = _panel_simulado()
    p = rotacion.panel(adrs)
    corte = p.index[600]
    W1, _ = rotacion.pesos(p, rp)
    p2 = p.copy(); p2.loc[p2.index > corte] *= 0.3
    rp2 = rp.copy(); rp2.loc[rp2.index >= corte] = 9999      # el riesgo país del mismo día no se usa
    W2, _ = rotacion.pesos(p2, rp2)
    assert W1.loc[:corte].equals(W2.loc[:corte])


def test_rotacion_reglas():
    import rotacion
    adrs, rp = _panel_simulado()
    p = rotacion.panel(adrs)
    W, hab = rotacion.pesos(p, rp)
    assert (W.sum(axis=1) <= 1 + 1e-9).all()
    assert set(np.round(W.values.ravel(), 6)) <= {0.0, round(1 / 3, 6)}
    reb_idx = rotacion.fechas_rebalanceo(p.index)
    assert (W.sum(axis=1).loc[reb_idx][~hab.loc[reb_idx]] == 0).all()   # revisión con riesgo país subiendo: efectivo
    rp_sube = pd.Series(np.linspace(500, 3000, len(p)), index=p.index)
    Ws, _ = rotacion.pesos(p, rp_sube)
    assert Ws.values.sum() == 0
    # Solo cambia el día de revisión semanal
    cambios = W.index[(W.diff().abs().sum(axis=1) > 0)]
    reb = set(rotacion.fechas_rebalanceo(p.index))
    assert all(d in reb for d in cambios)


def test_dia_de_revision():
    import rotacion
    lunes = pd.bdate_range("2026-11-30", "2026-12-07")             # termina un lunes
    assert pd.Timestamp("2026-12-07") not in rotacion.fechas_rebalanceo(lunes)
    assert pd.Timestamp("2026-12-04") in rotacion.fechas_rebalanceo(lunes)
    viernes = pd.bdate_range("2026-11-30", "2026-12-11")
    assert pd.Timestamp("2026-12-11") in rotacion.fechas_rebalanceo(viernes)
    santo = pd.bdate_range("2026-03-23", "2026-04-02")             # Viernes Santo 2026: 3 de abril
    assert pd.Timestamp("2026-04-02") in rotacion.fechas_rebalanceo(santo)


def test_cartera_real():
    import cartera
    idx = pd.bdate_range("2026-12-07", periods=4)
    precios = pd.DataFrame({"A": [100, 110, 110, 121], "B": [100, 100, 100, 100]}, index=idx, dtype=float)
    reg = [{"fecha": "2026-12-07", "ticker": "A", "accion": "MANTENER"},
           {"fecha": "2026-12-07", "ticker": "B", "accion": "AFUERA"}]
    r = cartera.real(reg, [], precios)
    # mitad del capital en A desde el día siguiente, menos 30 bps sobre esa mitad al entrar
    esperado = 10_000 * (1 + 0.5 * 0.10 - 0.5 * 0.003) * (1 + 0.5 * 0.0) * (1 + 0.5 * 0.10)
    assert abs(r["senales"][-1] - esperado) < 0.5, (r["senales"], esperado)
    assert abs(r["quietos"][-1] - 10_000 * (1.05) * 1.0 * 1.05) < 0.5


def test_referencias_de_acierto():
    import seguimiento
    s = pd.Series(np.r_[np.arange(100, 130), np.arange(130, 100, -1)].astype(float),
                  index=pd.bdate_range("2026-01-01", periods=60))
    reg = [{"fecha": str(d.date()), "ticker": "X", "accion": "MANTENER", "precio": 1.0, "estrategia": "e"}
           for d in s.index[:30]]
    ev = seguimiento.evaluar(reg, {"X": s})
    ref = ev["referencias"]
    assert ev["acierto"] == ref["siempre_comprado"]          # siempre comprado == la vara
    assert ref["moneda"] == 0.5 and ref["margen_moneda"] > 0.3


def test_mensaje_de_avisos():
    import avisos
    out = {"generado": "2026-12-09", "actualizado": "2026-12-09T16:12-03:00",
           "papeles": [{"ticker": "GGAL", "accion": "COMPRAR", "precio": 40.5},
                       {"ticker": "YPF", "accion": "MANTENER", "precio": 30.0}],
           "rotacion": {"es_rebalanceo": True, "entran": ["CEPU"], "salen": [], "cartera": [{"ticker": "CEPU"}]},
           "arbitraje": {"pares": [{"desalineada": True, "simultanea": True, "brecha": 0.02, "media": 0.0, "local": "BMA"},
                                   {"desalineada": True, "simultanea": False, "brecha": 0.02, "media": 0.0, "local": "PAMP"}]}}
    m = avisos.armar_mensaje(out, "provisorio")
    assert "Comprar GGAL" in m and "YPF" not in m and "entran CEPU" in m
    assert "BMA" in m and "PAMP" not in m                    # brechas no simultáneas no avisan
    assert "BMA" not in avisos.armar_mensaje(out, "cierre")
    quieto = {"papeles": [{"ticker": "X", "accion": "AFUERA", "precio": 1}], "rotacion": {"es_rebalanceo": False}}
    assert avisos.armar_mensaje(quieto, "cierre") is None


def test_sin_mirar_el_futuro():
    """Cambiar los precios futuros no puede cambiar la señal de hoy."""
    df = serie_simulada()
    corte = 1000
    alterado = df.copy()
    alterado.iloc[corte + 1:, :4] *= 3.0
    for nombre, fn in ESTRATEGIAS.items():
        a, b = fn(df).iloc[: corte + 1], fn(alterado).iloc[: corte + 1]
        assert a.equals(b), f"{nombre} mira el futuro"


def test_ejecucion_al_dia_siguiente():
    df = serie_simulada(n=10)
    pos = pd.Series(0.0, index=df.index)
    pos.iloc[3] = 1.0                       # señal al cierre del día 3
    res = correr(df, pos, costo_bps=0)
    assert res["posicion"].iloc[3] == 0 and res["posicion"].iloc[4] == 1
    assert np.isclose(res["ret_estrategia"].iloc[4], res["ret_activo"].iloc[4])


def test_buy_and_hold_sin_costos_iguala_al_activo():
    df = serie_simulada()
    res = correr(df, ESTRATEGIAS["buy_and_hold"](df), costo_bps=0)
    # señal al cierre del día 0, entra para el retorno del día 1: replica el activo desde el cierre 0
    assert np.isclose(res["equity"].iloc[-1] - 1, df["Close"].iloc[-1] / df["Close"].iloc[0] - 1)


def test_costos_se_cobran_en_cada_cambio():
    df = serie_simulada(n=20)
    pos = pd.Series([0, 1, 1, 0, 1] + [0] * 15, index=df.index, dtype=float)
    res = correr(df, pos, costo_bps=100)
    assert np.isclose(res["costo"].sum(), 4 * 0.01)   # entra, sale, entra, sale


def test_azar_no_tiene_ventaja():
    """En una caminata aleatoria sin tendencia, ninguna estrategia debería ganar de forma consistente."""
    sharpes = []
    for s in range(30):
        df = serie_simulada(seed=s, drift=0.0)
        res = correr(df, ESTRATEGIAS["cruce_medias_rsi"](df), costo_bps=30)
        sharpes.append(metricas(res)["sharpe"])
    assert np.mean(sharpes) < 0.3, np.mean(sharpes)


if __name__ == "__main__":
    for nombre, fn in list(globals().items()):
        if nombre.startswith("test_"):
            fn()
            print("OK", nombre)
