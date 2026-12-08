"""Rotación por fuerza relativa con filtro de riesgo país.

Reglas fijadas ANTES de mirar cualquier resultado (no se optimizan):
- Cada semana, al cierre del último día hábil, se ordenan los ADRs por su suba
  de los últimos 6 meses sin contar el último mes (de 126 a 21 ruedas atrás).
  Saltear el último mes evita comprar justo después de un pico de corto plazo.
- Se compran en partes iguales (1/3 cada uno) los 3 primeros, solo si esa suba
  es positiva. Si hay menos de 3 con suba positiva, el resto queda en efectivo.
- Solo se invierte si el riesgo país viene bajando: el valor del día anterior
  está por debajo de su media de 50 ruedas. Si no, todo en efectivo.
- Se opera al día siguiente, con 30 bps de costo por cada punto de cartera
  que cambia de manos.

Advertencias que la app muestra:
- Sesgo de supervivencia: el universo son los 13 ADRs que existen hoy. Los que
  dejaron de cotizar no están, y eso mejora un poco el pasado.
- La tabla de robustez se muestra solo para ver si el resultado depende de un
  parámetro puntual. No se usa para elegir: la regla de arriba es la que vale.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LOOKBACK = 126
SALTO = 21
TOP = 3
MEDIA_RP = 50
COSTO_BPS = 30.0
DIAS_ANIO = 252


# ---------------- datos ----------------

def cargar_riesgo(path: str | Path) -> pd.Series | None:
    p = Path(path)
    if not p.exists():
        return None
    d = pd.read_csv(p, parse_dates=["fecha"])
    s = d.set_index("fecha")["valor"].astype(float).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s if len(s) > MEDIA_RP else None


def panel(adrs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Cierres en USD de todos los ADRs en un mismo calendario."""
    p = pd.DataFrame({t: d["Close"] for t, d in adrs.items()}).sort_index()
    return p.ffill(limit=5)


def riesgo_en_calendario(rp: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Riesgo país del día ANTERIOR en cada fecha (no se usa el dato del mismo día)."""
    todo = rp.reindex(rp.index.union(index)).ffill()
    return todo.reindex(index).shift(1)


def _feriados_nyse(desde: pd.Timestamp, hasta: pd.Timestamp) -> pd.DatetimeIndex:
    from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                        USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                        USThanksgivingDay, nearest_workday)

    class NYSE(AbstractHolidayCalendar):
        rules = [Holiday("Año nuevo", month=1, day=1, observance=nearest_workday), USMartinLutherKingJr,
                 USPresidentsDay, GoodFriday, USMemorialDay,
                 Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
                 Holiday("Independencia", month=7, day=4, observance=nearest_workday), USLaborDay,
                 USThanksgivingDay, Holiday("Navidad", month=12, day=25, observance=nearest_workday)]

    return NYSE().holidays(desde, hasta)


def fechas_rebalanceo(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Último día hábil de cada semana (normalmente el viernes).

    Para las semanas ya cerradas sale de los datos. Para la semana en curso,
    el último día con datos solo cuenta si el siguiente día hábil de Nueva
    York cae en otra semana (viernes, o jueves antes de un viernes feriado)."""
    s = index.to_series()
    semanas = s.groupby(index.to_period("W-FRI")).max()
    ult = index[-1]
    fer = _feriados_nyse(ult, ult + pd.Timedelta(days=10))
    sig = ult + pd.offsets.CustomBusinessDay(1, holidays=fer)
    if sig.to_period("W-FRI") == ult.to_period("W-FRI"):
        semanas = semanas.iloc[:-1]
    return pd.DatetimeIndex(semanas.values)


# ---------------- estrategia ----------------

def momentum(precios: pd.DataFrame, lookback: int = LOOKBACK, salto: int = SALTO) -> pd.DataFrame:
    return precios.shift(salto) / precios.shift(lookback) - 1


def pesos(precios: pd.DataFrame, rp: pd.Series | None, lookback: int = LOOKBACK,
          top: int = TOP, filtro: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Pesos decididos al cierre de cada día (se ejecutan al día siguiente)."""
    mom = momentum(precios, lookback)
    if filtro and rp is not None:
        rpa = riesgo_en_calendario(rp, precios.index)
        habilitado = rpa < rpa.rolling(MEDIA_RP, min_periods=MEDIA_RP).mean()
        habilitado = habilitado.where(rpa.rolling(MEDIA_RP).mean().notna(), False)
    else:
        habilitado = pd.Series(True, index=precios.index)
    W = pd.DataFrame(np.nan, index=precios.index, columns=precios.columns)
    for d in fechas_rebalanceo(precios.index):
        fila = pd.Series(0.0, index=precios.columns)
        m = mom.loc[d].dropna()
        m = m[m > 0]
        if bool(habilitado.loc[d]) and len(m):
            fila[m.nlargest(top).index] = 1.0 / top
        W.loc[d] = fila
    return W.ffill().fillna(0.0), habilitado


def correr(precios: pd.DataFrame, W: pd.DataFrame, costo_bps: float = COSTO_BPS) -> pd.Series:
    """Retorno diario de la cartera: pesos del cierre anterior, costo por giro."""
    ret = precios.pct_change(fill_method=None).fillna(0.0)
    We = W.shift(1).fillna(0.0)
    giro = (We - We.shift(1).fillna(0.0)).abs().sum(axis=1)
    return (We * ret).sum(axis=1) - giro * costo_bps / 10_000


def partes_iguales(precios: pd.DataFrame) -> pd.Series:
    """Referencia: todos los papeles disponibles en partes iguales, sin vender nunca."""
    ret = precios.pct_change(fill_method=None)
    disp = precios.notna() & precios.shift(1).notna()
    w = disp.div(disp.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    return (w * ret.fillna(0.0)).sum(axis=1)


def metricas(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 20:
        return {}
    eq = (1 + r).cumprod()
    anios = len(r) / DIAS_ANIO
    return {
        "total": round(float(eq.iloc[-1] - 1), 4),
        "cagr": round(float(eq.iloc[-1] ** (1 / anios) - 1), 4),
        "sharpe": round(float(r.mean() / r.std() * np.sqrt(DIAS_ANIO)), 2) if r.std() > 0 else None,
        "max_drawdown": round(float((eq / eq.cummax() - 1).min()), 4),
    }


def inicio_valido(precios: pd.DataFrame, lookback: int = LOOKBACK) -> pd.Timestamp:
    """Primer día con al menos TOP + 2 papeles con historia suficiente para rankear."""
    n = momentum(precios, lookback).notna().sum(axis=1)
    ok = n[n >= TOP + 2]
    return ok.index[0] if len(ok) else precios.index[-1]


def curva(r: pd.Series, base: float = 10_000) -> pd.Series:
    return base * (1 + r).cumprod()


# ---------------- salida para la app ----------------

def resultado(adrs: dict[str, pd.DataFrame], rp: pd.Series | None, nombres: dict[str, str]) -> dict:
    precios = panel(adrs)
    if rp is None:
        return {"error": "No hay datos de riesgo país hoy; la rotación se recalcula en la próxima corrida."}
    W, habilitado = pesos(precios, rp)
    desde = max(inicio_valido(precios), riesgo_en_calendario(rp, precios.index).rolling(MEDIA_RP).mean().first_valid_index())
    r_estr = correr(precios, W)[lambda s: s.index > desde]
    r_ref = partes_iguales(precios)[lambda s: s.index > desde]

    # Estado actual
    hoy = precios.index[-1]
    mom = momentum(precios).loc[hoy].dropna().sort_values(ascending=False)
    rpa = riesgo_en_calendario(rp, precios.index)
    media = rpa.rolling(MEDIA_RP).mean()
    actuales = [t for t in W.columns if W.loc[hoy, t] > 0]
    rebal = fechas_rebalanceo(precios.index)
    ult_rebal = rebal[-1]
    previo = rebal[-2] if len(rebal) > 1 else None
    antes = [t for t in W.columns if previo is not None and W.loc[previo, t] > 0]
    es_rebalanceo = ult_rebal == hoy
    entran = sorted(set(actuales) - set(antes)) if es_rebalanceo else []
    salen = sorted(set(antes) - set(actuales)) if es_rebalanceo else []

    # La cartera actual se decidió en la última revisión: se explica con los datos de ESE día.
    rp_val, rp_media = float(rpa.iloc[-1]), float(media.iloc[-1])
    rp_dec, media_dec = float(rpa.loc[ult_rebal]), float(media.loc[ult_rebal])
    hab_dec = bool(habilitado.loc[ult_rebal])
    mom_dec = momentum(precios).loc[ult_rebal]
    cuando = "Hoy" if es_rebalanceo else f"En la revisión del {ult_rebal:%d/%m}"
    explic = []
    if hab_dec:
        explic.append(f"{cuando}, el riesgo país estaba en {rp_dec:.0f} pb, debajo de su media de {MEDIA_RP} ruedas "
                      f"({media_dec:.0f} pb): venía bajando, así que la regla permitía invertir.")
    else:
        explic.append(f"{cuando}, el riesgo país estaba en {rp_dec:.0f} pb, arriba de su media de {MEDIA_RP} ruedas "
                      f"({media_dec:.0f} pb): venía subiendo, así que la regla mandó a efectivo.")
    if actuales:
        explic.append("Comprados en partes iguales: " + ", ".join(actuales) + ", los de mayor suba de los últimos "
                      "6 meses sin contar el último mes, entre los que subieron.")
    elif hab_dec:
        explic.append("Ningún papel tenía suba positiva en esa ventana, así que quedó en efectivo.")
    if es_rebalanceo:
        explic.append("Estos son los papeles para la semana que viene.")
    else:
        explic.append(f"Hoy el riesgo país está en {rp_val:.0f} pb (media {rp_media:.0f} pb). La cartera no cambia "
                      "hasta la próxima revisión, al cierre del último día hábil de la semana.")
    bajando = bool(habilitado.loc[hoy])

    robustez = []
    for lb in (63, 126, 252):
        for filtro in (True, False):
            Wx, _ = pesos(precios, rp, lookback=lb, filtro=filtro)
            m = metricas(correr(precios, Wx)[lambda s: s.index > desde])
            robustez.append({"lookback": lb, "filtro": filtro, "elegida": lb == LOOKBACK and filtro, **m})

    eq_e, eq_r = curva(r_estr), curva(r_ref)
    sem = eq_e.resample("W-FRI").last().index
    puntos = [[str(d.date()), round(float(eq_e.asof(d)), 0), round(float(eq_r.asof(d)), 0)] for d in sem if d >= eq_e.index[0]]

    return {
        "fecha": str(hoy.date()),
        "habilitado": bajando,
        "riesgo_pais": round(rp_val), "riesgo_media": round(rp_media),
        "riesgo_serie": [round(float(x)) for x in rpa.iloc[-120:].ffill().fillna(0)],
        "riesgo_media_serie": [round(float(x)) for x in media.iloc[-120:].fillna(0)],
        "decision": {"fecha": str(ult_rebal.date()), "habilitado": hab_dec,
                     "riesgo_pais": round(rp_dec), "riesgo_media": round(media_dec)},
        "cartera": [{"ticker": t, "nombre": nombres.get(t, t), "peso": round(float(W.loc[hoy, t]), 4),
                     "momentum": round(float(mom_dec.get(t, np.nan)), 4)} for t in actuales],
        "ranking": [{"ticker": t, "momentum": round(float(v), 4), "en_cartera": t in actuales} for t, v in mom.items()],
        "ultimo_rebalanceo": str(ult_rebal.date()), "es_rebalanceo": bool(es_rebalanceo),
        "entran": entran, "salen": salen,
        "explicacion": explic,
        "backtest": {"desde": str(r_estr.index[0].date()) if len(r_estr) else None,
                     "estrategia": metricas(r_estr), "partes_iguales": metricas(r_ref),
                     "exposicion": round(float((W.loc[r_estr.index].sum(axis=1) > 0).mean()), 3) if len(r_estr) else None,
                     "curva": puntos},
        "robustez": robustez,
        "reglas": {"lookback": LOOKBACK, "salto": SALTO, "top": TOP, "media_rp": MEDIA_RP, "costo_bps": COSTO_BPS},
        "_pesos_hoy": {t: round(float(W.loc[hoy, t]), 4) for t in W.columns if W.loc[hoy, t] > 0},
    }
