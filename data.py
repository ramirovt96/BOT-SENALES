"""Carga de precios diarios y ajuste por CCL.

Fuentes:
- load_byma():  acciones locales en pesos, desde BYMA Data (API pública, 24hs).
- load_yahoo(): ADRs en dólares, desde Yahoo Finance.
- load_csv():   CSV con columnas Date, Open, High, Low, Close, Volume.

Por qué importa el CCL: en BYMA la acción local se arbitra contra su ADR,
o sea precio_local_ARS ≈ ADR_USD * CCL / ratio. Una suba en pesos puede ser
solo el CCL moviéndose. Por eso el análisis técnico se hace sobre el precio
en dólares (local / CCL de mercado) y el CCL se sigue como serie aparte.

Los ratios ADR -> acciones locales pueden cambiar: verificalos.
"""
from __future__ import annotations

import pandas as pd

# Ticker BYMA -> (ADR, acciones locales por cada ADR)
PARES = {
    "GGAL": ("GGAL", 10),
    "BMA": ("BMA", 10),
    "YPFD": ("YPF", 1),
    "PAMP": ("PAM", 25),
}

COLS = ["Open", "High", "Low", "Close", "Volume"]
PRECIOS = ["Open", "High", "Low", "Close"]
TZ_AR = "America/Argentina/Buenos_Aires"
BYMA_URL = ("https://open.bymadata.com.ar/vanoms-be-core/rest/api/bymadata/free/"
            "chart/historical-series/history")


def _limpiar(df: pd.DataFrame) -> pd.DataFrame:
    df = df[[c for c in COLS if c in df.columns]].copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.dropna(subset=["Close"])


def _udf_a_df(j: dict) -> pd.DataFrame:
    """Convierte la respuesta de BYMA Data (formato t/o/h/l/c/v) a DataFrame diario."""
    fechas = (pd.to_datetime(j["t"], unit="s", utc=True)
              .tz_convert(TZ_AR).normalize().tz_localize(None))
    return pd.DataFrame({"Open": j["o"], "High": j["h"], "Low": j["l"],
                         "Close": j["c"], "Volume": j["v"]}, index=fechas)


def load_byma(ticker: str, start: str = "2019-01-01", end: str | None = None,
              plazo: str = "24HS") -> pd.DataFrame:
    """Histórico diario en pesos desde BYMA Data, bajado en tramos de un año."""
    import requests

    desde = int(pd.Timestamp(start, tz=TZ_AR).timestamp())
    hasta = int((pd.Timestamp(end, tz=TZ_AR) if end else pd.Timestamp.now(tz=TZ_AR)).timestamp())
    partes, a = [], desde
    while a < hasta:
        b = min(a + 365 * 86400, hasta)
        r = requests.get(BYMA_URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"},
                         params={"symbol": f"{ticker} {plazo}", "resolution": "D", "from": a, "to": b})
        r.raise_for_status()
        j = r.json()
        if j.get("t"):
            partes.append(_udf_a_df(j))
        a = b + 1
    if not partes:
        raise RuntimeError(f"BYMA no devolvió datos para {ticker} {plazo}")
    return _limpiar(pd.concat(partes))


def load_yahoo(ticker: str, start: str = "2019-01-01", end: str | None = None) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError(f"Yahoo no devolvió datos para {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return _limpiar(df)


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    return _limpiar(df)


def save_csv(df: pd.DataFrame | pd.Series, path: str) -> None:
    df.to_csv(path, index_label="Date")


# ---------- CCL ----------

def ccl_implicito(local: pd.DataFrame, adr: pd.DataFrame, ratio: float) -> pd.Series:
    """CCL implícito de un par: pesos que cuestan `ratio` acciones locales / dólares del ADR.
    Solo en fechas en que operaron ambos mercados."""
    s = (local["Close"] * ratio / adr["Close"]).dropna()
    s.name = "CCL"
    return s


def ccl_mercado(locales: dict[str, pd.DataFrame], adrs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """CCL implícito de cada par y la mediana entre pares (el 'CCL de mercado').

    Usar la mediana evita que el CCL de una sola acción (con su propio ruido de
    arbitraje) defina el tipo de cambio de todas."""
    cols = {t: ccl_implicito(locales[t], adrs[t], PARES[t][1]) for t in locales if t in adrs}
    out = pd.DataFrame(cols)
    out["CCL"] = out.median(axis=1, skipna=True)
    return out


def corregir_escalas(locales: dict[str, pd.DataFrame], adrs: dict[str, pd.DataFrame],
                     umbral: float = 0.5) -> dict[str, float]:
    """Detecta acciones cuyo precio local viene en otra escala (ej. 10x menor).

    Compara el CCL implícito mediano de cada par con el de los demás pares. Si
    difiere en casi una potencia de 10, reescala los precios locales y avisa.
    Devuelve los factores aplicados."""
    import numpy as np

    pares = ccl_mercado(locales, adrs).drop(columns="CCL")
    factores = {}
    for t in pares.columns:
        otros = pares.drop(columns=t).median(axis=1)
        dif = np.log10((otros / pares[t]).median())
        if abs(dif) > umbral:
            f = 10 ** round(dif)
            locales[t] = locales[t].copy()
            locales[t][PRECIOS] = locales[t][PRECIOS] * f
            locales[t]["Volume"] = locales[t]["Volume"] / f
            factores[t] = f
            print(f"[aviso] {t}: el precio de BYMA venía en otra escala; se multiplicó por {f:g}. "
                  "Verificá contra tu pantalla.")
    return factores


def a_dolares(local: pd.DataFrame, ccl: pd.Series, max_dias_sin_ccl: int = 2) -> pd.DataFrame:
    """Precio local en dólares = pesos / CCL de mercado del día.

    Si un día operó BYMA pero no EE.UU. (feriado allá), se usa el último CCL
    conocido, hasta `max_dias_sin_ccl` ruedas. Así no se usa ningún dato futuro."""
    tc = ccl.reindex(local.index).ffill(limit=max_dias_sin_ccl)
    usd = local.copy()
    usd[PRECIOS] = local[PRECIOS].div(tc, axis=0)
    usd["Volume"] = local["Volume"] * local["Close"] / tc       # volumen en USD
    return usd.dropna(subset=["Close"])


def serie_usd_larga(local: pd.DataFrame, adr: pd.DataFrame, ratio: float,
                    ccl: pd.Series) -> pd.DataFrame:
    """Historia larga en dólares por acción local.

    BYMA Data solo da ~2 años. Antes de eso se usa ADR / ratio, que es el mismo
    precio en dólares salvo la brecha de arbitraje (normalmente < 1%). Desde que
    hay datos de BYMA se usa local / CCL de mercado."""
    corta = a_dolares(local, ccl)
    larga = adr.copy()
    larga[PRECIOS] = adr[PRECIOS] / ratio
    larga["Volume"] = adr["Volume"] * adr["Close"]
    if corta.empty:
        return larga
    return pd.concat([larga[larga.index < corta.index[0]], corta])


def brecha_vs_mercado(ccl_pares: pd.DataFrame) -> pd.DataFrame:
    """Cuánto se aparta el CCL implícito de cada par del CCL de mercado, en %.
    Positivo: la acción local está cara contra su ADR (implica un CCL más alto)."""
    pares = [c for c in ccl_pares.columns if c != "CCL"]
    return ccl_pares[pares].div(ccl_pares["CCL"], axis=0).sub(1).mul(100)
