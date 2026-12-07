"""Análisis técnico estilo Murphy: swings, retrocesos y extensiones de Fibonacci.

Clave para no mirar el futuro: un pivote (máximo o mínimo de swing) en la barra i
recién se CONFIRMA en la barra i + k, cuando ya pasaron k barras sin superarlo.
Todo lo que se decide en el día t usa solo pivotes confirmados hasta t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators import sma

RETROCESOS = [0.236, 0.382, 0.5, 0.618, 0.786]
EXTENSIONES = [1.272, 1.618, 2.618]


def pivotes(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Pivotes confirmados. Columnas: tipo ('H'/'L'), precio, fecha_pivote; índice = fecha de confirmación."""
    h, l = df["High"].to_numpy(), df["Low"].to_numpy()
    filas = []
    for j in range(2 * k, len(df)):
        i = j - k
        ventana = slice(i - k, j + 1)
        if h[i] == h[ventana].max():
            filas.append((df.index[j], "H", h[i], df.index[i]))
        if l[i] == l[ventana].min():
            filas.append((df.index[j], "L", l[i], df.index[i]))
    out = pd.DataFrame(filas, columns=["confirmado", "tipo", "precio", "fecha_pivote"])
    return out.set_index("confirmado")


def niveles(minimo: float, maximo: float) -> dict[str, float]:
    """Niveles de un tramo alcista (de mínimo a máximo)."""
    rango = maximo - minimo
    n = {f"ret {r:.1%}": maximo - r * rango for r in RETROCESOS}
    n.update({f"ext {e:.1%}": minimo + e * rango for e in EXTENSIONES})
    return n


def ultimo_tramo(df: pd.DataFrame, k: int = 5) -> tuple[float, float, pd.Timestamp, pd.Timestamp] | None:
    """Último tramo alcista confirmado: mínimo de swing seguido de un máximo más alto."""
    p = pivotes(df, k).sort_values("fecha_pivote")
    altos, bajos = p[p.tipo == "H"], p[p.tipo == "L"]
    if altos.empty or bajos.empty:
        return None
    alto = altos.iloc[-1]
    previos = bajos[bajos.fecha_pivote < alto.fecha_pivote]
    if previos.empty:
        return None
    bajo = previos.iloc[-1]
    return bajo.precio, alto.precio, bajo.fecha_pivote, alto.fecha_pivote


def fibo_murphy(df: pd.DataFrame, k: int = 5, zona=(0.382, 0.618), stop_ret: float = 0.786,
                objetivo_ext: float = 1.618, lenta: int = 200, media: int = 50) -> pd.Series:
    """Compra retrocesos dentro de una tendencia alcista.

    1. Tendencia (filtro largo plazo): cierre > SMA200 y SMA50 > SMA200.
    2. Tramo: último mínimo de swing confirmado y el máximo confirmado posterior.
    3. Zona: el precio retrocede al 38,2%-61,8% del tramo.
    4. Confirmación: cierre por encima del máximo del día anterior, sin perder el 61,8%.
    5. Salidas: stop si cierra bajo el 78,6%, objetivo en la extensión 161,8%,
       o si se pierde la tendencia (cierre bajo SMA200).
    """
    c, hi, lo = df["Close"].to_numpy(), df["High"].to_numpy(), df["Low"].to_numpy()
    s_lenta, s_media = sma(df["Close"], lenta).to_numpy(), sma(df["Close"], media).to_numpy()
    piv = pivotes(df, k)
    por_dia = {d: g for d, g in piv.groupby(level=0)}

    pos = np.zeros(len(df))
    ult_bajo = ult_alto = None          # (precio, fecha_pivote)
    tramo = None                        # (L, H) vigente
    armado = adentro = False
    stop = objetivo = None

    for j, d in enumerate(df.index):
        if d in por_dia:                                    # pivotes que se confirman hoy
            for _, p in por_dia[d].sort_values("fecha_pivote").iterrows():
                if p.tipo == "L":
                    ult_bajo = (p.precio, p.fecha_pivote)
                else:
                    ult_alto = (p.precio, p.fecha_pivote)
            if (not adentro and ult_bajo and ult_alto and ult_alto[1] > ult_bajo[1]
                    and ult_alto[0] > ult_bajo[0]):
                nuevo = (ult_bajo[0], ult_alto[0])
                if nuevo != tramo:
                    tramo, armado = nuevo, False

        tendencia = not np.isnan(s_lenta[j]) and c[j] > s_lenta[j] and s_media[j] > s_lenta[j]

        if adentro:
            if c[j] < stop or c[j] >= objetivo or (not np.isnan(s_lenta[j]) and c[j] < s_lenta[j]):
                adentro, tramo, armado = False, None, False
        elif tramo and tendencia:
            L, H = tramo
            rango = H - L
            if c[j] < L:                                    # tramo invalidado
                tramo, armado = None, False
            else:
                if (H - lo[j]) / rango >= zona[0]:
                    armado = True
                piso = H - zona[1] * rango
                if armado and j > 0 and c[j] > hi[j - 1] and c[j] >= piso and c[j] < H:
                    adentro = True
                    stop = H - stop_ret * rango
                    objetivo = L + objetivo_ext * rango
        pos[j] = 1.0 if adentro else 0.0
    return pd.Series(pos, index=df.index)
