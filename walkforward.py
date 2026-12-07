"""Walk-forward desde el primer dato de cada papel.

Cada 1° de enero se elige qué estrategia y qué parámetros usar ese año, mirando
SOLO los datos anteriores (ventana que crece). Ese año se opera con lo elegido.
Los años operados se encadenan: eso es el resultado "fuera de muestra" real,
sin sesgo de elegir el período ni los parámetros mirando el resultado.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from itertools import product

import numpy as np
import pandas as pd

from backtest import DIAS_ANIO, correr, metricas
from fibonacci import fibo_murphy
from strategies import buy_and_hold, cruce_medias_rsi, macd_tendencia


def grilla() -> dict[str, callable]:
    """Todas las configuraciones candidatas, con nombre legible."""
    g = {"buy_and_hold": buy_and_hold}
    for rap, len_, rmax in product([10, 20, 50], [100, 200], [70, 80]):
        g[f"medias {rap}/{len_} rsi<{rmax}"] = partial(cruce_medias_rsi, rapida=rap, lenta=len_, rsi_max=rmax)
    for filt in [100, 200]:
        g[f"macd filtro {filt}"] = partial(macd_tendencia, filtro=filt)
    for k, obj in product([5, 10], [1.272, 1.618]):
        g[f"fibonacci k{k} obj{obj}"] = partial(fibo_murphy, k=k, objetivo_ext=obj)
    return g


FAMILIAS = {"buy_and_hold": "buy_and_hold", "medias": "medias", "macd": "macd", "fibonacci": "fibonacci"}


def familia(nombre: str) -> str:
    return nombre.split(" ")[0]


@dataclass
class ResultadoWF:
    ticker: str
    inicio_oos: pd.Timestamp
    elecciones: pd.DataFrame          # año -> config elegida (por familia y global)
    posiciones: dict[str, pd.Series]  # 'sugerencia' y cada familia, ya encadenadas
    resultados: dict[str, pd.DataFrame]
    metricas: pd.DataFrame
    pos_por_config: dict[str, pd.Series]


def walk_forward(ticker: str, df: pd.DataFrame, costo_bps: float = 30.0,
                 anios_min: int = 3, criterio: str = "sharpe") -> ResultadoWF:
    configs = grilla()
    pos_cfg = {n: f(df) for n, f in configs.items()}
    res_cfg = {n: correr(df, p, costo_bps) for n, p in pos_cfg.items()}

    primer_anio = df.index[0].year + anios_min + (0 if df.index[0].month == 1 else 1)
    anios = [a for a in range(primer_anio, df.index[-1].year + 1)]
    if not anios:
        raise ValueError(f"{ticker}: historia demasiado corta")

    # Se descarta el primer año de entrenamiento como calentamiento: las medias de
    # 200 días todavía no existen y todas las estrategias estarían afuera.
    inicio_train = df.index[min(250, len(df) - 1)]
    filas = []
    for a in anios:
        corte = pd.Timestamp(f"{a}-01-01")
        punt = {}
        for n, r in res_cfg.items():
            m = metricas(r[(r.index >= inicio_train) & (r.index < corte)])
            v = m.get(criterio, np.nan)
            punt[n] = -np.inf if v is None or np.isnan(v) else v
        fila = {"anio": a, "sugerencia": max(punt, key=punt.get)}
        for fam in ["medias", "macd", "fibonacci"]:
            cand = {n: v for n, v in punt.items() if familia(n) == fam}
            fila[fam] = max(cand, key=cand.get)
        fila["buy_and_hold"] = "buy_and_hold"
        filas.append(fila)
    elec = pd.DataFrame(filas).set_index("anio")

    inicio = pd.Timestamp(f"{anios[0]}-01-01")
    posiciones, resultados, mets = {}, {}, {}
    for col in ["sugerencia", "medias", "macd", "fibonacci", "buy_and_hold"]:
        pos = pd.Series(0.0, index=df.index)
        for a, cfg in elec[col].items():
            mask = df.index.year == a
            pos[mask] = pos_cfg[cfg][mask]
        # antes del primer año operado: la posición de la config del primer año,
        # para que el primer día no pague una entrada artificial si ya estaba comprada
        previo = df.index < inicio
        pos[previo] = pos_cfg[elec[col].iloc[0]][previo]
        r = correr(df, pos, costo_bps)
        r = r[r.index >= inicio]
        posiciones[col], resultados[col] = pos, r
        mets[col] = metricas(r)
    return ResultadoWF(ticker, inicio, elec, posiciones, resultados, pd.DataFrame(mets).T, pos_cfg)


def operaciones(df: pd.DataFrame, pos: pd.Series, desde: pd.Timestamp | None = None) -> pd.DataFrame:
    """Lista de operaciones: entrada y salida, ejecutadas al cierre del día siguiente a la señal."""
    p = pos.reindex(df.index).fillna(0.0)
    cambios = p.diff().fillna(p)
    ops, entrada = [], None
    idx = list(df.index)
    for j, d in enumerate(idx):
        if j + 1 >= len(idx):
            ejec = None
        else:
            ejec = idx[j + 1]
        if cambios.iloc[j] > 0:
            entrada = (d, ejec)
        elif cambios.iloc[j] < 0 and entrada:
            ops.append({"senal_compra": entrada[0], "compra": entrada[1], "senal_venta": d, "venta": ejec})
            entrada = None
    if entrada:
        ops.append({"senal_compra": entrada[0], "compra": entrada[1], "senal_venta": None, "venta": None})
    out = pd.DataFrame(ops)
    if out.empty:
        return out
    c = df["Close"]
    out["precio_compra"] = [c.get(x, np.nan) if x is not None else np.nan for x in out["compra"]]
    out["precio_venta"] = [c.get(x, np.nan) if x is not None else np.nan for x in out["venta"]]
    out["abierta"] = out["venta"].isna()
    ult = c.iloc[-1]
    out["resultado"] = np.where(out["abierta"], ult / out["precio_compra"] - 1,
                                out["precio_venta"] / out["precio_compra"] - 1)
    if desde is not None:
        out = out[out["senal_compra"] >= desde]
    return out.reset_index(drop=True)


def anualizar(r: pd.Series) -> float:
    eq = (1 + r).prod()
    anios = len(r) / DIAS_ANIO
    return eq ** (1 / anios) - 1 if anios > 0 else np.nan
