"""Motor de backtest diario.

Reglas para no engañarse:
- La señal se calcula con el cierre del día t y se opera al día siguiente:
  la posición de t se aplica al retorno de t -> t+1 (shift de 1).
- Cada cambio de posición paga costo (comisión + derechos + spread) en bps.
- Las métricas se reportan dentro y fuera de muestra por separado.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DIAS_ANIO = 252


def correr(df: pd.DataFrame, posicion: pd.Series, costo_bps: float = 30.0) -> pd.DataFrame:
    ret = df["Close"].pct_change().fillna(0.0)
    pos = posicion.reindex(df.index).fillna(0.0)
    pos_ejecutada = pos.shift(1).fillna(0.0)          # se opera al día siguiente
    giro = pos_ejecutada.diff().abs().fillna(pos_ejecutada.abs())
    costo = giro * costo_bps / 10_000
    ret_estr = pos_ejecutada * ret - costo
    out = pd.DataFrame({
        "ret_activo": ret,
        "posicion": pos_ejecutada,
        "costo": costo,
        "ret_estrategia": ret_estr,
    })
    out["equity"] = (1 + out["ret_estrategia"]).cumprod()
    return out


def metricas(res: pd.DataFrame) -> dict:
    r = res["ret_estrategia"]
    if len(r) < 2:
        return {}
    eq = (1 + r).cumprod()
    anios = len(r) / DIAS_ANIO
    cagr = eq.iloc[-1] ** (1 / anios) - 1 if anios > 0 else np.nan
    vol = r.std() * np.sqrt(DIAS_ANIO)
    sharpe = r.mean() / r.std() * np.sqrt(DIAS_ANIO) if r.std() > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    # trades: tramos continuos comprados
    tramos = (res["posicion"] > 0).astype(int)
    id_tramo = (tramos.diff() == 1).cumsum()
    ret_tramos = r[tramos == 1].groupby(id_tramo[tramos == 1]).apply(lambda x: (1 + x).prod() - 1)
    return {
        "retorno_total": eq.iloc[-1] - 1,
        "cagr": cagr,
        "volatilidad": vol,
        "sharpe": sharpe,
        "max_drawdown": dd,
        "exposicion": res["posicion"].mean(),
        "trades": int(len(ret_tramos)),
        "acierto": float((ret_tramos > 0).mean()) if len(ret_tramos) else np.nan,
        "costos_pagados": res["costo"].sum(),
    }


def separar(res: pd.DataFrame, corte: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return res[res.index < corte], res[res.index >= corte]


def tabla(resultados: dict[str, dict]) -> pd.DataFrame:
    t = pd.DataFrame(resultados).T
    fmt_pct = ["retorno_total", "cagr", "volatilidad", "max_drawdown", "exposicion", "acierto", "costos_pagados"]
    for c in fmt_pct:
        if c in t:
            t[c] = (t[c].astype(float) * 100).round(1)
    if "sharpe" in t:
        t["sharpe"] = t["sharpe"].astype(float).round(2)
    return t
