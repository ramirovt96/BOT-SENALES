"""Cartera virtual: USD 10.000 siguiendo las sugerencias al pie de la letra.

Tres carteras, siempre con los mismos precios (ADR en dólares) y 30 bps de costo
por cada punto de cartera que cambia:
- Señales: cada uno de los papeles tiene asignada una parte igual del capital.
  Si la sugerencia es Comprar o Mantener, esa parte está invertida; si no, en
  efectivo.
- Rotación: los pesos de la estrategia de rotación.
- Quietos: todos los papeles en partes iguales, sin vender nunca.

Real: arranca el día que empezó el seguimiento, con lo registrado cada cierre.
Backtest: lo mismo hacia atrás, con las estrategias elegidas sin mirar el futuro.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = 10_000.0
COSTO_BPS = 30.0
ALCISTAS = {"COMPRAR", "MANTENER"}


def _correr(precios: pd.DataFrame, W: pd.DataFrame, costo_bps: float = COSTO_BPS) -> pd.Series:
    ret = precios.pct_change(fill_method=None).fillna(0.0)
    We = W.reindex(precios.index).ffill().fillna(0.0).shift(1).fillna(0.0)
    giro = (We - We.shift(1).fillna(0.0)).abs().sum(axis=1)
    return (We * ret).sum(axis=1) - giro * costo_bps / 10_000


# ---------------- real ----------------

def cargar_log(path: str | Path) -> list[dict]:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else []


def agregar_rotacion(log: list[dict], fecha: str, pesos: dict[str, float]) -> list[dict]:
    if not any(r["fecha"] == fecha for r in log):
        log.append({"fecha": fecha, "pesos": pesos})
        log.sort(key=lambda r: r["fecha"])
    return log


def real(registro: list[dict], rot_log: list[dict], precios: pd.DataFrame) -> dict:
    """Curvas reales desde el inicio del seguimiento."""
    if not registro:
        return {"inicio": None, "ruedas": 0}
    inicio = pd.Timestamp(min(r["fecha"] for r in registro))
    p = precios[precios.index >= inicio]
    tickers = sorted({r["ticker"] for r in registro})
    n = len(tickers)

    piv = pd.DataFrame(0.0, index=pd.DatetimeIndex(sorted({pd.Timestamp(r["fecha"]) for r in registro})), columns=tickers)
    for r in registro:
        piv.loc[pd.Timestamp(r["fecha"]), r["ticker"]] = (1.0 / n) if r["accion"] in ALCISTAS else 0.0
    W_sen = piv.reindex(p.index).ffill().fillna(0.0)

    W_rot = pd.DataFrame(0.0, index=p.index, columns=p.columns)
    if rot_log:
        rl = pd.DataFrame([{**{"fecha": pd.Timestamp(x["fecha"])}, **x["pesos"]} for x in rot_log]).set_index("fecha")
        W_rot = rl.reindex(columns=p.columns).fillna(0.0).reindex(p.index).ffill().fillna(0.0)

    W_q = pd.DataFrame(1.0 / len(p.columns), index=p.index, columns=p.columns)
    pp = p[tickers] if set(tickers) <= set(p.columns) else p
    curvas = {
        "senales": BASE * (1 + _correr(pp, W_sen.reindex(columns=pp.columns).fillna(0.0))).cumprod(),
        "rotacion": BASE * (1 + _correr(p, W_rot)).cumprod() if rot_log else None,
        "quietos": BASE * (1 + _correr(p, W_q, costo_bps=0)).cumprod(),
    }
    fechas = [str(d.date()) for d in p.index]
    out = {"inicio": str(inicio.date()), "ruedas": int(len(p) - 1), "fechas": fechas,
           "inicio_rotacion": rot_log[0]["fecha"] if rot_log else None}
    for k, c in curvas.items():
        out[k] = [round(float(x), 2) for x in c] if c is not None else None
    out["finales"] = {k: (round(float(c.iloc[-1]), 2) if c is not None else None) for k, c in curvas.items()}
    return out


# ---------------- backtest ----------------

def backtest_senales(resultados: dict[str, dict[str, pd.DataFrame]], min_papeles: int = 4) -> dict:
    """Combina el walk-forward de cada papel: partes iguales entre los que ya
    están en su período fuera de muestra, y la misma referencia sin vender nunca."""
    est = pd.DataFrame({t: r["sugerencia"]["ret_estrategia"] for t, r in resultados.items()})
    ref = pd.DataFrame({t: r["buy_and_hold"]["ret_activo"] for t, r in resultados.items()})
    ref = ref.where(est.notna())
    n = est.notna().sum(axis=1)
    validos = n[n >= min_papeles].index
    if not len(validos):
        return {}
    est, ref = est.loc[validos[0]:], ref.loc[validos[0]:]
    r_e, r_r = est.mean(axis=1, skipna=True).fillna(0.0), ref.mean(axis=1, skipna=True).fillna(0.0)
    eq_e, eq_r = BASE * (1 + r_e).cumprod(), BASE * (1 + r_r).cumprod()
    sem = eq_e.resample("W-FRI").last().index
    from rotacion import metricas
    return {
        "desde": str(r_e.index[0].date()),
        "estrategia": metricas(r_e), "partes_iguales": metricas(r_r),
        "curva": [[str(d.date()), round(float(eq_e.asof(d)), 0), round(float(eq_r.asof(d)), 0)] for d in sem if d >= eq_e.index[0]],
    }
