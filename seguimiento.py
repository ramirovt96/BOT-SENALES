"""Registro de sugerencias y evaluación de aciertos.

Cada corrida agrega una fila por papel y fecha de datos (si no estaba). El
registro vive en docs/seguimiento.json dentro del repo, así cada sugerencia
queda en el historial de git con su fecha y no se puede corregir después.

Cómo se evalúa una sugerencia, HORIZONTE ruedas después:
- COMPRAR / MANTENER aciertan si el precio subió.
- VENDER / AFUERA aciertan si el precio no subió.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HORIZONTE = 20
ALCISTAS = {"COMPRAR", "MANTENER"}


def cargar(path: Path) -> list[dict]:
    if path.exists():
        return json.loads(path.read_text())
    return []


def agregar(registro: list[dict], papeles: list[dict]) -> list[dict]:
    hechas = {(r["fecha"], r["ticker"]) for r in registro}
    for p in papeles:
        clave = (p["fecha"], p["ticker"])
        if clave not in hechas:
            registro.append({"fecha": p["fecha"], "ticker": p["ticker"], "accion": p["accion"],
                             "precio": p["precio"], "estrategia": p["estrategia"]})
    registro.sort(key=lambda r: (r["fecha"], r["ticker"]))
    return registro


def evaluar(registro: list[dict], precios: dict[str, pd.Series], horizonte: int = HORIZONTE) -> dict:
    """Resumen global y por papel. `precios` = cierres en USD por ticker (para mirar hacia adelante)."""
    filas = []
    for r in registro:
        s = precios.get(r["ticker"])
        if s is None:
            continue
        fecha = pd.Timestamp(r["fecha"])
        if fecha not in s.index:
            continue
        j = s.index.get_loc(fecha)
        if j + horizonte >= len(s):
            filas.append({**r, "evaluada": False})
            continue
        ret = float(s.iloc[j + horizonte] / s.iloc[j] - 1)
        alcista = r["accion"] in ALCISTAS
        filas.append({**r, "evaluada": True, "ret": ret, "acierto": (ret > 0) if alcista else (ret <= 0)})

    df = pd.DataFrame(filas)
    vacio = {"horizonte": horizonte, "inicio": registro[0]["fecha"] if registro else None,
             "registradas": len(registro), "evaluadas": 0, "acierto": None,
             "ret_medio_comprado": None, "ret_medio_afuera": None, "por_papel": {}, "cambios": [],
             "referencias": None}
    if df.empty:
        return vacio
    ev = df[df["evaluada"]]
    out = dict(vacio)
    out["evaluadas"] = int(len(ev))
    if len(ev):
        out["acierto"] = _r(ev["acierto"].mean())
        comp = ev[ev["accion"].isin(ALCISTAS)]["ret"]
        afue = ev[~ev["accion"].isin(ALCISTAS)]["ret"]
        out["ret_medio_comprado"] = _r(comp.mean()) if len(comp) else None
        out["ret_medio_afuera"] = _r(afue.mean()) if len(afue) else None
        for t, g in ev.groupby("ticker"):
            out["por_papel"][t] = {"evaluadas": int(len(g)), "acierto": _r(g["acierto"].mean())}
        # Varas para saber si el acierto vale algo, sobre las MISMAS sugerencias:
        # - siempre comprado: habría acertado cada vez que el papel subió.
        # - moneda: acierta la mitad de las veces en promedio. Con pocas
        #   evaluaciones el azar puede dar bastante más o menos; el margen
        #   indica el rango donde cae el 95% de las veces. Como las ventanas de
        #   20 ruedas de días seguidos se pisan, cuenta como evaluaciones
        #   independientes solo una de cada `horizonte` (criterio conservador).
        n = max(1.0, len(ev) / horizonte)
        out["referencias"] = {
            "siempre_comprado": _r((ev["ret"] > 0).mean()),
            "moneda": 0.5,
            "margen_moneda": _r(1.96 * np.sqrt(0.25 / n)),
        }

    # Cambios de señal (compras y ventas) con su resultado hasta hoy.
    cambios = []
    for t, g in df.sort_values("fecha").groupby("ticker"):
        s = precios.get(t)
        for _, r in g[g["accion"].isin(["COMPRAR", "VENDER"])].iterrows():
            ult = float(s.iloc[-1]) if s is not None else np.nan
            cambios.append({"fecha": r["fecha"], "ticker": t, "accion": r["accion"], "precio": r["precio"],
                            "desde_entonces": _r(ult / r["precio"] - 1)})
    out["cambios"] = sorted(cambios, key=lambda c: c["fecha"], reverse=True)[:30]
    return out


def _r(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) else round(x, 4)
