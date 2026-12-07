"""Brechas desalineadas entre la acción local y su ADR.

Brecha de un par = CCL implícito del par / CCL de mercado - 1, donde el CCL de
mercado es la mediana de los CCL implícitos de todos los pares en ese momento.
Positiva: la local está cara contra su ADR. Negativa: está barata.

Por qué una foto a las 16:15 y no el cierre: BYMA cierra a las 17:00 y Nueva
York a las 18:00. Comparar cierres mezcla una hora de movimiento del ADR con
la brecha. La foto toma los dos precios en el mismo minuto.

Rango habitual: con las fotos guardadas (cuando haya al menos MIN_FOTOS); antes
de eso, con cierres diarios, que exageran el desvío por la falta de
simultaneidad y por eso marcan menos alertas.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "America/Argentina/Buenos_Aires"
UMBRAL_Z = 2.0
COSTO = 0.006          # ida y vuelta aproximado de las dos patas, como fracción
VENTANA = 250          # ruedas para el rango habitual con cierres
MIN_FOTOS = 30
VENTANA_REV = 60       # para la estadística de reversión
DIAS_REV = 5


# ---------------- precios ----------------

def foto_local(loc: str, ahora: pd.Timestamp) -> tuple[pd.Timestamp | None, float | None, str]:
    """Último precio de la acción local hoy, con su hora si BYMA la da."""
    import requests

    from data import BYMA_URL

    desde = int(ahora.normalize().timestamp())
    hasta = int(ahora.timestamp())
    for res in ("1", "5"):
        try:
            j = requests.get(BYMA_URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"},
                             params={"symbol": f"{loc} 24HS", "resolution": res, "from": desde, "to": hasta}).json()
            if j.get("t"):
                ts = pd.Timestamp(j["t"][-1], unit="s", tz="UTC").tz_convert(TZ)
                if ts.normalize() == ahora.normalize():
                    return ts, float(j["c"][-1]), f"BYMA {res} min"
        except Exception:
            pass
    return None, None, "sin dato intradiario"


def foto_adr(adr: str, hasta: pd.Timestamp | None) -> tuple[pd.Timestamp | None, float | None]:
    """Precio del ADR en el minuto más cercano anterior a `hasta` (o el último)."""
    import yfinance as yf

    try:
        d = yf.download(adr, period="1d", interval="1m", progress=False, auto_adjust=False)
    except Exception:
        return None, None
    if d is None or d.empty:
        return None, None
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    s = d["Close"].dropna()
    s.index = s.index.tz_convert(TZ)
    if hasta is not None:
        s = s[s.index <= hasta]
    if s.empty:
        return None, None
    return s.index[-1], float(s.iloc[-1])


def tomar_foto(universo: dict, escalas: dict[str, float], ahora: pd.Timestamp | None = None) -> dict:
    """Foto simultánea de todos los pares. Devuelve CCL por par, de mercado y brechas."""
    ahora = ahora or pd.Timestamp.now(tz=TZ)
    filas = {}
    for adr, (loc, ratio, _) in universo.items():
        ts_l, p_l, fuente = foto_local(loc, ahora)
        if p_l is None:
            continue
        ts_a, p_a = foto_adr(adr, ts_l)
        if p_a is None:
            continue
        desfase = abs((ts_l - ts_a).total_seconds()) / 60 if ts_l is not None and ts_a is not None else None
        filas[adr] = {"local": p_l * escalas.get(adr, 1.0), "adr": p_a, "ccl": p_l * escalas.get(adr, 1.0) * ratio / p_a,
                      "hora_local": ts_l.strftime("%H:%M") if ts_l is not None else None,
                      "hora_adr": ts_a.strftime("%H:%M") if ts_a is not None else None,
                      "desfase_min": round(desfase, 1) if desfase is not None else None, "fuente": fuente}
    if len(filas) < 3:
        return {"momento": ahora.isoformat(), "pares": filas, "ccl": None}
    mercado = float(np.median([f["ccl"] for f in filas.values()]))
    for f in filas.values():
        f["brecha"] = round(f["ccl"] / mercado - 1, 5)
        f["ccl"] = round(f["ccl"], 2)
    return {"momento": ahora.isoformat(timespec="minutes"), "ccl": round(mercado, 2), "pares": filas}


# ---------------- historia ----------------

def brechas_diarias(locales: dict[str, pd.DataFrame], adrs: dict[str, pd.DataFrame],
                    universo: dict) -> tuple[pd.DataFrame, dict[str, float]]:
    """Brechas con cierres diarios (no simultáneos) y factor de escala de cada local."""
    ccl = {}
    for adr, (loc, ratio, _) in universo.items():
        if adr in locales and adr in adrs:
            s = (locales[adr]["Close"] * ratio / adrs[adr]["Close"]).dropna()
            if len(s):
                ccl[adr] = s
    if len(ccl) < 3:
        return pd.DataFrame(), {}
    t = pd.DataFrame(ccl)
    mercado = t.median(axis=1)
    escalas = {}
    for c in t:
        rel = (mercado / t[c]).dropna().median()
        f = 10 ** round(np.log10(rel)) if abs(np.log10(rel)) > 0.5 else 1.0
        escalas[c] = f
        t[c] = t[c] * f
    mercado = t.median(axis=1)
    return t.div(mercado, axis=0) - 1, escalas


def reversion(b: pd.Series, umbral: float = UMBRAL_Z, ventana: int = VENTANA_REV, dias: int = DIAS_REV) -> dict:
    """De las veces que la brecha se fue a más de `umbral` desvíos (medidos solo con
    el pasado), en cuántas volvió a menos de 1 desvío dentro de `dias` ruedas."""
    b = b.dropna()
    media = b.rolling(ventana, min_periods=ventana // 2).mean().shift(1)
    desv = b.rolling(ventana, min_periods=ventana // 2).std().shift(1)
    z = (b - media) / desv
    eventos, volvio = 0, 0
    afuera = False
    zz = z.to_numpy()
    for i in range(len(zz)):
        if np.isnan(zz[i]):
            continue
        if not afuera and abs(zz[i]) >= umbral:
            afuera = True
            eventos += 1
            fut = zz[i + 1:i + 1 + dias]
            if np.any(np.abs(fut[~np.isnan(fut)]) <= 1):
                volvio += 1
        elif afuera and abs(zz[i]) < 1:
            afuera = False
    return {"eventos": eventos, "volvio": volvio, "pct": round(volvio / eventos, 3) if eventos else None}


def evaluar_pares(foto: dict | None, diarias: pd.DataFrame, fotos_previas: list[dict],
                  universo: dict) -> list[dict]:
    if foto:   # la foto de hoy nunca forma parte de su propio rango
        fotos_previas = [f for f in fotos_previas if f["momento"][:10] != foto["momento"][:10]]
    out = []
    for adr in universo:
        if diarias.empty or adr not in diarias:
            continue
        hist_d = diarias[adr].dropna()
        previas = [f["pares"][adr]["brecha"] for f in fotos_previas if adr in f.get("pares", {}) and "brecha" in f["pares"][adr]]
        if len(previas) >= MIN_FOTOS:
            base, fuente_rango = pd.Series(previas[-VENTANA:]), f"{len(previas)} fotos de las 16:15"
        else:
            base, fuente_rango = hist_d.iloc[-VENTANA:], "cierres diarios (provisorio)"
        media, desv = float(base.mean()), float(base.std())
        if foto and adr in foto.get("pares", {}) and "brecha" in foto["pares"][adr]:
            p = foto["pares"][adr]
            actual, simultanea = p["brecha"], True
            extra = {k: p.get(k) for k in ("hora_local", "hora_adr", "desfase_min", "fuente")}
            if p.get("desfase_min") is not None and p["desfase_min"] > 10:
                simultanea = False
        else:
            actual, simultanea, extra = float(hist_d.iloc[-1]), False, {"fuente": "cierre diario"}
        z = (actual - media) / desv if desv > 0 else 0.0
        desalineada = abs(z) >= UMBRAL_Z and abs(actual - media) >= COSTO
        out.append({
            "ticker": adr, "local": universo[adr][0], "brecha": round(actual, 5), "media": round(media, 5),
            "desvio": round(desv, 5), "z": round(z, 2), "desalineada": bool(desalineada),
            "lado": ("local cara" if actual > media else "local barata") if desalineada else None,
            "simultanea": simultanea, "rango": fuente_rango, "reversion": reversion(hist_d), **extra,
        })
    out.sort(key=lambda r: -abs(r["z"]))
    return out


def cargar_fotos(path: Path) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


def guardar_foto(path: Path, fotos: list[dict], foto: dict, maximo: int = 400) -> list[dict]:
    if foto.get("ccl"):
        fotos = [f for f in fotos if f["momento"][:10] != foto["momento"][:10]] + [foto]
        fotos = fotos[-maximo:]
        path.write_text(json.dumps(fotos, ensure_ascii=False))
    return fotos


def foto_de_hoy(fotos: list[dict], hoy: str) -> dict | None:
    for f in reversed(fotos):
        if f["momento"][:10] == hoy:
            return f
    return None
