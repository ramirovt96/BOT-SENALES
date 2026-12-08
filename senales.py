"""Sugerencia del día por papel, con explicación breve e historial de aciertos.

Uso:
  python senales.py carpeta_datos/ salida.json

La carpeta debe tener <ADR>_adr.csv (Yahoo, historia completa) y, opcional,
<LOCAL>_byma.csv (BYMA Data, formato t/o/h/l/c/v) para el CCL y la brecha.

La señal se calcula sobre el ADR en dólares: la acción local está arbitrada
contra el ADR vía CCL, así que en dólares es el mismo precio (salvo la brecha,
que se informa aparte).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import metricas
from data import _limpiar, _udf_a_df, load_csv
from fibonacci import niveles, ultimo_tramo
from indicators import macd, rsi, sma
from walkforward import familia, operaciones, walk_forward

# ADR -> (ticker local en BYMA, acciones locales por ADR, nombre)
UNIVERSO = {
    "GGAL": ("GGAL", 10, "Grupo Financiero Galicia"),
    "BMA": ("BMA", 10, "Banco Macro"),
    "BBAR": ("BBAR", 3, "BBVA Argentina"),
    "SUPV": ("SUPV", 5, "Grupo Supervielle"),
    "YPF": ("YPFD", 1, "YPF"),
    "PAM": ("PAMP", 25, "Pampa Energía"),
    "CEPU": ("CEPU", 10, "Central Puerto"),
    "TGS": ("TGSU2", 5, "Transportadora de Gas del Sur"),
    "EDN": ("EDN", 20, "Edenor"),
    "TEO": ("TECO2", 5, "Telecom Argentina"),
    "LOMA": ("LOMA", 5, "Loma Negra"),
    "CRESY": ("CRES", 10, "Cresud"),
    "IRS": ("IRSA", 10, "IRSA"),
}

NOMBRES_FAMILIA = {
    "medias": "cruce de medias con filtro RSI",
    "macd": "MACD con filtro de tendencia",
    "fibonacci": "retrocesos de Fibonacci (Murphy)",
    "buy_and_hold": "quedarse comprado",
}


def fmt_pct(x: float, signo: bool = True) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "s/d"
    s = f"{x * 100:+.1f}%" if signo else f"{x * 100:.1f}%"
    return s.replace(".", ",")


def usd(x: float) -> str:
    return f"USD {x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def explicar(df: pd.DataFrame, accion: str, config: str, op_abierta: dict | None) -> list[str]:
    """Dos a cuatro frases en castellano que justifican la sugerencia."""
    c = df["Close"]
    s50, s200 = sma(c, 50).iloc[-1], sma(c, 200).iloc[-1]
    r = rsi(c).iloc[-1]
    h = macd(c)["hist"].iloc[-1]
    ult = c.iloc[-1]
    frases = []

    if np.isnan(s200):
        frases.append("Todavía no hay 200 ruedas de historia para medir la tendencia.")
    else:
        dist = ult / s200 - 1
        if ult > s200 and s50 > s200:
            frases.append(f"Tendencia alcista: el precio está {fmt_pct(dist)} sobre la media de 200 ruedas y la de 50 está por encima.")
        elif ult < s200 and s50 < s200:
            frases.append(f"Tendencia bajista: el precio está {fmt_pct(dist)} respecto de la media de 200 ruedas y la de 50 está por debajo.")
        else:
            frases.append(f"Tendencia indefinida: el precio está {fmt_pct(dist)} respecto de la media de 200 y las medias no confirman dirección.")

    estado_rsi = "sobrecomprado" if r >= 70 else "sobrevendido" if r <= 30 else "neutral"
    frases.append(f"RSI {r:.0f} ({estado_rsi}); MACD {'positivo' if h > 0 else 'negativo'}.")

    tramo = ultimo_tramo(df, k=10)
    if tramo:
        L, H, _, _ = tramo
        if H > L:
            ret = (H - ult) / (H - L)
            if 0 < ret < 1:
                frases.append(f"Retrocedió {ret * 100:.0f}% del último tramo alcista ({usd(L)} → {usd(H)}).")
            elif ult >= H:
                frases.append(f"Supera el máximo del último tramo alcista ({usd(H)}).")

    fam = NOMBRES_FAMILIA.get(familia(config), config)
    if accion == "COMPRAR":
        frases.append(f"La estrategia elegida para este año ({fam}) da señal de compra al cierre de hoy.")
    elif accion == "VENDER":
        frases.append(f"La estrategia elegida para este año ({fam}) da señal de salida al cierre de hoy.")
    elif accion == "MANTENER" and op_abierta:
        frases.append(f"La estrategia ({fam}) está comprada desde el {op_abierta['fecha']} a {usd(op_abierta['precio'])} "
                      f"({fmt_pct(op_abierta['resultado'])} hasta hoy).")
    elif accion == "AFUERA":
        frases.append(f"La estrategia ({fam}) no tiene señal de compra: conviene esperar.")
    return frases


def leer_byma(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    j = pd.read_csv(path)
    if j.empty:
        return None
    return _limpiar(_udf_a_df({k: j[k].tolist() for k in "tohlcv"}))


def brechas(carpeta: Path, adrs: dict[str, pd.DataFrame]) -> dict:
    """CCL implícito de cada par, CCL de mercado y brecha. Detecta escalas y ratios raros."""
    ccl = {}
    for adr, (loc, ratio, _) in UNIVERSO.items():
        b = leer_byma(carpeta / f"{loc}_byma.csv")
        if b is None or adr not in adrs:
            continue
        s = (b["Close"] * ratio / adrs[adr]["Close"]).dropna()
        if len(s):
            ccl[adr] = s
    if len(ccl) < 3:
        return {}
    tabla = pd.DataFrame(ccl).ffill(limit=2)
    mercado = tabla.median(axis=1)
    out = {"ccl": round(float(mercado.dropna().iloc[-1]), 2), "fecha": str(mercado.dropna().index[-1].date()), "pares": {}}
    for adr in tabla:
        dif = (tabla[adr] / mercado).dropna()
        if dif.empty:
            continue
        mediana = dif.median()
        aviso = None
        if abs(np.log10(mediana)) > 0.5:
            aviso = f"precio local en otra escala (x{10 ** round(-np.log10(mediana)):g})"
            dif = dif / 10 ** round(np.log10(mediana))
        elif abs(mediana - 1) > 0.05:
            aviso = f"ratio ADR sospechoso (el CCL implícito difiere {fmt_pct(mediana - 1)} del mercado)"
        out["pares"][adr] = {"brecha": round(float(dif.iloc[-1] - 1), 4), "aviso": aviso}
    return out


def procesar(ticker: str, df: pd.DataFrame, costo_bps: float = 30.0) -> dict:
    wf = walk_forward(ticker, df, costo_bps)
    anio = df.index[-1].year
    config = wf.elecciones.loc[anio, "sugerencia"] if anio in wf.elecciones.index else wf.elecciones["sugerencia"].iloc[-1]
    pos = wf.posiciones["sugerencia"]
    hoy, ayer = pos.iloc[-1], pos.iloc[-2]
    accion = "COMPRAR" if hoy > ayer else "VENDER" if hoy < ayer else ("MANTENER" if hoy else "AFUERA")

    ops = operaciones(df, pos, desde=wf.inicio_oos)
    abierta = None
    if len(ops) and ops["abierta"].iloc[-1] and not pd.isna(ops["compra"].iloc[-1]):
        o = ops.iloc[-1]
        abierta = {"fecha": o["compra"].strftime("%d/%m/%Y"), "precio": float(o["precio_compra"]), "resultado": float(o["resultado"])}

    m = wf.metricas
    cerradas = ops[~ops["abierta"]] if len(ops) else ops
    hist = {
        "desde": str(wf.inicio_oos.date()),
        "sugerencia": {k: _num(m.loc["sugerencia", k]) for k in ["cagr", "sharpe", "max_drawdown", "exposicion"]},
        "buy_and_hold": {k: _num(m.loc["buy_and_hold", k]) for k in ["cagr", "sharpe", "max_drawdown"]},
        "familias": {f: {k: _num(m.loc[f, k]) for k in ["cagr", "sharpe", "max_drawdown"]} for f in ["medias", "macd", "fibonacci"]},
        "operaciones": int(len(cerradas)),
        "acierto": _num((cerradas["resultado"] > 0).mean()) if len(cerradas) else None,
        "ganancia_media": _num(cerradas["resultado"].mean()) if len(cerradas) else None,
        "le_gana_a_bh": bool(m.loc["sugerencia", "sharpe"] > m.loc["buy_and_hold", "sharpe"]),
    }
    ult_ops = []
    for _, o in ops.tail(6).iloc[::-1].iterrows():
        ult_ops.append({
            "compra": o["compra"].strftime("%d/%m/%Y") if not pd.isna(o["compra"]) else None,
            "precio_compra": _num(o["precio_compra"]),
            "venta": o["venta"].strftime("%d/%m/%Y") if not pd.isna(o["venta"]) else None,
            "precio_venta": _num(o["precio_venta"]),
            "resultado": _num(o["resultado"]),
        })
    tramo = ultimo_tramo(df, k=10)
    fib = None
    if tramo and tramo[1] > tramo[0]:
        fib = {"min": round(tramo[0], 3), "max": round(tramo[1], 3),
               "niveles": {k: round(v, 3) for k, v in niveles(tramo[0], tramo[1]).items()}}
    cierre = df["Close"]
    return {
        "ticker": ticker,
        "nombre": UNIVERSO.get(ticker, (ticker, 1, ticker))[2],
        "local": UNIVERSO.get(ticker, (ticker,))[0],
        "fecha": str(df.index[-1].date()),
        "precio": round(float(cierre.iloc[-1]), 3),
        "var_dia": _num(cierre.iloc[-1] / cierre.iloc[-2] - 1),
        "var_mes": _num(cierre.iloc[-1] / cierre.iloc[-22] - 1) if len(cierre) > 22 else None,
        "accion": accion,
        "estrategia": config,
        "explicacion": explicar(df, accion, config, abierta),
        "historial": hist,
        "ultimas_operaciones": ult_ops,
        "elecciones": {str(a): c for a, c in wf.elecciones["sugerencia"].items()},
        "fibonacci": fib,
        "serie": [round(float(x), 3) for x in cierre.iloc[-260:]],
        "_wf": {"sugerencia": wf.resultados["sugerencia"], "buy_and_hold": wf.resultados["buy_and_hold"]},
    }


def _num(x):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) or np.isinf(x) else round(x, 4)


def main(carpeta: str, salida: str, log: str | None = None, modo: str = "cierre",
         fotos_path: str | None = None, foto_simulada: dict | None = None,
         rot_log: str | None = None, riesgo: str | None = None) -> dict:
    import arbitraje
    import cartera
    import rotacion
    import seguimiento

    carpeta = Path(carpeta)
    adrs = {}
    for t in UNIVERSO:
        p = carpeta / f"{t}_adr.csv"
        if p.exists():
            adrs[t] = load_csv(str(p))
    papeles = []
    for t, df in adrs.items():
        try:
            papeles.append(procesar(t, df))
            print(f"{t}: {papeles[-1]['accion']} ({papeles[-1]['estrategia']})")
        except Exception as e:
            print(f"[aviso] {t}: {e}")
    ultima = max(p["fecha"] for p in papeles)
    wf_res = {p["ticker"]: p.pop("_wf") for p in papeles}
    ahora = pd.Timestamp.now(tz=arbitraje.TZ)
    out = {"generado": ultima, "modo": modo, "actualizado": ahora.isoformat(timespec="minutes"),
           "papeles": papeles, "fx": brechas(carpeta, adrs)}

    # Brechas desalineadas
    locales = {}
    for adr, (loc, _, _) in UNIVERSO.items():
        b = leer_byma(carpeta / f"{loc}_byma.csv")
        if b is not None:
            locales[adr] = b
    diarias, escalas = arbitraje.brechas_diarias(locales, adrs, UNIVERSO)
    fpath = Path(fotos_path) if fotos_path else None
    fotos = arbitraje.cargar_fotos(fpath) if fpath else []
    if modo == "provisorio":
        foto = foto_simulada or arbitraje.tomar_foto(UNIVERSO, escalas, ahora)
    else:
        foto = arbitraje.foto_de_hoy(fotos, str(ahora.date()))
    pares = arbitraje.evaluar_pares(foto, diarias, fotos, UNIVERSO) if not diarias.empty else []
    if modo == "provisorio" and fpath and foto:
        arbitraje.guardar_foto(fpath, fotos, foto)
    out["arbitraje"] = {"momento": foto["momento"] if foto else None, "ccl": foto.get("ccl") if foto else None,
                        "umbral_z": arbitraje.UMBRAL_Z, "costo": arbitraje.COSTO, "pares": pares}
    print(f"Brechas: {sum(p['desalineada'] for p in pares)} desalineadas de {len(pares)}"
          f" (foto {'de ' + foto['momento'] if foto else 'no disponible'})")

    # Rotación con filtro de riesgo país
    rp = rotacion.cargar_riesgo(riesgo or carpeta / "riesgo_pais.csv")
    try:
        rot = rotacion.resultado(adrs, rp, {t: v[2] for t, v in UNIVERSO.items()})
    except Exception as e:
        print(f"[aviso] rotación: {e}")
        rot = {"error": f"No se pudo calcular la rotación: {e}"}
    pesos_rot = rot.pop("_pesos_hoy", None)
    out["rotacion"] = rot
    if "error" not in rot:
        print(f"Rotación: {'invertida en ' + ', '.join(c['ticker'] for c in rot['cartera']) if rot['cartera'] else 'en efectivo'}"
              f" (riesgo país {rot['riesgo_pais']} vs media {rot['riesgo_media']})")

    # Seguimiento real: la provisoria nunca entra en los registros
    reg = seguimiento.cargar(Path(log)) if log else []
    rlog = cartera.cargar_log(rot_log) if rot_log else []
    if log and modo == "cierre":
        reg = seguimiento.agregar(reg, papeles)
        Path(log).write_text(json.dumps(reg, ensure_ascii=False, indent=0))
        if rot_log and pesos_rot is not None and "error" not in rot:
            rlog = cartera.agregar_rotacion(rlog, rot["fecha"], pesos_rot)
            Path(rot_log).write_text(json.dumps(rlog, ensure_ascii=False, indent=0))
    if log:
        out["seguimiento"] = seguimiento.evaluar(reg, {t: d["Close"] for t, d in adrs.items()})

    # Cartera virtual
    precios = rotacion.panel(adrs)
    out["cartera"] = {
        "real": cartera.real(reg, rlog, precios),
        "backtest_senales": cartera.backtest_senales(wf_res),
        "backtest_rotacion": {k: rot["backtest"][k] for k in ("desde", "estrategia", "partes_iguales", "curva")}
                             if "error" not in rot else {},
    }

    Path(salida).write_text(json.dumps(out, ensure_ascii=False))
    print(f"\nGuardado {salida} ({len(papeles)} papeles, datos al {ultima}, modo {modo})")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta")
    ap.add_argument("salida")
    ap.add_argument("--log", default=None, help="registro de seguimiento (json)")
    ap.add_argument("--modo", choices=["cierre", "provisorio"], default="cierre")
    ap.add_argument("--fotos", default=None, help="registro de fotos de brechas (json)")
    ap.add_argument("--rotacion", default=None, help="registro de la cartera de rotación (json)")
    a = ap.parse_args()
    main(a.carpeta, a.salida, a.log, a.modo, a.fotos, rot_log=a.rotacion)
