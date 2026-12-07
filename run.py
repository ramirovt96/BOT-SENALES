"""Corre las estrategias y compara dentro vs fuera de muestra.

Uso principal (acciones BYMA medidas en dólares CCL):
  python run.py --byma GGAL YPFD PAMP BMA --corte 2024-01-01

Otros:
  python run.py --byma GGAL --moneda ars        # comparar contra el análisis en pesos
  python run.py --yahoo GGAL YPF                # ADRs directo en USD
  python run.py --csv datos/GGAL_usd.csv        # desde CSV, sin internet

Siempre guarda los datos bajados en la carpeta datos/.
"""
import argparse
import os

import pandas as pd

from backtest import correr, metricas, separar, tabla
from data import (PARES, a_dolares, brecha_vs_mercado, ccl_mercado, corregir_escalas, load_byma, load_csv,
                  load_yahoo, save_csv, serie_usd_larga)
from fibonacci import niveles, ultimo_tramo
from strategies import ESTRATEGIAS

pd.set_option("display.width", 160)


RESUMEN: dict[str, dict] = {}


def mostrar(titulo: str, d: dict) -> None:
    print(f"\n-- {titulo} --")
    if not any(d.values()):
        print("  (sin datos en este período)")
    else:
        print(tabla(d).to_string())


def resumen_final() -> None:
    """Una tabla angosta (entra en la pantalla del celular): fuera de muestra por papel."""
    if not RESUMEN:
        return
    print("\n" + "=" * 40 + "\nRESUMEN FUERA DE MUESTRA\nret% total / Sharpe / máx caída%\n" + "=" * 40)
    for papel, fuera in RESUMEN.items():
        print(f"\n{papel}")
        for est, m in fuera.items():
            if m:
                print(f"  {est:<17}{m['retorno_total']*100:>7.1f}{m['sharpe']:>6.2f}{m['max_drawdown']*100:>7.1f}")


def evaluar(nombre: str, df: pd.DataFrame, corte: str, costo_bps: float) -> None:
    print(f"\n=== {nombre}  ({df.index[0].date()} a {df.index[-1].date()}, corte {corte}) ===")
    dentro, fuera = {}, {}
    for est, fn in ESTRATEGIAS.items():
        res = correr(df, fn(df), costo_bps=costo_bps)
        a, b = separar(res, corte)
        dentro[est], fuera[est] = metricas(a), metricas(b)
    mostrar("Dentro de muestra (para elegir parámetros)", dentro)
    mostrar("Fuera de muestra (lo que importa)", fuera)
    RESUMEN[nombre] = fuera
    print("\n-- Señal de hoy --")
    for est, fn in ESTRATEGIAS.items():
        if est == "buy_and_hold":
            continue
        pos = fn(df)
        hoy, ayer = pos.iloc[-1], pos.iloc[-2]
        accion = "COMPRAR" if hoy > ayer else "VENDER" if hoy < ayer else ("MANTENER comprado" if hoy else "QUEDARSE afuera")
        print(f"  {est}: {accion} (cierre {df.index[-1].date()})")
    tramo = ultimo_tramo(df)
    if tramo:
        L, H, fL, fH = tramo
        print(f"\n-- Fibonacci del último tramo alcista: mínimo {L:.4g} ({fL.date()}) -> máximo {H:.4g} ({fH.date()}) --")
        print(f"  Cierre actual: {df['Close'].iloc[-1]:.4g}")
        for n, v in niveles(L, H).items():
            print(f"  {n:>10}: {v:.4g}")


def modo_byma(tickers, desde, corte, costo_bps, moneda):
    os.makedirs("datos", exist_ok=True)
    # Para el CCL de mercado se usan todos los pares conocidos, no solo los pedidos.
    universo = sorted(set(tickers) | set(PARES))
    locales, adrs = {}, {}
    for t in universo:
        try:
            locales[t] = load_byma(t, start=desde)
            save_csv(locales[t], f"datos/{t}_ars.csv")
            if t in PARES:
                adrs[t] = load_yahoo(PARES[t][0], start=desde)
                save_csv(adrs[t], f"datos/{PARES[t][0]}_adr.csv")
        except Exception as e:                      # un papel que falla no frena al resto
            print(f"[aviso] {t}: {e}")
    corregir_escalas(locales, {t: adrs[t] for t in PARES if t in adrs})
    ccl = ccl_mercado({t: locales[t] for t in PARES if t in locales},
                      {t: adrs[t] for t in PARES if t in adrs})
    save_csv(ccl, "datos/ccl.csv")

    ult = ccl.dropna(subset=["CCL"]).iloc[-1]
    print(f"\nCCL de mercado (mediana de pares) al {ccl['CCL'].dropna().index[-1].date()}: {ult['CCL']:.2f}")
    print("Brecha de cada par vs CCL de mercado (%; positivo = local cara vs ADR):")
    print(brecha_vs_mercado(ccl).dropna(how="all").iloc[-1].round(2).to_string())

    for t in tickers:
        if t not in locales:
            continue
        if moneda == "usd":
            if t in adrs:
                df = serie_usd_larga(locales[t], adrs[t], PARES[t][1], ccl["CCL"])
            else:
                df = a_dolares(locales[t], ccl["CCL"])
            save_csv(df, f"datos/{t}_usd.csv")
            evaluar(f"{t} USD", df, corte, costo_bps)
        else:
            evaluar(f"{t} en ARS", locales[t], corte, costo_bps)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--byma", nargs="*", default=[], help="tickers BYMA, ej. GGAL YPFD")
    p.add_argument("--yahoo", nargs="*", default=[], help="tickers de Yahoo, ej. GGAL YPF")
    p.add_argument("--csv", nargs="*", default=[])
    p.add_argument("--moneda", choices=["usd", "ars"], default="usd")
    p.add_argument("--desde", default="2015-01-01")
    p.add_argument("--corte", default="2024-01-01", help="desde esta fecha es fuera de muestra")
    p.add_argument("--costo-bps", type=float, default=30.0, help="costo por entrada o salida, en bps")
    a = p.parse_args()

    if a.byma:
        modo_byma(a.byma, a.desde, a.corte, a.costo_bps, a.moneda)
    for t in a.yahoo:
        df = load_yahoo(t, start=a.desde)
        os.makedirs("datos", exist_ok=True)
        save_csv(df, f"datos/{t}_yahoo.csv")
        evaluar(f"{t} (Yahoo)", df, a.corte, a.costo_bps)
    for path in a.csv:
        evaluar(os.path.basename(path), load_csv(path), a.corte, a.costo_bps)
    resumen_final()


if __name__ == "__main__":
    main()
