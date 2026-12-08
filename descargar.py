"""Baja los datos del universo: ADRs (Yahoo, historia completa) y locales (BYMA Data).

Uso: python descargar.py carpeta_destino
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from data import BYMA_URL
from senales import UNIVERSO


def main(destino: str) -> None:
    import yfinance as yf

    d = Path(destino)
    d.mkdir(parents=True, exist_ok=True)
    for adr in UNIVERSO:
        for intento in range(3):
            try:
                df = yf.download(adr, period="max", auto_adjust=True, progress=False)
                if df.empty:
                    raise RuntimeError("sin datos")
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df.to_csv(d / f"{adr}_adr.csv", index_label="Date")
                print(adr, len(df))
                break
            except Exception as e:
                print(f"[aviso] {adr} intento {intento + 1}: {e}")
                time.sleep(5)

    fin = int(time.time())
    for adr, (loc, _, _) in UNIVERSO.items():
        partes, a = [], fin - 3 * 365 * 86400
        while a < fin:
            try:
                j = requests.get(BYMA_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"},
                                 params={"symbol": f"{loc} 24HS", "resolution": "D", "from": a, "to": a + 365 * 86400}).json()
                if j.get("t"):
                    partes.append(pd.DataFrame({k: j[k] for k in "tohlcv"}))
            except Exception as e:
                print(f"[aviso] BYMA {loc}: {e}")
            a += 365 * 86400 + 1
        if partes:
            pd.concat(partes).drop_duplicates("t").to_csv(d / f"{loc}_byma.csv", index=False)
        print(loc, sum(len(p) for p in partes))

    bajar_riesgo(d / "riesgo_pais.csv")


RIESGO_URL = "https://api.argentinadatos.com/v1/finanzas/indices/riesgo-pais"
RIESGO_RESPALDO = Path("riesgo_pais.csv")   # copia guardada en el repo


def bajar_riesgo(destino: Path) -> None:
    """Riesgo país diario (argentinadatos.com). Si falla, usa la última copia del repo."""
    for intento in range(3):
        try:
            j = requests.get(RIESGO_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"}).json()
            df = pd.DataFrame(j)[["fecha", "valor"]].dropna().sort_values("fecha")
            if len(df) < 100:
                raise RuntimeError(f"solo {len(df)} datos")
            df.to_csv(destino, index=False)
            df.to_csv(RIESGO_RESPALDO, index=False)
            print("riesgo país", len(df), "hasta", df["fecha"].iloc[-1])
            return
        except Exception as e:
            print(f"[aviso] riesgo país intento {intento + 1}: {e}")
            time.sleep(5)
    if RIESGO_RESPALDO.exists():
        destino.write_bytes(RIESGO_RESPALDO.read_bytes())
        print("[aviso] riesgo país: se usa la copia guardada")


if __name__ == "__main__":
    main(sys.argv[1])
