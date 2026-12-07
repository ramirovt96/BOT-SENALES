"""Estrategias. Cada una devuelve una serie de posición deseada al CIERRE del día t:
1 = comprado, 0 = afuera. El backtest la ejecuta recién al día siguiente.
"""
import pandas as pd

from indicators import macd, rsi, sma


def cruce_medias_rsi(df: pd.DataFrame, rapida: int = 20, lenta: int = 100,
                     rsi_n: int = 14, rsi_max: float = 75) -> pd.Series:
    """Comprado si la media rápida está sobre la lenta, salvo que el RSI esté sobrecomprado
    al momento de entrar. Una vez adentro, sale solo cuando la rápida cruza abajo."""
    import numpy as np

    c = df["Close"]
    tendencia = (sma(c, rapida) > sma(c, lenta)).to_numpy()
    r = rsi(c, rsi_n).to_numpy()
    pos = np.zeros(len(df))
    adentro = False
    for j in range(len(df)):
        if not adentro and tendencia[j] and r[j] < rsi_max:
            adentro = True
        elif adentro and not tendencia[j]:
            adentro = False
        pos[j] = 1.0 if adentro else 0.0
    return pd.Series(pos, index=df.index)


def macd_tendencia(df: pd.DataFrame, filtro: int = 200) -> pd.Series:
    """Comprado si el histograma MACD es positivo y el precio está sobre la media de `filtro`."""
    c = df["Close"]
    m = macd(c)
    return ((m["hist"] > 0) & (c > sma(c, filtro))).astype(float)


def buy_and_hold(df: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=df.index)


from fibonacci import fibo_murphy  # noqa: E402

ESTRATEGIAS = {
    "fibo_murphy": fibo_murphy,
    "cruce_medias_rsi": cruce_medias_rsi,
    "macd_tendencia": macd_tendencia,
    "buy_and_hold": buy_and_hold,
}
