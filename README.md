# Bot de señales — Fase 1

Señales diarias de compra/venta para acciones BYMA y ADRs, con backtest honesto
(se opera al día siguiente, con costos, y se mira fuera de muestra).

## Sin instalar nada: Google Colab

Abrí https://colab.research.google.com, menú Archivo > Subir notebook, elegí
`bot_senales_colab.ipynb` y ejecutá las celdas en orden.

## En tu compu

    pip install yfinance pandas numpy requests
    python tests.py
    python run.py --byma GGAL YPFD PAMP BMA --corte 2024-01-01

Opciones: `--moneda ars` (analizar en pesos, para comparar), `--desde 2019-01-01`,
`--costo-bps 30` (costo por cada entrada o salida), `--csv archivo.csv`.

## Moneda: por qué en dólares CCL

En BYMA la acción local se arbitra contra su ADR: pesos ≈ ADR × CCL / ratio.
Analizar en pesos mezcla el movimiento de la acción con el del CCL. El bot:

1. Baja cada acción de BYMA Data (pesos; la API gratuita da ~2 años) y su ADR
   de Yahoo (dólares, historia larga). Antes de los datos de BYMA, el precio en
   dólares sale de ADR / ratio.
2. Calcula el CCL implícito de cada par (local × ratio / ADR) y toma la
   mediana como CCL de mercado.
3. Pasa la acción local a dólares (pesos / CCL de mercado) y corre el análisis
   técnico sobre esa serie.
4. Muestra la brecha de cada par contra el CCL de mercado (base de la fase 2).

Todo queda guardado en `datos/` (ARS, ADR, USD y `ccl.csv`).

## Archivos

- `data.py` — BYMA Data, Yahoo, CSV, CCL implícito y de mercado, conversión a USD
  (verificar ratios ADR en `PARES`).
- `bot_senales_colab.ipynb` — para correr todo en Colab.
- `indicators.py` — SMA, EMA, RSI, MACD.
- `strategies.py` — estrategias; cada una devuelve 1 (comprado) o 0 (afuera).
- `fibonacci.py` — swings confirmados, niveles de retroceso/extensión y la
  estrategia `fibo_murphy`: en tendencia alcista (cierre > SMA200, SMA50 > SMA200)
  compra el retroceso al 38,2–61,8% del último tramo cuando cierra sobre el máximo
  del día anterior; stop bajo el 78,6%, objetivo en la extensión 161,8%.
- `backtest.py` — motor y métricas (CAGR, Sharpe, drawdown, trades, acierto).
- `run.py` — compara estrategias dentro vs fuera de muestra y da la señal de hoy.
- `tests.py` — verifica que no se mire el futuro y que los costos se cobren.

## Cómo leer los resultados

Los parámetros se eligen mirando solo "dentro de muestra". Una estrategia vale
la pena si fuera de muestra le gana a buy & hold en Sharpe o drawdown con
costos incluidos. Si solo funciona dentro de muestra, está sobreajustada.

## Próximas fases

2. Spreads: CCL implícito y arbitraje ADR vs local (z-score).
3. Modelo de machine learning con validación walk-forward.
4. Señal diaria automática (aviso cuando cambia la posición).

## Agregados (diciembre 2026)

- `correr.py` — corre todo; es lo único que llama la automatización de GitHub.
- `rotacion.py` — top 3 por fuerza relativa, solo con riesgo país bajando (reglas fijas).
- `cartera.py` — cartera virtual de USD 10.000: señales, rotación y los 13 quietos.
- `avisos.py` — avisos por Telegram (secretos TELEGRAM_TOKEN y TELEGRAM_CHAT).
- El seguimiento compara el acierto contra "siempre comprado" y una moneda.
