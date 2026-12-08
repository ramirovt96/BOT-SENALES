"""Avisos por Telegram: un mensaje solo cuando algo cambia.

Configuración (secretos del repo en GitHub, nunca en el código):
- TELEGRAM_TOKEN: el que da @BotFather al crear el bot.
- TELEGRAM_CHAT: tu número de chat. Si falta, el bot te lo manda por Telegram
  la primera vez que corre, después de que le escribas /start.

Qué avisa:
- Un papel pasa a Comprar o Vender.
- La rotación cambia de papeles (día de revisión semanal) o pasa a efectivo.
- En la provisoria de las 16:07, brechas desalineadas medidas con precios
  simultáneos (las de cierres diarios no, porque no son confiables).
No manda nada si no hay novedades, ni repite el mismo mensaje dos veces.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import requests

API = "https://api.telegram.org/bot{token}/{metodo}"


def url_app() -> str:
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    if "/" in repo:
        dueno, nombre = repo.split("/", 1)
        return f"https://{dueno.lower()}.github.io/{nombre}/"
    return ""


def num(x: float, d: int = 2) -> str:
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x: float) -> str:
    return ("+" if x > 0 else "") + num(x * 100, 1) + "%"


def armar_mensaje(out: dict, modo: str) -> str | None:
    lineas = []
    for p in out.get("papeles", []):
        if p["accion"] == "COMPRAR":
            lineas.append(f"🟢 Comprar {p['ticker']} a USD {num(p['precio'])}")
        elif p["accion"] == "VENDER":
            lineas.append(f"🔴 Vender {p['ticker']} a USD {num(p['precio'])}")

    rot = out.get("rotacion") or {}
    if rot and "error" not in rot and rot.get("es_rebalanceo") and (rot.get("entran") or rot.get("salen")):
        partes = []
        if rot.get("entran"):
            partes.append("entran " + ", ".join(rot["entran"]))
        if rot.get("salen"):
            partes.append("salen " + ", ".join(rot["salen"]))
        estado = ", ".join(c["ticker"] for c in rot.get("cartera", [])) or "todo en efectivo"
        lineas.append(f"🔄 Rotación: {'; '.join(partes)}. Queda: {estado}.")

    if modo == "provisorio":
        for b in (out.get("arbitraje") or {}).get("pares", []):
            if b.get("desalineada") and b.get("simultanea"):
                lado = "cara" if b["brecha"] > b["media"] else "barata"
                lineas.append(f"⚖️ {b['local']} local {lado} contra el ADR: brecha {pct(b['brecha'])} "
                              f"(lo habitual {pct(b['media'])})")

    if not lineas:
        return None
    hora = (out.get("actualizado") or "")[11:16]
    fecha = "/".join(reversed((out.get("generado") or "").split("-")))
    titulo = (f"Señales provisorias de las {hora} (pueden cambiar al cierre)" if modo == "provisorio"
              else f"Señales del cierre del {fecha}")
    pie = [url_app()] if url_app() else []
    return "\n".join([titulo, ""] + lineas + [""] + pie).strip()


def _llamar(token: str, metodo: str, **datos) -> dict:
    r = requests.post(API.format(token=token, metodo=metodo), data=datos, timeout=30)
    return r.json()


def main(salida: str, modo: str, estado_path: str = "avisos.json") -> None:
    token = os.environ.get("TELEGRAM_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT", "").strip()
    if not token:
        print("Avisos: sin TELEGRAM_TOKEN, no se manda nada")
        return
    try:
        if not chat:
            res = _llamar(token, "getUpdates")
            chats = {u["message"]["chat"]["id"] for u in res.get("result", []) if "message" in u}
            for c in chats:
                _llamar(token, "sendMessage", chat_id=c,
                        text=f"Hola. Tu número de chat es {c}. Guardalo en GitHub como secreto TELEGRAM_CHAT "
                             "y desde la próxima corrida te llegan los avisos.")
            print(f"Avisos: falta TELEGRAM_CHAT; se mandó el número a {len(chats)} chat(s)"
                  if chats else "Avisos: falta TELEGRAM_CHAT y nadie le escribió /start al bot todavía")
            return

        out = json.loads(Path(salida).read_text())
        texto = armar_mensaje(out, modo)
        if not texto:
            print("Avisos: sin novedades")
            return
        clave = f"{out.get('generado')}-{modo}"
        huella = hashlib.sha1(texto.split("\n", 2)[-1].encode()).hexdigest()
        estado = json.loads(Path(estado_path).read_text()) if Path(estado_path).exists() else {}
        if estado.get(clave) == huella:
            print("Avisos: este mensaje ya se mandó")
            return
        res = _llamar(token, "sendMessage", chat_id=chat, text=texto, disable_web_page_preview="true")
        if not res.get("ok"):
            print(f"Avisos: Telegram respondió {res.get('description', 'error')}")
            return
        estado[clave] = huella
        estado = dict(sorted(estado.items())[-60:])
        Path(estado_path).write_text(json.dumps(estado, indent=0))
        print("Avisos: mensaje enviado")
    except Exception as e:                       # un aviso que falla nunca frena el bot
        print(f"Avisos: no se pudo mandar ({type(e).__name__})")
