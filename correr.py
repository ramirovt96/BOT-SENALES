"""Corre todo el bot. Es lo único que llama la automatización de GitHub, así
cualquier cambio futuro se sube en el zip sin tocar la automatización.

Modo: antes de las 17:00 de Buenos Aires, provisorio (con foto de brechas);
después, cierre (definitivo, entra en el seguimiento). Se puede forzar:
  python correr.py cierre
"""
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

DATOS = "/tmp/datos"


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in ("provisorio", "cierre"):
        modo = sys.argv[1]
    else:
        modo = "provisorio" if datetime.now(ZoneInfo("America/Argentina/Buenos_Aires")).hour < 17 else "cierre"
    print(f"== Modo {modo} ==")

    subprocess.run([sys.executable, "tests.py"], check=True)
    subprocess.run([sys.executable, "descargar.py", DATOS], check=True)

    import senales
    senales.main(DATOS, "senales.json", log="seguimiento.json", modo=modo,
                 fotos_path="brechas.json", rot_log="rotacion.json")

    import avisos
    avisos.main("senales.json", modo)


if __name__ == "__main__":
    main()
