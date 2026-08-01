"""
Descarga las bases de CASEN 2024 desde el Observatorio Social.

Sin este paso el proyecto no es reproducible: las bases pesan mas de 1,5 GB
y no se versionan en el repositorio.

Uso:  python src/download_datos.py
"""
import sys

import requests

from utils import RAW

BASE = "https://observatorio.ministeriodesarrollosocial.gob.cl/storage/docs/casen/2024"

ARCHIVOS = {
    "casen_2024.dta": "Base principal, 877 variables (~1,5 GB)",
    "casen_2024_provincia_comuna.dta": "Llave geografica + factor de expansion comunal",
    "Libro_de_codigos_Casen_2024_prov_comuna.xlsx": "Libro de codigos y tabla CUT",
}

# Firmas de archivo esperadas: un 200 de un portal caido puede devolver HTML
# con extension .dta y romper el pipeline mucho mas adelante.
FIRMAS = {".dta": b"<stata_dta", ".xlsx": b"PK\x03\x04"}


def descargar(nombre: str, descripcion: str) -> bool:
    destino = RAW / nombre
    if destino.exists() and destino.stat().st_size > 1024:
        print(f"  ya existe, se omite: {nombre} "
              f"({destino.stat().st_size / 1024**2:.1f} MB)")
        return True

    url = f"{BASE}/{nombre}"
    print(f"  descargando {nombre} - {descripcion}")

    try:
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("Content-Length", 0))
            bajado = 0
            with open(destino, "wb") as f:
                for bloque in r.iter_content(chunk_size=1024 * 512):
                    f.write(bloque)
                    bajado += len(bloque)
                    if total:
                        pct = 100 * bajado / total
                        print(f"\r    {pct:5.1f}%  "
                              f"{bajado/1024**2:7.1f} / {total/1024**2:.1f} MB",
                              end="", flush=True)
            print()
    except requests.RequestException as e:
        print(f"\n    ERROR de descarga: {e}")
        return False

    # Validacion de firma
    sufijo = destino.suffix.lower()
    if sufijo in FIRMAS:
        with open(destino, "rb") as f:
            cabecera = f.read(16)
        if not cabecera.startswith(FIRMAS[sufijo]):
            print(f"    ERROR: {nombre} no tiene la firma esperada de {sufijo}. "
                  f"El servidor probablemente devolvio una pagina de error.")
            destino.unlink()
            return False

    print(f"    OK  {destino.stat().st_size / 1024**2:.1f} MB")
    return True


def main():
    print(f"Destino: {RAW}\n")
    ok = all(descargar(n, d) for n, d in ARCHIVOS.items())

    if ok:
        print("\nTodas las bases estan disponibles. Siguiente paso:")
        print("  python src/01_tabla_maestra.py")
    else:
        print("\nFaltan archivos. Se pueden descargar a mano desde:")
        print("  https://observatorio.ministeriodesarrollosocial.gob.cl/encuesta-casen-2024")
        sys.exit(1)


if __name__ == "__main__":
    main()
