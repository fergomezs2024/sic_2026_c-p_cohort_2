"""
Inspecciona las bases crudas de CASEN 2024 para descubrir su estructura real
antes de construir nada. Paso obligatorio: el libro de codigos dice que
variables existen, pero solo mirando el archivo se sabe como vienen.

Uso:  python src/00_inspeccionar.py
"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)


def inspeccionar_llave_geografica():
    ruta = RAW / "casen_2024_provincia_comuna.dta"
    print("=" * 80)
    print("LLAVE GEOGRAFICA:", ruta.name)
    print("=" * 80)

    df = pd.read_stata(ruta, convert_categoricals=False)
    print("Filas x columnas:", df.shape)
    print("Columnas:", list(df.columns))
    print("\nPrimeras filas:")
    print(df.head(5).to_string())
    print("\nValores unicos por columna:")
    print(df.nunique())
    return df


def inspeccionar_codebook():
    ruta = RAW / "Libro_de_codigos_Casen_2024_prov_comuna.xlsx"
    print("\n" + "=" * 80)
    print("LIBRO DE CODIGOS:", ruta.name)
    print("=" * 80)

    hojas = pd.read_excel(ruta, sheet_name=None)
    for nombre, hoja in hojas.items():
        print(f"\n--- Hoja '{nombre}' {hoja.shape} ---")
        print(hoja.head(25).to_string())


def inspeccionar_base_principal():
    """La base completa es pesada: se lee solo el encabezado para listar
    variables sin cargar los ~200 mil registros en memoria."""
    ruta = RAW / "casen_2024.dta"
    print("\n" + "=" * 80)
    print("BASE PRINCIPAL:", ruta.name)
    print("=" * 80)

    if not ruta.exists():
        print("Aun no descargada. Saltando.")
        return

    print("Tamano en disco:", round(ruta.stat().st_size / 1024**2, 1), "MB")

    with pd.io.stata.StataReader(ruta, convert_categoricals=False) as lector:
        etiquetas = lector.variable_labels()

    print("Total de variables:", len(etiquetas))
    print("\nVariables relevantes para autonomia economica femenina:")
    claves = (
        "sexo", "edad", "activ", "ocup", "ytrab", "ytot", "yaut", "esc",
        "educ", "pco1", "pobreza", "expr", "expc", "region", "comuna",
        "trabajo", "rama", "oficio", "jefe", "hogar", "o1", "o9", "o10",
    )
    for var, etiqueta in etiquetas.items():
        if any(c in var.lower() for c in claves):
            print(f"  {var:<20} {etiqueta}")


if __name__ == "__main__":
    inspeccionar_llave_geografica()
    inspeccionar_codebook()
    inspeccionar_base_principal()
