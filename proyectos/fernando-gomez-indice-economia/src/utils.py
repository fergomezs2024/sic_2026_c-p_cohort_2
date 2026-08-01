"""Utilidades compartidas del proyecto."""
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
PROC = BASE / "data" / "processed"
OUT = BASE / "output"
FIG = OUT / "figuras"

for _d in (PROC, OUT, FIG):
    _d.mkdir(parents=True, exist_ok=True)


def resolver(df: pd.DataFrame, candidatas, obligatoria: bool = True):
    """Devuelve el primer nombre de columna presente en el DataFrame.

    Los nombres de variables de CASEN cambian entre versiones (ytrabajocor,
    ytrabajocorh, yautcor...). En vez de hardcodear, se probó alternativas y
    se deja registro de cual se uso.
    """
    for c in candidatas:
        if c in df.columns:
            return c
    if obligatoria:
        raise KeyError(
            f"Ninguna de estas columnas existe en la base: {candidatas}. "
            f"Revisa el libro de codigos."
        )
    return None


def cargar_cut() -> pd.DataFrame:
    """Tabla Codigo Unico Territorial desde el Anexo 1 del libro de codigos.

    El Anexo trae las 346 comunas del pais con sus nombres de region y
    provincia. Es la tabla de referencia geografica.
    """
    ruta = RAW / "Libro_de_codigos_Casen_2024_prov_comuna.xlsx"
    crudo = pd.read_excel(ruta, sheet_name="Anexo1", header=None)

    # La cabecera real esta en la fila con "Código Región"; los datos empiezan
    # justo despues. Se busca esa fila en vez de asumir su posicion.
    fila_cab = crudo.index[
        crudo.apply(lambda f: f.astype(str).str.contains("Código Región").any(), axis=1)
    ][0]

    tabla = crudo.iloc[fila_cab + 1 :, 2:8].copy()
    tabla.columns = [
        "cod_region", "nombre_region",
        "cod_provincia", "nombre_provincia",
        "cod_comuna", "nombre_comuna",
    ]
    tabla = tabla.dropna(subset=["cod_comuna"])
    tabla["cod_comuna"] = tabla["cod_comuna"].astype(int)
    tabla["cod_region"] = tabla["cod_region"].astype(int)
    tabla["nombre_comuna"] = tabla["nombre_comuna"].astype(str).str.strip()
    tabla["nombre_region"] = tabla["nombre_region"].astype(str).str.strip()
    return tabla.reset_index(drop=True)


def ponderado(serie: pd.Series, pesos: pd.Series) -> float:
    """Media ponderada que ignora nulos. Devuelve NaN si no queda nada."""
    valido = serie.notna() & pesos.notna()
    if not valido.any() or pesos[valido].sum() == 0:
        return float("nan")
    return float((serie[valido] * pesos[valido]).sum() / pesos[valido].sum())


def mediana_ponderada(serie: pd.Series, pesos: pd.Series) -> float:
    """Mediana ponderada por factor de expansion.

    Necesaria porque los ingresos son muy asimetricos: la media se dispara
    con pocos casos altos y distorsiona la comparacion entre comunas.
    """
    valido = serie.notna() & pesos.notna() & (pesos > 0)
    if not valido.any():
        return float("nan")
    d = pd.DataFrame({"v": serie[valido], "w": pesos[valido]}).sort_values("v")
    acum = d["w"].cumsum()
    corte = d["w"].sum() / 2
    return float(d.loc[acum >= corte, "v"].iloc[0])
