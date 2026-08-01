"""
Núcleo de cálculo del IAEM, reutilizable por la app de Streamlit.

Todas las funciones son puras: reciben un DataFrame comunal y devuelven
resultados. Así la app solo se encarga de la interfaz, y esta lógica se puede
testear sin levantar Streamlit. Recalcula en vivo lo que en el pipeline hacen
los scripts 02, 05, 07 y 04 (el índice, la incertidumbre, el ajuste por
desarrollo y el comparador). El modelo individual (03) queda fuera porque
necesita el archivo crudo de 1,5 GB.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, StandardScaler

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"
OUT = BASE / "output"

DIMS = ["participacion_fem", "ingreso_propio_fem", "escolaridad_fem"]
DIMS_ETIQUETA = {
    "participacion_fem": "Participación laboral femenina",
    "ingreso_propio_fem": "Mujeres con ingreso propio",
    "escolaridad_fem": "Escolaridad femenina",
}
EJE_PARIDAD = "razon_ingreso_mh"
ESTRUCTURALES = ["tasa_pobreza", "pct_rural", "escolaridad_masc",
                 "ingreso_mediano_masc", "ocupacion_masc", "log_poblacion"]
SIMILITUD = ["ingreso_mediano_masc", "escolaridad_masc", "ocupacion_masc", "log_poblacion"]

# Insumos de incertidumbre: denominador y tipo de estimador de cada dimensión.
INFO_SE = {
    "participacion_fem":  {"neff": "neff_mujeres_1564",  "tipo": "proporcion"},
    "ingreso_propio_fem": {"neff": "neff_mujeres_15mas", "tipo": "proporcion"},
    "escolaridad_fem":    {"neff": "neff_mujeres_25mas", "tipo": "media",
                           "sd": "sd_escolaridad_fem"},
}

COLUMNAS_MINIMAS = ["cod_comuna", "nombre_comuna", "nombre_region",
                    "n_muestra", "poblacion_expandida"] + DIMS + [EJE_PARIDAD]


# --------------------------------------------------------------------------- #
# Carga
# --------------------------------------------------------------------------- #
def cargar_tabla(fuente=None) -> pd.DataFrame:
    """Carga la tabla maestra comunal (la del repo o una subida por el usuario)."""
    ruta = PROC / "tabla_maestra_comunal.csv" if fuente is None else fuente
    df = pd.read_csv(ruta)
    return df


def validar_columnas(df: pd.DataFrame) -> list[str]:
    """Devuelve la lista de columnas mínimas que faltan (vacía si está todo)."""
    return [c for c in COLUMNAS_MINIMAS if c not in df.columns]


def cargar_deff() -> dict:
    ruta = PROC / "efecto_diseno.json"
    if ruta.exists():
        return json.loads(ruta.read_text(encoding="utf-8"))
    return {}


def cargar_resultados_modelo() -> dict:
    """Resultados fijos del modelo individual (script 03), si están presentes."""
    salida = {}
    fm = OUT / "comparacion_modelos.csv"
    fi = OUT / "importancia_variables.csv"
    if fm.exists():
        salida["modelos"] = pd.read_csv(fm, index_col=0)
    if fi.exists():
        salida["importancia"] = pd.read_csv(fi)
    return salida


# --------------------------------------------------------------------------- #
# Índice
# --------------------------------------------------------------------------- #
def construir_indice(df: pd.DataFrame, min_muestra: int = 100,
                     pesos: dict | None = None) -> pd.DataFrame:
    """Filtra por muestra, normaliza min-max y arma el IAEM como promedio ponderado."""
    d = df.copy()
    d["confiable"] = d["n_muestra"] >= min_muestra
    d = d[d["confiable"]].copy().reset_index(drop=True)

    # Imputa nulos de las dimensiones con la mediana regional, como el pipeline.
    for col in DIMS:
        if d[col].isna().any():
            d[col] = d.groupby("nombre_region")[col].transform(
                lambda s: s.fillna(s.median()))
            d[col] = d[col].fillna(d[col].median())

    normal = MinMaxScaler((0, 100)).fit_transform(d[DIMS])
    for i, col in enumerate(DIMS):
        d[f"z_{col}"] = normal[:, i]

    if pesos is None:
        pesos = {c: 1 / 3 for c in DIMS}
    total = sum(pesos.values()) or 1.0
    w = {c: pesos.get(c, 0) / total for c in DIMS}

    d["IAEM"] = sum(d[f"z_{c}"] * w[c] for c in DIMS)
    d["ranking"] = d["IAEM"].rank(ascending=False, method="min").astype(int)
    d.attrs["pesos"] = w
    return d


def correlacion_paradoja(d: pd.DataFrame) -> tuple[float, float]:
    """Pearson entre el IAEM y la razón de ingreso mujer/hombre."""
    from scipy import stats
    sub = d[["IAEM", EJE_PARIDAD]].dropna()
    if len(sub) < 3:
        return float("nan"), float("nan")
    r, p = stats.pearsonr(sub["IAEM"], sub[EJE_PARIDAD])
    return float(r), float(p)


# --------------------------------------------------------------------------- #
# Incertidumbre
# --------------------------------------------------------------------------- #
def agregar_incertidumbre(d: pd.DataFrame, deff: dict | None = None) -> pd.DataFrame:
    """Error estándar del IAEM por comuna, con n efectivo de Kish y efecto diseño."""
    deff = deff or {}
    d = d.copy()
    w = d.attrs.get("pesos", {c: 1 / 3 for c in DIMS})

    componentes = []
    for col, spec in INFO_SE.items():
        if spec["neff"] not in d.columns:
            d["se_iaem"] = np.nan
            return d
        neff = d[spec["neff"]].clip(lower=1)
        if spec["tipo"] == "proporcion":
            p = d[col].clip(0, 1)
            se = np.sqrt(p * (1 - p) / neff)
        else:
            se = d.get(spec["sd"], pd.Series(np.nan, index=d.index)) / np.sqrt(neff)
        se = se * np.sqrt(deff.get(col, {}).get("deff", 1.0))
        rango = d[col].max() - d[col].min()
        rango = rango if rango else 1.0
        componentes.append((w[col] * se * 100 / rango) ** 2)

    d["se_iaem"] = np.sqrt(sum(componentes))
    d["ic_bajo"] = (d["IAEM"] - 1.96 * d["se_iaem"]).clip(lower=0)
    d["ic_alto"] = (d["IAEM"] + 1.96 * d["se_iaem"]).clip(upper=100)

    mediana = d["IAEM"].median()
    d["tramo"] = np.where(d["ic_alto"] < mediana, "Bajo la mediana",
                 np.where(d["ic_bajo"] > mediana, "Sobre la mediana",
                          "No distinguible de la mediana"))
    return d


def fiabilidad(d: pd.DataFrame) -> float:
    if "se_iaem" not in d or d["se_iaem"].isna().all() or d["IAEM"].var() == 0:
        return float("nan")
    return float(1 - (d["se_iaem"] ** 2).mean() / d["IAEM"].var())


def diferencia_minima_detectable(d: pd.DataFrame) -> float:
    if "se_iaem" not in d or d["se_iaem"].isna().all():
        return float("nan")
    return float(1.96 * np.sqrt(2) * d["se_iaem"].median())


# --------------------------------------------------------------------------- #
# Índice ajustado por desarrollo comunal (residuo OLS)
# --------------------------------------------------------------------------- #
def indice_ajustado(d: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    d = d.copy()
    if "poblacion_expandida" in d and "log_poblacion" not in d:
        d["log_poblacion"] = np.log(d["poblacion_expandida"].clip(lower=1))
    faltan = [c for c in ESTRUCTURALES if c not in d.columns]
    if faltan:
        d["iaem_ajustado"] = np.nan
        return d, float("nan")
    X = d[ESTRUCTURALES].copy()
    X = X.fillna(X.median())
    modelo = LinearRegression().fit(X, d["IAEM"])
    d["iaem_esperado"] = modelo.predict(X)
    d["iaem_ajustado"] = d["IAEM"] - d["iaem_esperado"]
    return d, float(modelo.score(X, d["IAEM"]))


# --------------------------------------------------------------------------- #
# Tipologías (K-means)
# --------------------------------------------------------------------------- #
def clustering(d: pd.DataFrame, k: int = 4) -> tuple[pd.Series, float]:
    variables = DIMS + [EJE_PARIDAD]
    sub = d[variables].dropna()
    if len(sub) <= k:
        return pd.Series(0, index=d.index), float("nan")
    X = StandardScaler().fit_transform(sub)
    modelo = KMeans(n_clusters=k, random_state=42, n_init=10)
    etiquetas = modelo.fit_predict(X)
    sil = silhouette_score(X, etiquetas) if k >= 2 else float("nan")
    # Renumera por IAEM medio para que el grupo 0 sea el de menor autonomía.
    grupos = pd.Series(etiquetas, index=sub.index)
    orden = d.loc[sub.index].groupby(grupos)["IAEM"].mean().sort_values().index
    remap = {v: n for n, v in enumerate(orden)}
    salida = pd.Series(np.nan, index=d.index)
    salida.loc[sub.index] = grupos.map(remap).values
    return salida, float(sil)


def curva_silueta(d: pd.DataFrame, kmax: int = 8) -> pd.DataFrame:
    variables = DIMS + [EJE_PARIDAD]
    X = StandardScaler().fit_transform(d[variables].dropna())
    filas = []
    for k in range(2, kmax + 1):
        if len(X) <= k:
            continue
        et = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
        filas.append({"k": k, "silueta": silhouette_score(X, et)})
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------- #
# Comparador de comunas pares (k-NN)
# --------------------------------------------------------------------------- #
def comparador(d: pd.DataFrame, n_pares: int = 10) -> pd.DataFrame:
    d = d.copy().reset_index(drop=True)
    if "log_poblacion" not in d:
        d["log_poblacion"] = np.log(d["poblacion_expandida"].clip(lower=1))
    faltan = [c for c in SIMILITUD if c not in d.columns]
    if faltan:
        d["brecha_vs_pares"] = np.nan
        return d
    Xs = StandardScaler().fit_transform(d[SIMILITUD].fillna(d[SIMILITUD].median()))
    k = min(n_pares + 1, len(d))
    _, idx = NearestNeighbors(n_neighbors=k).fit(Xs).kneighbors(Xs)
    vecinos = idx[:, 1:]

    med, p75, dim_prior, referentes = [], [], [], []
    for i in range(len(d)):
        pares = d.iloc[vecinos[i]]
        med.append(pares["IAEM"].median())
        p75.append(pares["IAEM"].quantile(.75))
        rez = {c: (d.loc[i, c] - pares[c].median()) / (d[c].std() or 1) for c in DIMS}
        peor = min(rez, key=rez.get)
        dim_prior.append(DIMS_ETIQUETA[peor])
        top = pares.nlargest(3, "IAEM")
        referentes.append(" · ".join(f"{r.nombre_comuna} ({r.IAEM:.0f})"
                                     for r in top.itertuples()))
    d["iaem_mediana_pares"] = med
    d["margen_alcanzable"] = np.maximum(0, np.array(p75) - d["IAEM"])
    d["brecha_vs_pares"] = d["IAEM"] - d["iaem_mediana_pares"]
    d["dimension_prioritaria"] = dim_prior
    d["referentes"] = referentes
    return d
