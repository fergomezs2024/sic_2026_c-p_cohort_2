"""
Modelo predictivo: quien es ella vs donde vive.

Pregunta de investigacion
-------------------------
Que explica mejor que una mujer chilena participe del mercado laboral: sus
caracteristicas individuales (edad, escolaridad, hijos, jefatura) o el
contexto economico de la comuna donde vive?

Diseno experimental (tres modelos anidados)
-------------------------------------------
M1  Solo caracteristicas individuales.
M2  Individuales + contexto territorial EXOGENO.
M3  Individuales + IAEM  <-- CON FUGA, se entrena a proposito para mostrarla.

EL PROBLEMA DE FUGA QUE M3 DEMUESTRA
------------------------------------
El IAEM de una comuna se construye agregando, entre otras cosas, la tasa de
participacion laboral de las mujeres de esa comuna. Usarlo para predecir la
participacion individual de una mujer de esa misma comuna es introducir el
promedio del target como variable explicativa: data leakage de manual.

M3 existe unicamente para cuantificar el efecto. Si su AUC es notoriamente
superior al de M2, esa diferencia NO es capacidad predictiva: es el modelo
leyendo la respuesta. El modelo que se reporta como valido es M2.

Por eso el contexto territorial de M2 se construye solo con variables del
mercado laboral MASCULINO de la comuna (ingreso mediano, escolaridad y tasa
de ocupacion de los hombres). Describen la fuerza economica local sin
contener informacion sobre el resultado de las mujeres.

Uso:  python src/03_modelo_predictivo.py
"""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils import FIG, OUT, PROC, RAW, mediana_ponderada, ponderado

SEMILLA = 42

VARS_INDIVIDUALES = [
    "edad", "esc", "es_jefa", "tam_hogar",
    "n_menores_6", "n_menores_6_17", "n_adultos_mayores",
]
VARS_TERRITORIALES = [
    "ing_mediano_masc_com", "esc_masc_com", "ocupacion_masc_com",
]

sns.set_theme(style="whitegrid", palette="muted")


def cargar_personas() -> pd.DataFrame:
    """Carga todas las personas (no solo mujeres): la composicion del hogar
    se calcula sobre el hogar completo."""
    ruta = RAW / "casen_2024.dta"
    columnas = ["folio", "id_persona", "sexo", "edad", "activ", "pco1",
                "esc", "ytrabajocor", "yautcor"]
    print("Cargando CASEN 2024 ...")
    df = pd.read_stata(ruta, columns=columnas, convert_categoricals=False)

    geo = pd.read_stata(RAW / "casen_2024_provincia_comuna.dta",
                        convert_categoricals=False)
    df = df.merge(geo, on=["folio", "id_persona"], how="inner", validate="1:1")

    for col in ("esc", "ytrabajocor", "yautcor"):
        df.loc[df[col] < 0, col] = np.nan

    print(f"  {len(df):,} personas en {df['comuna'].nunique()} comunas")
    return df


def construir_contexto_masculino(df: pd.DataFrame) -> pd.DataFrame:
    """Agregados comunales del mercado laboral masculino.

    Exogenos respecto del target: describen a los hombres de la comuna, no a
    las mujeres cuya participacion se quiere predecir.
    """
    h = df[(df["sexo"] == 1) & df["edad"].between(15, 64)]
    filas = []
    for comuna, g in h.groupby("comuna"):
        ocupados = g[g["activ"] == 1]
        filas.append({
            "comuna": int(comuna),
            "ing_mediano_masc_com": mediana_ponderada(
                ocupados["ytrabajocor"], ocupados["expc"]),
            "esc_masc_com": ponderado(g["esc"], g["expc"]),
            "ocupacion_masc_com": ponderado(
                (g["activ"] == 1).astype(float), g["expc"]),
        })
    ctx = pd.DataFrame(filas)
    print(f"  contexto masculino calculado para {len(ctx)} comunas")
    return ctx


def construir_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Arma la matriz de modelado: una fila por mujer de 15 a 64 anos."""
    # --- Composicion del hogar, calculada sobre todos sus integrantes ---
    df["_menor6"] = (df["edad"] < 6).astype(int)
    df["_menor6_17"] = df["edad"].between(6, 17).astype(int)
    df["_am"] = (df["edad"] >= 65).astype(int)

    hogar = df.groupby("folio").agg(
        tam_hogar=("id_persona", "count"),
        n_menores_6=("_menor6", "sum"),
        n_menores_6_17=("_menor6_17", "sum"),
        n_adultos_mayores=("_am", "sum"),
    ).reset_index()

    ctx = construir_contexto_masculino(df)

    # --- Poblacion objetivo: mujeres en edad de trabajar ---
    d = df[(df["sexo"] == 2) & df["edad"].between(15, 64)].copy()
    d = d.merge(hogar, on="folio", how="left")
    d = d.merge(ctx, on="comuna", how="left")

    # El IAEM se pega solo para el modelo M3 (demostracion de fuga).
    iaem = pd.read_csv(OUT / "iaem_comunal.csv")[["cod_comuna", "IAEM"]]
    d = d.merge(iaem, left_on="comuna", right_on="cod_comuna", how="left")

    d["es_jefa"] = (d["pco1"] == 1).astype(int)

    # TARGET: participa de la fuerza de trabajo (ocupada o desocupada).
    # Se excluye 'activ' de las features por construccion: ES el target.
    d["participa"] = d["activ"].isin([1, 2]).astype(int)

    # Solo comunas con IAEM valido, para que los tres modelos se comparen
    # sobre exactamente la misma poblacion.
    antes = len(d)
    d = d.dropna(subset=["IAEM"] + VARS_TERRITORIALES)
    print(f"  {antes:,} mujeres 15-64 -> {len(d):,} con comuna analizable")

    print(f"\nTasa de participacion laboral femenina en la muestra: "
          f"{d['participa'].mean():.1%}")
    return d


def evaluar(nombre, modelo, X_tr, X_te, y_tr, y_te, cv_completo=None):
    modelo.fit(X_tr, y_tr)
    proba = modelo.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, proba)

    linea = f"  {nombre:<42} AUC test = {auc:.4f}"
    if cv_completo is not None:
        cv = cross_val_score(modelo, cv_completo[0], cv_completo[1],
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA),
                             scoring="roc_auc", n_jobs=-1)
        linea += f"  |  CV 5-fold = {cv.mean():.4f} (+/- {cv.std():.4f})"
    print(linea)
    return modelo, proba, auc


def main():
    df = cargar_personas()
    d = construir_dataset(df)

    y = d["participa"]
    conjuntos = {
        "M1 individuales": VARS_INDIVIDUALES,
        "M2 individuales + territorio exogeno": VARS_INDIVIDUALES + VARS_TERRITORIALES,
        "M3 individuales + IAEM (CON FUGA)": VARS_INDIVIDUALES + ["IAEM"],
    }

    # Un unico split, compartido por todos los modelos: si cada uno tuviera
    # su propia particion las comparaciones no serian validas.
    idx_tr, idx_te = train_test_split(
        d.index, test_size=0.25, random_state=SEMILLA, stratify=y)
    print(f"\nEntrenamiento: {len(idx_tr):,} mujeres | Prueba: {len(idx_te):,}")

    print("\n" + "=" * 78)
    print("REGRESION LOGISTICA (baseline)")
    print("=" * 78)
    resultados = {}
    for nombre, cols in conjuntos.items():
        pipe = Pipeline([
            ("escalar", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=SEMILLA)),
        ])
        X = d[cols].fillna(d[cols].median())
        _, _, auc = evaluar(nombre, pipe, X.loc[idx_tr], X.loc[idx_te],
                            y.loc[idx_tr], y.loc[idx_te])
        resultados[("logistica", nombre)] = auc

    print("\n" + "=" * 78)
    print("GRADIENT BOOSTING")
    print("=" * 78)
    modelos_gb, probas = {}, {}
    for nombre, cols in conjuntos.items():
        gb = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, max_depth=6,
            random_state=SEMILLA, early_stopping=True, validation_fraction=0.1)
        X = d[cols]
        modelo, proba, auc = evaluar(
            nombre, gb, X.loc[idx_tr], X.loc[idx_te], y.loc[idx_tr], y.loc[idx_te],
            cv_completo=(X, y))
        resultados[("boosting", nombre)] = auc
        modelos_gb[nombre] = (modelo, cols)
        probas[nombre] = proba

    # ---------------- Interpretacion de resultados ----------------
    nom1, nom2, nom3 = list(conjuntos)
    a1, a2, a3 = (resultados[("boosting", n)] for n in (nom1, nom2, nom3))

    print("\n" + "=" * 78)
    print("QUIEN ES ELLA vs DONDE VIVE")
    print("=" * 78)
    print(f"Aporte del territorio exogeno (M2 - M1): {a2 - a1:+.4f} AUC")
    if a2 - a1 > 0.002:
        print("  El contexto economico de la comuna SI aporta poder predictivo")
        print("  por encima de las caracteristicas individuales de la mujer.")
    else:
        print("  El contexto comunal casi no aporta una vez conocidas las")
        print("  caracteristicas individuales: pesa mas quien es ella.")

    print(f"\nEfecto de la fuga (M3 - M2):             {a3 - a2:+.4f} AUC")
    print("  Esta diferencia NO es capacidad predictiva. Es el IAEM filtrando")
    print("  el promedio comunal del target. M3 se descarta; se reporta M2.")

    # ---------------- Metricas detalladas del modelo valido ----------------
    modelo, cols = modelos_gb[nom2]
    X_te = d.loc[idx_te, cols]
    y_te = y.loc[idx_te]
    pred = modelo.predict(X_te)

    print("\n" + "=" * 78)
    print(f"MODELO REPORTADO: {nom2}")
    print("=" * 78)
    print(classification_report(y_te, pred,
                                target_names=["No participa", "Participa"],
                                digits=3))

    print("Matriz de confusion:")
    mc = confusion_matrix(y_te, pred)
    print(pd.DataFrame(mc,
                       index=["real: no participa", "real: participa"],
                       columns=["pred: no", "pred: si"]).to_string())

    # ---------------- Importancia por permutacion ----------------
    print("\nImportancia por permutacion (caida de AUC al romper cada variable):")
    imp = permutation_importance(modelo, X_te, y_te, n_repeats=8,
                                 random_state=SEMILLA, scoring="roc_auc", n_jobs=-1)
    ranking = (pd.DataFrame({
        "variable": cols,
        "importancia": imp.importances_mean,
        "sd": imp.importances_std,
    }).sort_values("importancia", ascending=False))
    print(ranking.to_string(index=False))
    ranking.to_csv(OUT / "importancia_variables.csv", index=False,
                   encoding="utf-8-sig")

    territorial = ranking[ranking["variable"].isin(VARS_TERRITORIALES)]["importancia"].sum()
    individual = ranking[ranking["variable"].isin(VARS_INDIVIDUALES)]["importancia"].sum()
    total = territorial + individual
    print(f"\nPeso relativo  ->  individual: {individual/total:.1%}  |  "
          f"territorial: {territorial/total:.1%}")

    # ---------------- Figuras ----------------
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for nombre in conjuntos:
        fpr, tpr, _ = roc_curve(y_te, probas[nombre])
        estilo = "--" if "FUGA" in nombre else "-"
        ax.plot(fpr, tpr, estilo,
                label=f"{nombre} (AUC={resultados[('boosting', nombre)]:.3f})")
    ax.plot([0, 1], [0, 1], ":", color="gray", label="Azar (AUC=0.500)")
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title("Participacion laboral femenina: individuo vs territorio\n"
                 "(la curva punteada esta contaminada por fuga)", weight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "06_curvas_roc.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    colores = ["#c53030" if v in VARS_TERRITORIALES else "#2b6cb0"
               for v in ranking["variable"]]
    ax.barh(ranking["variable"], ranking["importancia"],
            xerr=ranking["sd"], color=colores, alpha=.85)
    ax.invert_yaxis()
    ax.set_xlabel("Caida de AUC al permutar la variable")
    ax.set_title("Que predice la participacion laboral femenina\n"
                 "azul = individual, rojo = territorial", weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "07_importancia.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay(mc, display_labels=["No participa", "Participa"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Matriz de confusion - modelo M2")
    fig.tight_layout()
    fig.savefig(FIG / "08_matriz_confusion.png", dpi=150)
    plt.close(fig)

    resumen = pd.DataFrame(
        [{"algoritmo": a, "modelo": m, "auc": v} for (a, m), v in resultados.items()]
    ).pivot(index="modelo", columns="algoritmo", values="auc").round(4)
    resumen.to_csv(OUT / "comparacion_modelos.csv", encoding="utf-8-sig")
    print(f"\nResumen de modelos:\n{resumen.to_string()}")
    print(f"\nSalidas en {OUT}")


if __name__ == "__main__":
    main()
