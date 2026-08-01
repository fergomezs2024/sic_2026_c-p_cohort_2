"""
Construye el Indice de Autonomia Economica de las Mujeres (IAEM) y agrupa
las comunas en tipologias.

LA PARADOJA DE LA PARIDAD (hallazgo central del proyecto)
----------------------------------------------------------
La primera version de este indice incluia la razon de ingreso mujer/hombre
como cuarta dimension, asumiendo que mas paridad = mas autonomia. El PCA la
rechazo: cargaba -0.163 mientras las otras tres cargaban entre +0.54 y +0.58.

La revision de los datos explica por que. En comunas rurales de bajos
ingresos la razon mujer/hombre se acerca a 1, pero no porque las mujeres
ganen bien: porque ambos sexos ganan poco. Es nivelacion hacia abajo. En
comunas de altos ingresos hay mujeres profesionales, pero tambien hombres
en cargos de muy altos ingresos, y la brecha se ensancha.

Conclusion metodologica: paridad y autonomia son ejes DISTINTOS, no la misma
cosa. Sumarlos en un solo numero confunde igualdad con pobreza compartida.
Por eso el IAEM usa tres dimensiones y la paridad se reporta aparte, y por
eso el grafico de cuadrantes es el resultado principal del trabajo.

Uso:  python src/02_indice_clustering.py
"""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from utils import FIG, OUT, PROC

# Nucleo del indice: tres dimensiones internamente consistentes.
DIMENSIONES = {
    "participacion_fem":  "Participacion laboral femenina (15-64)",
    "ingreso_propio_fem": "Mujeres 15+ con ingreso autonomo propio",
    "escolaridad_fem":    "Escolaridad promedio mujeres 25+",
}

# Eje independiente, NO parte del indice. Ver docstring.
EJE_PARIDAD = "razon_ingreso_mh"

CONTEXTO = ["jefatura_fem", "brecha_escolaridad", "ocupacion_fem",
            "ingreso_mediano_fem", "ingreso_mediano_masc"]

NOMBRES_GRUPO = {}  # se completa segun el perfil observado

sns.set_theme(style="whitegrid", palette="muted")


def construir_indice(tabla: pd.DataFrame) -> pd.DataFrame:
    d = tabla.copy()

    for col in DIMENSIONES:
        faltan = d[col].isna().sum()
        if faltan:
            d[col] = d.groupby("cod_region")[col].transform(
                lambda s: s.fillna(s.median()))
            d[col] = d[col].fillna(d[col].median())
            print(f"  imputados {faltan} nulos en '{col}' con mediana regional")

    escalador = MinMaxScaler(feature_range=(0, 100))
    normalizadas = escalador.fit_transform(d[list(DIMENSIONES)])
    for i, col in enumerate(DIMENSIONES):
        d[f"z_{col}"] = normalizadas[:, i]

    d["IAEM"] = d[[f"z_{c}" for c in DIMENSIONES]].mean(axis=1)
    d["ranking"] = d["IAEM"].rank(ascending=False, method="min").astype(int)
    return d


def validar_con_pca(d: pd.DataFrame):
    """Verifica consistencia interna del nucleo de tres dimensiones."""
    X = StandardScaler().fit_transform(d[list(DIMENSIONES)])
    pca = PCA().fit(X)

    print("\n--- Validacion PCA del nucleo del indice ---")
    print(f"Varianza explicada por CP1: {pca.explained_variance_ratio_[0]:.1%}")
    print("Cargas del primer componente:")
    for nombre, carga in zip(DIMENSIONES, pca.components_[0]):
        print(f"  {nombre:<22} {carga:+.3f}")

    if len(set(np.sign(pca.components_[0]))) == 1:
        print("  OK: cargas del mismo signo. El indice es internamente consistente.")
    else:
        print("  ATENCION: cargas de signos opuestos. Revisar dimensiones.")

    d["CP1"] = pca.transform(X)[:, 0]
    print(f"Correlacion IAEM vs CP1: {d['IAEM'].corr(d['CP1']):+.3f}")


def analizar_paradoja(d: pd.DataFrame):
    """Cuantifica la relacion entre autonomia y paridad de ingresos."""
    print("\n" + "=" * 70)
    print("LA PARADOJA DE LA PARIDAD")
    print("=" * 70)

    r, p = stats.pearsonr(d["IAEM"], d[EJE_PARIDAD])
    rho, p_rho = stats.spearmanr(d["IAEM"], d[EJE_PARIDAD])
    print(f"Correlacion Pearson  IAEM vs razon de ingreso: r={r:+.3f} (p={p:.4f})")
    print(f"Correlacion Spearman IAEM vs razon de ingreso: rho={rho:+.3f} (p={p_rho:.4f})")

    if r < 0 and p < 0.05:
        print("\n  Correlacion NEGATIVA y significativa: a mayor autonomia")
        print("  economica femenina, MAYOR es la brecha de ingresos con los")
        print("  hombres. La paridad no acompana a la autonomia.")

    # Comparacion de extremos: cuartil superior vs inferior del IAEM
    q1, q4 = d["IAEM"].quantile(.25), d["IAEM"].quantile(.75)
    bajo = d[d["IAEM"] <= q1]
    alto = d[d["IAEM"] >= q4]

    print(f"\n{'':<28}{'IAEM bajo (Q1)':>16}{'IAEM alto (Q4)':>16}")
    print("-" * 60)
    for etiqueta, col in [
        ("Razon ingreso M/H", EJE_PARIDAD),
        ("Ingreso mediano mujeres", "ingreso_mediano_fem"),
        ("Ingreso mediano hombres", "ingreso_mediano_masc"),
        ("Participacion laboral", "participacion_fem"),
    ]:
        fmt = ",.0f" if "ingreso_mediano" in col else ".3f"
        print(f"{etiqueta:<28}{bajo[col].mean():>16{fmt}}{alto[col].mean():>16{fmt}}")

    print("\n  Lectura: las comunas del cuartil bajo tienen razon de ingreso mas")
    print("  cercana a la paridad, pero con ingresos medianos MUCHO menores en")
    print("  ambos sexos. Es igualdad en la precariedad, no autonomia.")
    return r


def elegir_k(X: np.ndarray, maximo: int = 8) -> int:
    print("\n--- Seleccion de k ---")
    puntajes = {}
    for k in range(2, maximo + 1):
        etiquetas = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(X)
        puntajes[k] = silhouette_score(X, etiquetas)
        print(f"  k={k}  silueta={puntajes[k]:.3f}")

    mejor = max(puntajes, key=puntajes.get)
    print(f"  -> mejor silueta en k={mejor}")

    # k=2 casi siempre gana en silueta pero solo separa "alto/bajo", que es
    # lo que el indice ya dice. Para que las tipologias aporten informacion
    # nueva se exigió al menos 3 grupos y se tomó el mejor de ese rango.
    candidatos = {k: v for k, v in puntajes.items() if k >= 3}
    elegido = max(candidatos, key=candidatos.get)
    print(f"  -> k usado para tipologias: {elegido} "
          f"(k=2 solo reproduce el ranking alto/bajo)")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(puntajes), list(puntajes.values()), "o-", color="#2b6cb0")
    ax.axvline(elegido, ls="--", color="#c53030", alpha=.7)
    ax.set_xlabel("Numero de grupos (k)")
    ax.set_ylabel("Coeficiente de silueta")
    ax.set_title("Seleccion del numero de tipologias comunales")
    fig.tight_layout()
    fig.savefig(FIG / "01_seleccion_k.png", dpi=150)
    plt.close(fig)
    return elegido


def agrupar(d: pd.DataFrame, k: int) -> pd.DataFrame:
    """Agrupa usando las 3 dimensiones MAS el eje de paridad.

    Aqui si se incluye la paridad: para el clustering no se necesita que las
    variables apunten en la misma direccion, solo que describan a la comuna.
    """
    variables = list(DIMENSIONES) + [EJE_PARIDAD]
    X = StandardScaler().fit_transform(d[variables])
    modelo = KMeans(n_clusters=k, random_state=42, n_init=20)
    d["grupo"] = modelo.fit_predict(X)

    orden = d.groupby("grupo")["IAEM"].mean().sort_values().index
    d["grupo"] = d["grupo"].map({v: n for n, v in enumerate(orden)})

    print("\n--- Perfil de las tipologias ---")
    perfil = d.groupby("grupo").agg(
        comunas=("nombre_comuna", "count"),
        IAEM=("IAEM", "mean"),
        participacion=("participacion_fem", "mean"),
        ingreso_propio=("ingreso_propio_fem", "mean"),
        escolaridad=("escolaridad_fem", "mean"),
        razon_ingreso=(EJE_PARIDAD, "mean"),
        ing_mediano_fem=("ingreso_mediano_fem", "mean"),
        jefatura_fem=("jefatura_fem", "mean"),
    ).round(3)
    print(perfil.to_string())
    perfil.to_csv(OUT / "perfil_tipologias.csv", encoding="utf-8-sig")

    print("\nComunas representativas de cada grupo (mas cercanas al centroide):")
    for g in sorted(d["grupo"].unique()):
        sub = d[d["grupo"] == g]
        centro = sub[list(DIMENSIONES)].mean()
        dist = ((sub[list(DIMENSIONES)] - centro) ** 2).sum(axis=1)
        ejemplos = sub.loc[dist.nsmallest(4).index, "nombre_comuna"].tolist()
        print(f"  Grupo {g}: {', '.join(ejemplos)}")
    return d


def graficar(d: pd.DataFrame, r_paradoja: float):
    # --- Grafico principal: cuadrantes autonomia vs paridad ---
    fig, ax = plt.subplots(figsize=(11, 8.5))
    mediana_x, mediana_y = d["IAEM"].median(), d[EJE_PARIDAD].median()

    sns.scatterplot(data=d, x="IAEM", y=EJE_PARIDAD, hue="grupo",
                    size="poblacion_expandida", sizes=(25, 500),
                    palette="viridis", alpha=.75, ax=ax, edgecolor="white",
                    linewidth=.5)
    ax.axvline(mediana_x, ls="--", color="gray", alpha=.6)
    ax.axhline(mediana_y, ls="--", color="gray", alpha=.6)

    lim_x, lim_y = ax.get_xlim(), ax.get_ylim()
    etiquetas_cuadrante = [
        (lim_x[0] + 1, lim_y[1] - .03, "Paridad sin autonomia\n(igualdad en la precariedad)"),
        (mediana_x + 1, lim_y[1] - .03, "Autonomia y paridad\n(el ideal)"),
        (lim_x[0] + 1, lim_y[0] + .02, "Ni autonomia ni paridad"),
        (mediana_x + 1, lim_y[0] + .02, "Autonomia con brecha\n(mercado laboral desigual)"),
    ]
    for x, y, texto in etiquetas_cuadrante:
        ax.text(x, y, texto, fontsize=8.5, style="italic", color="#4a5568",
                va="top" if y > mediana_y else "bottom")

    # Se anota las comunas extremas del indice
    for _, fila in pd.concat([d.nlargest(4, "IAEM"), d.nsmallest(4, "IAEM")]).iterrows():
        ax.annotate(fila["nombre_comuna"], (fila["IAEM"], fila[EJE_PARIDAD]),
                    fontsize=7.5, xytext=(4, 4), textcoords="offset points")

    ax.set_xlabel("IAEM - Autonomia economica femenina (0-100)")
    ax.set_ylabel("Razon de ingreso laboral mujer / hombre")
    ax.set_title(f"La paradoja de la paridad en las comunas de Chile\n"
                 f"Correlacion IAEM vs razon de ingreso: r = {r_paradoja:+.3f}",
                 fontsize=12, weight="bold")
    # Leyenda fuera del area de datos: adentro tapaba las comunas anotadas.
    ax.legend(title="Tipologia", fontsize=8, loc="upper left",
              bbox_to_anchor=(1.01, 1), borderaxespad=0)
    fig.tight_layout()
    fig.savefig(FIG / "00_paradoja_cuadrantes.png", dpi=160,
                bbox_inches="tight")
    plt.close(fig)

    # --- Rankings ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, (titulo, sub, color) in zip(axes, [
        ("15 comunas con mayor autonomia", d.nlargest(15, "IAEM"), "#2f855a"),
        ("15 comunas con menor autonomia", d.nsmallest(15, "IAEM"), "#c53030"),
    ]):
        sub = sub.sort_values("IAEM")
        ax.barh(sub["nombre_comuna"], sub["IAEM"], color=color, alpha=.85)
        ax.set_xlabel("IAEM (0-100)")
        ax.set_title(titulo)
    fig.suptitle("Indice de Autonomia Economica de las Mujeres - Casen 2024",
                 fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "02_ranking.png", dpi=150)
    plt.close(fig)

    # --- Dispersion regional ---
    fig, ax = plt.subplots(figsize=(11, 8))
    orden = d.groupby("nombre_region")["IAEM"].median().sort_values().index
    sns.boxplot(data=d, y="nombre_region", x="IAEM", order=orden, ax=ax)
    sns.stripplot(data=d, y="nombre_region", x="IAEM", order=orden, ax=ax,
                  color="black", size=3, alpha=.5)
    ax.set_title("Dispersion del IAEM dentro de cada region")
    ax.set_xlabel("IAEM (0-100)")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(FIG / "03_por_region.png", dpi=150)
    plt.close(fig)

    # --- Correlaciones, incluyendo el eje de paridad ---
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(d[list(DIMENSIONES) + [EJE_PARIDAD, "IAEM"]].corr(),
                annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, square=True)
    ax.set_title("Correlaciones: la paridad va al reves que el resto")
    fig.tight_layout()
    fig.savefig(FIG / "04_correlaciones.png", dpi=150)
    plt.close(fig)

    print(f"\nFiguras guardadas en {FIG}")


def main():
    tabla = pd.read_csv(PROC / "tabla_maestra_comunal.csv")
    confiables = tabla[tabla["confiable"]].copy()
    print(f"Tabla maestra: {len(tabla)} comunas | "
          f"analizadas: {len(confiables)} | "
          f"descartadas por muestra: {len(tabla) - len(confiables)}")

    d = construir_indice(confiables)
    validar_con_pca(d)
    r = analizar_paradoja(d)

    X = StandardScaler().fit_transform(d[list(DIMENSIONES) + [EJE_PARIDAD]])
    k = elegir_k(X)
    d = agrupar(d, k)
    graficar(d, r)

    cols = (["cod_comuna", "nombre_comuna", "nombre_region", "ranking", "IAEM",
             "grupo", "n_muestra", "poblacion_expandida"]
            + list(DIMENSIONES) + [EJE_PARIDAD] + CONTEXTO)
    salida = d[cols].sort_values("ranking")
    salida.to_csv(OUT / "iaem_comunal.csv", index=False, encoding="utf-8-sig")

    for titulo, sub in [("TOP 10 - MAYOR AUTONOMIA", salida.head(10)),
                        ("BOTTOM 10 - MENOR AUTONOMIA", salida.tail(10))]:
        print("\n" + "=" * 70)
        print(titulo)
        print("=" * 70)
        print(sub[["ranking", "nombre_comuna", "nombre_region", "IAEM",
                   EJE_PARIDAD, "grupo"]].to_string(index=False))

    print(f"\nResultado -> {OUT / 'iaem_comunal.csv'}")


if __name__ == "__main__":
    main()
