"""
Comparador de comunas pares: benchmarking entre comunas con condiciones
estructurales parecidas.

El problema que resuelve
------------------------
Un ranking nacional le sirve de poco a un municipio. Que Galvarino este en el
puesto 314 de 314 no le dice a nadie que hacer, y compararse con Nunoa es
inutil: son realidades economicas incomparables.

La pregunta util es otra: entre las comunas que parten de condiciones
parecidas a la mia, hay algunas a las que les va mejor? En que exactamente?

Como se define "comuna par"
---------------------------
Aqui esta la decision central del diseno. Si se definiera la similitud con
las mismas variables que despues se comparan, el ejercicio seria circular: un
par "que lo hace mejor" seria simplemente un punto un poco distinto.

Por eso se separan los dos espacios:

  SIMILITUD  -> condiciones estructurales de la comuna, medidas sobre el
                mercado laboral MASCULINO y el tamano poblacional. Son cosas
                que la comuna no cambia en el corto plazo.

  COMPARACION -> resultados de las mujeres (las tres dimensiones del IAEM).

Asi, cuando dos comunas con el mismo punto de partida llegan a resultados
distintos, esa diferencia NO se explica por "es que somos pobres". Ahi hay
margen real de politica publica, y eso es lo que el comparador mide.

Uso:
    python src/04_comparador.py                 # tabla completa + casos destacados
    python src/04_comparador.py Galvarino       # ficha de una comuna
"""
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from utils import FIG, OUT, PROC

# Condiciones estructurales: definen quien se parece a quien.
ESTRUCTURALES = [
    "ingreso_mediano_masc",   # fuerza economica del mercado laboral local
    "escolaridad_masc",       # capital humano general de la comuna
    "ocupacion_masc",         # dinamismo del empleo local
    "log_poblacion",          # escala: una comuna rural no se compara con una capital
]

# Resultados: lo que efectivamente se comparan entre pares.
RESULTADOS = {
    "participacion_fem":  "Participacion laboral femenina",
    "ingreso_propio_fem": "Mujeres con ingreso propio",
    "escolaridad_fem":    "Escolaridad femenina (anos)",
}

N_PARES = 10

sns.set_theme(style="whitegrid", palette="muted")


def preparar() -> pd.DataFrame:
    maestra = pd.read_csv(PROC / "tabla_maestra_comunal.csv")
    iaem = pd.read_csv(OUT / "iaem_comunal.csv")[
        ["cod_comuna", "IAEM", "ranking", "grupo"]]

    d = maestra[maestra["confiable"]].merge(iaem, on="cod_comuna", how="inner")
    d["log_poblacion"] = np.log(d["poblacion_expandida"])
    return d.reset_index(drop=True)


def encontrar_pares(d: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Para cada comuna, las N_PARES mas cercanas en condiciones estructurales."""
    X = StandardScaler().fit_transform(d[ESTRUCTURALES])

    # N_PARES + 1 porque el vecino mas cercano de una comuna es ella misma.
    nn = NearestNeighbors(n_neighbors=N_PARES + 1).fit(X)
    _, indices = nn.kneighbors(X)
    vecinos = indices[:, 1:]  # se descartan la propia comuna

    filas = []
    for i, fila in d.iterrows():
        pares = d.iloc[vecinos[i]]

        # Referencia realista: la mediana de los pares, no el maximo nacional.
        mediana_pares = pares["IAEM"].median()
        techo_pares = pares["IAEM"].quantile(.75)

        mejores = pares.nlargest(3, "IAEM")

        # Dimension prioritaria: aquella donde la comuna esta mas por debajo
        # de sus pares, medida en desviaciones estandar nacionales para que
        # las tres dimensiones sean comparables entre si.
        rezagos = {}
        for col in RESULTADOS:
            sd = d[col].std()
            rezagos[col] = (fila[col] - pares[col].median()) / sd if sd else 0.0
        prioritaria = min(rezagos, key=rezagos.get)

        filas.append({
            "cod_comuna": fila["cod_comuna"],
            "nombre_comuna": fila["nombre_comuna"],
            "nombre_region": fila["nombre_region"],
            "ranking_nacional": int(fila["ranking"]),
            "grupo": int(fila["grupo"]),
            "IAEM": fila["IAEM"],
            "iaem_mediana_pares": mediana_pares,
            "iaem_p75_pares": techo_pares,
            # Positivo = le va mejor que a comunas de condiciones similares.
            "brecha_vs_pares": fila["IAEM"] - mediana_pares,
            # Cuanto podria mejorar sin salirse de lo que sus pares ya logran.
            "margen_alcanzable": max(0.0, techo_pares - fila["IAEM"]),
            "dimension_prioritaria": RESULTADOS[prioritaria],
            "rezago_prioritaria_sd": rezagos[prioritaria],
            "referentes": " | ".join(
                f"{r.nombre_comuna} ({r.IAEM:.0f})" for r in mejores.itertuples()),
            "pares": " | ".join(pares["nombre_comuna"]),
        })

    return pd.DataFrame(filas), vecinos


def validar(comp: pd.DataFrame):
    """Si los pares no se parecen en resultados, la definicion no sirve."""
    r = comp["IAEM"].corr(comp["iaem_mediana_pares"])
    print("\n--- Validacion de la definicion de pares ---")
    print(f"Correlacion IAEM comuna vs mediana de sus pares: r = {r:+.3f}")
    if r > 0.5:
        print("  Las condiciones estructurales predicen razonablemente el")
        print("  resultado. Los pares son comparables y la brecha residual")
        print("  es interpretable como margen de mejora.")
    else:
        print("  ATENCION: correlacion baja. Las condiciones estructurales")
        print("  explican poco del resultado; la brecha seria mas ruido que senal.")

    disp = comp["brecha_vs_pares"]
    print(f"\nBrecha vs pares -> media {disp.mean():+.2f} | "
          f"desv. est. {disp.std():.2f} | "
          f"rango [{disp.min():+.1f}, {disp.max():+.1f}]")
    return r


def ficha(comp: pd.DataFrame, nombre: str):
    """Diagnostico legible de una comuna."""
    fila = comp[comp["nombre_comuna"].str.lower() == nombre.lower()]
    if fila.empty:
        parecidas = comp[comp["nombre_comuna"].str.lower().str.contains(
            nombre.lower(), regex=False)]["nombre_comuna"].tolist()
        print(f"No encuentro '{nombre}'.")
        if parecidas:
            print("Quisiste decir:", ", ".join(parecidas[:8]))
        else:
            print("Puede que no este entre las 314 comunas analizables.")
        return
    f = fila.iloc[0]

    print("\n" + "=" * 74)
    print(f"  {f['nombre_comuna'].upper()}  -  {f['nombre_region']}")
    print("=" * 74)
    print(f"IAEM: {f['IAEM']:.1f}   |   Puesto nacional: {f['ranking_nacional']} de 314"
          f"   |   Tipologia: grupo {f['grupo']}")

    print(f"\nComparada con sus {N_PARES} comunas de condiciones similares:")
    print(f"  Mediana de los pares : {f['iaem_mediana_pares']:.1f}")
    print(f"  Esta comuna          : {f['IAEM']:.1f}")

    brecha = f["brecha_vs_pares"]
    if brecha < -2:
        print(f"\n  >> Rinde {abs(brecha):.1f} puntos POR DEBAJO de comunas que")
        print("     parten de condiciones equivalentes. Esa diferencia no se")
        print("     explica por el nivel economico local.")
    elif brecha > 2:
        print(f"\n  >> Rinde {brecha:.1f} puntos POR ENCIMA de sus pares.")
        print("     Es un caso de exito relativo: logra mas de lo que sus")
        print("     condiciones economicas harian esperar.")
    else:
        print(f"\n  >> Rinde en linea con sus pares ({brecha:+.1f} puntos).")

    if f["margen_alcanzable"] > 0.5:
        print(f"\n  Margen alcanzable: +{f['margen_alcanzable']:.1f} puntos para")
        print(f"  igualar al 25% mejor de sus pares (IAEM {f['iaem_p75_pares']:.1f}).")
        print("  No es una meta abstracta: son comunas parecidas que ya lo logran.")

    print(f"\n  Donde esta la mayor brecha: {f['dimension_prioritaria']}")
    print(f"  ({f['rezago_prioritaria_sd']:+.2f} desviaciones estandar vs. sus pares)")

    print(f"\n  Referentes a mirar: {f['referentes']}")
    print(f"\n  Grupo de comparacion:\n    {f['pares']}")


def graficar(comp: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    for ax, (titulo, sub, color) in zip(axes, [
        ("Rinden MENOS de lo que sus condiciones permitirian\n"
         "(mayor margen de politica publica)",
         comp.nsmallest(15, "brecha_vs_pares"), "#c53030"),
        ("Rinden MAS de lo que sus condiciones harian esperar\n"
         "(casos de exito relativo)",
         comp.nlargest(15, "brecha_vs_pares"), "#2f855a"),
    ]):
        sub = sub.sort_values("brecha_vs_pares")
        ax.barh(sub["nombre_comuna"], sub["brecha_vs_pares"], color=color, alpha=.85)
        ax.axvline(0, color="black", lw=.8)
        ax.set_xlabel("Puntos de IAEM respecto de la mediana de sus pares")
        ax.set_title(titulo, fontsize=10.5)

    fig.suptitle("Brecha no explicada por las condiciones estructurales",
                 fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "09_brecha_vs_pares.png", dpi=150)
    plt.close(fig)

    # El ranking nacional y la brecha vs pares miden cosas distintas: si
    # coincidieran, el comparador no aportaria nada nuevo.
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.scatterplot(data=comp, x="IAEM", y="brecha_vs_pares", hue="grupo",
                    palette="viridis", alpha=.8, ax=ax, edgecolor="white", linewidth=.5)
    ax.axhline(0, color="black", lw=.8, ls="--")
    for _, f in pd.concat([comp.nsmallest(4, "brecha_vs_pares"),
                           comp.nlargest(4, "brecha_vs_pares")]).iterrows():
        ax.annotate(f["nombre_comuna"], (f["IAEM"], f["brecha_vs_pares"]),
                    fontsize=7.5, xytext=(4, 3), textcoords="offset points")
    r = comp["IAEM"].corr(comp["brecha_vs_pares"])
    # Los cuadrantes fuera de la diagonal son los casos que el ranking no ve.
    ax.axvline(comp["IAEM"].median(), color="gray", lw=.8, ls=":", alpha=.7)
    ax.set_xlabel("IAEM (posicion absoluta)")
    ax.set_ylabel("Brecha vs. comunas pares (posicion relativa)")
    ax.set_title(f"Ser pobre no es lo mismo que rendir mal\n"
                 f"r = {r:+.3f}: relacionadas, pero {1 - r**2:.0%} de la brecha "
                 f"no la explica el ranking",
                 fontsize=12, weight="bold")
    ax.legend(title="Tipologia", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "10_absoluto_vs_relativo.png", dpi=150)
    plt.close(fig)
    return r


def main():
    comp, _ = encontrar_pares(preparar())
    validar(comp)

    comp.sort_values("brecha_vs_pares").to_csv(
        OUT / "comparador_comunas.csv", index=False, encoding="utf-8-sig")

    if len(sys.argv) > 1:
        ficha(comp, " ".join(sys.argv[1:]))
        return

    r = graficar(comp)

    print("\n" + "=" * 74)
    print("COMUNAS QUE RINDEN MENOS DE LO QUE SUS CONDICIONES PERMITIRIAN")
    print("=" * 74)
    print(comp.nsmallest(10, "brecha_vs_pares")[
        ["nombre_comuna", "nombre_region", "IAEM", "iaem_mediana_pares",
         "brecha_vs_pares", "dimension_prioritaria"]].to_string(index=False))

    print("\n" + "=" * 74)
    print("CASOS DE EXITO RELATIVO")
    print("=" * 74)
    print(comp.nlargest(10, "brecha_vs_pares")[
        ["nombre_comuna", "nombre_region", "IAEM", "iaem_mediana_pares",
         "brecha_vs_pares"]].to_string(index=False))

    print("\n" + "=" * 74)
    print("ESTO NO ES EL RANKING OTRA VEZ (pero tampoco es independiente)")
    print("=" * 74)
    print(f"Correlacion entre IAEM absoluto y brecha vs pares: r = {r:+.3f}")
    print(f"El ranking absoluto explica el {r**2:.0%} de la varianza de la brecha,")
    print(f"y deja {1 - r**2:.0%} sin explicar. Las dos medidas comparten senal")
    print("pero no son la misma cosa.")
    print("\nParte de esa correlacion es un artefacto conocido: la mediana de los")
    print("pares regresa hacia el centro de la distribucion, asi que una comuna")
    print("con IAEM extremo tiende a mostrar brecha del mismo signo. Por eso la")
    print("brecha se lee junto a la ficha, no como un segundo ranking.")

    # La prueba de que aportan informacion distinta son los casos discordantes:
    # comunas cuya posicion cambia de signo al pasar de una medida a la otra.
    mediana_iaem = comp["IAEM"].median()
    ricas_rezagadas = comp[(comp["IAEM"] > mediana_iaem) &
                           (comp["brecha_vs_pares"] < -2)]
    pobres_destacadas = comp[(comp["IAEM"] < mediana_iaem) &
                             (comp["brecha_vs_pares"] > 2)]

    print(f"\nCasos discordantes, que es donde el comparador aporta:")
    print(f"  {len(ricas_rezagadas)} comunas sobre la mediana nacional rinden bajo sus pares")
    print(f"  {len(pobres_destacadas)} comunas bajo la mediana nacional rinden sobre sus pares")

    if len(ricas_rezagadas):
        print("\n  Acomodadas pero rezagadas (el ranking no las delata):")
        print(ricas_rezagadas.nsmallest(5, "brecha_vs_pares")[
            ["nombre_comuna", "nombre_region", "ranking_nacional",
             "IAEM", "brecha_vs_pares"]].to_string(index=False))

    if len(pobres_destacadas):
        print("\n  Pobres pero destacadas (el ranking las esconde):")
        print(pobres_destacadas.nlargest(5, "brecha_vs_pares")[
            ["nombre_comuna", "nombre_region", "ranking_nacional",
             "IAEM", "brecha_vs_pares"]].to_string(index=False))

    print("\nDistribucion de la dimension prioritaria:")
    print(comp["dimension_prioritaria"].value_counts().to_string())

    # Fichas de ejemplo: un rezagado, un caso de exito y el ultimo del ranking.
    for nombre in [comp.nsmallest(1, "brecha_vs_pares").iloc[0]["nombre_comuna"],
                   comp.nlargest(1, "brecha_vs_pares").iloc[0]["nombre_comuna"],
                   "Galvarino"]:
        ficha(comp, nombre)

    print(f"\n\nTabla completa -> {OUT / 'comparador_comunas.csv'}")
    print("Ficha de una comuna:  python src/04_comparador.py <nombre>")


if __name__ == "__main__":
    main()
