"""
Genera el dashboard visual del proyecto: un unico archivo HTML autocontenido.

Por que un HTML y no una app
-----------------------------
El dashboard tiene que abrirse con doble clic en cualquier computador del
grupo, sin instalar nada, sin levantar un servidor y sin conexion. Todo va
embebido: los datos como JSON, los graficos dibujados en SVG con JavaScript
sin librerias. Sirve igual para revisarlo en casa que para proyectarlo.

Que muestra, y por que en ese orden
------------------------------------
No repite el ranking del README. Lo corrige. El orden de las secciones sigue
lo que el analisis puede sostener, de mas solido a mas fragil:

  1. El indice CON su intervalo de confianza. Ningun par consecutivo del
     ranking es distinguible y casi la mitad de las comunas no se separan de
     la mediana nacional, asi que el grafico muestra bandas y cada comuna se
     rotula por lo que su intervalo permite afirmar -bajo la mediana, sobre
     ella, o indistinguible- en vez de por un cuartil que no se sostiene.
  2. La paradoja de la paridad, con el analisis de robustez que muestra
     donde sobrevive y donde no. Es el hallazgo mas citado del trabajo y el
     que mas se debilita al controlar por region: hay que mostrarlo entero.
  3. Composicion vs contexto, que es el resultado mejor sostenido.
  4. El comparador de pares, comuna por comuna.
  5. Las limitaciones, con nombre y numero.

Uso:  python src/06_dashboard.py
      -> output/dashboard.html
"""
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from utils import OUT, PROC

PLANTILLA = __file__.replace("06_dashboard.py", "dashboard_template.html")

DIMS = ["participacion_fem", "ingreso_propio_fem", "escolaridad_fem"]
PARIDAD = "razon_ingreso_mh"


def ic_correlacion(x: pd.Series, y: pd.Series) -> dict:
    """Correlacion de Pearson con intervalo de confianza via transformada z.

    El intervalo importa mas que el p-valor: dos cortes pueden tener el mismo
    signo y muy distinta precision, y es justo lo que pasa aqui.
    """
    x, y = pd.Series(x).astype(float), pd.Series(y).astype(float)
    ok = x.notna() & y.notna()
    x, y, n = x[ok], y[ok], int(ok.sum())
    if n < 5:
        return {"r": np.nan, "p": np.nan, "lo": np.nan, "hi": np.nan, "n": n}

    r, p = stats.pearsonr(x, y)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    ee = 1 / np.sqrt(n - 3)
    return {"r": float(r), "p": float(p), "n": n,
            "lo": float(np.tanh(z - 1.96 * ee)),
            "hi": float(np.tanh(z + 1.96 * ee))}


def robustez_paradoja(d: pd.DataFrame) -> list:
    """La paradoja bajo distintos cortes de los datos.

    El hallazgo estrella del proyecto es una correlacion de -0,159 que explica
    el 2,5% de la varianza. Antes de presentarla hay que saber si aguanta.
    Estos son los cortes que la ponen a prueba: si el efecto fuera general,
    deberia aparecer dentro de cada region y no solo al comparar el pais entero.
    """
    es_rm = d["nombre_region"].str.contains("Metropolitana", na=False)

    # Correlacion dentro de region: se le resta a cada comuna la media de su
    # region, de modo que solo queda la variacion entre comunas vecinas.
    dm = d.copy()
    for col in ("IAEM", PARIDAD):
        dm[col + "_dm"] = dm[col] - dm.groupby("nombre_region")[col].transform("mean")

    cortes = [
        ("Todas las comunas (lo que reporta el informe)",
         d["IAEM"], d[PARIDAD]),
        ("Solo muestras grandes (n ≥ 300)",
         d.loc[d.n_muestra >= 300, "IAEM"], d.loc[d.n_muestra >= 300, PARIDAD]),
        ("Excluyendo la Región Metropolitana",
         d.loc[~es_rm, "IAEM"], d.loc[~es_rm, PARIDAD]),
        ("Solo la Región Metropolitana",
         d.loc[es_rm, "IAEM"], d.loc[es_rm, PARIDAD]),
        ("DENTRO de cada región (controlando por región)",
         dm["IAEM_dm"], dm[PARIDAD + "_dm"]),
    ]
    salida = []
    for etiqueta, x, y in cortes:
        r = ic_correlacion(x, y)
        r["corte"] = etiqueta
        r["significativo"] = bool(r["p"] < 0.05) if pd.notna(r["p"]) else False
        salida.append(r)
    return salida


def cuartiles_paradoja(d: pd.DataFrame) -> list:
    """La tabla Q1 vs Q4: la evidencia mas fuerte de la paradoja.

    Mas convincente que la correlacion, porque muestra el mecanismo: en las
    comunas mas igualitarias ambos sexos ganan poco.
    """
    bajo = d[d["IAEM"] <= d["IAEM"].quantile(.25)]
    alto = d[d["IAEM"] >= d["IAEM"].quantile(.75)]
    filas = [
        ("Razon de ingreso mujer/hombre", PARIDAD, "ratio"),
        ("Ingreso mediano de las mujeres", "ingreso_mediano_fem", "peso"),
        ("Ingreso mediano de los hombres", "ingreso_mediano_masc", "peso"),
        ("Participacion laboral femenina", "participacion_fem", "pct"),
    ]
    return [{"indicador": nom, "formato": fmt,
             "q1": float(bajo[col].mean()), "q4": float(alto[col].mean())}
            for nom, col, fmt in filas]


def siluetas(d: pd.DataFrame) -> list:
    """Calidad real del agrupamiento, para no presentarlo como mas de lo que es."""
    X = StandardScaler().fit_transform(d[DIMS + [PARIDAD]])
    return [{"k": k, "silueta": float(silhouette_score(
        X, KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(X)))}
        for k in range(2, 9)]


def recopilar() -> dict:
    inc = pd.read_csv(OUT / "iaem_con_incertidumbre.csv")
    ajus = pd.read_csv(OUT / "iaem_ajustado.csv")
    # Diagnostico del ajuste: lo calcula 07_indice_ajustado.py y lo se lee tal
    # cual, para que las cifras del panel y las de la consola no se separen.
    diag_ajuste = json.loads(
        (OUT / "diagnostico_ajuste.json").read_text(encoding="utf-8"))
    maestra = pd.read_csv(PROC / "tabla_maestra_comunal.csv")
    comp = pd.read_csv(OUT / "comparador_comunas.csv")
    modelos = pd.read_csv(OUT / "comparacion_modelos.csv")
    importancia = pd.read_csv(OUT / "importancia_variables.csv")
    perfil = pd.read_csv(OUT / "perfil_tipologias.csv")

    d = inc.merge(
        maestra[["cod_comuna", "n_muestra", "n_mujeres_1564",
                 "ingreso_mediano_fem", "ingreso_mediano_masc"]],
        on="cod_comuna", how="left", suffixes=("", "_m"))
    d = d.merge(
        ajus[["cod_comuna", "iaem_ajustado", "se_ajustado", "iaem_esperado",
              "rank_ajustado", "cuartil_ajustado", "salto", "robusta",
              "forma_estable", "ajustado_significativo", "tasa_pobreza",
              "pct_rural"]],
        on="cod_comuna", how="left")
    d = d.merge(
        comp[["cod_comuna", "brecha_vs_pares", "iaem_mediana_pares",
              "margen_alcanzable", "dimension_prioritaria", "referentes",
              "pares", "iaem_p75_pares"]],
        on="cod_comuna", how="left")

    # Se ordena por IAEM para que el buscador y los graficos compartan indice.
    d = d.sort_values("IAEM", ascending=False).reset_index(drop=True)

    comunas = [{
        "nombre": r.nombre_comuna,
        "region": r.nombre_region.replace("Region ", "").replace("Región ", ""),
        "iaem": round(float(r.IAEM), 1),
        "se": round(float(r.se_iaem), 2),
        "lo": round(float(r.iaem_ic_bajo), 1),
        "hi": round(float(r.iaem_ic_alto), 1),
        "tramo": r.tramo,
        "tramo_desc": r.tramo_desc,
        "precision": r.precision,
        "ranking": int(r.ranking),
        "grupo": int(r.grupo),
        "n": int(r.n_muestra),
        "n_muj": int(r.n_mujeres_1564),
        "paridad": round(float(r.razon_ingreso_mh), 3),
        "part": round(float(r.participacion_fem) * 100, 1),
        "ing": round(float(r.ingreso_propio_fem) * 100, 1),
        "esc": round(float(r.escolaridad_fem), 1),
        "ing_fem": int(r.ingreso_mediano_fem),
        "ing_masc": int(r.ingreso_mediano_masc),
        "brecha": round(float(r.brecha_vs_pares), 1),
        "med_pares": round(float(r.iaem_mediana_pares), 1),
        "p75_pares": round(float(r.iaem_p75_pares), 1),
        "margen": round(float(r.margen_alcanzable), 1),
        # --- ajuste por nivel de desarrollo comunal (07) ---
        "aj": round(float(r.iaem_ajustado), 1),
        "aj_se": round(float(r.se_ajustado), 2),
        "aj_esperado": round(float(r.iaem_esperado), 1),
        "aj_rank": int(r.rank_ajustado),
        "aj_cuartil": int(r.cuartil_ajustado),
        "aj_salto": int(r.salto),
        "aj_robusta": bool(r.robusta),
        "pobreza": round(float(r.tasa_pobreza) * 100, 1),
        "rural": round(float(r.pct_rural) * 100, 1),
        "prioridad": r.dimension_prioritaria,
        "referentes": r.referentes,
        "pares_lista": r.pares,
    } for r in d.itertuples()]

    # Diagnostico de precision, recalculado aqui para que el HTML sea
    # autoexplicativo sin depender de que alguien haya leido la consola.
    se, iaem = d["se_iaem"], d["IAEM"]
    orden = d.sort_values("IAEM", ascending=False).reset_index(drop=True)
    dif = orden["IAEM"].diff(-1).abs()
    se_par = np.sqrt(orden["se_iaem"] ** 2 + orden["se_iaem"].shift(-1) ** 2)
    med = iaem.median()

    q1 = d[d["IAEM"] <= iaem.quantile(.25)]
    q4 = d[d["IAEM"] >= iaem.quantile(.75)]

    brecha_sig = int((comp.merge(d[["cod_comuna", "se_iaem"]], on="cod_comuna")
                      .pipe(lambda t: t["brecha_vs_pares"].abs() > 1.96 * t["se_iaem"])
                      ).sum())

    diag = {
        "comunas": len(d),
        "descartadas": int((~maestra["confiable"]).sum()),
        "personas": 218367,
        "cobertura_pob": float(
            maestra.loc[maestra.confiable, "poblacion_expandida"].sum()
            / maestra["poblacion_expandida"].sum()),
        "se_mediano": float(se.median()),
        "ic_mediano": float(1.96 * se.median()),
        "sd_entre": float(iaem.std()),
        "fiabilidad": float(1 - (se ** 2).mean() / iaem.var()),
        "pares_dist": int((dif > 1.96 * se_par).sum()),
        "pares_tot": len(d) - 1,
        "indist_mediana": int(((d.iaem_ic_bajo < med) & (d.iaem_ic_alto > med)).sum()),
        # Diferencia minima detectable entre DOS comunas: entran los errores de
        # las dos, no el de una. Es la cifra que explica por que no hay ranking.
        "dmd": float(1.96 * np.sqrt(2) * se.median()),
        "sep_extremos": float((q4.IAEM.mean() - q1.IAEM.mean())
                              / np.sqrt(q4.se_iaem.mean() ** 2 + q1.se_iaem.mean() ** 2)),
        "tramo_bajo": int((d.tramo == "bajo").sum()),
        "tramo_medio": int((d.tramo == "medio").sum()),
        "tramo_alto": int((d.tramo == "alto").sum()),
        "bajo_100_muj": int((d.n_mujeres_1564 < 100).sum()),
        "prec_alta": int((d.precision == "alta").sum()),
        "prec_media": int((d.precision == "media").sum()),
        "prec_baja": int((d.precision == "baja").sum()),
        "brecha_sig": brecha_sig,
        "paridad_exacta": int((d[PARIDAD].round(3) == 1.0).sum()),
        # La razon de ingreso no se comporta como variable continua: es un
        # cociente de sueldos redondos, asi que se apelmaza en fracciones
        # simples. Estas dos cifras miden cuanto.
        "paridad_top3": int(d[PARIDAD].round(4).value_counts().head(3).sum()),
        "paridad_valores": int(d[PARIDAD].round(4).nunique()),
        "n_min": int(d.n_mujeres_1564.min()),
        "n_med": int(d.n_muestra.median()),
    }

    return {
        "comunas": comunas,
        "diag": diag,
        "robustez": robustez_paradoja(d),
        "cuartiles": cuartiles_paradoja(d),
        "siluetas": siluetas(d),
        "modelos": modelos.to_dict("records"),
        "importancia": importancia.head(9).to_dict("records"),
        "tipologias": perfil.to_dict("records"),
        "corr_dims": d[DIMS].corr().round(3).values.tolist(),
        "ajuste": diag_ajuste,
    }


def main():
    datos = recopilar()

    with open(PLANTILLA, encoding="utf-8") as f:
        html = f.read()

    html = html.replace(
        "/*__DATOS__*/",
        json.dumps(datos, ensure_ascii=False, allow_nan=False,
                   default=lambda o: None),
    )

    destino = OUT / "dashboard.html"
    destino.write_text(html, encoding="utf-8")

    print("=" * 66)
    print("DASHBOARD GENERADO")
    print("=" * 66)
    print(f"Archivo: {destino}")
    print(f"Tamano:  {destino.stat().st_size/1024:.0f} KB (autocontenido)")
    print(f"Comunas: {datos['diag']['comunas']}")
    print("\nAbrilo con doble clic, o:")
    print(f"  start {destino}")
    print("\nNo necesita servidor, conexion ni instalar nada.")


if __name__ == "__main__":
    main()
