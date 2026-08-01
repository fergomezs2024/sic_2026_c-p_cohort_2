"""
Cuantifica el error estandar del IAEM de cada comuna y convierte el ranking
en algo que se puede leer sin mentir.

El problema que resuelve
------------------------
El IAEM se calcula sobre muestras comunales que van de 100 a 8.402 personas.
Una comuna con 135 encuestados y otra con 2.933 aparecen en la misma tabla,
una en el puesto 314 y otra en el 126, como si ambas cifras tuvieran la misma
solidez. No la tienen.

Este script calcula, para cada comuna, cuanto se movería su IAEM si se volviera
a levantar la encuesta. La respuesta cambia como hay que leer todo lo demas.
Las cifras exactas las imprime main(); el orden de magnitud es este:

  - Ningun par consecutivo del ranking es distinguible. Ninguno de los 313.
  - La mitad de las comunas no se distinguen de la mediana nacional.
  - Pero la mayor parte de la varianza ENTRE comunas si es señal real.

De ahi la lectura correcta, que es mas angosta que "el indice sirve en tramos":

    el indice separa los extremos y NO ordena el medio.

Sirve para decir "esta comuna esta entre las de menor autonomia del pais". No
sirve para decir en que cuartil cae, ni para compararla con la que tiene al
lado en la tabla. La razon esta en la aritmetica: para distinguir dos comunas
hace falta una diferencia de ~15 puntos (1,96 * raiz(2) * el error tipico), y
la mitad central del pais entera cabe en una banda de 20 puntos.

Por eso asignar_tramos() NO parte el pais en cuartiles. Clasifica cada comuna
segun lo que su intervalo permite afirmar: por debajo de la mediana nacional,
por encima, o indistinguible de ella. La tercera categoria es la mas grande y
eso es un resultado, no una falla del metodo.

Metodo
------
Cada dimension es una media ponderada sobre un subconjunto de mujeres:

  participacion  -> proporcion sobre mujeres de 15 a 64
  ingreso propio -> proporcion sobre mujeres de 15+
  escolaridad    -> media de anos sobre mujeres de 25+

Para proporciones:  SE = sqrt( p(1-p) / n_eff )
Para la media:      SE = sd / sqrt( n_eff )

n_eff es el tamano efectivo de Kish, que descuenta la perdida de precision
por tener factores de expansion desiguales (ver 01_tabla_maestra.py).

Despues se propaga a la escala del indice. El IAEM es el promedio de tres
dimensiones normalizadas min-max, asi que cada dimension entra dividida por
su rango nacional y el promedio divide por 3:

  SE(IAEM) = (1/3) * sqrt( sum_d ( SE_d * 100 / rango_d )^2 )

Kish no captura el efecto de conglomerado (Casen entrevista varias viviendas
por manzana y los vecinos se parecen), asi que encima se aplica el factor
sqrt(deff) que 01_tabla_maestra.py mide sobre las UPM reales de la encuesta.
Es por dimension: la escolaridad se agrupa mucho mas entre vecinos que la
participacion laboral.

Queda un sesgo que NO se corrige: la propagacion supone independencia entre
las tres dimensiones, y estan correlacionadas entre 0,67 y 0,84 porque se
miden sobre las mismas mujeres. Por eso estas cifras siguen siendo una cota
inferior del error real, aunque bastante mas ajustada que sin el deff. El
indice es algo menos preciso de lo que este script indica, no mas.

Uso:  python src/05_incertidumbre.py
"""
import json

import numpy as np
import pandas as pd

from utils import OUT, PROC

# Las mismas tres dimensiones de 02_indice_clustering.py, con el denominador
# sobre el que se calcula cada una y el tipo de estimador que es.
DIMENSIONES = {
    "participacion_fem":  {"neff": "neff_mujeres_1564",  "tipo": "proporcion"},
    "ingreso_propio_fem": {"neff": "neff_mujeres_15mas", "tipo": "proporcion"},
    "escolaridad_fem":    {"neff": "neff_mujeres_25mas", "tipo": "media",
                           "sd": "sd_escolaridad_fem"},
}


def cargar_deff() -> dict:
    """Factores de efecto de diseno medidos en 01_tabla_maestra.py.

    Si el archivo no esta, se sigue con factor 1 y se avisa: es preferible un
    resultado explicitamente sin corregir que uno que falla en silencio.
    """
    ruta = PROC / "efecto_diseno.json"
    if not ruta.exists():
        print("AVISO: falta efecto_diseno.json. Los errores estandar NO incluyen")
        print("       el efecto de conglomerado y saldran ~20% mas chicos de lo")
        print("       que corresponde. Corre 01_tabla_maestra.py para generarlo.\n")
        return {}
    return json.loads(ruta.read_text(encoding="utf-8"))


def calcular_errores(maestra: pd.DataFrame, iaem: pd.DataFrame) -> pd.DataFrame:
    """Error estandar de cada dimension y del IAEM, comuna por comuna."""
    deff = cargar_deff()
    d = iaem.merge(
        maestra[["cod_comuna", "n_mujeres_1564", "n_mujeres_15mas",
                 "n_mujeres_25mas", "n_mujeres_ocupadas", "n_hombres_ocupados",
                 "neff_mujeres_1564", "neff_mujeres_15mas",
                 "neff_mujeres_25mas", "sd_escolaridad_fem"]],
        on="cod_comuna", how="left",
    )

    # Un n efectivo negativo, nulo o mayor que la muestra real es imposible y
    # delata un error de calculo aguas arriba (paso una vez: expc llega como
    # entero desde Stata y la suma al cuadrado desbordaba). Sin esta guarda el
    # error se propaga como un error estandar absurdo pero plausible.
    for col, spec in DIMENSIONES.items():
        neff, n_real = d[spec["neff"]], d[spec["neff"].replace("neff_", "n_")]
        malos = neff.isna() | (neff <= 0) | (neff > n_real * 1.01)
        if malos.any():
            raise SystemExit(
                f"n efectivo invalido en '{spec['neff']}' para "
                f"{int(malos.sum())} comunas (ej: "
                f"{d.loc[malos, 'nombre_comuna'].head(3).tolist()}). "
                f"Revisa n_efectivo() en 01_tabla_maestra.py."
            )

    componentes = []
    for col, spec in DIMENSIONES.items():
        neff = d[spec["neff"]].clip(lower=1)

        if spec["tipo"] == "proporcion":
            p = d[col].clip(0, 1)
            se = np.sqrt(p * (1 - p) / neff)
        else:
            se = d[spec["sd"]] / np.sqrt(neff)

        # Efecto de conglomerado: encima del n efectivo de Kish, que solo
        # descuenta la desigualdad de los pesos.
        se = se * np.sqrt(deff.get(col, {}).get("deff", 1.0))

        d[f"se_{col}"] = se

        # Paso a la escala 0-100 del indice: cada dimension se normalizo
        # dividiendo por su rango nacional observado.
        rango = d[col].max() - d[col].min()
        componentes.append((se * 100 / rango) ** 2)

    # Promedio de tres dimensiones -> el error se divide por 3.
    d["se_iaem"] = np.sqrt(sum(componentes)) / 3
    d["iaem_ic_bajo"] = (d["IAEM"] - 1.96 * d["se_iaem"]).clip(lower=0)
    d["iaem_ic_alto"] = (d["IAEM"] + 1.96 * d["se_iaem"]).clip(upper=100)
    return d


def clasificar_precision(d: pd.DataFrame) -> pd.DataFrame:
    """Parte las comunas en tres tercios segun el tamano de su error estandar.

    Son tercios de ESTA distribucion, no un estandar de calidad: "alta" quiere
    decir "entre el tercio mejor medido del pais", no "medida con precision
    suficiente". Los cortes salen de los datos y se imprimen en main() para que
    se vean. Una version anterior usaba cortes fijos en 3 y 7 puntos con una
    justificacion que no correspondia a ningun calculo; se reemplazaron por
    esto, que es lo que la etiqueta realmente significa.
    """
    d["precision"] = pd.qcut(
        d["se_iaem"], 3, labels=["alta", "media", "baja"]).astype(str)
    return d


def asignar_tramos(d: pd.DataFrame) -> pd.DataFrame:
    """Clasifica cada comuna por lo que su intervalo permite afirmar.

    Por que no son cuartiles
    ------------------------
    Partir el pais en cuartiles produce una etiqueta que la mayoria de las
    comunas no puede sostener: los cuartiles centrales miden ~10 puntos de
    ancho y el intervalo de confianza tipico mide mas del doble. Con cuartiles,
    cerca del 80% de las comunas tenia un intervalo que cruzaba un corte, o sea
    que su etiqueta se decidia por azar de muestreo.

    Que se usa en cambio
    --------------------
    Una comparacion contra la mediana nacional, que es la unica division que el
    error permite resolver:

      bajo   el intervalo completo queda por debajo de la mediana nacional
      alto   el intervalo completo queda por encima
      medio  el intervalo cruza la mediana -> NO se distingue de ella

    Cada etiqueta es una afirmacion que se sostiene. "medio" no significa
    "autonomia intermedia": significa que no se tiene precision para ubicarla, y
    es la categoria mas numerosa.
    """
    mediana = d["IAEM"].median()
    d["tramo"] = np.where(
        d["iaem_ic_alto"] < mediana, "bajo",
        np.where(d["iaem_ic_bajo"] > mediana, "alto", "medio"))
    d["tramo_desc"] = d["tramo"].map({
        "bajo":  "Bajo la mediana nacional",
        "medio": "No distinguible de la mediana",
        "alto":  "Sobre la mediana nacional",
    })
    return d


def diagnostico(d: pd.DataFrame) -> dict:
    """Las cifras que hay que reportar para que el indice sea leible."""
    se, iaem = d["se_iaem"], d["IAEM"]

    # Fiabilidad tipo ICC: que fraccion de la varianza observada entre comunas
    # es variacion real y no ruido de muestreo.
    var_error = (se ** 2).mean()
    fiabilidad = 1 - var_error / iaem.var()

    mediana_nac = iaem.median()
    indistinguibles = int(((d["iaem_ic_bajo"] < mediana_nac) &
                           (d["iaem_ic_alto"] > mediana_nac)).sum())

    # Pares consecutivos del ranking: se distinguen o no?
    orden = d.sort_values("IAEM", ascending=False).reset_index(drop=True)
    dif = orden["IAEM"].diff(-1).abs()
    se_par = np.sqrt(orden["se_iaem"] ** 2 + orden["se_iaem"].shift(-1) ** 2)
    pares_ok = int((dif > 1.96 * se_par).sum())

    # Diferencia minima detectable entre DOS comunas tipicas. Es la cifra que
    # ordena todo lo demas y la que hay que citar: comparar la distancia entre
    # grupos contra el error de UNA sola comuna deja fuera la mitad del error.
    dmd = float(1.96 * np.sqrt(2) * se.median())

    # Comunas tipicas de los extremos. Se compara una comuna de arriba contra
    # una de abajo, no promedios de grupo: es la afirmacion que el dashboard
    # necesita sostener.
    q1 = d[d["IAEM"] <= iaem.quantile(.25)]
    q4 = d[d["IAEM"] >= iaem.quantile(.75)]
    sep_extremos = (q4["IAEM"].mean() - q1["IAEM"].mean()) / np.sqrt(
        q4["se_iaem"].mean() ** 2 + q1["se_iaem"].mean() ** 2)

    return {
        "comunas": len(d),
        "se_mediano": float(se.median()),
        "se_p10": float(se.quantile(.10)),
        "se_p90": float(se.quantile(.90)),
        "ic95_ancho_mediano": float(2 * 1.96 * se.median()),
        "diferencia_minima_detectable": dmd,
        "sd_entre_comunas": float(iaem.std()),
        "fiabilidad": float(fiabilidad),
        "indistinguibles_de_mediana": indistinguibles,
        "pct_indistinguibles": float(indistinguibles / len(d)),
        "pares_consecutivos_distinguibles": pares_ok,
        "pares_totales": len(d) - 1,
        "separacion_extremos_se": float(sep_extremos),
        "precision_alta": int((d["precision"] == "alta").sum()),
        "precision_media": int((d["precision"] == "media").sum()),
        "precision_baja": int((d["precision"] == "baja").sum()),
        "tramo_bajo": int((d["tramo"] == "bajo").sum()),
        "tramo_medio": int((d["tramo"] == "medio").sum()),
        "tramo_alto": int((d["tramo"] == "alto").sum()),
        "comunas_bajo_100_mujeres": int((d["n_mujeres_1564"] < 100).sum()),
        "min_mujeres_1564": int(d["n_mujeres_1564"].min()),
    }


def main():
    maestra = pd.read_csv(PROC / "tabla_maestra_comunal.csv")
    iaem = pd.read_csv(OUT / "iaem_comunal.csv")

    faltantes = [c for c in ("neff_mujeres_1564", "sd_escolaridad_fem")
                 if c not in maestra.columns]
    if faltantes:
        raise SystemExit(
            f"La tabla maestra no trae {faltantes}. Volve a correr "
            f"'python src/01_tabla_maestra.py' con la version actual del script."
        )

    d = asignar_tramos(clasificar_precision(calcular_errores(maestra, iaem)))
    stats = diagnostico(d)

    destino = OUT / "iaem_con_incertidumbre.csv"
    d.to_csv(destino, index=False, encoding="utf-8-sig")

    print("=" * 72)
    print("INCERTIDUMBRE DEL IAEM")
    print("=" * 72)
    print(f"Comunas analizadas: {stats['comunas']}")
    print(f"\nError estandar del IAEM (puntos del indice):")
    print(f"  mediana {stats['se_mediano']:.2f}   "
          f"p10 {stats['se_p10']:.2f}   p90 {stats['se_p90']:.2f}")
    print(f"  intervalo de confianza 95% tipico: +/- "
          f"{1.96*stats['se_mediano']:.1f} puntos "
          f"(ancho {stats['ic95_ancho_mediano']:.1f})")
    print(f"  desviacion estandar ENTRE comunas: "
          f"{stats['sd_entre_comunas']:.1f} puntos")

    print(f"  diferencia minima detectable entre dos comunas: "
          f"{stats['diferencia_minima_detectable']:.1f} puntos")
    print(f"    (1,96 * raiz(2) * error tipico: entran los errores de LAS DOS)")

    print(f"\nQue se sostiene y que no:")
    print(f"  Fiabilidad del indice: {stats['fiabilidad']:.3f}")
    print(f"    -> el {stats['fiabilidad']:.0%} de la variacion entre comunas es")
    print(f"       real; el resto es ruido de muestreo. Es una COTA SUPERIOR:")
    print(f"       se calcula con errores que siguen algo subestimados.")
    print(f"  Pares consecutivos del ranking distinguibles: "
          f"{stats['pares_consecutivos_distinguibles']} de {stats['pares_totales']}")
    print(f"    -> el puesto exacto NO es interpretable.")
    print(f"  Comunas indistinguibles de la mediana nacional: "
          f"{stats['indistinguibles_de_mediana']} "
          f"({stats['pct_indistinguibles']:.0%})")
    print(f"  Separacion entre una comuna tipica del 25% superior y una del")
    print(f"  25% inferior: {stats['separacion_extremos_se']:.1f} errores estandar")
    print(f"    -> los EXTREMOS si se distinguen. El medio no.")

    print(f"\nClasificacion segun lo que el intervalo permite afirmar:")
    print(f"  bajo la mediana nacional   {stats['tramo_bajo']:>4} "
          f"({stats['tramo_bajo']/stats['comunas']:.0%})")
    print(f"  NO distinguible de ella    {stats['tramo_medio']:>4} "
          f"({stats['tramo_medio']/stats['comunas']:.0%})")
    print(f"  sobre la mediana nacional  {stats['tramo_alto']:>4} "
          f"({stats['tramo_alto']/stats['comunas']:.0%})")
    afirmables = stats["tramo_bajo"] + stats["tramo_alto"]
    print(f"  -> solo en {afirmables} de {stats['comunas']} comunas "
          f"({afirmables/stats['comunas']:.0%}) se puede afirmar algo.")

    cortes = d.groupby("precision")["se_iaem"].max()
    print(f"\nPrecision relativa (tercios de esta misma distribucion):")
    print(f"  alta   {stats['precision_alta']:>3}  (SE hasta {cortes.get('alta', float('nan')):.1f})")
    print(f"  media  {stats['precision_media']:>3}  (SE hasta {cortes.get('media', float('nan')):.1f})")
    print(f"  baja   {stats['precision_baja']:>3}  (SE hasta {cortes.get('baja', float('nan')):.1f})")

    print(f"\nTamano de la submuestra que sostiene el indice:")
    print(f"  el filtro de 01_tabla_maestra.py cuenta la muestra completa, pero")
    print(f"  el indice se calcula solo sobre mujeres. La comuna con menos tiene")
    print(f"  {stats['min_mujeres_1564']} mujeres de 15 a 64, y "
          f"{stats['comunas_bajo_100_mujeres']} de {stats['comunas']} tienen menos de 100.")

    print(f"\nLas 10 estimaciones menos precisas (leer con cuidado):")
    print(d.nlargest(10, "se_iaem")[
        ["nombre_comuna", "nombre_region", "IAEM", "se_iaem",
         "n_mujeres_1564"]].round(2).to_string(index=False))

    print(f"\nNota: estas cifras ya incluyen el efecto de conglomerado medido")
    print(f"sobre las UPM reales de la encuesta, pero siguen siendo una cota")
    print(f"inferior: la propagacion supone independencia entre tres dimensiones")
    print(f"que correlacionan entre 0,67 y 0,84. El indice es menos preciso que")
    print(f"esto, no mas.")

    print(f"\nResultado -> {destino}")
    return stats


if __name__ == "__main__":
    main()
