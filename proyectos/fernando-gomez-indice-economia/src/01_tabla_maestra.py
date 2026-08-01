"""
Construye la tabla maestra comunal: una fila por comuna con los indicadores
que alimentan el Indice de Autonomia Economica de las Mujeres (IAEM).

Decision metodologica clave
---------------------------
Casen 2024 NO es representativa a nivel comunal. El propio Ministerio de
Desarrollo Social advierte que "no recomienda realizar estimaciones a nivel
provincial y comunal", pero entrega el factor de expansion comunal (expc)
para quien quiera hacerlo bajo su responsabilidad.

La postura adoptada: se usa expc, pero se calcula el tamano muestral efectivo de
cada comuna y se marcan como NO CONFIABLES las que no alcanzan un minimo.
Asi el indice es transparente sobre donde puede sostenerse y donde no.

Uso:  python src/01_tabla_maestra.py
"""
import json

import numpy as np
import pandas as pd

from utils import PROC, RAW, cargar_cut, mediana_ponderada, ponderado, resolver

# Minimo de personas encuestadas para reportar una comuna.
#
# OJO: cuenta la muestra COMPLETA, no la femenina, que es la que realmente
# sostiene el indice. Hay comunas que pasan este filtro con 108 encuestados y
# solo 32 mujeres de 15 a 64. No se excluyen -subir el umbral a 100 mujeres
# dejaria fuera casi la mitad del pais- pero su error estandar es grande y
# 05_incertidumbre.py las marca como poco precisas. main() imprime cuantas son.
MIN_MUESTRA = 100


def cargar_casen() -> pd.DataFrame:
    """Carga la base principal quedandose solo con las variables necesarias.

    Leer las ~700 variables completas requeriria varios GB de RAM, asi que
    primero se lista el encabezado y despues se piden solo lo que se usa.
    """
    ruta = RAW / "casen_2024.dta"
    print(f"Leyendo encabezado de {ruta.name} ...")

    with pd.io.stata.StataReader(ruta, convert_categoricals=False) as lector:
        disponibles = list(lector.variable_labels().keys())

    print(f"  la base declara {len(disponibles)} variables")

    def buscar(candidatas, obligatoria=True):
        for c in candidatas:
            if c in disponibles:
                return c
        if obligatoria:
            raise KeyError(f"No encontre ninguna de {candidatas}")
        return None

    campos = {
        "folio": buscar(["folio"]),
        "id_persona": buscar(["id_persona"]),
        "varunit": buscar(["varunit", "cod_upm"]),
        "sexo": buscar(["sexo"]),
        "edad": buscar(["edad"]),
        "activ": buscar(["activ"]),
        "pco1": buscar(["pco1"]),
        "esc": buscar(["esc", "escolaridad"]),
        "y_trabajo": buscar(["ytrabajocor", "ytrabajocorh", "yoprcor"]),
        "y_autonomo": buscar(["yautcor", "yaut"]),
    }
    # Opcional, se usa como variable de contexto: contrato de trabajo escrito.
    campos["contrato"] = buscar(["o19", "o15"], obligatoria=False)

    # Condiciones estructurales de la comuna. No entran al indice: se usan en
    # 07_indice_ajustado.py para descontar cuanto del resultado femenino se
    # explica por el nivel de desarrollo del territorio. Sin ellas el indice
    # confunde "aqui las mujeres son autonomas" con "aqui la comuna es rica".
    campos["pobreza"] = buscar(["pobreza"], obligatoria=False)
    campos["area"] = buscar(["area", "zona"], obligatoria=False)

    usar = [v for v in campos.values() if v is not None]
    print("  variables resueltas:")
    for k, v in campos.items():
        print(f"    {k:<12} -> {v}")

    print("Cargando datos (esto toma un momento) ...")
    df = pd.read_stata(ruta, columns=usar, convert_categoricals=False)

    # Se renombra a nombres estables para que el resto del script no dependa
    # de como se llamaron las variables este ano.
    inverso = {v: k for k, v in campos.items() if v is not None}
    df = df.rename(columns=inverso)
    print(f"  cargadas {df.shape[0]:,} personas x {df.shape[1]} variables")
    return df


def unir_geografia(df: pd.DataFrame) -> pd.DataFrame:
    """Pega comuna y factor de expansion comunal via folio + id_persona."""
    geo = pd.read_stata(
        RAW / "casen_2024_provincia_comuna.dta", convert_categoricals=False
    )
    antes = len(df)
    df = df.merge(geo, on=["folio", "id_persona"], how="inner", validate="1:1")
    print(f"Merge geografico: {antes:,} -> {len(df):,} personas "
          f"({len(df)/antes:.1%} conservado)")
    return df


def n_efectivo(pesos: pd.Series) -> float:
    """Tamano muestral efectivo de Kish: (sum w)^2 / sum(w^2).

    Cuando los factores de expansion son desiguales, 200 encuestados NO
    equivalen a 200 observaciones independientes: los casos con peso alto
    dominan la estimacion. Kish mide cuantas observaciones de igual peso
    darian la misma precision.

    Captura solo la variabilidad de los pesos, no el efecto de conglomerado
    del diseno muestral. Ese segundo efecto se mide aparte en efecto_diseno()
    y 05_incertidumbre.py lo aplica encima de este n_eff.
    """
    # float64 obligatorio: Stata entrega expc como entero y la suma de pesos
    # de una comuna grande elevada al cuadrado (~2e10) desborda el entero de
    # 32 bits, devolviendo un n efectivo negativo.
    w = pesos.dropna().astype("float64")
    w = w[w > 0]
    if len(w) == 0 or (w ** 2).sum() == 0:
        return float("nan")
    return float(w.sum() ** 2 / (w ** 2).sum())


def efecto_diseno(df: pd.DataFrame) -> dict:
    """Mide cuanta precision se pierde porque la muestra viene en conglomerados.

    Por que hace falta
    ------------------
    Casen no entrevista personas sueltas: entrevista varias viviendas dentro de
    una misma manzana (la UPM, identificada por 'varunit'). Los vecinos se
    parecen entre si, asi que 6 encuestados de la misma manzana aportan menos
    informacion que 6 encuestados de manzanas distintas. Ignorarlo hace que
    todos los errores estandar salgan mas chicos de lo que son.

    Como se mide
    ------------
    Con la correlacion intraclase (ICC) por ANOVA de una via sobre las UPM, y
    de ahi el efecto de diseno de Kish:

        deff = 1 + (m - 1) * ICC        m = tamano medio del conglomerado

    El error estandar real es sqrt(deff) veces el que sale de suponer muestreo
    aleatorio simple. 05_incertidumbre.py aplica ese factor.

    Se calcula por dimension y no una sola vez para todo, porque el
    agrupamiento no es parejo: la escolaridad se parece mucho mas entre vecinos
    que la participacion laboral, y usar un promedio unico subestimaria el
    error de una y exageraria el de la otra.
    """
    def icc_anova(y: pd.Series, upm: pd.Series) -> dict | None:
        ok = y.notna() & upm.notna()
        y, upm = y[ok].astype("float64"), upm[ok]
        grupos = y.groupby(upm)
        n_i, N, k = grupos.size(), len(y), grupos.ngroups
        if N < 100 or k < 2 or N == k:
            return None

        ssb = float((n_i * (grupos.mean() - y.mean()) ** 2).sum())
        ssw = float(((y - upm.map(grupos.mean())) ** 2).sum())
        msb, msw = ssb / (k - 1), ssw / (N - k)

        # Tamano de conglomerado corregido: la formula de ICC supone grupos
        # iguales y los los no lo son.
        m0 = (N - (n_i ** 2).sum() / N) / (k - 1)
        denom = msb + (m0 - 1) * msw
        # El ICC se trunca en 0: un valor negativo significa "sin agrupamiento
        # detectable", no que los conglomerados aporten precision extra.
        icc = max(0.0, float((msb - msw) / denom)) if denom > 0 else 0.0

        m_medio = N / k
        return {"icc": icc, "m_medio": float(m_medio),
                "deff": max(1.0, 1 + (m_medio - 1) * icc),
                "n": int(N), "conglomerados": int(k)}

    mujeres = df[df["es_mujer"]]
    subpoblaciones = {
        "participacion_fem": (mujeres[mujeres["edad_activa"]], "en_fuerza"),
        "ingreso_propio_fem": (mujeres[mujeres["edad"] >= 15], "tiene_ingreso_propio"),
        "escolaridad_fem": (mujeres[mujeres["adulta"]], "esc"),
    }

    salida = {}
    print("\nEfecto de conglomerado del diseno muestral (por UPM):")
    print(f"  {'dimension':<20}{'ICC':>8}{'m':>7}{'deff':>8}{'factor SE':>11}")
    for nombre, (sub, col) in subpoblaciones.items():
        r = icc_anova(sub[col].astype("float64"), sub["varunit"])
        if r is None:
            print(f"  {nombre:<20}  sin datos suficientes -> factor 1 (sin correccion)")
            r = {"icc": 0.0, "m_medio": float("nan"), "deff": 1.0,
                 "n": 0, "conglomerados": 0}
        salida[nombre] = r
        print(f"  {nombre:<20}{r['icc']:>8.4f}{r['m_medio']:>7.2f}"
              f"{r['deff']:>8.3f}{np.sqrt(r['deff']):>11.3f}")

    print("  -> los errores estandar de 05_incertidumbre.py se multiplican por")
    print("     estos factores. Sin ellos el indice pareceria mas preciso de lo")
    print("     que es.")
    return salida


def calcular_indicadores(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega a nivel comunal los siete indicadores del indice.

    Ademas de los indicadores, guarda los tamanos de submuestra y los n
    efectivos de cada denominador. Sin ellos no se puede calcular el error
    estandar de cada estimacion comunal, y sin error estandar el ranking se
    lee como si fuera exacto cuando no lo es (ver src/05_incertidumbre.py).
    """
    # Codificacion Casen: sexo 1=hombre, 2=mujer; activ 1=ocupado,
    # 2=desocupado, 3=inactivo. Los negativos son no-respuesta.
    for col in ("esc", "y_trabajo", "y_autonomo"):
        df.loc[df[col] < 0, col] = np.nan

    df["es_mujer"] = df["sexo"] == 2
    df["edad_activa"] = df["edad"].between(15, 64)
    df["adulta"] = df["edad"] >= 25
    df["ocupado"] = df["activ"] == 1
    df["en_fuerza"] = df["activ"].isin([1, 2])
    df["es_jefe"] = df["pco1"] == 1
    df["tiene_ingreso_propio"] = df["y_autonomo"].fillna(0) > 0

    # Contexto territorial. Codificacion Casen: pobreza 1=extrema, 2=no
    # extrema, 3=no pobre; area 1=urbano, 2=rural.
    if "pobreza" in df:
        df["es_pobre"] = df["pobreza"].isin([1, 2]).astype(float)
    if "area" in df:
        df["es_rural"] = (df["area"] == 2).astype(float)

    filas = []
    for comuna, g in df.groupby("comuna"):
        mujeres = g[g["es_mujer"]]
        hombres = g[~g["es_mujer"]]
        m_activa = mujeres[mujeres["edad_activa"]]
        h_activa = hombres[hombres["edad_activa"]]

        m_ocup = m_activa[m_activa["ocupado"]]
        h_ocup = h_activa[h_activa["ocupado"]]

        ing_m = mediana_ponderada(m_ocup["y_trabajo"], m_ocup["expc"])
        ing_h = mediana_ponderada(h_ocup["y_trabajo"], h_ocup["expc"])

        # Jefatura femenina se mide sobre hogares, no personas: se conserva
        # con un registro por folio (el del jefe de hogar).
        jefes = g[g["es_jefe"]]

        # Denominadores reales de cada dimension del indice. Cada indicador se
        # calcula sobre un subconjunto distinto de mujeres, asi que su
        # precision tambien es distinta.
        m_15 = mujeres[mujeres["edad"] >= 15]
        m_25 = mujeres[mujeres["adulta"]]

        filas.append({
            "cod_comuna": int(comuna),
            "n_muestra": len(g),
            "n_mujeres_muestra": len(mujeres),
            "poblacion_expandida": g["expc"].sum(),

            # --- Insumos para el calculo de error estandar (05_incertidumbre) ---
            "n_mujeres_1564": len(m_activa),
            "n_mujeres_15mas": len(m_15),
            "n_mujeres_25mas": len(m_25),
            "n_mujeres_ocupadas": len(m_ocup),
            "n_hombres_ocupados": len(h_ocup),
            "neff_mujeres_1564": n_efectivo(m_activa["expc"]),
            "neff_mujeres_15mas": n_efectivo(m_15["expc"]),
            "neff_mujeres_25mas": n_efectivo(m_25["expc"]),
            # Dispersion intra-comunal de la escolaridad: la escolaridad es una
            # media, no una proporcion, asi que su error depende de cuanto
            # varian los anos de estudio dentro de la comuna.
            "sd_escolaridad_fem": float(m_25["esc"].std()),

            # 1. Participacion laboral femenina (15-64)
            "participacion_fem": ponderado(
                m_activa["en_fuerza"].astype(float), m_activa["expc"]),

            # 2. Tasa de ocupacion femenina (15-64)
            "ocupacion_fem": ponderado(
                m_activa["ocupado"].astype(float), m_activa["expc"]),

            # 3. Mujeres 15+ con ingreso autonomo propio
            "ingreso_propio_fem": ponderado(
                mujeres[mujeres["edad"] >= 15]["tiene_ingreso_propio"].astype(float),
                mujeres[mujeres["edad"] >= 15]["expc"]),

            # 4. Razon de ingreso laboral mujer/hombre (1 = paridad)
            "razon_ingreso_mh": ing_m / ing_h if ing_h and ing_h > 0 else np.nan,
            "ingreso_mediano_fem": ing_m,
            "ingreso_mediano_masc": ing_h,

            # 5. Jefatura de hogar femenina
            "jefatura_fem": ponderado(
                jefes["es_mujer"].astype(float), jefes["expc"]),

            # 6. Escolaridad promedio mujeres 25+
            "escolaridad_fem": ponderado(
                mujeres[mujeres["adulta"]]["esc"],
                mujeres[mujeres["adulta"]]["expc"]),

            # Condiciones estructurales de la comuna, medidas sobre los
            # hombres. Se usan en 04_comparador.py para definir comunas pares:
            # describen la fuerza economica local sin contener informacion
            # sobre el resultado de las mujeres, que es lo que se comparan.
            "ocupacion_masc": ponderado(
                h_activa["ocupado"].astype(float), h_activa["expc"]),
            "participacion_masc": ponderado(
                h_activa["en_fuerza"].astype(float), h_activa["expc"]),
            "escolaridad_masc": ponderado(
                hombres[hombres["adulta"]]["esc"],
                hombres[hombres["adulta"]]["expc"]),

            # Nivel de desarrollo de la comuna, medido sin mirar a las
            # mujeres. Junto con las tres variables masculinas de arriba
            # forman el espacio estructural de 07_indice_ajustado.py.
            "tasa_pobreza": ponderado(g["es_pobre"], g["expc"])
                            if "es_pobre" in g else np.nan,
            "pct_rural": ponderado(g["es_rural"], g["expc"])
                         if "es_rural" in g else np.nan,

            # 7. Brecha de escolaridad (mujeres - hombres, en anos)
            "brecha_escolaridad": (
                ponderado(mujeres[mujeres["adulta"]]["esc"],
                          mujeres[mujeres["adulta"]]["expc"])
                - ponderado(hombres[hombres["adulta"]]["esc"],
                            hombres[hombres["adulta"]]["expc"])
            ),
        })

    tabla = pd.DataFrame(filas)
    tabla["confiable"] = tabla["n_muestra"] >= MIN_MUESTRA
    return tabla


def calcular_por_mitades(df: pd.DataFrame) -> pd.DataFrame:
    """Repite el calculo sobre dos mitades aleatorias e independientes.

    Para que sirve
    --------------
    El indice y sus controles se estiman de las MISMAS personas. Si una comuna
    saco por azar hogares mas educados, suben a la vez la escolaridad femenina
    (que entra al indice) y la masculina (que es control), y la correlacion
    entre ambas queda inflada por ruido compartido, no por una relacion real.

    Con dos mitades independientes se puede medir cuanto vale esa inflacion:
    se compara el ajuste dentro de una misma mitad contra el ajuste cruzado
    entre mitades. Las dos tienen el mismo nivel de ruido, asi que la unica
    diferencia es si ese ruido esta compartido. Lo usa 07_indice_ajustado.py.

    La particion es por FOLIO, no por persona: partir un hogar dejaria a sus
    integrantes repartidos entre las dos mitades y volveria a compartir ruido,
    que es justo lo que se quiere evitar.
    """
    rng = np.random.default_rng(42)
    folios = df["folio"].unique()
    asignacion = pd.Series(rng.permutation(len(folios)) % 2, index=folios)

    partes = []
    for mitad in (0, 1):
        sub = df[df["folio"].map(asignacion) == mitad]
        t = calcular_indicadores(sub.copy())
        t["mitad"] = mitad
        partes.append(t)

    salida = pd.concat(partes, ignore_index=True)
    print(f"\nMitades independientes: {len(salida)} filas "
          f"({salida['cod_comuna'].nunique()} comunas x 2)")
    return salida


def main():
    df = cargar_casen()
    df = unir_geografia(df)

    tabla = calcular_indicadores(df)
    cut = cargar_cut()
    tabla = tabla.merge(cut, on="cod_comuna", how="left")

    # calcular_indicadores() dejo en df las columnas derivadas (es_mujer,
    # edad_activa, en_fuerza...), asi que el efecto de diseno se mide despues.
    (PROC / "efecto_diseno.json").write_text(
        json.dumps(efecto_diseno(df), indent=1), encoding="utf-8")

    orden = ["cod_comuna", "nombre_comuna", "cod_region", "nombre_region",
             "nombre_provincia", "n_muestra", "n_mujeres_muestra",
             "poblacion_expandida", "confiable"]
    resto = [c for c in tabla.columns if c not in orden]
    tabla = tabla[orden + resto].sort_values("cod_comuna")

    destino = PROC / "tabla_maestra_comunal.csv"
    tabla.to_csv(destino, index=False, encoding="utf-8-sig")

    mitades = calcular_por_mitades(df)
    mitades.to_csv(PROC / "tabla_maestra_mitades.csv",
                   index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print(f"TABLA MAESTRA -> {destino}")
    print("=" * 70)
    print(f"Comunas totales:            {len(tabla)}")
    print(f"Comunas confiables (n>={MIN_MUESTRA}): {tabla['confiable'].sum()}")
    print(f"Comunas descartadas:        {(~tabla['confiable']).sum()}")
    print(f"Poblacion expandida total:  {tabla['poblacion_expandida'].sum():,.0f}")

    # El filtro cuenta la muestra COMPLETA, pero el indice se calcula solo
    # sobre mujeres. Conviene ver el tamano del denominador que manda.
    ok = tabla[tabla["confiable"]]
    print(f"\nMujeres de 15 a 64 en las comunas que pasan el filtro:")
    print(f"  minimo {ok['n_mujeres_1564'].min():.0f}   "
          f"mediana {ok['n_mujeres_1564'].median():.0f}   "
          f"maximo {ok['n_mujeres_1564'].max():.0f}")
    print(f"  comunas con menos de 100 mujeres 15-64: "
          f"{int((ok['n_mujeres_1564'] < 100).sum())} de {len(ok)}")
    print(f"  -> el filtro MIN_MUESTRA mira la muestra total, no la femenina.")
    print(f"     Estas comunas no se excluyen, pero su error estandar es grande")
    print(f"     y 05_incertidumbre.py las marca como poco precisas.")
    print("\nMuestra de la tabla:")
    print(tabla.head(10).to_string(index=False))
    print("\nNulos por indicador:")
    print(tabla.isna().sum()[lambda s: s > 0])


if __name__ == "__main__":
    main()
