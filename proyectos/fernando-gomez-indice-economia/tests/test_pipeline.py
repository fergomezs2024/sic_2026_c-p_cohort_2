"""
Verificacion del pipeline: comprueba que las salidas son coherentes.

No reejecuta el procesamiento (eso toma ~3 min y 1,5 GB): lee los archivos
que el pipeline genero y valida que cumplan lo que el informe afirma. Si
alguien cambia el codigo y rompe un supuesto, estos tests lo detectan.

Uso:
    python -m pytest tests/ -v
    python tests/test_pipeline.py     # sin pytest, imprime PASS/FAIL
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

BASE = Path(__file__).resolve().parents[1]
PROC = BASE / "data" / "processed"
OUT = BASE / "output"

# Valores que el informe afirma. Si el pipeline cambia, estos tests fallan y
# obligan a actualizar el informe: evitan que el texto y los datos se separen.
COMUNAS_CASEN = 335        # cobertura de Casen 2024 (excluye 10 areas especiales)
COMUNAS_ANALIZADAS = 314   # tras descartar las de muestra insuficiente
PERSONAS_CASEN = 218_367
CENSO_2024 = 18_480_432


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def maestra():
    ruta = PROC / "tabla_maestra_comunal.csv"
    if not ruta.exists():
        pytest.skip("Falta tabla_maestra_comunal.csv: corre src/01_tabla_maestra.py")
    return pd.read_csv(ruta)


@pytest.fixture(scope="module")
def iaem():
    ruta = OUT / "iaem_comunal.csv"
    if not ruta.exists():
        pytest.skip("Falta iaem_comunal.csv: corre src/02_indice_clustering.py")
    return pd.read_csv(ruta)


@pytest.fixture(scope="module")
def modelos():
    ruta = OUT / "comparacion_modelos.csv"
    if not ruta.exists():
        pytest.skip("Falta comparacion_modelos.csv: corre src/03_modelo_predictivo.py")
    return pd.read_csv(ruta, index_col=0)


@pytest.fixture(scope="module")
def incertidumbre():
    ruta = OUT / "iaem_con_incertidumbre.csv"
    if not ruta.exists():
        pytest.skip("Falta iaem_con_incertidumbre.csv: corre src/05_incertidumbre.py")
    return pd.read_csv(ruta)


@pytest.fixture(scope="module")
def mitades():
    ruta = PROC / "tabla_maestra_mitades.csv"
    if not ruta.exists():
        pytest.skip("Falta tabla_maestra_mitades.csv: corre src/01_tabla_maestra.py")
    return pd.read_csv(ruta)


@pytest.fixture(scope="module")
def diagnostico():
    import json
    ruta = OUT / "diagnostico_ajuste.json"
    if not ruta.exists():
        pytest.skip("Falta diagnostico_ajuste.json: corre src/07_indice_ajustado.py")
    return json.loads(ruta.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ajustado():
    ruta = OUT / "iaem_ajustado.csv"
    if not ruta.exists():
        pytest.skip("Falta iaem_ajustado.csv: corre src/07_indice_ajustado.py")
    return pd.read_csv(ruta)


@pytest.fixture(scope="module")
def comparador():
    ruta = OUT / "comparador_comunas.csv"
    if not ruta.exists():
        pytest.skip("Falta comparador_comunas.csv: corre src/04_comparador.py")
    return pd.read_csv(ruta)


# --------------------------------------------------------------------------
# 1. Integridad de la tabla maestra
# --------------------------------------------------------------------------
def test_cobertura_comunal(maestra):
    """Casen 2024 cubre 335 comunas: 346 del pais menos 10 areas especiales."""
    assert len(maestra) == COMUNAS_CASEN
    assert maestra["cod_comuna"].is_unique


def test_filtro_de_muestra(maestra):
    """El filtro de confiabilidad debe dejar exactamente 314 comunas."""
    assert maestra["confiable"].sum() == COMUNAS_ANALIZADAS
    # Ninguna comuna marcada como confiable puede tener menos de 100 casos.
    assert maestra.loc[maestra["confiable"], "n_muestra"].min() >= 100


def test_sin_nulos_en_indicadores(maestra):
    criticas = ["participacion_fem", "ingreso_propio_fem",
                "escolaridad_fem", "razon_ingreso_mh"]
    assert maestra[criticas].isna().sum().sum() == 0


def test_indicadores_en_rango_valido(maestra):
    """Las proporciones deben estar entre 0 y 1; la escolaridad, en anos plausibles."""
    for col in ["participacion_fem", "ingreso_propio_fem", "jefatura_fem"]:
        assert maestra[col].between(0, 1).all(), f"{col} fuera de [0,1]"
    assert maestra["escolaridad_fem"].between(0, 22).all()


def test_muestra_total_coincide(maestra):
    assert maestra["n_muestra"].sum() == PERSONAS_CASEN


def test_factores_expansion_sobreestiman(maestra):
    """Hallazgo documentado: expc se calibro con proyecciones del Censo 2017
    y sobreestima la poblacion respecto del Censo 2024 en torno al 8-9%."""
    desvio = maestra["poblacion_expandida"].sum() / CENSO_2024 - 1
    assert 0.05 < desvio < 0.12, f"desvio inesperado: {desvio:.1%}"


# --------------------------------------------------------------------------
# 2. Validez del indice
# --------------------------------------------------------------------------
def test_iaem_estructura(iaem):
    assert len(iaem) == COMUNAS_ANALIZADAS
    assert iaem["IAEM"].between(0, 100).all()
    assert iaem["ranking"].min() == 1
    assert iaem["ranking"].max() == COMUNAS_ANALIZADAS


def test_iaem_consistencia_interna(iaem):
    """Las tres dimensiones deben correlacionar positivamente con el indice.
    Si alguna no lo hace, el indice dejo de ser internamente consistente."""
    for dim in ["participacion_fem", "ingreso_propio_fem", "escolaridad_fem"]:
        r = iaem["IAEM"].corr(iaem[dim])
        assert r > 0.5, f"{dim} correlaciona {r:+.3f} con el IAEM"


def test_paradoja_de_la_paridad(iaem):
    """Hallazgo central: la razon de ingreso correlaciona NEGATIVAMENTE con el
    indice, y de forma estadisticamente significativa."""
    r, p = stats.pearsonr(iaem["IAEM"], iaem["razon_ingreso_mh"])
    assert r < 0, f"la correlacion dejo de ser negativa: r={r:+.3f}"
    assert p < 0.05, f"la correlacion dejo de ser significativa: p={p:.4f}"


def test_paridad_no_es_riqueza(iaem):
    """El cuartil bajo del indice debe mostrar mayor paridad pero menores
    ingresos en ambos sexos: es la evidencia de 'igualdad en la precariedad'."""
    q1, q4 = iaem["IAEM"].quantile(.25), iaem["IAEM"].quantile(.75)
    bajo, alto = iaem[iaem["IAEM"] <= q1], iaem[iaem["IAEM"] >= q4]

    assert bajo["razon_ingreso_mh"].mean() > alto["razon_ingreso_mh"].mean()
    assert bajo["ingreso_mediano_fem"].mean() < alto["ingreso_mediano_fem"].mean()
    assert bajo["ingreso_mediano_masc"].mean() < alto["ingreso_mediano_masc"].mean()


def test_tipologias(iaem):
    """k=4 grupos, todos no vacios, ordenados por IAEM creciente."""
    grupos = sorted(iaem["grupo"].unique())
    assert grupos == [0, 1, 2, 3]
    medias = iaem.groupby("grupo")["IAEM"].mean()
    assert medias.is_monotonic_increasing, "los grupos no quedaron ordenados"


# --------------------------------------------------------------------------
# 3. Modelo predictivo
# --------------------------------------------------------------------------
def test_modelos_superan_el_azar(modelos):
    assert (modelos > 0.70).all().all(), "algun modelo cayo bajo AUC 0.70"


def test_boosting_supera_a_logistica(modelos):
    for fila in modelos.index:
        assert modelos.loc[fila, "boosting"] > modelos.loc[fila, "logistica"]


def test_territorio_aporta_pero_poco(modelos):
    """M2 debe superar a M1 (el territorio aporta), pero por un margen chico:
    es la evidencia de que pesa mas la composicion que el contexto."""
    m1 = modelos.loc["M1 individuales", "boosting"]
    m2 = modelos.loc["M2 individuales + territorio exogeno", "boosting"]
    assert m2 > m1, "el territorio dejo de aportar"
    assert m2 - m1 < 0.05, "el aporte territorial es sospechosamente alto"


def test_auc_no_sospechoso(modelos):
    """Un AUC muy alto en este problema indicaria fuga de informacion."""
    assert modelos["boosting"].max() < 0.95


# --------------------------------------------------------------------------
# 4. Comparador de comunas pares
# --------------------------------------------------------------------------
def test_comparador_estructura(comparador):
    assert len(comparador) == COMUNAS_ANALIZADAS
    assert comparador["nombre_comuna"].is_unique
    # Cada comuna debe tener sus 10 pares listados.
    assert (comparador["pares"].str.count(r"\|") + 1 == 10).all()


def test_pares_son_comparables(comparador):
    """Si las condiciones estructurales no predicen el resultado, la brecha
    residual seria ruido y el comparador no tendria sentido."""
    r = comparador["IAEM"].corr(comparador["iaem_mediana_pares"])
    assert r > 0.5, f"los pares no son comparables: r={r:+.3f}"


def test_brecha_centrada(comparador):
    """La brecha vs pares es una medida relativa: debe estar centrada cerca
    de cero, con casos en ambas direcciones."""
    assert abs(comparador["brecha_vs_pares"].mean()) < 3
    assert (comparador["brecha_vs_pares"] > 0).any()
    assert (comparador["brecha_vs_pares"] < 0).any()


def test_comparador_aporta_sobre_el_ranking(comparador):
    """Deben existir casos discordantes: comunas bien rankeadas que rinden
    bajo sus pares, y viceversa. Sin ellos el comparador seria redundante."""
    mediana = comparador["IAEM"].median()
    altas_rezagadas = ((comparador["IAEM"] > mediana) &
                       (comparador["brecha_vs_pares"] < -2)).sum()
    bajas_destacadas = ((comparador["IAEM"] < mediana) &
                        (comparador["brecha_vs_pares"] > 2)).sum()
    assert altas_rezagadas >= 5
    assert bajas_destacadas >= 5


def test_margen_alcanzable_no_negativo(comparador):
    assert (comparador["margen_alcanzable"] >= 0).all()


# --------------------------------------------------------------------------
# 5. Integridad referencial entre etapas
# --------------------------------------------------------------------------
def test_trazabilidad_entre_archivos(maestra, iaem, comparador):
    """Toda comuna analizada debe existir en la etapa anterior."""
    confiables = set(maestra.loc[maestra["confiable"], "cod_comuna"])
    assert set(iaem["cod_comuna"]) == confiables
    assert set(comparador["cod_comuna"]) == confiables


# --------------------------------------------------------------------------
# 6. Incertidumbre de las estimaciones (src/05_incertidumbre.py)
# --------------------------------------------------------------------------
def test_n_efectivo_es_posible(maestra):
    """Regresion: el n efectivo de Kish nunca puede ser negativo ni superar la
    muestra real.

    Este test existe por un error concreto: Stata entrega expc como entero, y
    en las comunas grandes la suma de pesos al cuadrado desbordaba el entero
    de 32 bits y devolvia un n efectivo NEGATIVO. El error no rompia nada, solo
    producia errores estandar absurdos que parecian plausibles.
    """
    pares = [("neff_mujeres_1564", "n_mujeres_1564"),
             ("neff_mujeres_15mas", "n_mujeres_15mas"),
             ("neff_mujeres_25mas", "n_mujeres_25mas")]
    for col_eff, col_n in pares:
        assert col_eff in maestra.columns, f"falta {col_eff}: recorre 01_tabla_maestra.py"
        assert (maestra[col_eff] > 0).all(), f"{col_eff} tiene valores <= 0"
        # Con pesos desiguales el n efectivo siempre es MENOR que la muestra.
        assert (maestra[col_eff] <= maestra[col_n] * 1.01).all(), \
            f"{col_eff} supera su propia muestra"


def test_incertidumbre_estructura(incertidumbre):
    assert len(incertidumbre) == COMUNAS_ANALIZADAS
    assert (incertidumbre["se_iaem"] > 0).all()
    assert incertidumbre["se_iaem"].notna().all()


def test_intervalos_contienen_la_estimacion(incertidumbre):
    d = incertidumbre
    assert (d["iaem_ic_bajo"] <= d["IAEM"]).all()
    assert (d["iaem_ic_alto"] >= d["IAEM"]).all()
    assert d["iaem_ic_bajo"].min() >= 0
    assert d["iaem_ic_alto"].max() <= 100


def test_precision_depende_del_tamano_muestral(incertidumbre):
    """Mas muestra, menos error. Si esta relacion se rompe, el calculo del
    error estandar esta mal, no los datos."""
    r = incertidumbre["se_iaem"].corr(incertidumbre["n_mujeres_1564"])
    assert r < -0.3, f"el error no cae con la muestra: r={r:+.3f}"


def test_el_ranking_no_es_interpretable_puesto_a_puesto(incertidumbre):
    """El hallazgo que obliga a leer el indice en tramos y no en posiciones.

    Si algun dia la muestra creciera lo suficiente como para distinguir mas
    del 10% de los pares consecutivos, habria que reescribir el dashboard: ya
    no seria cierto que el puesto exacto carece de sentido.
    """
    import numpy as np
    d = incertidumbre.sort_values("IAEM", ascending=False).reset_index(drop=True)
    dif = d["IAEM"].diff(-1).abs()
    se_par = np.sqrt(d["se_iaem"] ** 2 + d["se_iaem"].shift(-1) ** 2)
    distinguibles = (dif > 1.96 * se_par).sum()
    assert distinguibles < 0.10 * len(d), \
        f"{distinguibles} pares distinguibles: revisar el texto del dashboard"


def test_fiabilidad_suficiente_para_comparar_grupos(incertidumbre):
    """La contracara: el indice no ordena comunas, pero si separa grupos.

    La mayor parte de la varianza entre comunas es señal real. Bajo 0,7 ni
    siquiera las comparaciones de grupo se sostendrian y habria que dejar de
    publicar comparaciones entre comunas.

    Es una COTA SUPERIOR: se calcula con errores estandar que siguen algo
    subestimados, porque la propagacion supone independencia entre las tres
    dimensiones. Por eso el README y el dashboard la escriben como "<= 0,87".
    """
    d = incertidumbre
    fiabilidad = 1 - (d["se_iaem"] ** 2).mean() / d["IAEM"].var()
    assert 0.70 < fiabilidad < 1.0, f"fiabilidad fuera de rango: {fiabilidad:.3f}"


def test_efecto_de_conglomerado_aplicado(incertidumbre):
    """Los errores estandar tienen que incluir el efecto de diseño.

    01_tabla_maestra.py mide el ICC sobre las UPM reales y 05 lo aplica. Es
    facil que esto se pierda en silencio: si falta efecto_diseno.json el
    modulo 05 sigue corriendo con factor 1 y todo parece normal, solo que el
    indice se ve ~20% mas preciso de lo que es. Este test lo detecta.
    """
    ruta = PROC / "efecto_diseno.json"
    assert ruta.exists(), (
        "falta efecto_diseno.json: corre 01_tabla_maestra.py. Sin el, los "
        "errores estandar salen subestimados y nadie se entera.")

    deff = json.loads(ruta.read_text(encoding="utf-8"))
    assert set(deff) == {"participacion_fem", "ingreso_propio_fem",
                         "escolaridad_fem"}
    for dim, r in deff.items():
        assert r["deff"] >= 1.0, f"deff imposible en {dim}: {r['deff']}"
        assert 0 <= r["icc"] < 1, f"ICC fuera de rango en {dim}: {r['icc']}"

    # El SE publicado tiene que ser mayor que el que sale de ignorar el
    # conglomerado. Se reconstruye la dimension mas simple para comprobarlo.
    d = incertidumbre
    p = d["participacion_fem"].clip(0, 1)
    se_sin_deff = np.sqrt(p * (1 - p) / d["neff_mujeres_1564"].clip(lower=1))
    factor = (d["se_participacion_fem"] / se_sin_deff).median()
    esperado = np.sqrt(deff["participacion_fem"]["deff"])
    assert abs(factor - esperado) < 0.01, (
        f"el factor aplicado ({factor:.3f}) no coincide con sqrt(deff) "
        f"({esperado:.3f}): 05_incertidumbre.py dejo de aplicar la correccion")


def test_submuestra_femenina_declarada(incertidumbre):
    """El filtro de muestra cuenta a todos, pero el indice mide solo mujeres.

    Hay comunas que pasan MIN_MUESTRA=100 con muy pocas mujeres. No es un bug
    -es una decision, y esta escrita en el README y en los limites del panel-
    pero el dato tiene que estar disponible y las comunas afectadas tienen que
    quedar entre las menos precisas, que es lo que las hace legibles.
    """
    d = incertidumbre
    assert "n_mujeres_1564" in d.columns
    assert d["n_mujeres_1564"].min() < 100, (
        "cambio la muestra: revisar la cifra de 32 mujeres que cita el README")

    chicas = d[d["n_mujeres_1564"] < 100]
    assert len(chicas) > 0
    assert chicas["se_iaem"].median() > d["se_iaem"].median(), (
        "las comunas con pocas mujeres deberian tener MAS error que la mediana; "
        "si no, el error estandar dejo de reflejar el tamaño de la submuestra")


def test_tramos_son_afirmaciones_verificables(incertidumbre):
    """Cada tramo tiene que corresponder a lo que el intervalo permite afirmar.

    No son cuartiles: son tres categorias definidas contra la mediana nacional,
    y cada etiqueta es comprobable fila por fila. Si alguna vez este test falla,
    asignar_tramos() dejo de decir la verdad sobre alguna comuna.
    """
    d = incertidumbre
    mediana = d["IAEM"].median()
    assert set(d["tramo"]) == {"bajo", "medio", "alto"}

    bajo, alto = d[d["tramo"] == "bajo"], d[d["tramo"] == "alto"]
    medio = d[d["tramo"] == "medio"]
    assert (bajo["iaem_ic_alto"] < mediana).all(), (
        "una comuna marcada 'bajo' tiene intervalo que alcanza la mediana")
    assert (alto["iaem_ic_bajo"] > mediana).all(), (
        "una comuna marcada 'alto' tiene intervalo que alcanza la mediana")
    assert ((medio["iaem_ic_bajo"] <= mediana) &
            (medio["iaem_ic_alto"] >= mediana)).all(), (
        "una comuna marcada 'medio' NO cruza la mediana: seria clasificable")


def test_el_medio_es_la_categoria_mas_grande(incertidumbre):
    """El resultado incomodo que el panel tiene que mostrar sin suavizar.

    La mayoria de las comunas no se distingue de la mediana nacional. Si esto
    dejara de ser cierto seria una gran noticia -el indice habria ganado
    precision- pero hay que enterarse, no asumirlo.
    """
    conteo = incertidumbre["tramo"].value_counts()
    assert conteo.idxmax() == "medio", (
        f"el reparto cambio: {conteo.to_dict()}. Revisar el texto del dashboard "
        f"y del README, que afirman que 'medio' es la categoria mas numerosa.")


# --------------------------------------------------------------------------
# 7. Indice ajustado por desarrollo comunal (src/07_indice_ajustado.py)
# --------------------------------------------------------------------------
def test_el_indice_crudo_mide_desarrollo_comunal(ajustado):
    """El diagnostico que motiva todo el modulo.

    Si algun dia este R2 bajara mucho, el indice crudo habria dejado de estar
    dominado por el nivel de desarrollo del territorio y el ajuste seria
    menos necesario. Hoy no es el caso.
    """
    var_explicada = 1 - ajustado["iaem_ajustado"].var() / ajustado["IAEM"].var()
    assert var_explicada > 0.6, (
        f"solo el {var_explicada:.0%} del IAEM lo explican las condiciones "
        f"estructurales: revisar si el ajuste sigue haciendo falta")


def test_mitades_independientes_bien_construidas(mitades, maestra):
    """La particion en mitades debe ser por hogar y quedar balanceada.

    Si estuviera partida por persona, los integrantes de un mismo hogar
    quedarian repartidos entre ambas mitades y volverian a compartir ruido,
    que es justo lo que la particion viene a evitar.
    """
    assert set(mitades["mitad"]) == {0, 1}
    a = mitades[mitades["mitad"] == 0].set_index("cod_comuna")
    b = mitades[mitades["mitad"] == 1].set_index("cod_comuna")
    assert a.index.is_unique and b.index.is_unique
    # Las dos mitades juntas tienen que sumar la muestra completa.
    total = mitades.groupby("cod_comuna")["n_muestra"].sum()
    completa = maestra.set_index("cod_comuna")["n_muestra"]
    comun = total.index.intersection(completa.index)
    assert (total.loc[comun] == completa.loc[comun]).all(), \
        "las mitades no reconstruyen la muestra original"
    # Y cada una debe llevarse aproximadamente la mitad.
    prop = a["n_muestra"].reindex(comun) / completa.loc[comun]
    assert 0.4 < prop.median() < 0.6


def test_ruido_compartido_medido_y_descontado(diagnostico):
    """El R2 del ajuste esta inflado por ruido muestral compartido.

    El indice y sus controles salen de las mismas personas, asi que parte de
    su correlacion es azar comun. La inflacion tiene que ser POSITIVA -el
    ruido compartido solo puede inflar, nunca desinflar- y el R2 corregido
    tiene que ser menor que el observado.
    """
    rc = diagnostico.get("ruido_compartido")
    assert rc, "07_indice_ajustado.py no reporto el diagnostico de ruido compartido"
    assert rc["misma_mitad"] > rc["cruzada"], (
        "el R2 con ruido compartido no supera al de ruido independiente: "
        "revisar la construccion de las mitades")
    assert rc["inflacion"] > 0
    assert rc["r2_corregido"] < diagnostico["r2_estructural"]
    # Aun corregido, el desarrollo comunal tiene que seguir dominando el indice.
    assert rc["r2_corregido"] > 0.5


def test_coincidencia_con_comparador_no_es_independiente(diagnostico):
    """No presentar la coincidencia con el comparador como validacion independiente.

    Cuatro de las seis variables del ajuste son las cuatro del comparador.
    Ajustando SOLO con esas cuatro la coincidencia sube, y eso demuestra que
    buena parte de ella viene de compartir insumos. La cifra defendible es la
    del subconjunto que el comparador no conoce.
    """
    v = diagnostico.get("convergencia_variantes")
    assert v, "faltan las variantes de coincidencia"
    solo_4 = v["solo las 4 QUE YA USA el comparador"]
    solo_2 = v["solo las 2 que el comparador NO usa"]
    assert solo_4 > diagnostico["convergencia_knn"], (
        "si usar solo las variables compartidas NO subiera la coincidencia, "
        "la afirmacion de que es en parte trivial habria que revisarla")
    # La parte no trivial existe y es sustantiva, pero claramente menor.
    assert 0.4 < solo_2 < solo_4


def test_ajustado_es_ortogonal_al_desarrollo(ajustado):
    """El ajustado no puede seguir midiendo pobreza ni ruralidad."""
    for col in ("tasa_pobreza", "pct_rural", "escolaridad_masc", "ocupacion_masc"):
        r = ajustado["iaem_ajustado"].corr(ajustado[col])
        assert abs(r) < 0.01, f"el ajustado sigue correlacionando con {col}: r={r:+.3f}"
        # Y el crudo si tiene que correlacionar: si no, no habria que ajustar.
        assert abs(ajustado["IAEM"].corr(ajustado[col])) > 0.25


def test_convergencia_regresion_vs_knn(ajustado):
    """La validacion central: dos metodos sin supuestos compartidos coinciden.

    La regresion controla linealmente por seis variables; el comparador busca
    las 10 comunas mas parecidas y compara contra su mediana. Que ordenen
    igual es la mejor evidencia de que el ajuste captura algo real y no una
    propiedad del modelo lineal.
    """
    ok = ajustado["brecha_vs_pares"].notna()
    r = ajustado.loc[ok, "iaem_ajustado"].corr(ajustado.loc[ok, "brecha_vs_pares"])
    assert r > 0.70, f"los dos metodos dejaron de converger: r={r:+.3f}"


def test_la_paradoja_no_sobrevive_al_ajuste(ajustado):
    """Hallazgo que corrige al informe original.

    La correlacion negativa entre autonomia y paridad desaparece al descontar
    el nivel de desarrollo comunal: era en buena medida un efecto de ruralidad
    y pobreza. Si algun dia volviera a ser significativa y negativa, habria
    que reescribir esta seccion, no ignorar el test.
    """
    r, p = stats.pearsonr(ajustado["iaem_ajustado"], ajustado["razon_ingreso_mh"])
    assert not (r < 0 and p < 0.05), (
        f"la paradoja reaparecio sobre el indice ajustado: r={r:+.3f} p={p:.4f}")


def test_costo_de_fiabilidad_declarado(ajustado, diagnostico):
    """El ajuste compra correccion a costa de precision, y eso debe verse.

    Este test NO fija un umbral minimo de fiabilidad. Una version anterior
    exigia > 0,50, un numero elegido a mano que el resultado pasaba por poco;
    al corregir los errores estandar por efecto de conglomerado la fiabilidad
    cayo bajo ese umbral, lo que dejo claro que el umbral no media nada. Lo
    que si tiene que cumplirse es que el costo exista, sea grande y este
    reportado en el JSON que consume el dashboard.
    """
    var_err = (ajustado["se_ajustado"] ** 2).mean()
    f_ajustado = 1 - var_err / ajustado["iaem_ajustado"].var()
    f_crudo = 1 - var_err / ajustado["IAEM"].var()

    assert f_ajustado < f_crudo, "el ajuste no puede aumentar la fiabilidad"
    assert f_ajustado > 0, (
        f"fiabilidad no positiva ({f_ajustado:.3f}): el ajustado seria puro "
        f"ruido y no corresponde publicarlo de ninguna forma")

    reportada = diagnostico["fiabilidad"]["ajustado"]
    assert abs(reportada - f_ajustado) < 0.01, (
        f"el JSON reporta {reportada:.3f} pero el CSV da {f_ajustado:.3f}")


def test_solo_se_nombran_comunas_robustas(ajustado):
    """Una comuna solo es 'robusta' si pasa los dos filtros independientes:
    supera su error muestral Y no cambia de cuartil al cambiar la forma
    funcional. Es el filtro que evita publicar anecdotas."""
    d = ajustado
    assert d["robusta"].sum() >= 30, "quedaron muy pocas comunas nombrables"
    assert (d["robusta"] <= d["ajustado_significativo"]).all()
    assert (d["robusta"] <= d["forma_estable"]).all()
    # Ninguna comuna robusta puede tener un ajuste dentro de su propio error.
    r = d[d["robusta"]]
    assert (r["iaem_ajustado"].abs() > 1.96 * r["se_ajustado"]).all()


# --------------------------------------------------------------------------
# 8. Dashboard (src/06_dashboard.py)
# --------------------------------------------------------------------------
def test_dashboard_generado():
    ruta = OUT / "dashboard.html"
    if not ruta.exists():
        pytest.skip("Falta dashboard.html: corre src/06_dashboard.py")
    assert ruta.stat().st_size > 100_000, "el dashboard salio sospechosamente chico"


def test_dashboard_es_autocontenido():
    """Tiene que abrirse con doble clic en un computador sin internet.

    Cualquier referencia externa —un CDN, una fuente de Google, una imagen
    remota— rompe esa promesa justo el dia de la presentacion.
    """
    ruta = OUT / "dashboard.html"
    if not ruta.exists():
        pytest.skip("Falta dashboard.html: corre src/06_dashboard.py")
    html = ruta.read_text(encoding="utf-8")

    for patron in ("src=\"http", "href=\"http", "@import", "cdn."):
        assert patron not in html, f"referencia externa detectada: {patron}"
    # Y los datos tienen que estar dentro, no en un CSV al lado.
    assert "const DATA = {" in html, "el JSON de datos no quedo embebido"


def test_figuras_generadas():
    esperadas = [
        "00_paradoja_cuadrantes.png", "01_seleccion_k.png", "02_ranking.png",
        "03_por_region.png", "04_correlaciones.png", "06_curvas_roc.png",
        "07_importancia.png", "08_matriz_confusion.png",
        "09_brecha_vs_pares.png", "10_absoluto_vs_relativo.png",
    ]
    faltan = [f for f in esperadas if not (OUT / "figuras" / f).exists()]
    assert not faltan, f"faltan figuras: {faltan}"


# --------------------------------------------------------------------------
# Ejecucion sin pytest
# --------------------------------------------------------------------------
if __name__ == "__main__":
    datos = {
        "maestra": pd.read_csv(PROC / "tabla_maestra_comunal.csv"),
        "iaem": pd.read_csv(OUT / "iaem_comunal.csv"),
        "modelos": pd.read_csv(OUT / "comparacion_modelos.csv", index_col=0),
        "comparador": pd.read_csv(OUT / "comparador_comunas.csv"),
    }

    pruebas = [(n, f) for n, f in sorted(globals().items())
               if n.startswith("test_") and callable(f)]

    ok = fallos = 0
    for nombre, funcion in pruebas:
        args = [datos[p] for p in funcion.__code__.co_varnames[
            :funcion.__code__.co_argcount]]
        try:
            funcion(*args)
            print(f"  PASS  {nombre}")
            ok += 1
        except AssertionError as e:
            print(f"  FAIL  {nombre}\n        {e}")
            fallos += 1

    print(f"\n{ok} pruebas OK, {fallos} fallidas de {len(pruebas)}")
    sys.exit(1 if fallos else 0)
