"""
El IAEM ajustado por el nivel de desarrollo de la comuna.

El problema que resuelve
------------------------
El IAEM crudo tiene un defecto que no se ve hasta que se busca. Basta
regresarlo contra variables que NO miden a ninguna mujer -tasa de pobreza,
ruralidad, escolaridad e ingreso de los hombres, ocupacion masculina y tamano
poblacional- para obtener un R2 de 0,76.

Esa cifra hay que corregirla antes de citarla. El indice y sus controles se
estiman de las MISMAS personas, asi que comparten ruido de muestreo: una
comuna que por azar encuesto hogares mas educados sube a la vez su escolaridad
femenina (que entra al indice) y la masculina (que es control). Medido contra
dos mitades independientes de la muestra, ese ruido compartido infla el R2 en
0,11. El numero honesto es 0,65.

Aun corregido, dos tercios de lo que el indice ordena no es autonomia
economica femenina: es el nivel de desarrollo del territorio. Nunoa no
encabeza el ranking por lo que hace con sus mujeres; lo encabeza porque es
Nunoa. El indice responde "donde viven mejor las mujeres", que es una pregunta
legitima pero distinta de la que dice responder.

La correccion
-------------
Se regresa el IAEM contra las condiciones estructurales y se conserva el
RESIDUO: cuanta autonomia femenina logra la comuna por encima -o por debajo-
de lo que su nivel de desarrollo predice. Por construccion el resultado es
ortogonal a la pobreza, a la ruralidad y al mercado laboral masculino.

El espacio de control incluye SOLO variables que no son resultados de mujeres.
Esto no es una precaucion menor: si se controlara por escolaridad femenina se
estaria descontando parte del fenomeno que se quiere medir.

Relacion con el comparador (04)
-------------------------------
El comparador hace un ajuste parecido por otro camino: compara cada comuna con
sus 10 vecinas mas parecidas en condiciones estructurales. Los resultados
coinciden en r = 0,82, y es tentador presentarlo como validacion independiente.

No lo es, y conviene decirlo de entrada: CUATRO de las seis variables de este
modulo son exactamente las cuatro que usa el comparador. Con el mismo espacio
de entrada, coincidir es en buena medida aritmetica -de hecho, ajustando solo
con esas cuatro la coincidencia SUBE a 0,90-. Lo que la comparacion si
demuestra es que el resultado no depende de la forma funcional: una recta y
una vecindad k-NN son maquinarias muy distintas y ordenan igual.

La parte no trivial se mide ajustando solo con las dos variables que el
comparador no conoce, pobreza y ruralidad: ahi la coincidencia baja a 0,61.
Sigue siendo alta, y esa es la cifra defendible.

Lo que se pierde en el camino
-----------------------------
El ajuste tiene un costo estadistico que hay que declarar. Al quitar la mayor
parte de la varianza queda un residuo chico, pero el error de muestreo de cada
comuna sigue siendo el mismo de antes. La fiabilidad cae, y bastante.

Esa fiabilidad es ademas OPTIMISTA. Se calcula usando el error del IAEM, pero
los controles tambien se estiman con error, y ese error entra al residuo. La
cifra real es menor que la que se reporta; no se corrige porque estimarla
bien exigiria replicas del diseno muestral que no se tiene.

Lo mismo vale para los conteos de comunas "significativas" y "robustas": su
intervalo hereda el error del indice crudo sin sumarle el de estimar los seis
coeficientes, asi que ambos numeros son un techo. Se reportan como tales.

Por la misma razon, "ortogonal a la pobreza" significa ortogonal a la pobreza
MEDIDA. Con controles medidos con error, la regresion sub-corrige, asi que el
residuo conserva algo de desarrollo comunal. Menos que el indice crudo, pero
no cero.

Ese es el intercambio: el indice crudo mide con precision algo que no es del
todo lo que se quiere; el ajustado mide con menos precision algo mas cercano.

Uso:  python src/07_indice_ajustado.py
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from utils import FIG, OUT, PROC

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Espacio estructural: el nivel de desarrollo de la comuna, medido sin usar
# ningun resultado de mujeres. Cambiar esta lista cambia el significado del
# indice ajustado, asi que cada entrada esta justificada.
ESTRUCTURALES = {
    # Etiquetas de cara al usuario: van al JSON que consume el dashboard, asi
    # que llevan tildes. Se evitan simbolos fuera de cp1252 (como el de mayor
    # o igual) porque estas cadenas tambien se imprimen en consola.
    "tasa_pobreza":         "Tasa de pobreza por ingresos de la comuna",
    "pct_rural":            "Proporción de población rural",
    "escolaridad_masc":     "Escolaridad de los hombres de 25 o más",
    "ingreso_mediano_masc": "Ingreso laboral mediano de los hombres",
    "ocupacion_masc":       "Tasa de ocupación masculina 15-64",
    "log_poblacion":        "Tamaño poblacional (log)",
}

sns.set_theme(style="whitegrid", palette="muted")


def preparar() -> pd.DataFrame:
    maestra = pd.read_csv(PROC / "tabla_maestra_comunal.csv")
    inc = pd.read_csv(OUT / "iaem_con_incertidumbre.csv")
    comp = pd.read_csv(OUT / "comparador_comunas.csv")

    faltan = [c for c in ("tasa_pobreza", "pct_rural") if c not in maestra.columns]
    if faltan:
        raise SystemExit(
            f"La tabla maestra no trae {faltan}. Volve a correr "
            f"'python src/01_tabla_maestra.py' con la version actual del script."
        )

    d = inc.merge(
        maestra[["cod_comuna", "tasa_pobreza", "pct_rural", "escolaridad_masc",
                 "ingreso_mediano_masc", "ocupacion_masc", "poblacion_expandida"]],
        on="cod_comuna", how="inner", suffixes=("", "_m"))
    d = d.merge(comp[["cod_comuna", "brecha_vs_pares"]], on="cod_comuna", how="left")
    d["log_poblacion"] = np.log(d["poblacion_expandida"])
    return d.reset_index(drop=True)


def ajustar(d: pd.DataFrame):
    """Regresa el IAEM contra el espacio estructural y guarda el residuo."""
    X = sm.add_constant(d[list(ESTRUCTURALES)])
    modelo = sm.OLS(d["IAEM"], X).fit()

    d["iaem_esperado"] = modelo.fittedvalues
    d["iaem_ajustado"] = modelo.resid

    print("=" * 74)
    print("CUANTO DEL INDICE EXPLICA EL DESARROLLO DE LA COMUNA")
    print("=" * 74)
    print(f"R2 del IAEM contra condiciones estructurales : {modelo.rsquared:.3f}")
    print(f"R2 ajustado                                  : {modelo.rsquared_adj:.3f}")
    print(f"\n  -> el {modelo.rsquared:.0%} de lo que ordena el IAEM lo explican variables")
    print(f"     que no miden a ninguna mujer. Queda un {1-modelo.rsquared:.0%} de")
    print(f"     variacion propiamente femenina, y ese residuo es el indice ajustado.")

    print(f"\nAporte de cada condicion estructural:")
    for var in ESTRUCTURALES:
        r, _ = stats.pearsonr(d["IAEM"], d[var])
        print(f"  {ESTRUCTURALES[var]:<42} r={r:+.3f}  p={modelo.pvalues[var]:.4f}")
    return modelo


def verificar_ortogonalidad(d: pd.DataFrame):
    """El ajustado no debe correlacionar con nada del espacio estructural.

    Es una verificacion aritmetica -los residuos de OLS son ortogonales a los
    regresores por construccion- pero sirve como control de que el ajuste se
    aplico sobre las columnas correctas.
    """
    print("\n" + "=" * 74)
    print("EL AJUSTADO YA NO CORRELACIONA CON EL DESARROLLO MEDIDO")
    print("=" * 74)
    print(f"{'':44}{'crudo':>10}{'ajustado':>12}")
    for var, etiqueta in ESTRUCTURALES.items():
        r0, _ = stats.pearsonr(d["IAEM"], d[var])
        r1, _ = stats.pearsonr(d["iaem_ajustado"], d[var])
        print(f"  {etiqueta:<42}{r0:>+10.3f}{r1:>+12.3f}")
        assert abs(r1) < 1e-6, f"el ajuste no elimino {var}"

    print("\n  Los ceros son exactos por construccion, y ahi esta el limite del")
    print("  metodo: el residuo es ortogonal al desarrollo MEDIDO, no al real.")
    print("  Como los controles tambien se estiman con error, la regresion")
    print("  sub-corrige y el ajustado conserva algo de desarrollo comunal.")
    print("  Menos que el indice crudo, pero no cero.")


# Las cuatro variables estructurales que el comparador (04) ya usa para definir
# comunas pares. Importan porque acotan que tan independiente es la
# coincidencia entre ambos metodos: cuatro de las seis son las suyas.
COMPARTIDAS_CON_COMPARADOR = ["escolaridad_masc", "ingreso_mediano_masc",
                              "ocupacion_masc", "log_poblacion"]


def comparar_con_comparador(d: pd.DataFrame) -> dict:
    """Cuanto coincide este ajuste con el comparador, y cuanto de eso es trivial.

    Es tentador presentar la coincidencia como validacion independiente. No lo
    es: cuatro de las seis variables de este modulo son EXACTAMENTE las cuatro
    que 04_comparador.py usa para definir comunas pares. Con el mismo espacio
    de entrada, coincidir es en buena parte aritmetica.

    Lo que la comparacion si mide es robustez a la FORMA FUNCIONAL: una
    regresion lineal y una vecindad k-NN son maquinarias muy distintas. Y el
    ajuste con las dos variables que el comparador NO usa -pobreza y
    ruralidad- da una medida mas honesta de cuanta coincidencia hay mas alla
    de compartir insumos.
    """
    ok = d["brecha_vs_pares"].notna()
    r, p = stats.pearsonr(d.loc[ok, "iaem_ajustado"], d.loc[ok, "brecha_vs_pares"])
    rho, _ = stats.spearmanr(d.loc[ok, "iaem_ajustado"], d.loc[ok, "brecha_vs_pares"])

    print("\n" + "=" * 74)
    print("COINCIDENCIA CON EL COMPARADOR, Y QUE PARTE DE ELLA ES TRIVIAL")
    print("=" * 74)
    print(f"corr(IAEM ajustado, brecha vs pares) : r = {r:+.3f}  (p = {p:.2g})")
    print(f"                                       rho = {rho:+.3f}")

    nuevas = [v for v in ESTRUCTURALES if v not in COMPARTIDAS_CON_COMPARADOR]
    variantes = {
        "las 6 de este modulo": list(ESTRUCTURALES),
        "solo las 4 QUE YA USA el comparador": COMPARTIDAS_CON_COMPARADOR,
        "solo las 2 que el comparador NO usa": nuevas,
    }
    print(f"\n  Descomposicion, ajustando con distintos subconjuntos:")
    salida = {}
    for etiqueta, variables in variantes.items():
        resid = sm.OLS(d["IAEM"], sm.add_constant(d[variables])).fit().resid
        rr, _ = stats.pearsonr(resid[ok], d.loc[ok, "brecha_vs_pares"])
        salida[etiqueta] = float(rr)
        print(f"    {etiqueta:<38} r = {rr:+.3f}")

    print(f"\n  Lectura honesta: con las mismas cuatro variables del comparador")
    print(f"  la coincidencia SUBE a {salida['solo las 4 QUE YA USA el comparador']:+.3f}, o sea que buena parte de")
    print(f"  ella viene de compartir insumos, no de dos miradas independientes.")
    print(f"  Con las dos variables que el comparador no conoce baja a "
          f"{salida['solo las 2 que el comparador NO usa']:+.3f}:")
    print(f"  sigue siendo alta, y ESA es la parte no trivial.")
    print(f"\n  Conclusion correcta: esto valida que el resultado no depende de")
    print(f"  la forma funcional (recta vs vecindad), no que dos metodos")
    print(f"  independientes hayan convergido. No es lo mismo.")
    return {"r": float(r), "rho": float(rho), "variantes": salida}


def medir_ruido_compartido(r2_observado: float, comunas) -> dict:
    """Cuanto del R2 es una relacion real y cuanto es ruido muestral compartido.

    El problema
    -----------
    El indice y sus controles salen de las MISMAS personas encuestadas. La
    escolaridad femenina entra al indice; la masculina es control. Si una
    comuna saco por azar hogares mas educados, ambas suben juntas y la
    correlacion queda inflada sin que exista ninguna relacion adicional.

    La medicion
    -----------
    01_tabla_maestra.py calcula todo por segunda vez sobre dos mitades
    aleatorias e independientes (particion por hogar). Entonces:

      R2 dentro de una misma mitad -> indice y controles COMPARTEN ruido
      R2 cruzando las mitades      -> indice y controles con ruido INDEPENDIENTE

    Las dos mitades tienen el mismo tamano y por lo tanto el mismo nivel de
    ruido, asi que lo unico que cambia entre ambas cifras es si ese ruido esta
    compartido. La diferencia es la inflacion, y se resta del R2 observado.
    """
    from sklearn.preprocessing import MinMaxScaler

    ruta = PROC / "tabla_maestra_mitades.csv"
    if not ruta.exists():
        print("\n(sin tabla_maestra_mitades.csv: correr 01_tabla_maestra.py "
              "para medir el ruido compartido)")
        return {}

    # Mismas 314 comunas que el analisis principal: incluir las descartadas
    # por muestra insuficiente daria un R2 no comparable con el observado.
    mit = pd.read_csv(ruta)
    mit = mit[mit["cod_comuna"].isin(set(comunas))]
    dims = ["participacion_fem", "ingreso_propio_fem", "escolaridad_fem"]

    # log_poblacion no viene de 01: se deriva aqui, igual que en preparar().
    partes = {}
    for m in (0, 1):
        t = mit[mit["mitad"] == m].set_index("cod_comuna").copy()
        t["log_poblacion"] = np.log(t["poblacion_expandida"].clip(lower=1))
        for c in dims + list(ESTRUCTURALES):
            t[c] = t[c].fillna(t[c].median())
        t["IAEM"] = MinMaxScaler((0, 100)).fit_transform(t[dims]).mean(axis=1)
        partes[m] = t

    comun = partes[0].index.intersection(partes[1].index)
    A, B = partes[0].loc[comun], partes[1].loc[comun]
    ev = list(ESTRUCTURALES)

    r2 = lambda y, X: sm.OLS(y, sm.add_constant(X)).fit().rsquared
    misma = (r2(A["IAEM"], A[ev]) + r2(B["IAEM"], B[ev])) / 2
    cruzada = (r2(A["IAEM"], B[ev]) + r2(B["IAEM"], A[ev])) / 2
    inflacion = misma - cruzada
    corregido = r2_observado - inflacion

    print("\n" + "=" * 74)
    print("CUANTO DEL R2 ES RUIDO MUESTRAL COMPARTIDO")
    print("=" * 74)
    print(f"Sobre {len(comun)} comunas, con la muestra partida en dos mitades:")
    print(f"  R2 dentro de una misma mitad (comparte ruido) : {misma:.3f}")
    print(f"  R2 cruzando mitades (ruido independiente)     : {cruzada:.3f}")
    print(f"  Inflacion atribuible al ruido compartido      : {inflacion:+.3f}")
    print(f"\n  R2 observado con la muestra completa : {r2_observado:.3f}")
    print(f"  R2 corregido por ruido compartido    : {corregido:.3f}")
    print(f"\n  Las dos mitades tienen mas ruido que la muestra completa, asi")
    print(f"  que sus R2 absolutos son menores; lo comparable es la DIFERENCIA")
    print(f"  entre ambas, que es la parte espuria.")
    print(f"\n  La conclusion no cambia de fondo -el desarrollo comunal sigue")
    print(f"  explicando alrededor de dos tercios del indice- pero decir 'tres")
    print(f"  cuartas partes' seria atribuirle al fenomeno una porcion que en")
    print(f"  realidad es azar de muestreo.")
    return {"misma_mitad": float(misma), "cruzada": float(cruzada),
            "inflacion": float(inflacion), "r2_corregido": float(corregido),
            "comunas": int(len(comun))}


def fiabilidad(d: pd.DataFrame) -> dict:
    """El costo estadistico del ajuste, que es la parte incomoda.

    El error de muestreo de cada comuna no cambia al ajustar: lo que cambia es
    cuanta senal queda para que ese error contamine. La fiabilidad del indice
    ajustado es sistematicamente menor que la del crudo, y publicarlo sin
    decirlo seria repetir el error que este script vino a corregir.
    """
    var_err = (d["se_iaem"] ** 2).mean()
    f_crudo = 1 - var_err / d["IAEM"].var()
    f_ajust = 1 - var_err / d["iaem_ajustado"].var()

    # Intervalo del ajustado: hereda el error del crudo. Es una aproximacion
    # optimista -ignora el error de estimar los seis coeficientes- y por eso
    # se dice aqui y no en una nota al pie.
    d["se_ajustado"] = d["se_iaem"]
    d["ajustado_ic_bajo"] = d["iaem_ajustado"] - 1.96 * d["se_ajustado"]
    d["ajustado_ic_alto"] = d["iaem_ajustado"] + 1.96 * d["se_ajustado"]
    d["ajustado_significativo"] = (
        d["iaem_ajustado"].abs() > 1.96 * d["se_ajustado"])

    print("\n" + "=" * 74)
    print("LO QUE CUESTA EL AJUSTE")
    print("=" * 74)
    print(f"Fiabilidad del IAEM crudo    : {f_crudo:.3f}")
    print(f"Fiabilidad del IAEM ajustado : {f_ajust:.3f}")
    print(f"\n  Al descontar el desarrollo comunal se va el {1-d['iaem_ajustado'].var()/d['IAEM'].var():.0%} de la")
    print(f"  varianza, pero el error de muestreo sigue igual. El indice")
    print(f"  ajustado mide algo mas correcto, con menos precision.")

    n_sig = int(d["ajustado_significativo"].sum())
    print(f"\n  Comunas cuyo ajuste supera su propio error: {n_sig} de {len(d)} "
          f"({n_sig/len(d):.0%})")

    print(f"\n  Lectura directa: cerca del {1-f_ajust:.0%} de lo que varia el indice")
    print(f"  ajustado entre comunas es ruido de muestreo, no diferencia real.")
    print(f"  El valor ajustado de UNA comuna es, por si solo, poco informativo.")
    print(f"  Lo que si aguanta son las comparaciones de grupo y el resultado")
    print(f"  sobre la paradoja de la paridad, que se replica con tres formas")
    print(f"  funcionales distintas.")
    print(f"\n  No hay un umbral bajo el cual esto 'no se publica'. Una version")
    print(f"  anterior fijaba uno en 0,50, elegido a mano; que el resultado lo")
    print(f"  superara no demostraba nada. Se reporta la cifra y el lector juzga.")
    return {"crudo": float(f_crudo), "ajustado": float(f_ajust),
            "n_significativas": n_sig}


def paradoja_ajustada(d: pd.DataFrame) -> dict:
    """La paradoja de la paridad, antes y despues de descontar el desarrollo."""
    r0, p0 = stats.pearsonr(d["IAEM"], d["razon_ingreso_mh"])
    r1, p1 = stats.pearsonr(d["iaem_ajustado"], d["razon_ingreso_mh"])

    print("\n" + "=" * 74)
    print("QUE PASA CON LA PARADOJA DE LA PARIDAD")
    print("=" * 74)
    print(f"Sobre el IAEM crudo    : r = {r0:+.3f}  (p = {p0:.4f})")
    print(f"Sobre el IAEM ajustado : r = {r1:+.3f}  (p = {p1:.4f})")
    print(f"\n  La correlacion negativa que el informe presenta como hallazgo")
    print(f"  principal no sobrevive al ajuste. Era, en buena medida, un efecto")
    print(f"  de ruralidad y pobreza: las comunas rurales pobres tienen a la vez")
    print(f"  baja autonomia femenina y salarios comprimidos entre sexos.")
    print(f"\n  El mecanismo que describe el informe -igualdad en la precariedad-")
    print(f"  sigue siendo real y la tabla de cuartiles lo muestra. Lo que no se")
    print(f"  sostiene es presentarlo como una relacion general entre paridad y")
    print(f"  autonomia: entre comunas de desarrollo comparable, esa relacion")
    print(f"  desaparece.")
    return {"crudo_r": float(r0), "crudo_p": float(p0),
            "ajustado_r": float(r1), "ajustado_p": float(p1)}


def comparar_formas_funcionales(d: pd.DataFrame) -> dict:
    """Cuanto del resultado depende de haber elegido una regresion lineal.

    Un ajuste por regresion es una decision, no un dato: si el resultado
    cambiara al pasar de una recta a un bosque aleatorio, no seria un hallazgo
    sino un artefacto de la forma funcional. Aqui se compara con dos
    alternativas usando predicciones FUERA DE MUESTRA, que es la unica forma
    honesta de hacerlo: un modelo flexible ajustado y evaluado sobre los
    mismos 314 datos alcanza R2 de 0,99 ajustando ruido, y esa comparacion
    no dice nada.

    El resultado de esta prueba es el que decide que se puede nombrar y que no.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    X, y = d[list(ESTRUCTURALES)].values, d["IAEM"].values
    cv = KFold(5, shuffle=True, random_state=42)

    formas = {
        "lineal": LinearRegression(),
        "cuadratico": make_pipeline(
            StandardScaler(), PolynomialFeatures(2, include_bias=False),
            RidgeCV(alphas=np.logspace(-3, 3, 25))),
        "bosque aleatorio": RandomForestRegressor(
            n_estimators=500, min_samples_leaf=5, random_state=42),
    }

    print("\n" + "=" * 74)
    print("CUANTO DEPENDE EL RESULTADO DE LA FORMA FUNCIONAL ELEGIDA")
    print("=" * 74)

    residuos, r2 = {}, {}
    for nombre, modelo in formas.items():
        pred = cross_val_predict(modelo, X, y, cv=cv)
        residuos[nombre] = y - pred
        r2[nombre] = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        print(f"  R2 fuera de muestra, {nombre:<18} {r2[nombre]:.3f}")

    mejor = max(r2, key=r2.get)
    print(f"\n  Mejor forma funcional: {mejor}.")
    if mejor == "lineal":
        print(f"  La regresion lineal generaliza mejor que las alternativas")
        print(f"  flexibles, asi que usarla no es una simplificacion: es la")
        print(f"  eleccion correcta para estos datos.")

    print(f"\n  Coincidencia entre formas (correlacion de los residuos):")
    nombres = list(residuos)
    for i in range(len(nombres)):
        for j in range(i + 1, len(nombres)):
            rho, _ = stats.spearmanr(residuos[nombres[i]], residuos[nombres[j]])
            print(f"    {nombres[i]:<18} vs {nombres[j]:<18} rho = {rho:+.3f}")

    # Cuartil del ajuste segun cada forma. Es la unidad en la que el resultado
    # si es estable, y por eso es la unidad en la que hay que reportarlo.
    cuartiles = pd.DataFrame(
        {n: pd.qcut(r, 4, labels=[1, 2, 3, 4]).astype(int)
         for n, r in residuos.items()})
    d["cuartil_ajustado"] = cuartiles["lineal"].values
    d["forma_estable"] = (cuartiles.nunique(axis=1) == 1).values

    exacto = float((cuartiles.nunique(axis=1) == 1).mean())
    cercano = float(((cuartiles.max(axis=1) - cuartiles.min(axis=1)) <= 1).mean())

    print(f"\n  Mismo cuartil en las tres formas : {exacto:.0%} de las comunas")
    print(f"  Dentro de un cuartil de distancia: {cercano:.0%}")

    # Identidad individual: la parte que NO es estable.
    top = {n: set(np.argsort(-r)[:15]) for n, r in residuos.items()}
    bot = {n: set(np.argsort(r)[:15]) for n, r in residuos.items()}
    coinc_top = len(set.intersection(*top.values()))
    coinc_bot = len(set.intersection(*bot.values()))
    print(f"\n  Pero el top-15 individual coincide en solo {coinc_top} de 15 comunas,")
    print(f"  y el bottom-15 en {coinc_bot} de 15.")
    print(f"\n  Conclusion, la misma que para el indice crudo: el ajuste se lee")
    print(f"  en TRAMOS, no en puestos. Nombrar 'las 15 comunas que mas rinden")
    print(f"  sobre lo esperado' seria nombrar una lista que cambia si se cambia")
    print(f"  la regresion. Por eso mas abajo solo se nombran las comunas que")
    print(f"  sobreviven las tres formas Y superan su propio error muestral.")

    print(f"\n  La paradoja de la paridad, bajo cada forma funcional:")
    for nombre, r in residuos.items():
        rr, pp = stats.pearsonr(r, d["razon_ingreso_mh"])
        print(f"    {nombre:<18} r = {rr:+.3f}  p = {pp:.4f}  "
              f"{'significativo' if pp < 0.05 else 'NO significativo'}")
    print(f"  Muere con las tres. Esa conclusion si es robusta.")

    return {"r2_oof": r2, "mejor": mejor, "cuartil_exacto": exacto,
            "cuartil_cercano": cercano, "coinc_top15": coinc_top,
            "coinc_bot15": coinc_bot}


def movimientos(d: pd.DataFrame):
    """Que comunas cambian de lugar al ajustar, y cuales se pueden nombrar.

    Solo se nombran las que pasan los DOS filtros independientes:
      1. su ajuste supera su propio error de muestreo (|residuo| > 1,96 SE);
      2. caen en el mismo cuartil bajo las tres formas funcionales probadas.

    Sin ambos filtros la lista es una anecdota bien presentada.
    """
    d["rank_crudo"] = d["IAEM"].rank(ascending=False, method="min").astype(int)
    d["rank_ajustado"] = d["iaem_ajustado"].rank(ascending=False, method="min").astype(int)
    d["salto"] = d["rank_crudo"] - d["rank_ajustado"]
    d["robusta"] = d["ajustado_significativo"] & d["forma_estable"]

    print("\n" + "=" * 74)
    print("QUE COMUNAS CAMBIAN DE LUGAR, Y CUALES SE PUEDEN NOMBRAR")
    print("=" * 74)
    print(f"Movimiento absoluto mediano: {d['salto'].abs().median():.0f} puestos")
    print(f"Comunas que se mueven menos de 30 puestos: "
          f"{int((d['salto'].abs() <= 30).sum())} de {len(d)}")

    print(f"\nDe las {len(d)} comunas:")
    print(f"  {int(d['ajustado_significativo'].sum()):>3} superan su propio error muestral")
    print(f"  {int(d['forma_estable'].sum()):>3} caen en el mismo cuartil con las tres formas funcionales")
    print(f"  {int(d['robusta'].sum()):>3} cumplen AMBAS -> son las unicas que conviene nombrar")
    print(f"\n  Los dos primeros conteos son un TECHO: el intervalo del ajustado")
    print(f"  hereda el error del crudo sin sumarle el de estimar los seis")
    print(f"  coeficientes de la regresion. Con el error completo serian menos.")

    cols = ["nombre_comuna", "nombre_region", "IAEM", "iaem_ajustado",
            "se_ajustado", "rank_crudo", "rank_ajustado", "salto"]
    robustas = d[d["robusta"]]

    print("\n--- RINDEN POR ENCIMA de lo que su nivel de desarrollo predice ---")
    print("Comunas donde algo esta funcionando y el ranking crudo lo esconde.")
    print(robustas.nlargest(8, "iaem_ajustado")[cols].round(1).to_string(index=False))

    print("\n--- RINDEN POR DEBAJO: su lugar en el ranking venia del nivel ---")
    print("economico de la comuna, no de los resultados de sus mujeres.")
    print(robustas.nsmallest(8, "iaem_ajustado")[cols].round(1).to_string(index=False))

    print("\nOJO con el signo del salto: es en parte aritmetico. El ranking crudo")
    print("esta muy correlacionado con la pobreza comunal y el ajustado es")
    print("ortogonal a ella por construccion, asi que las comunas pobres tienden")
    print("a subir por definicion. Lo interpretable es el VALOR del ajuste y su")
    print("intervalo, no la cantidad de puestos que se movio.")


def graficar(d: pd.DataFrame, r_conv: float):
    # --- Crudo vs ajustado: el grafico que resume el modulo ---
    fig, ax = plt.subplots(figsize=(10, 7.5))
    sc = ax.scatter(d["IAEM"], d["iaem_ajustado"], c=d["tasa_pobreza"],
                    cmap="viridis_r", s=42, alpha=.8, edgecolor="white", lw=.6)
    ax.axhline(0, color="#2d3748", lw=1.4)
    ax.axvline(d["IAEM"].median(), color="gray", ls=":", lw=1, alpha=.7)
    plt.colorbar(sc, ax=ax, label="Tasa de pobreza comunal")

    for _, f in pd.concat([d.nlargest(5, "salto"), d.nsmallest(5, "salto")]).iterrows():
        ax.annotate(f["nombre_comuna"], (f["IAEM"], f["iaem_ajustado"]),
                    fontsize=8, xytext=(5, 4), textcoords="offset points")

    ax.set_xlabel("IAEM crudo (0-100)")
    ax.set_ylabel("IAEM ajustado por desarrollo comunal")
    ax.set_title("Lo que queda del indice al descontar el nivel de la comuna\n"
                 "Arriba de la linea: mas autonomia femenina de la esperable",
                 fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "11_crudo_vs_ajustado.png", dpi=150)
    plt.close(fig)

    # --- Convergencia con el comparador ---
    fig, ax = plt.subplots(figsize=(8, 7))
    ok = d["brecha_vs_pares"].notna()
    ax.scatter(d.loc[ok, "brecha_vs_pares"], d.loc[ok, "iaem_ajustado"],
               s=38, alpha=.7, color="#2b6cb0", edgecolor="white", lw=.5)
    lim = [d["brecha_vs_pares"].min() - 2, d["brecha_vs_pares"].max() + 2]
    ax.plot(lim, lim, ls="--", color="#c53030", lw=1.3, alpha=.8,
            label="coincidencia perfecta")
    ax.set_xlabel("Brecha vs. pares (k-NN, 04_comparador.py)")
    ax.set_ylabel("IAEM ajustado (regresion, este script)")
    ax.set_title(f"El resultado no depende de la forma funcional\n"
                 f"r = {r_conv:+.3f}  (comparten 4 de 6 variables: NO son "
                 f"metodos independientes)",
                 fontsize=11, weight="bold")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "12_convergencia_metodos.png", dpi=150)
    plt.close(fig)

    print(f"\nFiguras -> {FIG / '11_crudo_vs_ajustado.png'}")
    print(f"           {FIG / '12_convergencia_metodos.png'}")


def main():
    d = preparar()
    modelo = ajustar(d)
    verificar_ortogonalidad(d)
    ruido = medir_ruido_compartido(float(modelo.rsquared), d["cod_comuna"])
    conv = comparar_con_comparador(d)
    r_conv = conv["r"]
    fiab = fiabilidad(d)
    parad = paradoja_ajustada(d)
    formas = comparar_formas_funcionales(d)
    movimientos(d)
    graficar(d, r_conv)

    # El dashboard lee esto en vez de recalcularlo: una sola fuente de verdad
    # para cifras que aparecen en dos lugares distintos.
    diag = {
        "r2_estructural": float(modelo.rsquared),
        "ruido_compartido": ruido,
        "convergencia_knn": float(r_conv),
        "convergencia_variantes": conv["variantes"],
        "fiabilidad": fiab,
        "paradoja": parad,
        "formas": formas,
        "n_robustas": int(d["robusta"].sum()),
        "n_significativas": int(d["ajustado_significativo"].sum()),
        "n_forma_estable": int(d["forma_estable"].sum()),
        "estructurales": ESTRUCTURALES,
        "correlaciones": {
            v: {"crudo": float(stats.pearsonr(d["IAEM"], d[v])[0]),
                "ajustado": float(stats.pearsonr(d["iaem_ajustado"], d[v])[0])}
            for v in ESTRUCTURALES},
    }
    (OUT / "diagnostico_ajuste.json").write_text(
        json.dumps(diag, indent=1, ensure_ascii=False), encoding="utf-8")

    cols = ["cod_comuna", "nombre_comuna", "nombre_region",
            "IAEM", "se_iaem", "rank_crudo",
            "iaem_esperado", "iaem_ajustado", "se_ajustado",
            "ajustado_ic_bajo", "ajustado_ic_alto", "ajustado_significativo",
            "rank_ajustado", "salto", "cuartil_ajustado", "forma_estable",
            "robusta", "brecha_vs_pares",
            "razon_ingreso_mh", "tasa_pobreza", "pct_rural",
            "escolaridad_masc", "ocupacion_masc", "ingreso_mediano_masc",
            "n_muestra" if "n_muestra" in d.columns else "cod_comuna"]
    cols = list(dict.fromkeys(c for c in cols if c in d.columns))

    destino = OUT / "iaem_ajustado.csv"
    d[cols].sort_values("rank_ajustado").to_csv(
        destino, index=False, encoding="utf-8-sig")
    print(f"\nResultado -> {destino}")


if __name__ == "__main__":
    main()
