# Guía completa del proyecto

Cómo levantarlo, cómo probarlo y qué está haciendo exactamente en cada paso.

---

# Parte 1 — Qué es esto, en un párrafo

Se tomó **CASEN 2024** (la encuesta socioeconómica oficial de Chile, publicada en enero de
2026), se procesó para construir un **índice de autonomía económica femenina por
comuna**, se entrenó un **modelo predictivo** para saber si pesa más quién es cada mujer o
dónde vive, y se construyó un **comparador** que le dice a cada municipio con qué comunas
comparables debería medirse y en qué está fallando.

El proyecto responde tres preguntas encadenadas:

| # | Pregunta | Herramienta | Resultado |
|---|---|---|---|
| 1 | ¿Dónde tienen las mujeres más autonomía económica? | Índice + PCA + K-means | IAEM para 314 comunas |
| 2 | ¿Eso depende de la mujer o del lugar? | Modelo supervisado | 96% individual, 4% territorial |
| 3 | ¿Qué puede hacer un municipio con eso? | Comparador k-NN | Ficha con meta y referentes |

---

# Parte 2 — Cómo levantarlo

## Requisitos

- **Python 3.13** (probado en 3.13.1)
- **~2 GB de disco** libres para las bases originales
- **~4 GB de RAM** disponibles (el paso 1 carga un archivo de 1,5 GB)
- Conexión a internet para la primera descarga

## Instalación

```bash
cd indice-autonomia
pip install -r requirements.txt
```

Dependencias: `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`,
`openpyxl`, `requests`.

## Ejecución completa

Los scripts se corren **en orden**, porque cada uno consume la salida del anterior.

```bash
python src/download_datos.py        # descarga ~1,5 GB   (según conexión)
python src/01_tabla_maestra.py      # 1 min 46 s
python src/02_indice_clustering.py  #       16 s
python src/03_modelo_predictivo.py  # 3 min  2 s
python src/04_comparador.py         #        9 s
python src/05_incertidumbre.py      #        1 s
python src/07_indice_ajustado.py    #       10 s
python src/06_dashboard.py          #        5 s   -> output/dashboard.html
```

**Tiempo total de procesamiento: 5 min 29 s** (medido en Windows 11, Python 3.13.1). La
descarga inicial es aparte y solo se hace una vez.

### Si algo falla

| Síntoma | Causa | Solución |
|---|---|---|
| `FileNotFoundError: casen_2024.dta` | No se descargaron las bases | `python src/download_datos.py` |
| `no tiene la firma esperada` | El portal del Ministerio devolvió una página de error | Reintentar más tarde, o descargar a mano desde el Observatorio Social |
| `MemoryError` en el paso 1 | Menos de 4 GB de RAM libres | Cerrar otras aplicaciones; el paso 1 es el único pesado |
| `Falta iaem_comunal.csv` | Se saltó un paso | Correr los scripts en orden numérico |

El script de descarga **valida la firma binaria** de cada archivo (`<stata_dta` para los
`.dta`, `PK\x03\x04` para el `.xlsx`). Un portal caído puede responder HTTP 200 con una
página de error HTML: sin esa validación el pipeline fallaría 20 minutos después con un
mensaje incomprensible.

Los archivos ya descargados **no se vuelven a bajar**: el script los detecta y los omite.

## Ver los resultados

```bash
jupyter notebook notebooks/IAEM_presentacion.ipynb
```

El notebook (34 celdas) arma el relato completo. Carga los CSV ya procesados, así que
**ejecuta en segundos** — no vuelve a leer los 1,5 GB.

Consultar una comuna específica:

```bash
python src/04_comparador.py Galvarino
python src/04_comparador.py "Puerto Montt"
```

---

# Parte 3 — Cómo probarlo

## La suite de tests

```bash
python -m pytest tests/ -v          # 43 tests, ~3 s
python tests/test_pipeline.py       # mismo resultado sin pytest
```

Los tests **no reprocesan** los datos: leen las salidas generadas y verifican que cumplan
lo que el informe afirma. Corren en unos 3 segundos.

## Qué verifica cada bloque

**1. Integridad de la tabla maestra (6 tests)**
- Que sean exactamente 335 comunas, sin códigos duplicados
- Que el filtro de confiabilidad deje 314 y que ninguna "confiable" tenga menos de 100 casos
- Que no haya nulos en los indicadores críticos
- Que las proporciones estén en [0,1] y la escolaridad en años plausibles
- Que la suma de la muestra dé 218.367 personas
- **Que los factores de expansión sobreestimen entre 5% y 12%** — el hallazgo documentado

**2. Validez del índice (5 tests)**
- Que el IAEM esté en [0,100] y el ranking vaya de 1 a 314 sin huecos
- Que las tres dimensiones correlacionen positivamente con el índice (consistencia interna)
- **Que la paradoja de la paridad siga siendo negativa y significativa** (r < 0, p < 0,05)
- Que el grupo de menor IAEM muestre mayor paridad pero menores ingresos en ambos sexos
- Que las 4 tipologías existan y queden ordenadas por IAEM creciente
- Que cada etiqueta de tramo sea verificable fila por fila contra la mediana nacional
- **Que el efecto de conglomerado esté aplicado** — si falta `efecto_diseno.json` el
  pipeline sigue corriendo, pero con errores estándar ~20% más chicos de lo que deben

**3. Modelo predictivo (4 tests)**
- Que ningún modelo caiga bajo AUC 0,70
- Que el boosting supere a la regresión logística en los tres casos
- Que M2 supere a M1, **pero por menos de 0,05** — si el aporte territorial se disparara,
  algo se rompió
- **Que ningún AUC supere 0,95**: en este problema un valor así delataría fuga de información

**4. Comparador (5 tests)**
- Que cada comuna tenga sus 10 pares listados
- Que las condiciones estructurales predigan el resultado (r > 0,5), sin lo cual la brecha
  sería ruido
- Que la brecha esté centrada cerca de cero, con casos en ambas direcciones
- **Que existan casos discordantes en ambos sentidos** — sin ellos el comparador sería
  redundante con el ranking
- Que el margen alcanzable nunca sea negativo

**5. Trazabilidad (2 tests)**
- Que el conjunto de comunas sea idéntico entre las tres etapas
- Que las 10 figuras existan

## Por qué los tests están escritos así

No verifican solo que "el código no explote". **Verifican que los hallazgos del informe
sigan siendo ciertos.** Si alguien cambia el umbral de muestra, o agrega una dimensión al
índice, o toca las variables del modelo, los tests fallan y obligan a revisar si el texto
del informe sigue diciendo la verdad.

Es la protección contra el problema más común en trabajos de datos: que el código
evolucione y el informe quede describiendo una versión anterior.

---

# Parte 4 — El recorrido de los datos, paso a paso

## Vista general del flujo

```
   Observatorio Social (Ministerio de Desarrollo Social)
                       │
                       ▼
   [download_datos.py]  descarga + valida firma binaria
                       │
      ┌────────────────┼────────────────┐
      ▼                ▼                ▼
 casen_2024.dta   provincia_comuna   Libro de códigos
 1,5 GB           .dta               .xlsx
 218.367 personas llave geográfica   tabla CUT (346 comunas)
 877 variables    + factor expc
      │                │                │
      └────────────────┴────────────────┘
                       │
                       ▼
   [01_tabla_maestra.py]   ETL y agregación
                       │
                       ▼
        tabla_maestra_comunal.csv
        335 filas × 22 columnas
                       │
      ┌────────────────┼────────────────┐
      ▼                ▼                ▼
 [02_indice]      [03_modelo]      [04_comparador]
 PCA + K-means    Gradient Boosting   k-NN
      │                │                │
      ▼                ▼                ▼
 iaem_comunal    comparacion_      comparador_
 .csv            modelos.csv       comunas.csv
 314 comunas     3 modelos         314 fichas
```

## Paso 0 — `download_datos.py`

Baja tres archivos del Observatorio Social:

| Archivo | Tamaño | Qué contiene |
|---|---|---|
| `casen_2024.dta` | 1,5 GB | La encuesta completa: 218.367 personas × 877 variables |
| `casen_2024_provincia_comuna.dta` | 2,7 MB | Llave geográfica y el factor de expansión comunal |
| `Libro_de_codigos_..._prov_comuna.xlsx` | 30 KB | Diccionario de variables y tabla CUT |

**Por qué el archivo geográfico va aparte.** CASEN entrega la comuna en un archivo separado
por confidencialidad estadística: la base principal no trae la comuna directamente. Se unen
por `folio` + `id_persona`, y el merge conserva el 100% de los registros.

**Qué es la tabla CUT.** El *Código Único Territorial* es el identificador oficial de cada
comuna chilena (Iquique = 1101, Ñuñoa = 13120). Es la llave con la que cualquier dataset
chileno se cruza con cualquier otro. Viene en el Anexo 1 del libro de códigos, con las 346
comunas y sus nombres de región y provincia.

## Paso 1 — `01_tabla_maestra.py`

Transforma **218.367 personas en 335 comunas**. Es el paso pesado (1 min 56 s) y el que
concentra las decisiones difíciles.

**a) Carga selectiva.** Leer las 877 variables consumiría varios GB de RAM. El script
primero lee solo el encabezado, resuelve qué columnas necesita y pide únicamente esas: 10
variables en vez de 877.

**b) Resolución defensiva de nombres.** CASEN cambia los nombres de sus variables entre
versiones. En vez de asumir, el script prueba alternativas (`ytrabajocor` / `ytrabajocorh` /
`yoprcor`) y reporta cuál encontró. Si ninguna existe, falla de inmediato con un mensaje
claro en vez de producir resultados vacíos.

**c) Limpieza.** En CASEN los valores negativos codifican no-respuesta, no cantidades. Se
convierten a nulos antes de cualquier cálculo — si no, un `-99` arruinaría todos los
promedios.

**d) Agregación ponderada.** Cada persona representa a un número distinto de chilenos según
su factor de expansión `expc`. Todos los indicadores usan **media o mediana ponderada**.

Para los ingresos se usa **mediana**, no media: los ingresos son muy asimétricos y unos
pocos casos altos distorsionarían la comparación entre comunas.

**e) Filtro de confiabilidad.** Se calcula el tamaño muestral real de cada comuna y se
marcan como no confiables las que tienen menos de 100 personas encuestadas. Son 21 de 335.

**Salida:** 335 filas × 22 columnas, cero nulos.

## Paso 2 — `02_indice_clustering.py`

**a) Normalización.** Las tres dimensiones vienen en unidades distintas (proporciones y
años). Se llevan a escala 0–100 con min-max.

**b) El índice.** Promedio simple de las tres dimensiones. Se eligió promedio simple y no
los pesos del PCA de forma deliberada: los pesos iguales son transparentes y replicables.

**c) Validación con PCA.** El PCA no pondera: **valida**. Si las tres dimensiones midieran
cosas distintas, sus cargas tendrían signos distintos. Resultado: 82,6% de varianza en el
primer componente, todas las cargas del mismo signo, correlación IAEM ↔ CP1 de +1,000.

**d) K-means.** Agrupa comunas en tipologías. El número de grupos se elige por coeficiente
de silueta, con una restricción: k=2 ganaba pero solo reproduce el ranking alto/bajo que el
índice ya entrega, así que se exige k ≥ 3. Queda k=4.

**e) Renumeración de grupos.** K-means asigna números arbitrarios. Se renumeran por IAEM
medio, de modo que el grupo 0 sea siempre el de menor autonomía. Sin esto, cada ejecución
daría etiquetas distintas.

## Paso 3 — `03_modelo_predictivo.py`

Cambia de escala: del análisis comunal al **individual**, con 75.331 mujeres de 15 a 64 años.

**Target:** participa de la fuerza de trabajo (ocupada o desocupada).

**a) Composición del hogar.** Se calcula sobre **todos** los integrantes del hogar (no solo
las mujeres) y después se filtra: cuántos menores de 6 años hay, cuántos de 6 a 17, cuántos
adultos mayores, cuántas personas en total.

**b) El contexto territorial exógeno.** Aquí está la decisión clave. Se construye **solo
con el mercado laboral masculino** de la comuna: ingreso mediano, escolaridad y tasa de
ocupación de los hombres. Describe la fuerza económica local sin contener información sobre
el resultado de las mujeres.

**c) Tres modelos anidados**, con el mismo split para que sean comparables:

- **M1** — solo características individuales
- **M2** — individuales + territorio exógeno ← *el que se reporta*
- **M3** — individuales + IAEM ← *con fuga, entrenado a propósito*

**Por qué M3 tiene fuga.** El IAEM se construye agregando la participación laboral de las
mujeres de esa comuna. Usarlo para predecir la participación de una mujer de esa misma
comuna es meter el promedio del target como variable explicativa.

**d) Evaluación.** Split 75/25 estratificado, validación cruzada 5-fold, e importancia por
permutación (mide cuánto cae el AUC al romper cada variable).

## Paso 4 — `04_comparador.py`

**a) Dos espacios separados.** Esta es la decisión que evita la circularidad:

- **Similitud** — ingreso, escolaridad y ocupación masculina + logaritmo de la población.
  Condiciones que la comuna no cambia en el corto plazo.
- **Comparación** — las tres dimensiones del IAEM.

Se usa el logaritmo de la población porque la escala poblacional es multiplicativa: la
diferencia entre 5.000 y 50.000 habitantes importa mucho más que entre 500.000 y 545.000.

**b) k-NN.** Para cada comuna, las 10 más cercanas en el espacio estructural. Se piden 11
vecinos porque el más cercano a cada comuna es ella misma, y se descarta.

**c) Métricas por comuna:**
- **Brecha vs. pares** — IAEM menos la mediana de sus pares. Positivo = rinde mejor de lo
  que sus condiciones harían esperar.
- **Margen alcanzable** — cuánto le falta para igualar al percentil 75 de sus pares. Es una
  meta que comunas parecidas ya lograron, no una aspiración abstracta.
- **Dimensión prioritaria** — dónde está más rezagada, en desviaciones estándar nacionales
  para que las tres dimensiones sean comparables entre sí.
- **Referentes** — las 3 comunas pares con mejor IAEM, con nombre y cifra.

**d) Validación.** La correlación entre el IAEM de una comuna y la mediana de sus pares es
r = +0,789. Si fuera baja, la brecha residual sería ruido y el comparador no tendría
sentido.

---

# Parte 5 — Qué se logra

## Resultado 1 — La paradoja de la paridad

La razón de ingreso mujer/hombre **correlaciona negativamente** con la autonomía económica:
r = −0,159, p = 0,0048.

| | 25% de menor IAEM (79 comunas) | 25% de mayor IAEM (79 comunas) |
|---|---|---|
| Razón de ingreso M/H | **0,887** | 0,835 |
| Ingreso mediano mujeres | $466.016 | $650.988 |
| Ingreso mediano hombres | $528.942 | $817.865 |
| Participación laboral | 44,8% | 66,7% |

*Son promedios de grupo, no posiciones individuales: los extremos se separan por 5,1
errores estándar, pero ubicar una comuna concreta en un cuartil no se sostiene.*

Las comunas más igualitarias en razón de ingresos no son las más autónomas: **son las más
pobres**. Hombres y mujeres ganan parecido porque ambos ganan poco. Es nivelación hacia
abajo.

Esto se descubrió porque el PCA **rechazó** la variable: cargaba −0,163 mientras las otras
tres cargaban entre +0,54 y +0,58.

## Resultado 2 — Composición, no contexto

- El **índice** muestra variación territorial enorme: de 4,5 (Galvarino) a 97,1 (Ñuñoa).
- El **modelo** dice que el territorio explica solo el **3,9%** del poder predictivo.

No es contradicción. Las comunas difieren no porque el lugar cambie el comportamiento de
las mujeres, sino porque **las mujeres que viven en cada comuna son distintas** en edad y
escolaridad. Ñuñoa no *produce* autonomía: **concentra** mujeres con más años de estudio.

**Implicancia:** una intervención puramente territorial rendiría menos que una centrada en
la escolaridad femenina — la segunda variable más importante del modelo y la única de las
tres primeras sobre la que la política pública puede actuar.

## Resultado 3 — Un diagnóstico accionable por comuna

Lo que un municipio recibe no es un puesto en una lista:

```
GALVARINO — La Araucanía
IAEM 4.5  |  puesto 314 de 314  |  grupo 1

Mediana de sus 10 comunas pares : 22.6
Esta comuna                     :  4.5
>> Rinde 18.1 puntos bajo comunas que parten de condiciones equivalentes

Margen alcanzable: +19.5 puntos (el 25% mejor de sus pares ya lo logra)
Mayor brecha: Mujeres con ingreso propio (−1.75 s.d.)
Referentes: Quemchi (36) | San Juan de la Costa (30) | Ercilla (24)
```

El aporte están en los **57 casos discordantes** (18% del total), que el ranking no puede
mostrar:

- **23 comunas sobre la mediana nacional que rinden bajo sus pares** — Machalí (puesto 57),
  La Serena (puesto 126). Nadie las miraría.
- **34 comunas bajo la mediana nacional que rinden sobre sus pares** — Curarrehue, Contulmo.
  El ranking las entierra.

## Resultado 4 — Un hallazgo metodológico sobre la propia CASEN

La población expandida suma **20.095.516**, pero el Censo 2024 contó **18.480.432**. Los
factores de expansión de CASEN 2024 están calibrados con proyecciones del Censo 2017, que
sobreestimaron la población en **8,7%**.

Es una limitación que afecta a cualquier análisis que use esta base y que conviene declarar.

---

# Parte 6 — Preguntas que les pueden hacer

**"CASEN no es representativa a nivel comunal. ¿Cómo justifican el índice?"**
Correcto, y está documentado en el código y en el README. El Ministerio advierte que no
recomienda estimaciones comunales, pero entrega el factor `expc` para quien lo necesite.
La respuesta: se usa, se mide el tamaño muestral real de cada comuna, se descartan
las 21 con menos de 100 encuestados y se publica el `n_muestra` de cada una para que
cualquiera juzgue la solidez. Es una estimación indicativa, no oficial, y así se declara.

**"¿Por qué promedio simple y no los pesos del PCA?"**
Porque los pesos iguales son transparentes y replicables. El PCA se usó para validar, no
para ponderar — y la correlación entre el IAEM y el primer componente es +1,000, así que el
promedio simple captura exactamente lo mismo con menos opacidad.

**"¿Por qué la jefatura de hogar femenina no está en el índice?"**
Porque en Chile está fuertemente asociada a hogares monoparentales vulnerables. Alta
jefatura femenina puede indicar autonomía o precariedad, y el índice no puede distinguirlas.
Se conserva como variable de contexto.

**"El AUC de 0,805 no es altísimo."**
Correcto, y es lo esperable. Predecir decisiones laborales individuales con ocho variables
demográficas tiene un techo. Un AUC de 0,95 en este problema sería señal de fuga, no de
buen modelo — de hecho hay un test que falla si algún modelo lo supera.

**"¿El comparador no es el ranking otra vez?"**
Comparten señal: r = +0,649, o sea el ranking explica el 42% de la varianza de la brecha.
Pero deja 58% sin explicar, y parte de esa correlación es un artefacto de regresión a la
media en la construcción de la mediana de pares. El aporte real son los 57 casos
discordantes, que por definición el ranking no puede mostrar.

**"¿Cómo sé que esto no se rompió al modificar el código?"**
Corriendo `python -m pytest tests/`. Los 43 tests no verifican solo que el código funcione:
verifican que los hallazgos del informe sigan siendo ciertos.

---

# Parte 7 — Limitaciones honestas

1. **Representatividad comunal.** Las estimaciones son indicativas, no oficiales.
2. **Factores de expansión desactualizados** — ~8,7% de desvío respecto del Censo 2024.
3. **Corte transversal.** Una sola ola no permite afirmar causalidad ni medir evolución.
4. **El índice no mide trabajo no remunerado**, dimensión central de la autonomía económica
   femenina que el módulo usado de CASEN 2024 no captura.
5. **El modelo predice mal a las no participantes** (recall 0,546): identifica bien a quien
   trabaja, y con dificultad a quien no.
6. **El comparador no prueba causalidad.** Que una comuna rinda sobre sus pares no significa
   que sus políticas sean la causa; puede haber factores no observados.
7. **Riesgo de estigmatización.** Un ranking público de comunas puede leerse como juicio
   sobre sus habitantes. El análisis de composición refuerza justamente lo contrario.
