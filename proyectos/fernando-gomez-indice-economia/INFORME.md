# Índice de Autonomía Económica de las Mujeres (IAEM) — Comunas de Chile

Proyecto de análisis de datos públicos nacionales con **CASEN 2024**, la encuesta
socioeconómica más reciente de Chile (base de datos publicada en **enero de 2026**).

Se construyó un índice comunal de autonomía económica femenina para las 314 comunas
con muestra suficiente, se validó con PCA y se agrupan las comunas en tipologías
con K-means. Cada estimación se publica **con su intervalo de confianza**, porque el
tamaño de las muestras comunales no permite leer el resultado como un ranking exacto.

Después se descubrió que el índice medía en buena parte otra cosa —el nivel de desarrollo
de la comuna— y se construyó la versión que lo corrige. **Ese recorrido, y no el ranking,
es el resultado del trabajo.**

```bash
python src/06_dashboard.py && start output/dashboard.html
```

Un único archivo HTML, sin servidor ni instalación: gráficos con barras de error,
análisis de robustez del hallazgo principal y una ficha para cada una de las 314
comunas.

---

## El hallazgo que se tuvo que revisar: la paradoja de la paridad

Se empezó asumiendo que la **razón de ingreso mujer/hombre** era una dimensión más de
la autonomía económica: a más paridad salarial, más autonomía. **El PCA la rechazó.**

Mientras las otras tres dimensiones cargaban entre +0,54 y +0,58 en el primer
componente, la razón de ingreso cargaba **−0,163**: apuntaba en dirección contraria.

Al revisar los datos, la explicación resultó ser sustantiva, no un error:

| | 25% de menor IAEM (79 comunas) | 25% de mayor IAEM (79 comunas) |
|---|---|---|
| Razón de ingreso M/H | **0,887** (más cerca de la paridad) | **0,835** |
| Ingreso mediano mujeres | $466.016 | $650.988 |
| Ingreso mediano hombres | $528.942 | $817.865 |
| Participación laboral femenina | 44,8% | 66,7% |

*Son promedios de dos grupos de ~79 comunas, no posiciones individuales. Esa es
justamente la comparación que el error muestral sí permite: los extremos se separan por
5,1 errores estándar. Ubicar una comuna concreta en un cuartil es lo que no se sostiene.*

Las comunas más igualitarias en la razón de ingresos **no son las más autónomas: son
las más pobres.** Cuando el mercado laboral es pequeño y precario, hombres y mujeres
ganan parecido porque ambos ganan poco. Es *nivelación hacia abajo*, no equidad.

Correlación IAEM vs razón de ingreso: **r = −0,159 (p = 0,0048)** — negativa y
estadísticamente significativa. Spearman ρ = −0,180 (p = 0,0014).

### Hasta dónde aguanta este hallazgo

La correlación global es significativa pero **explica solo el 2,5% de la varianza**, así
que se sometió a cortes que la pusieran a prueba. Si el efecto fuera una regularidad
general, debería aparecer también *dentro* de cada región, no solo al comparar el país
entero:

| Corte de los datos | r | IC 95% | p | n |
|---|---|---|---|---|
| Todas las comunas | −0,159 | −0,265 a −0,049 | 0,005 | 314 |
| Solo muestras grandes (n ≥ 300) | **−0,381** | −0,504 a −0,243 | <0,001 | 166 |
| Solo la Región Metropolitana | **−0,429** | −0,628 a −0,176 | 0,002 | 52 |
| Excluyendo la Región Metropolitana | −0,084 | −0,203 a **+0,038** | 0,18 | 262 |
| **Dentro de cada región** | −0,093 | −0,201 a **+0,018** | 0,10 | 314 |

Se lee así: **el efecto se fortalece al quitar ruido muestral y desaparece al controlar
por región.** No es un artefacto —el mecanismo de la tabla de grupos extremos es real— pero
tampoco es una ley que se cumpla entre comunas vecinas. Describe una diferencia entre
los territorios ricos y pobres del país, y la Región Metropolitana hace buena parte del
trabajo.

**Y no sobrevive al ajuste por desarrollo comunal.** Sobre el IAEM ajustado (ver la
sección siguiente) la correlación pasa a **+0,092 (p = 0,10)**: cambia de signo y deja de
ser significativa, con las tres formas funcionales que se probó.

La lectura correcta: **la paradoja de la paridad es en buena medida una paradoja de la
ruralidad.** Las comunas rurales pobres tienen a la vez baja autonomía femenina y salarios
comprimidos entre sexos, y eso basta para generar la correlación negativa sin que exista
una relación general entre paridad y autonomía.

**Por eso la evidencia que hay que presentar es la tabla de grupos extremos, no el
coeficiente.** El mecanismo que describe —igualdad en la precariedad— sigue siendo real y
la tabla lo muestra con una claridad que un r de −0,159 nunca tuvo. Lo que no se sostiene
es presentarlo como una ley que se cumpla entre comunas comparables.

**Conclusión metodológica:** paridad y autonomía son ejes distintos. Sumarlos en un
solo número confunde igualdad con pobreza compartida. Por eso el IAEM final usa tres
dimensiones y la paridad se reporta como eje independiente.

### La variable más frágil del proyecto

La razón de ingreso es un cociente de dos medianas ponderadas calculadas sobre los
**ocupados de cada sexo**: en las comunas chicas son unas pocas decenas de casos por
celda. **28 de las 314 comunas marcan una razón de exactamente 1,000**, y no porque
haya paridad perfecta: es que ambas medianas caen en la misma cifra redonda, casi
siempre $500.000. Pencahue, el caso que se cita arriba como "paridad perfecta", es
exactamente eso. Conviene decirlo antes de que lo pregunten.

Casos extremos que ilustran el punto:
- **Vitacura** — IAEM 86,7, entre los más altos del país, pero razón de ingreso
  **0,496**: las mujeres ganan la mitad que los hombres.
- **Pencahue** — razón de ingreso **1,000** con IAEM 14,3, claramente bajo la mediana
  nacional. Es uno de los 28 casos de "paridad" por redondeo que se explican más abajo:
  sirve para ilustrar el punto, no como dato de paridad.
- **Chile Chico** — de los pocos casos sobre la mediana nacional donde las mujeres ganan
  **más** (1,132).

*Las tres comunas se pueden nombrar porque su intervalo de confianza queda entero de un
lado de la mediana nacional. La mayoría no cumple eso y por eso no se nombra.*

---

## La corrección más importante: qué mide realmente el índice

Antes de que lo pregunte otro, conviene preguntárselo uno. Si se regresa el IAEM contra
seis variables que **no miden a ninguna mujer** —tasa de pobreza comunal, ruralidad,
escolaridad e ingreso mediano de los hombres, ocupación masculina y tamaño poblacional—
el resultado es:

> **R² = 0,759** — pero esa cifra hay que corregirla antes de citarla.

El índice y sus controles se estiman de **las mismas personas encuestadas**. La escolaridad
femenina entra al índice y la masculina es control: si una comuna sacó por azar hogares más
educados, ambas suben juntas y la correlación queda inflada sin que exista relación
adicional. `01_tabla_maestra.py` recalcula todo sobre dos mitades aleatorias e
independientes (partidas por hogar) para medir cuánto vale esa inflación:

| | R² |
|---|---|
| Dentro de una misma mitad — índice y controles **comparten** ruido | 0,672 |
| Cruzando mitades — ruido **independiente** | 0,566 |
| **Inflación atribuible al ruido compartido** | **+0,107** |
| R² observado con la muestra completa | 0,759 |
| **R² corregido** | **0,653** |

Las dos mitades tienen más ruido que la muestra completa, así que sus R² absolutos son
menores; lo comparable entre ellas es la *diferencia*, que es la parte espuria.

> **Alrededor de dos tercios** de lo que ordena el índice es el nivel de desarrollo del
> territorio, no autonomía económica femenina.

La conclusión no cambia de fondo, pero decir "tres cuartas partes" sería atribuirle al
fenómeno una porción que en realidad es azar de muestreo. Ñuñoa no encabeza el ranking por
lo que hace con sus mujeres: lo encabeza porque es Ñuñoa. El IAEM crudo responde bien
*dónde viven mejor las mujeres*, que es una pregunta legítima pero distinta de la que dice
responder.

### El IAEM ajustado

`src/07_indice_ajustado.py` conserva el **residuo** de esa regresión: cuánta autonomía
femenina logra la comuna por encima —o por debajo— de lo que su nivel de desarrollo
predice. Por construcción queda ortogonal a la pobreza, la ruralidad y el mercado laboral
masculino.

| | IAEM crudo | IAEM ajustado |
|---|---|---|
| Correlación con la pobreza comunal | −0,669 | **0,000** |
| Correlación con la ruralidad | −0,644 | **0,000** |
| Correlación con la escolaridad masculina | +0,827 | **0,000** |
| **Fiabilidad** | ≤ 0,87 | **≤ 0,47** |

La última fila es el precio, y es alto. Al descontar la mayor parte de la varianza el error
de muestreo de cada comuna sigue igual, así que **cerca del 53% de lo que varía el índice
ajustado entre comunas es ruido de muestreo, no diferencia real.** El valor ajustado de
*una* comuna, por sí solo, dice poco.

Lo que sí aguanta con esa fiabilidad son las **comparaciones de grupo** y el resultado sobre
la paradoja de la paridad, que se replica con tres formas funcionales distintas. Es el
resultado principal del módulo y no depende de ordenar comunas una por una.

> Una versión anterior fijaba un umbral de 0,50 bajo el cual "no se publicaría" el índice
> ajustado. Era un número elegido a mano, y que el resultado lo superara no demostraba nada.
> Se eliminó. Con los errores estándar corregidos por conglomerado la fiabilidad quedó
> además **por debajo** de ese umbral, lo que ilustra bien por qué un umbral inventado no
> sirve como criterio.

Dos advertencias más sobre esa tabla, para no leerla mejor de lo que es:

1. **Los ceros son exactos por construcción, y ahí está el límite del método.** El residuo
   es ortogonal al desarrollo *medido*, no al real. Como los controles también se estiman
   con error, la regresión sub-corrige y el ajustado conserva algo de desarrollo comunal:
   menos que el índice crudo, pero no cero.
2. **La fiabilidad del ajustado es además optimista.** Se calcula con el error del IAEM,
   pero los controles también tienen error y ese error entra al residuo. La cifra real es
   menor. No se corrige porque estimarla bien exigiría réplicas del diseño muestral que
   CASEN no publica, y se prefiere declarar el sesgo antes que inventar una corrección.

### Coincidencia con el comparador, y qué parte de ella es trivial

El comparador de comunas pares (`04_comparador.py`) hace un ajuste parecido por otro
camino: compara cada comuna con sus 10 vecinas más parecidas, sin regresión ni forma
funcional. Los dos resultados coinciden en **r = +0,823** (Spearman +0,780).

Es tentador presentarlo como validación independiente. **No lo es, y conviene decirlo:**
cuatro de las seis variables de este módulo son exactamente las cuatro que usa el
comparador. Con el mismo espacio de entrada, coincidir es en buena medida aritmética.

| Ajustando con… | r con el comparador |
|---|---|
| Las 6 variables de este módulo | +0,823 |
| **Solo las 4 que el comparador ya usa** | **+0,900** |
| **Solo las 2 que el comparador no conoce** (pobreza, ruralidad) | **+0,610** |

Que la coincidencia *suba* a 0,900 al usar solo sus mismas variables confirma que buena
parte de ella viene de compartir insumos. Lo que la comparación sí demuestra es que el
resultado **no depende de la forma funcional**: una recta y una vecindad k-NN son
maquinarias muy distintas y ordenan igual. Y el +0,610 con dos variables que el comparador
nunca vio es la parte no trivial: sigue siendo alta, y es la cifra defendible.

### Cuánto depende esto de haber elegido una regresión lineal

Un ajuste por regresión es una decisión, no un dato. Se probó contra una especificación
cuadrática y un bosque aleatorio, con predicciones **fuera de muestra**:

| Forma funcional | R² fuera de muestra |
|---|---|
| **Lineal** | **0,744** |
| Cuadrática | 0,744 |
| Bosque aleatorio | 0,730 |

La lineal generaliza igual o mejor que las alternativas flexibles, así que usarla no es una
simplificación: es la elección correcta para estos datos. Las tres coinciden en el mismo
cuartil para el **60%** de las comunas y quedan a un cuartil de distancia en el **94%** —
pero el top-15 individual coincide en solo **10 de 15**.

Es la misma regla que ya impone el error muestral: **grupos sí, puestos no.** Por eso el
módulo solo nombra las **57 comunas** que pasan los dos filtros independientes: superan su
propio error de muestreo *y* no cambian de cuartil con ninguna de las tres formas
funcionales.

Ese conteo es un **techo**, no una cifra firme: el intervalo del ajustado hereda el error
del índice crudo sin sumarle el de estimar los seis coeficientes de la regresión. Con el
error completo serían menos de 57.

> **Cuidado con el salto de puestos.** Es en parte aritmético: el ranking crudo está muy
> correlacionado con la pobreza y el ajustado es ortogonal a ella por construcción, así que
> las comunas pobres tienden a subir por definición. Lo interpretable es el valor del ajuste
> y su intervalo, no cuántos lugares se movió.

---

## Metodología

### La advertencia que hay que tomarse en serio

**CASEN 2024 no es representativa a nivel comunal.** El Ministerio de Desarrollo Social
lo dice explícitamente: *"no se recomienda realizar estimaciones a nivel provincial y
comunal"*. Sin embargo, entrega el factor de expansión comunal (`expc`) para quien lo
necesite.

La postura adoptada, documentada en el código:

1. Se usa `expc`, pero se calcula el tamaño muestral real de cada comuna.
2. **Se descartan las comunas con menos de 100 personas encuestadas** — 21 de 335.
3. Se reporta el `n_muestra` de cada comuna en el CSV de salida, para que cualquiera
   pueda juzgar la solidez de cada estimación.

La cobertura de CASEN es de 335 comunas: excluye 10 "áreas especiales" definidas por el
INE (Ollagüe, Juan Fernández, Isla de Pascua, Cochamó, Chaitén, Futaleufú, Hualaihué,
Palena, Guaitecas y O'Higgins).

### Hallazgo secundario sobre los factores de expansión

La población expandida con `expc` suma **20.095.516 personas**, pero el **Censo 2024
contó 18.480.432**. Los factores de CASEN 2024 están calibrados con *proyecciones del
Censo 2017*, que sobreestimaron la población en aproximadamente **8,7%**. Es una
limitación relevante que conviene señalar en cualquier análisis que use esta base.

### Las tres dimensiones del índice

| Dimensión | Definición | Fuente |
|---|---|---|
| Participación laboral femenina | % de mujeres de 15 a 64 años en la fuerza de trabajo | `activ`, `sexo`, `edad` |
| Ingreso autónomo propio | % de mujeres de 15+ con ingreso autónomo mayor a cero | `yautcor` |
| Escolaridad femenina | Años promedio de escolaridad, mujeres de 25+ | `esc` |

Cada una se normaliza min-max a escala 0–100 y el IAEM es su **promedio simple**.

Se usó promedio simple y no los pesos del PCA de forma deliberada: los pesos iguales
son transparentes y replicables. El PCA se reserva para *validar*, no para ponderar.
CP1 explica el **82,6%** de la varianza y todas las cargas tienen el mismo signo.

Un matiz honesto sobre esa validación: la correlación IAEM vs CP1 de **+1,000** no es
un logro, es **aritmética**. Promediar tres variables que correlacionan entre 0,67 y
0,84 y descubrir que el primer componente coincide con ese promedio era el resultado
inevitable. Lo que el PCA sí aporta es el signo común de las cargas —eso podría haber
fallado y no falló— y, sobre todo, el **rechazo de la razón de ingreso**, que es donde
la técnica ganó su lugar en este trabajo.

### Cuánto vale cada estimación comunal

Las muestras comunales van de 100 a 8.402 personas, así que ninguna cifra es exacta.
`src/05_incertidumbre.py` calcula el error estándar de cada comuna a partir del *n*
efectivo de Kish, y el resultado cambia cómo hay que leer todo lo demás:

| | |
|---|---|
| Error estándar típico del IAEM | **5,1 puntos** (IC 95% de ±10,0) |
| Desviación estándar entre comunas | 15,3 puntos |
| **Diferencia mínima detectable entre dos comunas** | **14,2 puntos** |
| **Fiabilidad del índice** | **≤ 0,87** |
| Pares consecutivos del ranking distinguibles | **0 de 313** |
| Comunas indistinguibles de la mediana nacional | 149 (47%) |
| Separación entre una comuna típica del 25% superior y una del 25% inferior | **5,1 errores estándar** |

La fila que ordena todas las demás es la tercera. Para afirmar que dos comunas difieren
hay que contar el error de **las dos**: 1,96 × √2 × 5,1 = **14,2 puntos**. Y la mitad
central del país entera cabe en una banda de 20 puntos. De ahí la lectura correcta, que
es más angosta que "tramos sí, puestos no":

> **El índice separa los extremos y no ordena el medio.** Sirve para decir "Galvarino
> está entre las comunas de menor autonomía del país". No sirve para decir en qué puesto
> está, ni en qué cuartil, ni para compararla con la que tiene al lado en la tabla.

Por eso el índice **no se reporta en cuartiles**. Con cuartiles, el 79% de las comunas
tenía un intervalo que cruzaba un corte: su etiqueta la decidía el azar de muestreo. En
su lugar, cada comuna se clasifica por lo que su intervalo permite afirmar:

| Clasificación | Comunas | |
|---|---|---|
| Bajo la mediana nacional | 76 | 24% |
| **No distinguible de la mediana** | **149** | **47%** |
| Sobre la mediana nacional | 89 | 28% |

La categoría más grande es la que dice que no se sabe, y eso es un resultado, no una
falla del método: **solo en 165 de 314 comunas (53%) se puede afirmar algo.**

**El efecto de conglomerado ya está aplicado.** CASEN entrevista varias viviendas por
manzana y los vecinos se parecen, así que el *n* efectivo de Kish —que solo descuenta la
desigualdad de los pesos— no basta. `01_tabla_maestra.py` mide la correlación intraclase
sobre las UPM reales (`varunit`) y `05_incertidumbre.py` aplica el factor por dimensión:

| Dimensión | ICC | deff | factor sobre el error |
|---|---|---|---|
| Participación laboral (15–64) | 0,038 | 1,19 | ×1,09 |
| Ingreso propio (15+) | 0,037 | 1,25 | ×1,12 |
| **Escolaridad (25+)** | **0,203** | **2,12** | **×1,46** |

La escolaridad se agrupa mucho más entre vecinos que la participación laboral, así que un
factor único habría subestimado el error de una y exagerado el de la otra.

Aun así los intervalos siguen siendo una **cota inferior**, porque la propagación supone
independencia entre tres dimensiones que correlacionan entre 0,67 y 0,84 al medirse sobre
las mismas mujeres. Por eso la fiabilidad se reporta como **≤ 0,87** y no como 0,87: es un
techo. El índice es menos preciso que lo que dice esta tabla, no más.

### Lo que quedó fuera del índice, y por qué

**Jefatura de hogar femenina.** Es tentador sumarla como "más jefas = más autonomía",
pero en Chile la jefatura femenina está fuertemente asociada a hogares monoparentales
en situación de vulnerabilidad. Alta jefatura femenina puede indicar autonomía o
precariedad, y el índice no puede distinguir entre ambas. Se conserva como variable de
**contexto** para interpretar los grupos.

### Tipologías (K-means)

El coeficiente de silueta favorecía k=2, pero esa partición solo reproduce el ranking
alto/bajo que el índice ya entrega. Para que las tipologías aportaran información nueva
se exigió k ≥ 3 y se eligió el mejor de ese rango: **k = 4**.

**Advertencia sobre la fuerza de estos grupos.** La silueta de k=4 es **0,278**, y la
del mejor k posible (k=2) es 0,346. Bajo 0,5 la estructura se considera débil y bajo
0,25 prácticamente inexistente: estos datos están en esa zona. Las tipologías son una
**conveniencia descriptiva** para ordenar la exposición, no grupos naturales que los
datos revelen. Presentarlas como un descubrimiento sería sobrevender el resultado; lo
que sí sostienen es el contraste entre los grupos 0 y 1 que se explica abajo.

| Grupo | Comunas | IAEM | Participación | Escolaridad | Razón ingreso | Ejemplos |
|---|---|---|---|---|---|---|
| 0 | 87 | 31,6 | 48,3% | 9,6 | **0,992** | Punitaqui, Sagrada Familia, Nueva Imperial |
| 1 | 66 | 31,8 | 48,0% | 9,5 | **0,746** | Cabildo, Litueche, Melipeuco, Florida |
| 2 | 121 | 50,8 | 59,7% | 11,0 | 0,861 | Penco, Pica, Linares, Lebu |
| 3 | 40 | 70,7 | 70,3% | 12,9 | 0,811 | La Florida, Viña del Mar, Iquique |

**Los grupos 0 y 1 son la mejor justificación del clustering.** Tienen IAEM
prácticamente idéntico (31,6 vs 31,8) pero paridad de ingresos opuesta (0,992 vs 0,746).
Un ranking unidimensional los trataría como equivalentes; son realidades distintas y
requieren políticas distintas.

---

## Resultados

**Cuartil más alto:** Ñuñoa (97,1) · Providencia (92,8) · Las Condes (92,4) ·
Vitacura (86,7) · Santiago (86,7)

**Cuartil más bajo:** Galvarino (4,5) · La Higuera (9,0) · Lumaco (13,4) ·
Pencahue (14,3) · Combarbalá (14,9)

Esas cinco de arriba no están ordenadas entre sí de forma significativa —sus intervalos
se solapan— pero **el grupo entero sí se distingue del de abajo**, y por mucho. Esa es
la afirmación que los datos sostienen.

Nueve de las diez comunas con mayor autonomía están en la Región Metropolitana. La
excepción es **Chile Chico**, en Aysén. En el extremo opuesto, La Araucanía concentra
buena parte de las comunas con menor autonomía.

Una precaución sobre los extremos: la normalización min-max ancla toda la escala en los
casos más extremos, y esos casos son también los peor medidos. El piso de participación
lo fija Galvarino (n = 135) y el de escolaridad, Lumaco (n = 165), frente a una mediana
nacional de 330. Los extremos del índice son los puntos donde más conviene mirar el
intervalo de confianza antes de citar la cifra.

---

## Modelo predictivo: ¿quién es ella, o dónde vive?

El índice es descriptivo. Para responder una pregunta causal se entrenó un modelo
supervisado sobre **75.331 mujeres de 15 a 64 años**.

- **Target:** participa de la fuerza de trabajo (ocupada o desocupada)
- **Split:** 75/25 estratificado + validación cruzada 5-fold
- **Modelos:** regresión logística (baseline) vs. Gradient Boosting

### La trampa que se evita

**El IAEM no puede ser predictor de la participación laboral individual.** El índice se
construye agregando la participación de las mujeres de esa comuna: usarlo para predecir
la participación de una mujer de esa misma comuna es introducir el promedio del target
como variable explicativa — *data leakage* de manual.

Por eso el contexto territorial se construye **solo con el mercado laboral masculino** de
la comuna (ingreso mediano, escolaridad y tasa de ocupación de los hombres): describe la
fuerza económica local sin contener información sobre el resultado de las mujeres.

| Modelo | Variables | AUC (Gradient Boosting) | CV 5-fold |
|---|---|---|---|
| M1 | Solo individuales | 0,8008 | 0,7962 ± 0,0019 |
| **M2** | **+ territorio exógeno** ← *reportado* | **0,8053** | **0,8008 ± 0,0027** |
| M3 | + IAEM ← *con fuga, a propósito* | 0,8056 | 0,8014 ± 0,0023 |

### Un resultado que contradijo la hipótesis

Se esperaba que M3 inflara la métrica de forma evidente. **No lo hizo:** M3 − M2 = **+0,0003
AUC**. La precaución metodológica sigue siendo correcta, pero el efecto empírico resultó
nulo — y eso revela algo más importante que la fuga misma.

**Importancia por permutación:** edad (0,157) y escolaridad (0,073) dominan. El peso
relativo es **96,1% individual vs 3,9% territorial**.

Una limitación del modelo que conviene declarar: **no pondera por `expc`.** Trata a cada
mujer encuestada como una observación y no como la población que representa, así que los
grupos que CASEN sobremuestrea pesan más de lo que les corresponde. Para comparar el
poder predictivo relativo de M1, M2 y M3 —que es para lo que se usa— el sesgo afecta a
los tres por igual y la comparación se sostiene. Para leer los coeficientes como
descripción del país, no.

---

## La conclusión: composición vs. contexto

Aquí las dos mitades del trabajo entran en tensión:

- El **índice** muestra variación territorial enorme: de **4,5 (Galvarino) a 97,1 (Ñuñoa)**.
- El **modelo** dice que el territorio explica solo el **3,9%** del poder predictivo.

No es contradicción. Es la distinción clásica entre **efecto composición** y **efecto
contexto**:

> Las comunas difieren no tanto porque el lugar cambie el comportamiento de las mujeres,
> sino porque **las mujeres que viven en cada comuna son distintas** en edad y escolaridad.

Ñuñoa no *produce* autonomía económica: **concentra** mujeres con más años de estudio. El
IAEM es un buen termómetro de dónde está el problema, pero no debe leerse como si la
comuna fuera la causa.

**Implicancia de política pública:** una intervención puramente territorial rendiría menos
que una centrada en la escolaridad femenina — segunda variable más importante del modelo,
y la única de las tres primeras sobre la que la política pública puede actuar.

---

## Comparador de comunas pares

Un ranking nacional le sirve de poco a un municipio. Que Galvarino esté en el puesto 314
de 314 no le dice a nadie qué hacer, y compararse con Ñuñoa es inútil: son realidades
económicas incomparables.

La pregunta útil es otra: **entre las comunas que parten de condiciones parecidas a la
mía, ¿hay algunas a las que les va mejor, y en qué exactamente?**

### La decisión de diseño que evita la circularidad

Si se definiera la similitud con las mismas variables que después se comparan, el ejercicio
sería circular. Por eso se separan los dos espacios:

| Espacio | Variables | Rol |
|---|---|---|
| **Similitud** | Ingreso, escolaridad y ocupación **masculina** de la comuna + tamaño poblacional | Define quién se parece a quién |
| **Comparación** | Las tres dimensiones del IAEM (resultados de las mujeres) | Define qué se mide |

Cuando dos comunas con el mismo punto de partida llegan a resultados distintos, esa
diferencia **no se explica por "es que somos pobres"**. Ahí hay margen real de política
pública.

Cada comuna se compara con sus **10 vecinas más cercanas** en el espacio estructural
(k-NN). Validación: la correlación entre el IAEM de una comuna y la mediana de sus pares
es **r = +0,789** — las condiciones estructurales sí predicen el resultado, así que los
pares son comparables y la brecha residual es interpretable.

### Qué entrega, por comuna

- Su IAEM frente a la **mediana de sus pares** (no frente al máximo nacional)
- **Margen alcanzable**: cuánto podría subir para igualar al 25% mejor de sus pares — una
  meta que comunas parecidas ya lograron, no una aspiración abstracta
- **Dimensión prioritaria**: dónde está la mayor brecha, en desviaciones estándar
- **Referentes concretos** a mirar, con nombre y cifra

```bash
python src/04_comparador.py Galvarino
```

```
  GALVARINO  -  Región de La Araucanía
  IAEM: 4.5  |  Puesto nacional: 314 de 314  |  Tipología: grupo 1

  Mediana de los pares : 22.6
  Esta comuna          :  4.5

  >> Rinde 18.1 puntos POR DEBAJO de comunas que parten de
     condiciones equivalentes.

  Margen alcanzable: +19.5 puntos para igualar al 25% mejor de sus pares.
  Donde está la mayor brecha: Mujeres con ingreso propio (-1.75 s.d.)
  Referentes: Quemchi (36) | San Juan de la Costa (30) | Ercilla (24)
```

### Honestidad sobre sus límites

La brecha vs. pares **no es independiente del ranking**: r = +0,649, es decir, el IAEM
absoluto explica el **42%** de su varianza y deja **58%** sin explicar. Parte de esa
correlación es un artefacto conocido — la mediana de los pares regresa hacia el centro de
la distribución, así que una comuna con IAEM extremo tiende a mostrar brecha del mismo
signo.

Hay un límite más duro, y es el muestral: **solo 122 de las 314 comunas (39%) tienen una
brecha mayor que su propio intervalo de confianza.** En las otras 192 la diferencia con
sus pares cabe dentro del error de medición y no debería interpretarse. La ficha de cada
comuna reporta su error estándar justamente para poder hacer ese chequeo antes de sacar
conclusiones.

Por eso la brecha se lee **junto a la ficha**, no como un segundo ranking. Su aporte real
son los **57 casos discordantes** (18% del total):

- **23 comunas sobre la mediana nacional que rinden bajo sus pares** — Machalí (puesto 57)
  y La Serena (puesto 126) encabezan la lista. El ranking no las delata.
- **34 comunas bajo la mediana nacional que rinden sobre sus pares** — Curarrehue y
  Contulmo logran ~25 puntos más de lo que sus condiciones harían esperar. El ranking las
  esconde.

Esos casos son los que un ranking nunca muestra y son, en ambas direcciones, los más
interesantes para política pública: dónde hay holgura desaprovechada y dónde hay algo que
está funcionando y vale la pena estudiar.

---

## Estructura del proyecto

```
indice-autonomia/
├── data/
│   ├── raw/                        # descargas originales (no versionadas)
│   │   ├── casen_2024.dta                        1,5 GB · 877 variables
│   │   ├── casen_2024_provincia_comuna.dta       llave geográfica + expc
│   │   └── Libro_de_codigos_...xlsx              incluye tabla CUT
│   └── processed/
│       └── tabla_maestra_comunal.csv             335 comunas × 19 columnas
├── notebooks/
│   ├── 00_cuaderno_didactico.ipynb # enseña el método (48 celdas, 20 de código)
│   └── IAEM_presentacion.ipynb     # presenta los resultados (34 celdas)
├── src/
│   ├── utils.py                    # rutas, media/mediana ponderada, tabla CUT
│   ├── download_datos.py           # descarga + validación de firma de archivo
│   ├── 00_inspeccionar.py          # explora la estructura de las bases
│   ├── 01_tabla_maestra.py         # ETL: 218.367 personas → 335 comunas
│   ├── 02_indice_clustering.py     # índice, PCA, paradoja, K-means, figuras
│   ├── 03_modelo_predictivo.py     # M1/M2/M3, ROC, importancia por permutación
│   ├── 04_comparador.py            # comunas pares, brecha residual, fichas
│   ├── 05_incertidumbre.py         # error estándar por comuna, tramos, fiabilidad
│   ├── 07_indice_ajustado.py       # descuenta el desarrollo comunal; robustez
│   ├── 06_dashboard.py             # arma el HTML autocontenido
│   └── dashboard_template.html     # plantilla: CSS y gráficos SVG sin librerías
├── output/
│   ├── dashboard.html              # ← panel visual, se abre con doble clic
│   ├── iaem_comunal.csv            # resultado principal
│   ├── iaem_con_incertidumbre.csv  # + error estándar, IC 95%, tramo y precisión
│   ├── iaem_ajustado.csv           # residuo por desarrollo comunal, casos robustos
│   ├── diagnostico_ajuste.json     # cifras del ajuste que consume el dashboard
│   ├── comparador_comunas.csv      # pares, brecha y prioridad por comuna
│   ├── perfil_tipologias.csv
│   ├── comparacion_modelos.csv
│   ├── importancia_variables.csv
│   └── figuras/
│       ├── 00_paradoja_cuadrantes.png   ← gráfico principal
│       ├── 01_seleccion_k.png
│       ├── 02_ranking.png
│       ├── 03_por_region.png
│       ├── 04_correlaciones.png
│       ├── 06_curvas_roc.png
│       ├── 07_importancia.png
│       ├── 08_matriz_confusion.png
│       ├── 09_brecha_vs_pares.png
│       └── 10_absoluto_vs_relativo.png
├── tests/
│   └── test_pipeline.py            # 43 tests sobre las salidas (~3 s)
├── requirements.txt
├── .gitignore
├── GUIA.md                         # cómo levantarlo, probarlo y qué hace cada paso
└── README.md
```

## Cómo reproducirlo

```bash
pip install -r requirements.txt

python src/download_datos.py        # descarga ~1,5 GB y valida las firmas
python src/00_inspeccionar.py       # explora la estructura de las bases
python src/01_tabla_maestra.py      # ETL: 218.367 personas → 335 comunas (~1 min 45 s)
python src/02_indice_clustering.py  # índice, PCA, paradoja, K-means, figuras
python src/03_modelo_predictivo.py  # modelos M1/M2/M3 y evaluación
python src/04_comparador.py         # comunas pares y brecha residual
python src/05_incertidumbre.py      # error estándar, tramos y fiabilidad
python src/07_indice_ajustado.py    # ajuste por desarrollo comunal + robustez
python src/06_dashboard.py          # arma output/dashboard.html

python src/04_comparador.py Galvarino   # ficha de una comuna concreta
```

**Tiempo total de procesamiento: 5 min 29 s** (Windows 11, Python 3.13.1). La descarga
inicial es aparte y solo se hace una vez.

### Ver los resultados

```bash
python src/06_dashboard.py
start output/dashboard.html         # en macOS o Linux: open / xdg-open
```

`output/dashboard.html` es un **único archivo autocontenido**: los datos van embebidos
como JSON y los gráficos se dibujan en SVG sin librerías externas. Se abre con doble
clic en cualquier computador, sin instalar nada, sin levantar un servidor y sin
conexión — que es exactamente lo que hace falta el día de la presentación. Trae modo
claro y oscuro, tabla de datos detrás de cada gráfico y un buscador con la ficha de cada
una de las 314 comunas.

Los gráficos muestran **intervalos de confianza, no solo puntos**. Es la diferencia
principal con las figuras estáticas de `output/figuras/`.

### Verificación

```bash
python -m pytest tests/ -v      # 43 tests, ~3 s
```

Los tests no reprocesan los datos: leen las salidas y verifican que **los hallazgos del
informe sigan siendo ciertos** — que la paradoja siga siendo negativa y significativa, que
el aporte territorial siga siendo pequeño, que ningún AUC supere 0,95 (lo que delataría
fuga), que existan casos discordantes en el comparador. Si alguien cambia el código y rompe
un supuesto, los tests lo detectan antes que el profesor.

> **Guía completa en [`GUIA.md`](GUIA.md)**: instalación, solución de problemas, el recorrido
> de los datos paso a paso, y las preguntas que les pueden hacer en la presentación con sus
> respuestas.

Hay dos cuadernos, con propósitos distintos. Ambos cargan los resultados ya procesados, así
que ejecutan en segundos sin releer los 1,5 GB:

| Cuaderno | Para qué sirve |
|---|---|
| `00_cuaderno_didactico.ipynb` | **Enseña el método.** Cada concepto —ponderación, media vs. mediana, PCA, silueta, AUC, data leakage, k-NN— viene con código que lo demuestra en vivo sobre los datos reales. Incluye la reproducción del PCA que rechazó la razón de ingreso y un AUC calculado a mano. |
| `IAEM_presentacion.ipynb` | **Presenta los resultados.** El relato completo para exponer: hallazgos, figuras y conclusiones. |

`download_datos.py` valida la firma binaria de cada archivo (`<stata_dta`, `PK\x03\x04`):
un portal caído puede devolver HTTP 200 con una página de error, y sin esa validación el
pipeline fallaría mucho más adelante con un error incomprensible.

Los scripts resuelven los nombres de variables de forma defensiva: CASEN los cambia
entre versiones, así que `01_tabla_maestra.py` prueba varias alternativas
(`ytrabajocor` / `ytrabajocorh` / `yoprcor`, etc.) y reporta cuál encontró.

---

## Limitaciones

1. **Representatividad comunal.** Ya discutida. Las estimaciones comunales de CASEN son
   indicativas, no oficiales. El filtro de n ≥ 100 lo mitiga pero no lo elimina.
1. **El filtro de muestra cuenta a todos, no a las mujeres.** `MIN_MUESTRA = 100` mira la
   muestra completa de la comuna, pero el índice se calcula solo sobre mujeres. La comuna
   con menos tiene **32 mujeres de 15 a 64** (San Rosendo, con 117 encuestados en total), y
   **146 de las 314 comunas tienen menos de 100**. No se excluyen —subir el umbral a 100
   mujeres dejaría fuera casi la mitad del país— pero su error estándar es grande y quedan
   marcadas como poco precisas. Las 10 estimaciones menos precisas son casi todas de este
   grupo.
1. **El ranking no es interpretable puesto a puesto.** Con un error estándar típico de
   5,1 puntos hacen falta 14,2 puntos de diferencia para distinguir dos comunas: ninguno de
   los 313 pares consecutivos lo logra y el 47% de las comunas no se separa de la mediana
   nacional. **El índice separa los extremos y no ordena el medio.** Los intervalos son
   además una cota inferior: ya incluyen el efecto de conglomerado, pero siguen suponiendo
   independencia entre tres dimensiones que correlacionan fuerte.
1. **La razón de ingreso es casi discreta.** Cociente de dos medianas sobre submuestras de
   ocupados que en las comunas chicas son de unas pocas decenas de casos. El resultado se
   apelmaza en fracciones de sueldos redondos: **28 comunas marcan exactamente 1,000**, 22
   marcan 0,8333 (= 5/6) y 9 marcan 0,9091 (= 10/11). Son **59 comunas, el 19% del país,
   sobre tres valores.** No se comporta como una variable continua, y es justamente la
   variable sobre la que descansa la paradoja de la paridad.
1. **Las tipologías tienen estructura débil** (silueta 0,278). Son una conveniencia
   descriptiva, no grupos que los datos revelen.
1. **La validación con PCA es en parte tautológica.** Ver la sección de metodología.
1. **El modelo predictivo no pondera por `expc`.** Válido para comparar M1/M2/M3 entre
   sí; no para leer sus coeficientes como descripción de la población.
1. **El índice crudo mide en gran parte desarrollo comunal** (R² = 0,76 contra variables
   que no miden a ninguna mujer; 0,65 al descontar el ruido muestral compartido). El índice
   ajustado corrige eso a costa de bajar la fiabilidad de ≤0,87 a ≤0,47, o sea que **más de
   la mitad de lo que varía el ajustado es ruido**. Ninguna de las dos versiones es la
   correcta para todo: el crudo responde *dónde viven mejor las mujeres* con precisión
   razonable, el ajustado *dónde se logra más de lo esperable* con precisión baja, y sirve
   para comparar grupos más que comunas.
1. **Estimación directa, no SAE.** El Ministerio publica pobreza comunal con *Small Area
   Estimation* justamente porque la estimación directa a nivel comunal es frágil. Sigue
   siendo la limitación de fondo del proyecto.
2. **Factores de expansión desactualizados.** Calibrados con proyecciones del Censo 2017,
   con un desvío de ~8,7% respecto del Censo 2024.
3. **Corte transversal.** Con una sola ola no se puede afirmar causalidad ni medir
   evolución. La comparación con CASEN 2017 o 2022 es el paso natural siguiente.
4. **El índice no mide trabajo no remunerado.** Es una dimensión central de la autonomía
   económica femenina y CASEN 2024 no la captura en el módulo usado.
5. **Riesgo de estigmatización.** Un ranking público de comunas puede leerse como juicio
   sobre sus habitantes. El índice describe condiciones estructurales del mercado
   laboral local, no méritos individuales.

## Próximos pasos posibles

- Comparar con CASEN 2017 y 2022 para medir hacia dónde se movió cada comuna.
- Implementar SAE (*Small Area Estimation*), la metodología que el propio Ministerio usa
  para publicar pobreza comunal, y contrastar con las estimaciones directas.
- Mapa coroplético con el GeoJSON de comunas de la BCN.
- Cruzar con gasto municipal (SINIM) o con la oferta de salas cuna, que es una de las
  restricciones más citadas para la participación laboral femenina.

---

## Fuentes

- **CASEN 2024** — Observatorio Social, Ministerio de Desarrollo Social y Familia.
  Base publicada en enero de 2026.
  https://observatorio.ministeriodesarrollosocial.gob.cl/encuesta-casen-2024
- **Censo 2024** — Instituto Nacional de Estadísticas. Base publicada en diciembre de 2025.
  https://censo2024.ine.gob.cl/
- **Nota de uso de bases de datos CASEN 2024** — División Observatorio Social, enero 2026.
- **Estimaciones comunales de pobreza (SAE)** — Observatorio Social.
  https://observatorio.ministeriodesarrollosocial.gob.cl/pobreza-comunal
