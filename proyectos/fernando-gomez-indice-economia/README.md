# IAEM — Índice de Autonomía Económica de las Mujeres

**Comunas de Chile · CASEN 2024**

![Python](https://img.shields.io/badge/Python-3.13-blue) ![Comunas](https://img.shields.io/badge/comunas-314-2f855a) ![Personas](https://img.shields.io/badge/personas-218.367-2b6cb0) ![Tests](https://img.shields.io/badge/tests-43%20passing-brightgreen)

Se construyó un **índice comunal de autonomía económica femenina** para 314 comunas de Chile, se validó, se puso a prueba y se descubrió que medía en buena parte **otra cosa**: el nivel de desarrollo del territorio. Este repositorio documenta ese recorrido —no solo el ranking— con el código completo, reproducible y testeado.

<p align="center">
  <img src="output/figuras/00_paradoja_cuadrantes.png" width="720" alt="La paradoja de la paridad">
</p>

---

## TL;DR — en 30 segundos

- **Qué es:** un índice de 0 a 100 (IAEM) que resume la autonomía económica de las mujeres de cada comuna, a partir de CASEN 2024.
- **Hallazgo 1 — Paradoja de la paridad:** donde hombres y mujeres ganan parecido *no* es donde hay más autonomía, sino donde ambos ganan poco. *Igualdad en la precariedad.*
- **Hallazgo 2 — Composición, no contexto:** de lo que predice si una mujer trabaja, el **96%** es quién es ella (edad, educación) y solo el **4%** el territorio.
- **Hallazgo 3 — Qué mide de verdad:** ~**⅔** de lo que ordena el índice es el desarrollo de la comuna, no la autonomía femenina. Por eso se construyó una versión **ajustada** que lo corrige.
- **Lo honesto:** el índice **separa los extremos, no ordena el medio**. Es una estimación indicativa, no oficial.

> 📄 Informe completo y detallado: **[INFORME.md](INFORME.md)** · Documentación técnica: `revision/documentacion.html`

---

## 🚀 App interactiva (Streamlit)

**🔗 URL pública:** **<https://indiceautonomiaeconomicamujeresencuestacaden2024-fwkvnmsdt7syq.streamlit.app>**

Un **laboratorio interactivo** que no muestra resultados congelados: **recalcula el índice, la paradoja, la incertidumbre, el ajuste por desarrollo, las tipologías y el comparador en vivo** según los controles. Además permite **subir otra tabla comunal** (mismo formato) para reanalizar.

```bash
pip install -r requirements.txt
streamlit run app.py
```

| Requisito mínimo de la actividad | En la app |
|---|---|
| Visualizaciones (≥3) | **5** gráficos Plotly interactivos |
| Interactividad (≥2) | **9** controles: subir CSV, umbral de muestra, 3 pesos, `k`, región, comuna, vista |
| Indicadores / KPIs (≥3) | **8** métricas (`st.metric`) |
| Explicación no técnica | sección *"El hallazgo, en simple"* |

---

## Índice

1. [El problema y los datos](#1-el-problema-y-los-datos)
2. [Cómo se construye — paso a paso](#2-cómo-se-construye--paso-a-paso)
3. [Los métodos y sus cálculos](#3-los-métodos-y-sus-cálculos)
4. [Los hallazgos](#4-los-hallazgos)
5. [Resultados](#5-resultados)
6. [Cómo reproducirlo](#6-cómo-reproducirlo)
7. [Estructura del repositorio](#7-estructura-del-repositorio)
8. [Limitaciones](#8-limitaciones)

---

## 1. El problema y los datos

CASEN 2024 entrevistó a **218.367 personas**, no a los 18,5 millones de chilenos. El Ministerio advierte que **no es representativa a nivel comunal**, pero entrega el factor de expansión comunal (`expc`) para quien lo necesite. La postura adoptada: se usa, se mide el tamaño muestral real de cada comuna y se reporta su incertidumbre.

El **IAEM** es el **promedio simple** de tres dimensiones, cada una normalizada a escala 0–100:

| Dimensión | Definición | Variables CASEN |
|---|---|---|
| Participación laboral femenina | % de mujeres de 15–64 en la fuerza de trabajo | `activ, sexo, edad` |
| Ingreso autónomo propio | % de mujeres de 15+ con ingreso autónomo > 0 | `yautcor` |
| Escolaridad femenina | Años promedio de escolaridad, mujeres 25+ | `esc` |

Como cada persona **representa a muchas otras**, todos los indicadores van ponderados. La media ponderada es:

$$\bar{x}_w = \frac{\sum_i x_i \, w_i}{\sum_i w_i}$$

Para los **ingresos** se usa **mediana ponderada**, no media: los ingresos son asimétricos y unos pocos sueldos altos distorsionarían la comparación entre comunas.

---

## 2. Cómo se construye — paso a paso

Los scripts se corren **en orden**; cada uno consume la salida del anterior. Tiempo total: **5 min 29 s**.

| # | Script | Entra | Sale | Qué hace |
|---|---|---|---|---|
| 0 | `download_datos.py` | — | 3 archivos crudos | Descarga y **valida la firma binaria** de cada archivo |
| 1 | `01_tabla_maestra.py` | `casen_2024.dta` (1,5 GB) | `tabla_maestra_comunal.csv` | ETL: 218.367 personas → 335 comunas, ponderado |
| 2 | `02_indice_clustering.py` | tabla maestra | `iaem_comunal.csv` | Índice + validación PCA + K-means |
| 3 | `03_modelo_predictivo.py` | `casen_2024.dta` | `comparacion_modelos.csv` | Modelo M1/M2/M3, ¿quién o dónde? |
| 4 | `04_comparador.py` | tabla + índice | `comparador_comunas.csv` | Comunas pares (k-NN) |
| 5 | `05_incertidumbre.py` | tabla + índice | `iaem_con_incertidumbre.csv` | Error estándar e intervalos |
| 7 | `07_indice_ajustado.py` | índice + incertidumbre | `iaem_ajustado.csv` | Descuenta el desarrollo comunal |
| 6 | `06_dashboard.py` | todo lo anterior | `output/dashboard.html` | Panel visual autocontenido |

**Paso 1 — el ETL (el más pesado).** Carga selectiva (10 de 877 variables), resolución defensiva de nombres (`ytrabajocor`/`ytrabajocorh`/`yoprcor`), conversión de negativos a nulos (en CASEN `-99` = no responde), unión geográfica `folio + id_persona` con `validate="1:1"` para no duplicar filas en silencio.

**Paso 2 — el índice.** Normaliza, promedia, valida con PCA y agrupa en tipologías.

**Paso 3 — el modelo.** Cambia al nivel individual (75.331 mujeres de 15–64). Entrena tres modelos anidados para medir cuánto aporta el territorio, evitando *data leakage* (ver §3).

**Pasos 4, 5 y 7 — la interpretación honesta.** Comparador de pares, intervalos de confianza y la corrección por desarrollo comunal.

---

## 3. Los métodos y sus cálculos

### Normalización min-max

$$x_{norm} = 100 \cdot \frac{x - \min}{\max - \min}$$

El valor más bajo del país pasa a 0, el más alto a 100. Así las tres dimensiones son comparables y su promedio tiene sentido.

### Validación con PCA

El PCA no pondera: **valida**. Si las tres dimensiones midieran lo mismo, sus cargas tendrían el mismo signo. Resultado: CP1 explica el **82,6%** de la varianza, todas las cargas del mismo signo, correlación IAEM ↔ CP1 = **+1,000**. Y rechazó la razón de ingreso (carga −0,163), origen de la paradoja.

### K-means y silueta

Se eligió `k` maximizando la silueta con la restricción `k ≥ 3` (k=2 solo reproduce el ranking alto/bajo). Queda **k=4** (silueta 0,278, estructura débil declarada).

<p align="center"><img src="output/figuras/01_seleccion_k.png" width="520" alt="Selección de k"></p>

### Data leakage (fuga de información)

El IAEM se construye agregando la participación laboral de las mujeres de la comuna. Usarlo para predecir la participación *individual* sería meter el promedio del target como predictor. Por eso el contexto territorial se construye **solo con el mercado laboral masculino**.

### Incertidumbre: error estándar, Kish y efecto de conglomerado

Cada dimensión es una media o proporción sobre un subconjunto de mujeres:

$$SE_{prop} = \sqrt{\frac{p(1-p)}{n_{eff}}} \qquad SE_{media} = \frac{s}{\sqrt{n_{eff}}}$$

donde $n_{eff}$ es el tamaño efectivo de **Kish**, que descuenta la desigualdad de los pesos:

$$n_{eff} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}$$

Como CASEN entrevista varias viviendas por manzana (UPM), se aplica además el **efecto de diseño** por dimensión:

$$deff = 1 + (m-1)\cdot ICC \qquad\Rightarrow\qquad SE_{real} = \sqrt{deff}\cdot SE$$

| Dimensión | ICC | deff | factor sobre el error |
|---|---:|---:|---:|
| Participación laboral (15–64) | 0,038 | 1,19 | ×1,09 |
| Ingreso propio (15+) | 0,037 | 1,25 | ×1,12 |
| **Escolaridad (25+)** | **0,203** | **2,12** | **×1,46** |

El error se propaga a la escala del índice:

$$SE_{IAEM} = \frac{1}{3}\sqrt{\sum_d \left(\frac{SE_d \cdot 100}{rango_d}\right)^2}$$

Y la **diferencia mínima detectable** entre dos comunas (contando el error de ambas):

$$DMD = 1{,}96 \cdot \sqrt{2}\cdot SE_{mediano} \approx 14{,}2 \text{ puntos}$$

### R² corregido por ruido compartido (*cross-fitting*)

El índice y sus controles se estiman de las **mismas personas**, así que comparten ruido. Recalculando todo sobre dos mitades independientes de la muestra:

| Cálculo | R² |
|---|---:|
| Dentro de una misma mitad (comparten ruido) | 0,672 |
| Cruzando mitades (ruido independiente) | 0,566 |
| Inflación por ruido compartido | +0,107 |
| R² observado (muestra completa) | 0,759 |
| **R² corregido** | **0,653** |

---

## 4. Los hallazgos

### 4.1 La paradoja de la paridad

El PCA rechazó la razón de ingreso mujer/hombre. Al mirar los datos, la razón resultó sustantiva:

| | 25% de menor IAEM | 25% de mayor IAEM |
|---|---:|---:|
| Razón de ingreso M/H | **0,887** (más paridad) | 0,835 |
| Ingreso mediano mujeres | $466.016 | $650.988 |
| Ingreso mediano hombres | $528.942 | $817.865 |
| Participación laboral | 44,8% | 66,7% |

Las comunas más igualitarias en ingresos **son las más pobres**: ambos ganan poco. *Nivelación hacia abajo.* Correlación IAEM vs razón de ingreso: **r = −0,159 (p = 0,0048)**.

<p align="center"><img src="output/figuras/04_correlaciones.png" width="520" alt="Correlaciones"></p>

### 4.2 Composición vs. contexto

El índice varía muchísimo entre comunas (**4,5 → 97,1**), pero el modelo dice que el territorio explica solo el **3,9%** del poder predictivo. No es contradicción: **las mujeres que viven en cada comuna son distintas** en edad y escolaridad. Ñuñoa no *produce* autonomía: la **concentra**.

<p align="center">
  <img src="output/figuras/06_curvas_roc.png" width="420" alt="Curvas ROC">
  <img src="output/figuras/07_importancia.png" width="420" alt="Importancia de variables">
</p>

| Modelo | Variables | AUC (Gradient Boosting) |
|---|---|---:|
| M1 | Solo individuales | 0,8008 |
| **M2** | + territorio exógeno *(reportado)* | **0,8053** |
| M3 | + IAEM *(con fuga, a propósito)* | 0,8056 |

M3 − M2 = **+0,0003 AUC**: la fuga no infló nada, lo que confirma que el territorio pesa poco.

### 4.3 Qué mide realmente el índice

Regresado contra 6 variables que no miden a ninguna mujer: R² = 0,759; corregido, **0,653**. El **IAEM ajustado** conserva el residuo, quedando ortogonal al desarrollo:

| Correlación con… | IAEM crudo | IAEM ajustado |
|---|---:|---:|
| Pobreza comunal | −0,669 | 0,000 |
| Ruralidad | −0,644 | 0,000 |
| Escolaridad masculina | +0,827 | 0,000 |
| **Fiabilidad** | ≤ 0,87 | ≤ 0,47 |

<p align="center"><img src="output/figuras/11_crudo_vs_ajustado.png" width="620" alt="Crudo vs ajustado"></p>

### 4.4 El comparador de comunas pares

El aporte son los **57 casos discordantes** que el ranking esconde: comunas acomodadas que rinden bajo sus pares y comunas pobres que rinden sobre ellos.

<p align="center">
  <img src="output/figuras/09_brecha_vs_pares.png" width="420" alt="Brecha vs pares">
  <img src="output/figuras/10_absoluto_vs_relativo.png" width="420" alt="Absoluto vs relativo">
</p>

El comparador (k-NN) y el índice ajustado (regresión) coinciden en r = +0,823 — pero comparten 4 de 6 variables, así que eso valida la **robustez a la forma funcional**, no una convergencia independiente:

<p align="center"><img src="output/figuras/12_convergencia_metodos.png" width="480" alt="Convergencia de métodos"></p>

### 4.5 La incertidumbre

| | |
|---|---:|
| Error estándar típico del IAEM | 5,1 puntos |
| Diferencia mínima detectable | 14,2 puntos |
| Pares consecutivos distinguibles | 0 de 313 |
| Comunas indistinguibles de la mediana | 149 (47%) |

> **El índice separa los extremos y no ordena el medio.** Sirve para decir "Galvarino está entre las de menor autonomía", no para leer puestos exactos.

### 4.6 Hallazgo sobre los factores de expansión

La población expandida suma **20.095.516** frente a los **18.480.432** del Censo 2024: una sobreestimación de **~8,7%**, heredada de calibrar con proyecciones del Censo 2017.

---

## 5. Resultados

<p align="center">
  <img src="output/figuras/02_ranking.png" width="620" alt="Ranking de comunas">
  <img src="output/figuras/03_por_region.png" width="620" alt="Dispersión regional">
</p>

**Mayor autonomía:** Ñuñoa (97,1) · Providencia (92,8) · Las Condes (92,4) · Vitacura (86,7) · Santiago (86,7)
**Menor autonomía:** Galvarino (4,5) · La Higuera (9,0) · Lumaco (13,4) · Pencahue (14,3) · Combarbalá (14,9)

*Los extremos se distinguen entre sí; el orden dentro de cada lista, no.*

---

## 6. Cómo reproducirlo

```bash
pip install -r requirements.txt

python src/download_datos.py        # descarga ~1,5 GB y valida firmas
python src/01_tabla_maestra.py      # ETL      (~1 min 46 s)
python src/02_indice_clustering.py  # índice + PCA + K-means
python src/03_modelo_predictivo.py  # modelos M1/M2/M3
python src/04_comparador.py         # comunas pares
python src/05_incertidumbre.py      # error estándar y tramos
python src/07_indice_ajustado.py    # ajuste por desarrollo
python src/06_dashboard.py          # arma output/dashboard.html
```

**Ver los resultados:** abre `output/dashboard.html` con doble clic (un solo archivo, sin servidor).
**Ficha de una comuna:** `python src/04_comparador.py Galvarino`
**Verificar:** `python -m pytest tests/ -v` → **43 tests, ~3 s**.

Los tests no reprocesan los datos: verifican que **los hallazgos sigan siendo ciertos** (que la paradoja siga negativa y significativa, que ningún AUC supere 0,95, etc.).

### En Google Colab (sin descargar el 1,5 GB)

Todo el análisis se reproduce con **< 1 MB** de datos ya procesados:

1. Sube `notebooks/IAEM_colab.ipynb` a [Colab](https://colab.research.google.com).
2. Cuando lo pida, sube `revision/datos_para_colab.zip` (338 KB).
3. *Entorno de ejecución → Ejecutar todas.*

El cuaderno recalcula en vivo el índice, el PCA, la paradoja y el K-means (solo el modelo se muestra ya entrenado, porque requiere el archivo crudo).

### Publicar la app en Streamlit Cloud

1. El repositorio ya está en GitHub.
2. Entra a [share.streamlit.io](https://share.streamlit.io) e inicia sesión con la cuenta de GitHub.
3. **New app** → elige este repositorio, rama `main`, archivo principal `app.py`.
4. **Deploy.** Streamlit instala `requirements.txt` solo y publica una **URL pública**.
5. Pega esa URL arriba, en la sección *App interactiva*.

La app solo lee los CSV livianos del repo (`data/processed/`, `output/`), así que **no necesita el archivo de 1,5 GB** para funcionar en la nube.

---

## 7. Estructura del repositorio

```
indice-autonomia/
├── app.py                    # 🚀 app interactiva (Streamlit)
├── analisis.py               # lógica de cálculo que recalcula todo en vivo
├── src/                      # el pipeline (00 → 07 + dashboard + utils)
├── notebooks/
│   ├── 00_cuaderno_didactico.ipynb   # enseña el método paso a paso
│   ├── IAEM_presentacion.ipynb       # presenta los resultados
│   └── IAEM_colab.ipynb              # versión liviana para Colab
├── output/
│   ├── dashboard.html        # panel interactivo (doble clic)
│   ├── figuras/              # las 12 figuras de este README
│   └── *.csv, *.json         # resultados
├── revision/
│   ├── resumen_ejecutivo.html    # 1 página, para presentar
│   ├── documentacion.html        # documentación técnica completa
│   └── datos_para_colab.zip      # datos livianos para Colab
├── tests/test_pipeline.py    # 43 tests sobre las salidas
├── README.md                 # este archivo
└── INFORME.md                # informe extenso, con todo el detalle
```

---

## 8. Limitaciones

Resumen (detalle completo en **[INFORME.md](INFORME.md)**):

1. **Representatividad comunal:** estimaciones indicativas, no oficiales.
2. **El ranking no es interpretable puesto a puesto:** separa extremos, no ordena el medio.
3. **El índice crudo mide en gran parte desarrollo comunal** (R² corregido 0,65); el ajustado lo corrige a costa de fiabilidad (≤0,47).
4. **Factores de expansión desactualizados** (~8,7% de desvío vs Censo 2024).
5. **Corte transversal:** sin causalidad ni evolución temporal.
6. **No mide trabajo no remunerado**, dimensión central que el módulo usado de CASEN 2024 no captura.

---

## Dataset, licencia y fuentes

- **CASEN 2024** — Encuesta de Caracterización Socioeconómica Nacional. Observatorio Social, Ministerio de Desarrollo Social y Familia. **Microdatos de uso público** (base publicada en enero de 2026), disponibles **con cita obligatoria de la fuente** según las condiciones de uso del Observatorio Social. Volumen: **218.367 personas → 314 comunas** — suficiente para estimaciones comunales indicativas.
  - Portal y condiciones de uso: <https://observatorio.ministeriodesarrollosocial.gob.cl/encuesta-casen-2024>
- **Censo 2024** — Instituto Nacional de Estadísticas (base publicada en diciembre de 2025): <https://censo2024.ine.gob.cl/>

## Integrantes

- **Fernando Gómez**

Proyecto final · **Samsung Innovation Campus Chile 2026 — Cohort 2** · Curso de Código y Programación.
