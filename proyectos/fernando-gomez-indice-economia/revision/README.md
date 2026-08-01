# Documentación IAEM — carpeta `revision`

Explicación completa del proyecto **Índice de Autonomía Económica de las Mujeres**
(IAEM · Casen 2024): la teoría de cada técnica, la práctica paso a paso, los
hallazgos y las limitaciones.

## Ver la documentación

**Doble clic en `documentacion.html`.**

Es un único archivo autocontenido: las 12 figuras van embebidas y no usa librerías
externas. Se abre en cualquier navegador, sin instalar nada, sin servidor y sin
conexión a internet. Trae índice navegable y modo claro/oscuro (botón arriba a la
derecha).

## Contenido

- **1 · La teoría** — media/mediana ponderada, factor de expansión, min-max, PCA,
  K-means y silueta, AUC/ROC, data leakage, k-NN, error estándar / n efectivo de
  Kish / efecto de conglomerado, y R² corregido por ruido compartido.
- **2 · La práctica** — qué hace cada script (`01`→`07` + dashboard), qué entra,
  qué sale y las decisiones difíciles de cada uno.
- **3 · Los hallazgos** — paradoja de la paridad, composición vs. contexto, qué
  mide realmente el índice, el comparador y el hallazgo sobre los factores de
  expansión.
- **4 · Limitaciones** declaradas honestamente.

---

## Reproducir el proyecto (opcional)

La documentación solo necesita el navegador. Para regenerar los datos y las
figuras desde cero, desde la carpeta raíz del proyecto (`indice-autonomia/`):

```bash
pip install -r requirements.txt

python src/download_datos.py        # descarga ~1,5 GB y valida firmas
python src/01_tabla_maestra.py      # ETL      (~1 min 46 s)
python src/02_indice_clustering.py  # índice + PCA + K-means
python src/03_modelo_predictivo.py  # modelos M1/M2/M3
python src/04_comparador.py         # comunas pares
python src/05_incertidumbre.py      # error estándar y tramos
python src/07_indice_ajustado.py    # ajuste por desarrollo comunal
python src/06_dashboard.py          # arma output/dashboard.html

python -m pytest tests/ -v          # 43 tests, ~3 s
```

**Requisitos:** Python 3.13, ~2 GB de disco y ~4 GB de RAM libres. Tiempo total de
procesamiento: 5 min 29 s (la descarga inicial es aparte y se hace una sola vez).

> Para el detalle completo de instalación, solución de problemas y preguntas de
> presentación, ver `GUIA.md` en la raíz del proyecto.
