"""
IAEM — Laboratorio interactivo de autonomía económica femenina (CASEN 2024).

App de Streamlit que NO muestra resultados congelados: recalcula el índice, la
paradoja, la incertidumbre, el ajuste por desarrollo, las tipologías y el
comparador en vivo, según los controles y los datos que cargue el usuario.

Ejecutar:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analisis as A

st.set_page_config(page_title="IAEM · Autonomía económica femenina",
                   page_icon="📊", layout="wide")

COLOR_SEC = "#2b6cb0"


@st.cache_data(show_spinner=False)
def _tabla_base():
    return A.cargar_tabla()


@st.cache_data(show_spinner=False)
def _deff():
    return A.cargar_deff()


@st.cache_data(show_spinner=False)
def _modelo():
    return A.cargar_resultados_modelo()


# --------------------------------------------------------------------------- #
# Barra lateral: los controles que hacen la app "modificable"
# --------------------------------------------------------------------------- #
st.sidebar.title("⚙️ Controles")

st.sidebar.markdown("**1 · Datos**")
subido = st.sidebar.file_uploader(
    "Sube tu propia tabla comunal (CSV con el mismo formato) o usa la de CASEN 2024",
    type="csv")
if subido is not None:
    df_base = A.cargar_tabla(subido)
    origen = f"archivo subido ({subido.name})"
else:
    df_base = _tabla_base()
    origen = "CASEN 2024 (incluida)"

faltan = A.validar_columnas(df_base)
if faltan:
    st.error(f"Al CSV le faltan columnas necesarias: {faltan}. "
             "Usa el formato de `data/processed/tabla_maestra_comunal.csv`.")
    st.stop()

st.sidebar.markdown("**2 · Umbral de muestra mínima**")
min_muestra = st.sidebar.slider(
    "Descarta comunas con menos encuestados que este umbral", 30, 500, 100, 10,
    help="El pipeline original usa 100. Súbelo para quedarte solo con estimaciones "
         "más sólidas (menos comunas); bájalo para cubrir más país (más ruido).")

st.sidebar.markdown("**3 · Pesos de las dimensiones**")
st.sidebar.caption("El índice original usa promedio simple (33/33/33). Cámbialos "
                   "para ver cuánto depende el ranking de esa decisión.")
w_part = st.sidebar.slider("Participación laboral", 0.0, 1.0, 0.33, 0.01)
w_ing = st.sidebar.slider("Ingreso propio", 0.0, 1.0, 0.33, 0.01)
w_esc = st.sidebar.slider("Escolaridad", 0.0, 1.0, 0.34, 0.01)
pesos = {"participacion_fem": w_part, "ingreso_propio_fem": w_ing,
         "escolaridad_fem": w_esc}

st.sidebar.markdown("**4 · Tipologías (K-means)**")
k = st.sidebar.slider("Número de grupos (k)", 2, 8, 4)

st.sidebar.markdown("**5 · Vista del índice**")
vista = st.sidebar.radio("Vista del índice",
                         ["IAEM crudo", "IAEM ajustado por desarrollo"],
                         label_visibility="collapsed")

# --------------------------------------------------------------------------- #
# Cálculo en vivo
# --------------------------------------------------------------------------- #
d = A.construir_indice(df_base, min_muestra=min_muestra, pesos=pesos)
d = A.agregar_incertidumbre(d, _deff())
d, r2_ajuste = A.indice_ajustado(d)
d["grupo"], silueta = A.clustering(d, k=k)
d = A.comparador(d)
r_par, p_par = A.correlacion_paradoja(d)

col_indice = "IAEM" if vista == "IAEM crudo" else "iaem_ajustado"

regiones = sorted(d["nombre_region"].dropna().unique())
sel_reg = st.sidebar.multiselect("6 · Filtrar por región", regiones, default=regiones)
dv = d[d["nombre_region"].isin(sel_reg)] if sel_reg else d

st.sidebar.caption(f"Fuente de datos: {origen}")

# --------------------------------------------------------------------------- #
# Encabezado + pregunta de análisis
# --------------------------------------------------------------------------- #
st.title("📊 Autonomía económica de las mujeres en las comunas de Chile")
st.markdown(
    "**Pregunta de análisis:** ¿dónde tienen las mujeres más autonomía económica, "
    "y qué mide realmente un índice comunal construido con datos de encuesta? "
    "Mueve los controles de la izquierda para recalcular todo en vivo.")

# --------------------------------------------------------------------------- #
# Indicadores (KPIs)
# --------------------------------------------------------------------------- #
fiab = A.fiabilidad(d)
dmd = A.diferencia_minima_detectable(d)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Comunas analizadas", f"{len(d)}",
          help="Según el umbral de muestra elegido.")
c2.metric("IAEM mediano", f"{d['IAEM'].median():.1f}")
c3.metric("Fiabilidad del índice", f"≤ {fiab:.2f}" if fiab == fiab else "s/d",
          help="Fracción de la variación entre comunas que es señal, no ruido.")
c4.metric("Dif. mínima detectable", f"{dmd:.1f} pts" if dmd == dmd else "s/d",
          help="Diferencia necesaria para distinguir dos comunas.")
c5.metric("Paradoja (r)", f"{r_par:+.3f}" if r_par == r_par else "s/d",
          help="Correlación IAEM vs paridad salarial. Negativa = paradoja.")

st.divider()

# --------------------------------------------------------------------------- #
# Pestañas con las visualizaciones
# --------------------------------------------------------------------------- #
t1, t2, t3, t4, t5, t6 = st.tabs(
    ["🏆 Panorama", "🔀 La paradoja", "🎯 Qué mide", "🧩 Tipologías",
     "🔎 Comparador", "🤖 Modelo"])

with t1:
    st.subheader("Ranking comunal")
    etiqueta = "IAEM" if col_indice == "IAEM" else "IAEM ajustado"
    orden = dv.sort_values(col_indice, ascending=False)
    top = pd.concat([orden.head(15), orden.tail(15)])
    fig = px.bar(top, x=col_indice, y="nombre_comuna", color="nombre_region",
                 orientation="h", height=650,
                 labels={col_indice: etiqueta, "nombre_comuna": ""})
    fig.update_layout(yaxis={"categoryorder": "total ascending"},
                      legend_title="Región")
    st.plotly_chart(fig, width="stretch")
    st.caption("15 comunas de mayor y menor autonomía (según los filtros activos). "
               "Los extremos se distinguen entre sí; el orden fino, no.")

with t2:
    st.subheader("La paradoja de la paridad")
    fig = px.scatter(
        dv, x="IAEM", y=A.EJE_PARIDAD, color="grupo", size="poblacion_expandida",
        hover_name="nombre_comuna", size_max=32,
        color_continuous_scale="viridis", height=560,
        labels={"IAEM": "IAEM (autonomía)", A.EJE_PARIDAD: "Razón de ingreso M/H",
                "grupo": "Tipología"})
    fig.add_hline(y=dv[A.EJE_PARIDAD].median(), line_dash="dot", line_color="gray")
    fig.add_vline(x=dv["IAEM"].median(), line_dash="dot", line_color="gray")
    st.plotly_chart(fig, width="stretch")
    signo = "negativa" if r_par < 0 else "positiva"
    st.info(f"Correlación IAEM vs paridad salarial: **r = {r_par:+.3f}** "
            f"(p = {p_par:.4f}) — {signo}. Con los pesos y el umbral actuales, "
            "las comunas más igualitarias en ingresos tienden a ser las más pobres: "
            "*igualdad en la precariedad*, no autonomía.")

with t3:
    st.subheader("¿Autonomía femenina o desarrollo del territorio?")
    if r2_ajuste == r2_ajuste:
        st.markdown(
            f"El IAEM se explica en un **R² = {r2_ajuste:.2f}** con variables que no "
            "miden a ninguna mujer (pobreza, ruralidad, ingreso masculino…). "
            "El **índice ajustado** conserva solo lo que queda tras descontar eso.")
        fig = px.scatter(
            dv, x="IAEM", y="iaem_ajustado",
            color="tasa_pobreza" if "tasa_pobreza" in dv else None,
            hover_name="nombre_comuna", color_continuous_scale="viridis_r",
            height=520, labels={"IAEM": "IAEM crudo",
                                "iaem_ajustado": "IAEM ajustado",
                                "tasa_pobreza": "Pobreza"})
        fig.add_hline(y=0, line_color="#2d3748")
        st.plotly_chart(fig, width="stretch")
        st.caption("Sobre la línea: más autonomía femenina de la esperable dado el "
                   "nivel de desarrollo de la comuna.")
    else:
        st.warning("El CSV cargado no trae las variables estructurales "
                   "(pobreza, ruralidad, mercado masculino), así que no se puede "
                   "calcular el índice ajustado.")

with t4:
    st.subheader(f"Tipologías con k = {k}")
    sil_txt = f"{silueta:.3f}" if silueta == silueta else "s/d"
    st.markdown(f"Coeficiente de **silueta = {sil_txt}** "
                "(bajo 0,5 la estructura es débil; se declara como tal).")
    curva = A.curva_silueta(d)
    if not curva.empty:
        figk = px.line(curva, x="k", y="silueta", markers=True, height=300)
        figk.add_vline(x=k, line_dash="dash", line_color="#c53030")
        st.plotly_chart(figk, width="stretch")
    perfil = (d.dropna(subset=["grupo"]).groupby("grupo")
              .agg(comunas=("nombre_comuna", "count"), IAEM=("IAEM", "mean"),
                   escolaridad=("escolaridad_fem", "mean"),
                   razon_ingreso=(A.EJE_PARIDAD, "mean")).round(2))
    st.dataframe(perfil, width="stretch")

with t5:
    st.subheader("Comparador de comunas pares")
    comunas = sorted(d["nombre_comuna"].dropna().unique())
    pick = st.selectbox("Elige una comuna", comunas,
                        index=comunas.index("Galvarino") if "Galvarino" in comunas else 0)
    f = d[d["nombre_comuna"] == pick].iloc[0]
    a, b, c = st.columns(3)
    a.metric("IAEM", f"{f['IAEM']:.1f}")
    b.metric("Mediana de sus pares", f"{f.get('iaem_mediana_pares', float('nan')):.1f}")
    brecha = f.get("brecha_vs_pares", float("nan"))
    c.metric("Brecha vs. pares", f"{brecha:+.1f}",
             delta="rinde mejor" if brecha > 0 else "rinde peor")
    if pd.notna(f.get("dimension_prioritaria", np.nan)):
        st.markdown(f"**Mayor rezago:** {f['dimension_prioritaria']}  \n"
                    f"**Margen alcanzable:** +{f.get('margen_alcanzable', 0):.1f} puntos "
                    "para igualar al 25% mejor de sus pares  \n"
                    f"**Referentes a mirar:** {f.get('referentes', '—')}")
    st.caption("Cada comuna se compara con las 10 más parecidas en condiciones "
               "estructurales (mercado laboral masculino + tamaño), no con el país entero.")

with t6:
    st.subheader("Modelo predictivo: ¿quién es ella o dónde vive?")
    st.caption("Resultados del pipeline completo (script 03). Requiere el archivo "
               "crudo de 1,5 GB, así que se muestran ya calculados.")
    m = _modelo()
    if "modelos" in m:
        st.dataframe(m["modelos"], width="stretch")
    if "importancia" in m:
        imp = m["importancia"].copy()
        terr = ["ing_mediano_masc_com", "esc_masc_com", "ocupacion_masc_com"]
        imp["tipo"] = np.where(imp["variable"].isin(terr), "territorial", "individual")
        figi = px.bar(imp.sort_values("importancia"), x="importancia", y="variable",
                      color="tipo", orientation="h", height=380,
                      color_discrete_map={"individual": COLOR_SEC, "territorial": "#c53030"})
        st.plotly_chart(figi, width="stretch")
        res = imp.groupby("tipo")["importancia"].sum()
        if len(res):
            ind = res.get("individual", 0) / res.sum()
            st.info(f"Peso **individual: {ind:.0%}** vs **territorial: {1-ind:.0%}**. "
                    "Pesa mucho más quién es la mujer (edad, educación) que dónde vive.")
    if not m:
        st.warning("No se encontraron los resultados del modelo en `output/`.")

# --------------------------------------------------------------------------- #
# Explicación en lenguaje no técnico
# --------------------------------------------------------------------------- #
st.divider()
st.header("💡 El hallazgo, en simple")
st.markdown(
    """
Se quiso medir **dónde tienen las mujeres más autonomía económica** en Chile, comuna
por comuna. Aparecieron tres cosas que no eran obvias:

1. **Que hombres y mujeres ganen parecido no significa que a ellas les vaya bien.**
   En las comunas más pobres los sueldos son parecidos… porque *ambos* ganan poco.
   Es igualdad en la precariedad, no equidad.
2. **Pesa más quién es la mujer que dónde vive.** Su edad y su educación explican
   mucho más que la comuna si trabaja o no. La palanca útil es la **educación**.
3. **El índice mide, en buena parte, lo desarrollada que es la comuna**, no la
   autonomía de sus mujeres. Por eso se creó una versión **ajustada** que descuenta
   ese efecto — y esta app deja verla moviendo el selector de vista.

Lo honesto: con datos de encuesta, **el índice separa los extremos pero no ordena el
medio**. Sirve para decir "esta comuna está entre las de menor autonomía", no para
leer un puesto exacto.
""")

st.divider()
st.caption(
    "**Dataset:** CASEN 2024 — Observatorio Social, Ministerio de Desarrollo Social y "
    "Familia (microdatos de uso público, base publicada en enero de 2026). "
    "218.367 personas → 314 comunas. Fuente y licencia citadas en el README. "
    "Esta app recalcula el análisis en vivo; el modelo individual proviene del pipeline completo.")
