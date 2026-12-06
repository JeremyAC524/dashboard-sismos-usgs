import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy import stats

st.set_page_config(
    page_title="Sismos Significativos (1965–2016) | USGS",
    page_icon="🌍",
    layout="wide",
)

@st.cache_data
def cargar_datos():
    df = pd.read_csv("database.csv")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Year"] = df["Date"].dt.year
    return df

df = cargar_datos()

# Encabezado principal
st.title("🌍 Dashboard Interactivo: Sismos Significativos (1965–2016)")
st.markdown(
    "Exploración interactiva del conjunto de datos del Servicio Geológico de los Estados Unidos (USGS) "
    "con **23,412 registros** históricos de eventos sísmicos significativos."
)

# Panel lateral de filtros
st.sidebar.header("🎛️ Filtros de exploración")

tipos_disponibles = sorted(df["Type"].dropna().unique().tolist())
tipos_seleccionados = st.sidebar.multiselect(
    "Tipo de evento",
    options=tipos_disponibles,
    default=tipos_disponibles,
)

min_mag = float(df["Magnitude"].min())
max_mag = float(df["Magnitude"].max())
rango_mag = st.sidebar.slider(
    "Rango de magnitud",
    min_value=min_mag,
    max_value=max_mag,
    value=(min_mag, max_mag),
    step=0.1,
)

max_depth_dataset = float(df["Depth"].max())
prof_maxima = st.sidebar.slider(
    "Profundidad máxima (km)",
    min_value=0.0,
    max_value=max_depth_dataset,
    value=max_depth_dataset,
    step=10.0,
)

# Aplicar filtros
df_filtrado = df[
    (df["Type"].isin(tipos_seleccionados))
    & (df["Magnitude"] >= rango_mag[0])
    & (df["Magnitude"] <= rango_mag[1])
    & (df["Depth"] <= prof_maxima)
].copy()

if df_filtrado.empty:
    st.warning("No hay registros que cumplan con los filtros seleccionados. Ajusta los controles en la barra lateral.")
    st.stop()

# Componente 1: Métricas y tabla de datos filtrados
st.subheader("📊 Métricas y datos filtrados")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Eventos filtrados", f"{len(df_filtrado):,}")
col2.metric("Magnitud promedio", f"{df_filtrado['Magnitude'].mean():.2f}")
col3.metric("Desv. est. magnitud", f"{df_filtrado['Magnitude'].std():.2f}")
col4.metric("Profundidad promedio (km)", f"{df_filtrado['Depth'].mean():.2f}")

columnas_visibles = [c for c in ["Date", "Year", "Type", "Magnitude", "Depth", "Latitude", "Longitude"] if c in df_filtrado.columns]
st.dataframe(df_filtrado[columnas_visibles].head(200), use_container_width=True)

# Visualizaciones principales
st.subheader("📈 Visualizaciones del análisis")

g1, g2, g3 = st.columns(3)

with g1:
    fig1, ax1 = plt.subplots(figsize=(5, 3.8))
    ax1.hist(df_filtrado["Magnitude"].dropna(), bins=25, color="#2b6cb0", edgecolor="white")
    ax1.set_title("Distribución de Magnitud")
    ax1.set_xlabel("Magnitud")
    ax1.set_ylabel("Frecuencia")
    st.pyplot(fig1)

with g2:
    fig2, ax2 = plt.subplots(figsize=(5, 3.8))
    muestra = df_filtrado.sample(min(len(df_filtrado), 3000), random_state=42)
    ax2.scatter(muestra["Depth"], muestra["Magnitude"], alpha=0.4, s=12, color="#2f855a")
    ax2.set_title("Magnitud vs. Profundidad")
    ax2.set_xlabel("Profundidad (km)")
    ax2.set_ylabel("Magnitud")
    st.pyplot(fig2)

with g3:
    fig3, ax3 = plt.subplots(figsize=(5, 3.8))
    conteo_tipo = df_filtrado["Type"].value_counts()
    ax3.barh(conteo_tipo.index[::-1], conteo_tipo.values[::-1], color="#c05621")
    ax3.set_title("Eventos por Tipo")
    ax3.set_xlabel("Cantidad")
    ax3.set_ylabel("Tipo")
    st.pyplot(fig3)

# Componente 2: Narrativa en 4 preguntas para audiencia no técnica
st.subheader("🗣️ Hallazgos clave para toma de decisiones")

p1, p2 = st.columns(2)
with p1:
    st.markdown("**1. ¿Qué analicé?**")
    st.write(
        "Analicé 23,412 registros históricos de eventos sísmicos significativos ocurridos entre 1965 y 2016 "
        "según el USGS, comparando su tipo de evento, magnitud y profundidad."
    )
    st.markdown("**2. ¿Qué encontré?**")
    st.write(
        "La gran mayoría de los registros son sismos naturales (23,232 eventos), con una magnitud promedio "
        "cercana a 5.88 y una profundidad promedio de 70.79 km con alta variabilidad."
    )

with p2:
    st.markdown("**3. ¿Qué significa?**")
    st.write(
        "No existe una relación lineal directa entre la profundidad de un evento y su magnitud, y sí ocurren "
        "eventos extremos o atípicos que exigen prepararse más allá del promedio."
    )
    st.markdown("**4. ¿Qué se recomendaría?**")
    st.write(
        "Priorizar normativas sismorresistentes, planes de emergencia y evaluación de riesgo en zonas con "
        "historial de magnitudes altas o sismicidad frecuente."
    )

# Componente 3: Validación estadística interactiva
st.subheader("🔬 Validación estadística")

prueba_elegida = st.selectbox(
    "Selecciona una prueba estadística para evaluar en el subconjunto filtrado:",
    [
        "Correlación de Pearson (Magnitud vs. Profundidad)",
        "Prueba t de una muestra (Magnitud media vs. 5.88)",
    ],
)

mag_clean = df_filtrado["Magnitude"].dropna()
depth_clean = df_filtrado["Depth"].dropna()

if prueba_elegida.startswith("Correlación"):
    datos_par = df_filtrado[["Magnitude", "Depth"]].dropna()
    if len(datos_par) >= 3 and datos_par["Magnitude"].nunique() > 1 and datos_par["Depth"].nunique() > 1:
        r_val, p_val = stats.pearsonr(datos_par["Magnitude"], datos_par["Depth"])
        st.write(f"**Coeficiente r de Pearson:** `{r_val:.4f}` | **Valor p:** `{p_val:.4e}`")
        if p_val < 0.05:
            st.info("Interpretación: Existe una relación lineal estadísticamente significativa (p < 0.05) en el filtro actual, aunque conviene revisar su magnitud práctica.")
        else:
            st.info("Interpretación: No hay evidencia de relación lineal estadísticamente significativa (p ≥ 0.05) entre magnitud y profundidad en el filtro actual.")
    else:
        st.info("Selecciona un rango con mayor variación de datos para calcular la correlación.")
else:
    if len(mag_clean) >= 2 and mag_clean.nunique() > 1:
        t_stat, p_val = stats.ttest_1samp(mag_clean, popmean=5.88)
        st.write(f"**Estadístico t:** `{t_stat:.4f}` | **Valor p:** `{p_val:.4e}`")
        if p_val < 0.05:
            st.info("Interpretación: La magnitud promedio del filtro actual difiere de forma estadísticamente significativa de 5.88 (p < 0.05).")
        else:
            st.info("Interpretación: No se observa una diferencia estadísticamente significativa respecto a la referencia de 5.88 (p ≥ 0.05).")
    else:
        st.info("Selecciona al menos dos registros con variación en magnitud para ejecutar la prueba t.")