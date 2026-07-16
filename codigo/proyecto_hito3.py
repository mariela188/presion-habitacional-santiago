# %% [markdown]
# # Hito 3 — ¿Hacia dónde se expande la densificación?
# Regresión espacial (OLS → spatial lag/error) sobre el aumento de departamentos
# por distrito, cruzada al final con el hacinamiento como lente de riesgo.
#
# Continúa el Hito 2: mismo resultado (`delta_deptos`), misma escala distrital
# (donde el Moran's I ya fue significativo: 0.217), mismas variables del EDA-3.
# Fuentes: Censo 2017 (shapefile manzanas) + Censo 2024 (parquet manzanas) +
# cartografía distrital y comunal 2024.

# %% Setup
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from chiricoca.config import setup_style
from chiricoca.maps import choropleth_map
from esda.moran import Moran
from libpysal.weights import Queen
from spreg import OLS, ML_Error, ML_Lag

from gdsutils.geo import clip_geodataframe

setup_style(dpi=96)

BBOX = (-70.85, -33.65, -70.45, -33.30)  # Gran Santiago (xmin, ymin, xmax, ymax)
IMAGES = Path("images")

RUTA_2024 = Path("data/censo2024-cartografia/Cartografia_censo2024_Pais_Manzanas.parquet")
RUTA_2017 = Path("data/censo2017-microdatos/microdatos_manzana/Microdatos_Manzana.shp")
RUTA_DISTRITAL = Path("data/censo2024-cartografia/Cartografia_censo2024_Pais_Distrital.parquet")
RUTA_CARTO = Path("data/censo2024-cartografia/Cartografia_censo2024_Pais_Comunal.parquet")

# %% [markdown]
# ## Parte 1 — Carga y preparación (mismo patrón que Hito 2)
#
# Reconstruimos `delta_deptos` a nivel de manzana (variable espina del
# proyecto) y luego la agregamos a distrito, la escala donde el LISA del
# Hito 2 mostró autocorrelación espacial significativa. Reagregamos también
# los conteos crudos de las variables sociodemográficas del EDA-3
# (arriendo, ocupación, inmigrantes, escolaridad) para usarlas como
# ingredientes del modelo.

# %% Cargar Censo 2024 — manzanas RM (columnas mínimas necesarias)
COLS_2024 = [
    "MANZENT", "COD_REGION", "COMUNA",
    "n_tipo_viv_depto", "n_vp_ocupada",
    "n_viv_hacinadas", "n_inmigrantes", "n_per",
    "prom_escolaridad18", "n_ocupado",
    "n_tenencia_arrendada_contrato", "n_tenencia_arrendada_sin_contrato",
    "SHAPE",
]

gdf_2024 = (
    gpd.read_parquet(RUTA_2024, filters=[("COD_REGION", "=", 13)], columns=COLS_2024)
    .assign(
        geometry=lambda x: x.clip_by_rect(*BBOX),
        MANZENT=lambda x: x["MANZENT"].astype("Int64").astype(str),
    )
    .set_geometry("geometry")
    .pipe(lambda x: x[~x.is_empty])
    .drop(columns=["SHAPE"], errors="ignore")
)
print(f"Manzanas 2024 en Gran Santiago: {len(gdf_2024):,}")

# %% Cargar Censo 2017 — manzanas RM (solo lo necesario para delta_deptos)
COLS_2017 = ["MANZENT", "CUT", "VIV_TIPO_D"]

gdf_2017_raw = gpd.read_file(RUTA_2017, columns=COLS_2017 + ["geometry"])
df_2017 = (
    gdf_2017_raw[gdf_2017_raw["CUT"].astype(str).str.startswith("13")]
    .drop(columns="geometry")
    .assign(MANZENT=lambda x: x["MANZENT"].astype(str).str.strip())
)
print(f"Manzanas 2017 en RM: {len(df_2017):,}")

# %% Join 2017 + 2024 y derivar delta_deptos (mismo criterio que Hito 2)
gdf = gdf_2024.merge(df_2017, on="MANZENT", how="inner")
print(f"Manzanas en ambos censos (inner join): {len(gdf):,}")

# Negativos en VIV_TIPO_D son artefactos del INE (Censo 2017) → clip antes de operar
gdf["delta_deptos"] = gdf["n_tipo_viv_depto"] - gdf["VIV_TIPO_D"].clip(lower=0)

# %% Cargar distritos y agregar manzanas vía sjoin de centroides (UTM)
distritos = (
    gpd.read_parquet(RUTA_DISTRITAL, filters=[("COD_REGION", "=", 13)])
    .assign(geometry=lambda x: x.geometry.clip_by_rect(*BBOX))
    .set_geometry("geometry")
    .pipe(lambda x: x[~x.is_empty])
    .drop(columns=["SHAPE"], errors="ignore")
    .to_crs("EPSG:4326")  # parquet nativo en SIRGAS2000 (4674) — alinear con el resto
    .reset_index(drop=True)
)
distritos["distrito_id"] = distritos.index
print(f"Distritos en Gran Santiago (RM, BBOX): {len(distritos):,}")

gdf["_esc_x_per"] = gdf["prom_escolaridad18"] * gdf["n_per"]

COLS_SUMA = [
    "delta_deptos", "n_viv_hacinadas", "n_vp_ocupada", "n_inmigrantes",
    "n_per", "n_ocupado",
    "n_tenencia_arrendada_contrato", "n_tenencia_arrendada_sin_contrato",
    "_esc_x_per",
]

centroides = gdf.to_crs("EPSG:32719").geometry.centroid.to_crs("EPSG:4326")
gdf_pts = gpd.GeoDataFrame(gdf[COLS_SUMA], geometry=centroides, crs="EPSG:4326")

joined = gpd.sjoin(
    gdf_pts, distritos[["distrito_id", "geometry"]],
    how="left", predicate="within",
)

agg = (
    joined.dropna(subset=["distrito_id"])
    .groupby("distrito_id")[COLS_SUMA]
    .sum()
    .reset_index()
)
agg["n_manzanas"] = (
    joined.dropna(subset=["distrito_id"]).groupby("distrito_id").size().values
)

dist = (
    distritos.merge(agg, on="distrito_id", how="inner")
    .pipe(lambda x: x[x["n_manzanas"] > 0].copy())
    .reset_index(drop=True)
)
print(f"Distritos con manzanas asignadas: {len(dist):,}")

# %% Derivar ingredientes (proporciones y coordenadas)
def sdiv(a, b):
    return np.where(b > 0, a / b, np.nan)

dist["pct_hacinadas"] = sdiv(dist["n_viv_hacinadas"], dist["n_vp_ocupada"])
dist["pct_arrendada"] = sdiv(
    dist["n_tenencia_arrendada_contrato"] + dist["n_tenencia_arrendada_sin_contrato"],
    dist["n_vp_ocupada"],
)
dist["pct_inmigrantes"] = sdiv(dist["n_inmigrantes"], dist["n_per"])
dist["pct_ocupado"] = sdiv(dist["n_ocupado"], dist["n_per"])
# Escolaridad ponderada por población total (aproximación: no tenemos población
# 18+ desagregada a nivel manzana, así que usamos n_per como proxy del peso).
dist["escolaridad"] = sdiv(dist["_esc_x_per"], dist["n_per"])

utm = dist.to_crs("EPSG:32719").geometry.centroid
dist["x"], dist["y"] = utm.x.values, utm.y.values

# Cargar cartografía comunal para etiquetas en los mapas
# to_crs a 4326 explícito: el parquet trae SIRGAS2000 (EPSG:4674), y el resto
# del script trabaja en 4326 — sin esto, los sjoin de comuna mezclan CRS.
carto_stgo = (
    gpd.read_parquet(RUTA_CARTO, filters=[("COD_REGION", "=", 13)])
    .pipe(clip_geodataframe, BBOX)
    .to_crs("EPSG:4326")
)

# %% [markdown]
# ## Parte 2 — Verificar distribución del resultado antes de transformar
#
# `delta_deptos` a nivel distrital debería estar muy sesgada: pocos distritos
# concentran ganancias grandes de departamentos, la mayoría gana poco o nada.
# Verificamos con `.describe()` antes de decidir si hace falta transformar.

# %% Distribución de delta_deptos distrital
print(dist["delta_deptos"].describe().round(1))
print(f"\nAsimetría (skew): {dist['delta_deptos'].skew():.2f}")

# %% [markdown]
# **Qué hacemos con la asimetría:** aplicamos `arcsinh` (seno hiperbólico
# inverso). A diferencia de `log`, admite ceros y valores negativos (por si
# algún distrito perdió departamentos netos), y comprime la cola larga igual
# que un logaritmo para los valores grandes. Es la transformación adecuada
# para un modelo lineal cuando el resultado tiene esta forma.

# %% Transformar el resultado
dist["y_densif"] = np.arcsinh(dist["delta_deptos"])

# %% [markdown]
# ### Antes y después de `arcsinh`
#
# No es un mapa porque la pregunta aquí es "cuánto" (qué forma tiene la
# distribución), no "dónde" — un histograma responde mejor que un mapa.
# Comparamos la distribución cruda de `delta_deptos` con la transformada,
# marcando la media y la mediana en cada una: mientras más lejos estén una
# de otra, más asimétrica es la distribución.

# %% Histogramas: distribución cruda vs. transformada
fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle(
    "¿Por qué transformar la variable antes de modelar?\n"
    "Distribución de delta_deptos por distrito, cruda vs. arcsinh",
    fontsize=12,
)

for ax, col, titulo in [
    (ax_l, "delta_deptos", "Cruda (escala original)"),
    (ax_r, "y_densif", "Transformada (arcsinh)"),
]:
    valores = dist[col]
    ax.hist(valores, bins=30, color="#1565c0", alpha=0.75, edgecolor="white")
    media, mediana = valores.mean(), valores.median()
    ax.axvline(media, color="#c62828", linewidth=1.8, label=f"Media = {media:.1f}")
    ax.axvline(mediana, color="#2e7d32", linewidth=1.8, linestyle="--", label=f"Mediana = {mediana:.1f}")
    ax.set_title(f"{titulo}\nAsimetría (skew) = {valores.skew():.2f}", fontsize=10)
    ax.set_xlabel(col, fontsize=9)
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
fig.savefig(IMAGES / "hito3-00b-distribucion-arcsinh.png", dpi=192, bbox_inches="tight")
plt.show()

# %% [markdown]
# #### Guion — Por qué transformamos el resultado
#
# **Tipo de gráfico:** dos histogramas lado a lado, con la media (rojo) y la
# mediana (verde) marcadas en cada uno. No es un mapa: la pregunta acá es
# sobre la forma de la distribución, no sobre su ubicación geográfica.
#
# **Variables medidas:** `delta_deptos` distrital, antes y después de
# aplicar `arcsinh`.
#
# **Qué descubrimos:** en la escala cruda, la media (167.4) y la mediana
# (1.0) quedan muy separadas — la mayoría de los distritos casi no cambió,
# pero unos pocos con ganancias enormes arrastran la media muy por encima de
# lo típico (asimetría = 1.43). Tras aplicar `arcsinh`, media (0.5) y mediana
# (0.9) quedan prácticamente juntas y la asimetría cae a -0.06 — una
# distribución casi simétrica.
#
# **Por qué es relevante:** una regresión lineal ajusta peor cuando la media
# y la mediana están muy separadas (la cola de valores extremos "tironea" la
# fórmula). Ver ambos histogramas uno al lado del otro deja clara, sin
# necesidad de leer el número de asimetría, la razón concreta por la que
# transformamos el resultado antes de modelar.

# %% [markdown]
# ## Parte 3 — Pesos espaciales y preparación de la matriz del modelo
#
# Mismo criterio que el LISA distrital del Hito 2: vecindad Queen (comparten
# borde o vértice), eliminando distritos sin vecinos (islas) antes de correr
# cualquier modelo espacial — si no, el cálculo de autocorrelación falla o
# queda mal definido para esos casos.

# %% Pesos Queen + limpieza de islas
dist = dist.dropna(
    subset=["pct_arrendada", "pct_ocupado", "pct_inmigrantes", "escolaridad", "y_densif"]
).reset_index(drop=True)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    w_check = Queen.from_dataframe(dist)

dist = dist.drop(index=w_check.islands).reset_index(drop=True)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    w = Queen.from_dataframe(dist)

print(f"Distritos en el modelo: {len(dist):,}")
print(f"Islas excluidas: {len(w_check.islands):,}")

# Ingredientes: variables del EDA-3 (Hito 2) + ubicación (proxy de renta de suelo)
INGREDIENTES = ["pct_arrendada", "pct_ocupado", "pct_inmigrantes", "escolaridad", "x", "y"]
X = dist[INGREDIENTES].values
y = dist[["y_densif"]].values

# %% [markdown]
# ## Parte 4 — Modelo simple (OLS) + chequeo del supuesto espacial
#
# Ajustamos primero una regresión simple (OLS): cada ingrediente aporta un
# coeficiente que dice cuánto se asocia con `delta_deptos`, sin considerar
# todavía si el fenómeno se "contagia" entre distritos vecinos.
#
# El chequeo de rigor: miramos si lo que el modelo **no explicó** (los
# residuos) todavía forma manchas en el mapa. Si el Moran's I de los
# residuos es significativo, el modelo simple se quedó corto y hace falta
# uno que sí modele la dependencia espacial.

# %% OLS + diagnóstico espacial
ols = OLS(
    y, X, w=w, spat_diag=True, moran=True,
    name_y="densificacion (arcsinh)", name_x=INGREDIENTES,
)
print(ols.summary)

moran_ols = Moran(ols.u.flatten(), w)
print(f"\nMoran's I residuos OLS: {moran_ols.I:.4f}  (p = {moran_ols.p_norm:.4f})")
print(
    "→ Autocorrelación significativa en los residuos: hace falta un modelo espacial"
    if moran_ols.p_norm < 0.05 else
    "→ Sin autocorrelación significativa en los residuos: el OLS ya basta"
)

# %% [markdown]
# ## Parte 5 — Modelo espacial (spatial lag)
#
# El modelo `lag` agrega un ingrediente extra: cuánto vale el resultado
# (densificación, ya transformada) en los distritos vecinos. Su coeficiente
# `rho` responde la pregunta central de este hito: **¿la densificación de un
# distrito se contagia a sus vecinos?** Si `rho` es positivo y significativo,
# el corredor de densificación del Hito 2 tiene una lógica de expansión: los
# vecinos de las zonas ya densificadas son los próximos candidatos.

# %% Modelo spatial lag
lag = ML_Lag(y, X, w=w, name_y="densificacion (arcsinh)", name_x=INGREDIENTES)
print(lag.summary)

moran_lag = Moran(lag.u.flatten(), w)
print(f"\nrho (contagio espacial): {lag.rho:.4f}")
print(f"Moran's I residuos Lag: {moran_lag.I:.4f}  (p = {moran_lag.p_norm:.4f})")

# %% [markdown]
# ### Ver la "mancha" de errores en el mapa
#
# El Moran's I de los residuos es un número que resume si los errores del
# modelo se agrupan en el espacio. Este mapa lo hace visible: coloreamos
# cada distrito según su residuo (rojo = el modelo subestimó la
# densificación real; azul = la sobreestimó). Si el patrón de colores forma
# manchas compactas de un mismo tono, confirma visualmente lo que el
# Moran's I ya probaba con un número — y si esas manchas desaparecen al
# pasar del modelo simple al espacial, confirma que el ingrediente de
# contagio (rho) sí corrigió el problema.

# %% Mapa de residuos: modelo simple (OLS) vs modelo espacial (Lag)
dist["residuos_ols"] = ols.u.flatten()
dist["residuos_lag"] = lag.u.flatten()

# Escala de color COMPARTIDA entre ambos paneles: si cada uno usara su propio
# fisher_jenks, un mismo tono de rojo podría representar magnitudes distintas
# en cada mapa y la comparación visual "¿se ve menos manchado?" no sería justa.
vmax_residuos = max(dist["residuos_ols"].abs().max(), dist["residuos_lag"].abs().max())
bins_compartidos = np.linspace(-vmax_residuos, vmax_residuos, 6)

fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16, 8), layout="constrained")
fig.suptitle(
    "¿Dónde se equivocó el modelo? Residuos de la regresión sobre densificación\n"
    "Gran Santiago · Distritos censales 2024 (misma escala de color en ambos paneles)",
    fontsize=13,
)

for ax, col, nombre, m in [
    (ax_l, "residuos_ols", "Modelo simple (OLS)", moran_ols),
    (ax_r, "residuos_lag", "Modelo espacial (Lag)", moran_lag),
]:
    choropleth_map(
        dist, col, binning="custom", bins=bins_compartidos, palette="RdBu_r",
        edgecolor="white", linewidth=0.2, ax=ax,
    )
    carto_stgo.boundary.plot(ax=ax, color="#333", linewidth=0.7, alpha=0.8)
    ax.set_title(
        f"{nombre}\nMoran's I residuos = {m.I:.3f}  (p = {m.p_norm:.3f})",
        fontsize=10,
    )
    ax.set_xlim(-70.85, -70.45); ax.set_ylim(-33.65, -33.30); ax.axis("off")

fig.savefig(IMAGES / "hito3-00-residuos-ols-vs-lag.png", dpi=192, bbox_inches="tight")
plt.show()

# %% [markdown]
# #### Guion — Mapa de residuos: antes y después del ingrediente espacial
#
# **Tipo de gráfico:** dos choropleths lado a lado (paleta divergente
# rojo-azul), uno por modelo. El rojo indica distritos donde el modelo
# subestimó la densificación real; el azul, donde la sobreestimó.
#
# **Variables medidas:** el residuo (densificación real menos la predicha
# por cada modelo), en distritos censales del Gran Santiago.
#
# **Qué descubrimos:** con la misma escala de color en ambos paneles (para
# que la comparación sea justa), el patrón visual general se ve parecido —
# no hay una limpieza dramática a simple vista, e incluso algún distrito
# puntual conserva un color igual de intenso en el mapa Lag. Esto es
# esperable: el Moran's I no mide qué tan grande es el error de un distrito
# aislado, sino si los distritos vecinos tienden a compartir el mismo tono
# más de lo que el azar explicaría. Ese patrón de vecindad sí cambia de forma
# significativa (0.136, p < 0.001 → 0.015, p = 0.561) aunque no salte a la
# vista con la misma claridad.
#
# **Por qué es relevante:** este mapa no reemplaza al Moran's I — lo
# acompaña, y de paso demuestra por qué hace falta un número y no basta con
# mirar el mapa: el ojo humano no distingue con fiabilidad si hay o no
# agrupamiento espacial real. El mapa muestra el mismo territorio que ya
# conoces del Hito 2; el Moran's I es el que confirma, con rigor estadístico,
# que el ingrediente de contagio corrigió el problema que el modelo simple
# dejaba sin resolver.

# %% Modelo de contraste: spatial error (para decidir cuál describe mejor los datos)
# Usamos err.e_filtered = (I - lambda W) u para el Moran: es el residuo que
# debería ser iid si el modelo ya capturó la dependencia. err.u la conserva
# por construcción y da un Moran's I artificialmente alto (mismo criterio
# que la clase 05).
err = ML_Error(y, X, w=w, name_y="densificacion (arcsinh)", name_x=INGREDIENTES)
moran_err = Moran(err.e_filtered.flatten(), w)
print(err.summary)
print(f"\nlambda (dependencia por error): {err.lam:.4f}")
print(f"Moran's I residuos Error (filtrados): {moran_err.I:.4f}  (p = {moran_err.p_norm:.4f})")

# %% [markdown]
# #### Guion — Regresión espacial: ¿se contagia la densificación?
#
# **Tipo de gráfico/técnica:** regresión espacial (OLS → spatial lag/error).
# No es un mapa sino una tabla de coeficientes; el rigor se muestra
# comparando el Moran's I de los residuos antes y después de agregar el
# componente espacial.
#
# **Variables medidas:** `delta_deptos` distrital (transformado) como
# resultado; % arriendo, % ocupados, % inmigrantes, escolaridad promedio y
# ubicación como ingredientes.
#
# **Qué descubrimos:**
# - El OLS explica poco (R² = 0.107) pero es globalmente significativo
#   (F = 6.94, p < 0.001). De los ingredientes, solo **% inmigrantes** es
#   robustamente significativo (coef. = 21.9, p < 0.001); arriendo y
#   escolaridad quedan al borde (p ≈ 0.05–0.06); la ubicación (coordenada y)
#   también es significativa (p = 0.001).
# - El chequeo de supuesto confirma lo que temíamos: el Moran's I de los
#   residuos OLS es 0.136 (p < 0.001) — el modelo simple deja manchas
#   espaciales sin explicar, tal como advierte la regla del proyecto.
# - **rho = 0.273 (p < 0.001)**: la densificación de un distrito SÍ se
#   contagia a sus vecinos. Tras agregar ese término, el Moran's I de los
#   residuos cae a 0.015 (p = 0.56, ya no significativo) — el modelo
#   espacial absorbió la dependencia que el OLS dejaba sin explicar.
# - El modelo de error de contraste da lambda = 0.332 (p < 0.001) y también
#   limpia los residuos (Moran's I filtrado = -0.009, p = 0.84). Estadística-
#   mente el error tiene mejor ajuste (AIC 2216 vs 2223 del lag), pero el
#   **lag es el que responde la pregunta preventiva**: su descomposición de
#   impactos muestra que el efecto de % inmigrantes no se queda en el propio
#   distrito (directo = 19.9) sino que se derrama a los vecinos
#   (indirecto = 7.5, total = 27.4).
#
# **Por qué es relevante:** el contagio espacial confirmado (rho > 0,
# significativo) muestra que el corredor de densificación del Hito 2 no es
# estático — tiene una lógica de expansión hacia sus vecinos, lo que da un
# argumento concreto para vigilancia preventiva en esos distritos.

# %% [markdown]
# ## Parte 6 — Síntesis: próximas zonas de alerta
#
# Cruzamos la densificación **predicha** por el modelo con el hacinamiento
# **actual** (misma lógica que el mapa de alerta del Hito 2, pero ahora con
# una variable prospectiva en vez de solo la densificación ya observada).
# Usamos terciles de la distribución real, no cortes arbitrarios.

# %% Mapa de síntesis: densificación predicha × hacinamiento actual
dist["densif_pred"] = lag.predy.flatten()

t_pred = dist["densif_pred"].quantile(2 / 3)
t_hac = dist["pct_hacinadas"].quantile(2 / 3)
alto_pred = dist["densif_pred"] > t_pred
alto_hac = dist["pct_hacinadas"] > t_hac

dist["categoria"] = np.select(
    [alto_pred & alto_hac, alto_pred & ~alto_hac, ~alto_pred & alto_hac],
    ["Próxima alerta", "Solo densificación prevista", "Solo hacinamiento"],
    default="Sin señal",
)

print("\nDistribución de categorías de síntesis:")
print(dist["categoria"].value_counts())

COLORES_SINTESIS = {
    "Próxima alerta": "#880e4f",
    "Solo densificación prevista": "#c62828",
    "Solo hacinamiento": "#e65100",
    "Sin señal": "#eeeeee",
}
ORDEN_SINTESIS = ["Próxima alerta", "Solo densificación prevista", "Solo hacinamiento", "Sin señal"]

# Comuna de cada distrito en "Próxima alerta"
prox_alerta = dist[dist["categoria"] == "Próxima alerta"].copy()
prox_centro = prox_alerta.copy()
prox_centro["geometry"] = prox_centro.to_crs("EPSG:32719").geometry.centroid.to_crs("EPSG:4326")
prox_con_comuna = gpd.sjoin(
    prox_centro[["geometry"]], carto_stgo[["COMUNA", "geometry"]],
    how="left", predicate="within",
)
prox_alerta = prox_alerta.assign(COMUNA=prox_con_comuna["COMUNA"].values)
comunas_prox = set(prox_alerta["COMUNA"].dropna().tolist())

print(f"\nComunas con distritos de PRÓXIMA ALERTA: {sorted(comunas_prox)}")
print(f"Distritos en próxima alerta: {len(prox_alerta)}")

# ── Figura ────────────────────────────────────────────────────────────────────
fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(18, 9), layout="constrained")
fig.suptitle(
    "Próximas zonas de alerta habitacional — densificación prevista × hacinamiento actual\n"
    "Gran Santiago · Distritos censales 2024",
    fontsize=12,
)

for cat in reversed(ORDEN_SINTESIS):
    subset = dist[dist["categoria"] == cat]
    subset.plot(ax=ax_l, color=COLORES_SINTESIS[cat], linewidth=0.3, edgecolor="white", alpha=0.92)
carto_stgo.boundary.plot(ax=ax_l, color="#333", linewidth=0.8, alpha=0.85)

for _, row in carto_stgo.iterrows():
    cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
    es_prox = row["COMUNA"] in comunas_prox
    ax_l.text(cx, cy, row["COMUNA"],
              fontsize=7.5 if es_prox else 5.5, ha="center", va="center",
              color="#880e4f" if es_prox else "#555",
              fontweight="bold" if es_prox else "normal",
              bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                        alpha=0.85 if es_prox else 0.55, edgecolor="none"))

patches_sintesis = [mpatches.Patch(color=COLORES_SINTESIS[k], label=k) for k in ORDEN_SINTESIS]
ax_l.legend(handles=patches_sintesis, loc="lower left", fontsize=8.5, framealpha=0.9)
ax_l.set_title("Categorías de síntesis — todos los distritos", fontsize=10)
ax_l.set_xlim(-70.85, -70.45); ax_l.set_ylim(-33.65, -33.30); ax_l.axis("off")

dist.plot(ax=ax_r, color="#eeeeee", linewidth=0.3, edgecolor="white")
prox_alerta.plot(ax=ax_r, color="#880e4f", linewidth=0.5, edgecolor="white", alpha=0.92)
carto_stgo.boundary.plot(ax=ax_r, color="#333", linewidth=0.8, alpha=0.85)

for _, row in carto_stgo.iterrows():
    cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
    es_prox = row["COMUNA"] in comunas_prox
    ax_r.text(cx, cy, row["COMUNA"],
              fontsize=8.5 if es_prox else 6, ha="center", va="center",
              color="#880e4f" if es_prox else "#666",
              fontweight="bold" if es_prox else "normal",
              bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                        alpha=0.92 if es_prox else 0.6,
                        edgecolor="#880e4f" if es_prox else "none",
                        linewidth=1 if es_prox else 0))

ax_r.set_title(
    f"Próxima alerta: densificación prevista + hacinamiento ya crítico\n"
    f"N = {len(prox_alerta):,} distritos en {len(comunas_prox)} comunas",
    fontsize=10,
)
patches_r = [
    mpatches.Patch(color="#880e4f", label="PRÓXIMA ALERTA"),
    mpatches.Patch(color="#eeeeee", label="Sin coincidencia crítica"),
]
ax_r.legend(handles=patches_r, loc="lower left", fontsize=9, framealpha=0.9)
ax_r.set_xlim(-70.85, -70.45); ax_r.set_ylim(-33.65, -33.30); ax_r.axis("off")

fig.savefig(IMAGES / "hito3-01-proxima-alerta.png", dpi=192, bbox_inches="tight")
plt.show()

# %% [markdown]
# #### Guion — Mapa de síntesis: próximas zonas de alerta
#
# **Tipo de gráfico:** mapa de coincidencia distrital con 4 categorías,
# igual estilo que el mapa de alerta del Hito 2, pero cruzando una variable
# **predicha** (densificación esperada según el modelo) en vez de solo la
# densificación ya ocurrida.
#
# **Variables cruzadas:** densificación prevista por el modelo espacial
# (tercil superior) × % de viviendas hacinadas actual por distrito (tercil
# superior).
#
# **Qué descubrimos:** 38 distritos (de 354 evaluados) caen en "Próxima
# alerta", concentrados en 7 comunas: **Estación Central, Santiago, Quinta
# Normal** (las mismas 3 del mapa de Alerta del Hito 2, ahora explicadas por
# un modelo, no solo descritas), más **Independencia y Recoleta** — que en
# el Hito 2 aparecían como HH de hacinamiento pero NO como HH de
# densificación conjunta — y **San Bernardo y San Joaquín**, dos comunas
# que no estaban en el mapa de alerta original.
#
# **Por qué es relevante:** estos son los distritos donde el modelo anticipa
# presión inmobiliaria futura sobre territorios que YA tienen hacinamiento
# crítico. Independencia, Recoleta, San Bernardo y San Joaquín son la parte
# genuinamente **preventiva** del hallazgo: no aparecían como zona de alerta
# conjunta en el Hito 2, pero el modelo — a través del contagio espacial
# (rho) — los identifica como próximos candidatos. Es exactamente el
# escenario que la propuesta original busca anticipar, no solo documentar
# después de que ocurra.

# %% [markdown]
# ---
# ## Conclusión — Hito 3
#
# El Hito 2 mostró que la densificación (Moran's I = 0.217) y el
# hacinamiento (Moran's I = 0.565) tienen estructura espacial real, y que
# ambos coincidían en 6 distritos de Santiago, Estación Central y Quinta
# Normal. El Hito 3 responde la pregunta que quedó abierta — **¿hacia dónde
# sigue esa estructura?** — con tres hallazgos:
#
# **1. Lo sociodemográfico explica poco, salvo un factor.** Un modelo de
# regresión con arriendo, ocupación, escolaridad, inmigración y ubicación
# explica solo el 10.7% de la varianza de la densificación distrital
# (R² = 0.107). De esos ingredientes, únicamente **% de inmigrantes** es
# robustamente significativo (p < 0.001). Esto refuerza, con otro método, el
# hallazgo del EDA-3 del Hito 2: la densificación no se explica bien por el
# perfil socioeconómico de quienes ya viven ahí.
#
# **2. La densificación se contagia entre distritos vecinos.** El chequeo de
# supuesto (rigor metodológico) mostró que el modelo simple no bastaba: sus
# residuos aún formaban manchas espaciales (Moran's I = 0.136, p < 0.001).
# Al incorporar el término espacial, **rho = 0.273 (p < 0.001)** — un
# distrito con vecinos densificados tiene, en sí mismo, mayor densificación
# esperada — y esa dependencia desaparece de los residuos (Moran's I = 0.015,
# p = 0.56). El corredor de la Línea 5 identificado en el Hito 2 no es un
# conjunto estático de puntos rojos: tiene una lógica de expansión hacia sus
# vecinos.
#
# **3. El modelo extiende el mapa de alerta a zonas nuevas.** Cruzando la
# densificación prevista con el hacinamiento actual, "Próxima alerta" no solo
# reproduce las 3 comunas del Hito 2 (Santiago, Estación Central, Quinta
# Normal) sino que suma **Independencia, Recoleta, San Bernardo y San
# Joaquín** — comunas que no aparecían en el cruce original porque su
# densificación observada aún no era HH, pero que el modelo marca como
# próximas candidatas por su ubicación en el patrón de contagio y su
# hacinamiento ya crítico.
#
# **Síntesis:** la complicación original planteaba que la densificación
# ocurrió sin regulación suficiente y generó deterioro habitacional. El
# análisis visual y espacial fue indispensable para llegar a esta conclusión
# porque el problema no es aleatorio ni uniforme: es un fenómeno que se
# propaga geográficamente (rho significativo) desde corredores ya conocidos
# hacia vecinos identificables, y que hoy se superpone con hacinamiento
# crítico en comunas que todavía no estaban en el radar del Hito 2. Eso
# convierte la evidencia en algo accionable para MINVU y los municipios:
# no solo dónde ya ocurrió el problema, sino dónde vigilar antes de que se
# repita.

# %% [markdown]
# ---
# ## Exportación para la demo interactiva
#
# Deja en `data/derivados/` lo que la demo del navegador necesita para
# recalcular el cruce en vivo mientras se mueve `rho`.
#
# La identidad del modelo Lag es `predy = rho * Wy + Xb`, donde:
# - `Wy` = densificación observada de los distritos vecinos,
# - `Xb` = aporte de las variables propias del distrito.
#
# Ambos son **fijos**: no dependen de `rho`. Por eso la demo solo necesita esos
# dos vectores y no la matriz de pesos — mover `rho` es un multiply-add por
# distrito. Los coeficientes quedan congelados en su valor ajustado: la demo
# es un contrafactual sobre `rho`, no un reajuste del modelo.

# %% Exportar insumos de la demo interactiva
from libpysal.weights import lag_spatial

DERIVADOS = Path("data/derivados")
DERIVADOS.mkdir(parents=True, exist_ok=True)

# Wy: densificación observada de los vecinos. Se usa el mismo objeto `w` que
# ajustó el modelo, así que hereda la transformación que spreg dejó aplicada.
Wy = lag_spatial(w, dist["y_densif"].values)
# Xb: se despeja de la identidad, así reproduce `predy` por construcción.
Xb = lag.predy.flatten() - lag.rho * Wy

# Chequeo independiente: reconstruir Xb desde los coeficientes ajustados.
# ML_Lag.betas = [constante, b1..bk, rho] → el aporte propio usa betas[:-1].
# Si esto no cuadra, la identidad que usa la demo está mal y todo lo demás miente.
Xb_betas = (np.c_[np.ones(len(dist)), X] @ lag.betas[:-1]).flatten()
dif_xb = np.abs(Xb - Xb_betas).max()
print(f"Xb despejado vs. desde betas — max |dif|: {dif_xb:.2e}")
assert dif_xb < 1e-6, "La identidad predy = rho*Wy + Xb no se sostiene: revisar w/betas"

# Comuna de cada distrito: la demo la muestra en el panel y en el tooltip.
cent_dist = dist.copy()
cent_dist["geometry"] = (
    cent_dist.to_crs("EPSG:32719").geometry.centroid.to_crs("EPSG:4326")
)
dist_con_comuna = gpd.sjoin(
    cent_dist[["geometry"]], carto_stgo[["COMUNA", "geometry"]],
    how="left", predicate="within",
)
dist_con_comuna = dist_con_comuna[~dist_con_comuna.index.duplicated(keep="first")]

dist_demo = dist.assign(
    COMUNA=dist_con_comuna["COMUNA"].values, Wy=Wy, Xb=Xb
)

COLS_DEMO = [
    "distrito_id", "COMUNA", "pct_hacinadas", "Wy", "Xb",
    "densif_pred", "y_densif", "delta_deptos", "geometry",
]
dist_demo[COLS_DEMO].to_parquet(DERIVADOS / "hito3-distritos-demo.parquet")
carto_stgo[["COMUNA", "geometry"]].to_parquet(DERIVADOS / "hito3-comunas-demo.parquet")
np.savez(
    DERIVADOS / "hito3-modelo-demo.npz",
    rho=np.asarray(lag.rho), betas=lag.betas.flatten(),
)

print(f"rho ajustado: {float(lag.rho):.6f}")
print(f"Distritos exportados: {len(dist_demo):,}")
print(f"Exportado a {DERIVADOS}/")
