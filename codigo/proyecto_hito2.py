# %% [markdown]
# # Hito 2 — Mutación Vertical en el Gran Santiago (2017→2024)
# Brechas sociodemográficas entre manzanas que cambiaron de casas a departamentos
# y las que permanecieron estables.
# Fuentes: Censo 2017 (shapefile manzanas) + Censo 2024 (parquet manzanas, 218 cols)

# %% Setup
from pathlib import Path

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from chiricoca.config import setup_style
from chiricoca.geo.figures import small_multiples_from_geodataframe
from chiricoca.maps import choropleth_map

from gdsutils.geo import clip_geodataframe
from gdsutils.spatial import COLORES_LISA, calcular_lisa, graficar_lisa

setup_style(dpi=96)

BBOX = (-70.85, -33.65, -70.45, -33.30)  # Gran Santiago (xmin, ymin, xmax, ymax)
IMAGES = Path("images")

RUTA_2024 = Path("data/censo2024-cartografia/Cartografia_censo2024_Pais_Manzanas.parquet")
RUTA_2017 = Path("data/censo2017-microdatos/microdatos_manzana/Microdatos_Manzana.shp")
RUTA_CARTO = Path("data/censo2024-cartografia/Cartografia_censo2024_Pais_Comunal.parquet")

# %% [markdown]
# ## Parte 1 — Carga y preparación de datos
#
# ### ¿Qué hacemos aquí?
# 1. Cargamos las manzanas del Censo 2024 filtrando solo la RM y recortando al Gran Santiago.
# 2. Cargamos el shapefile de manzanas del Censo 2017 y hacemos lo mismo.
# 3. Unimos ambos por la columna MANZENT (el identificador único de cada manzana).
#    Solo conservamos manzanas presentes en AMBOS censos (inner join).
# 4. Derivamos las variables clave del análisis.
#
# ### ¿Por qué inner join y no outer?
# El 2024 tiene ~65k manzanas más que el 2017: son manzanas de urbanizaciones nuevas
# creadas después de 2017. Con inner join nos quedamos solo con el universo comparable
# (manzanas que ya existían en 2017), lo que permite medir cambios reales.
# Esto subestima la departamentización en zonas de expansión nueva — limitación a documentar.

# %% Cargar Censo 2024 — manzanas RM
COLS_2024 = [
    "MANZENT", "COD_REGION", "COMUNA",
    "n_tipo_viv_depto", "n_tipo_viv_casa", "n_vp", "n_vp_ocupada",
    "n_viv_hacinadas", "n_hog_allegados", "n_nucleos_hacinados_allegados",
    "n_deficit_cuantitativo", "n_viv_irrecuperables",
    "n_per", "n_hombres", "n_mujeres",
    "n_inmigrantes", "n_pueblos_orig",
    "n_hog", "prom_per_hog",
    "prom_escolaridad18",
    "n_jefatura_mujer", "n_hog_unipersonales",
    "n_tenencia_arrendada_contrato", "n_tenencia_arrendada_sin_contrato",
    "n_transporte_auto", "n_ocupado",
    "SHAPE",  # geometría binaria — geopandas la convierte automáticamente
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

# %% Cargar Censo 2017 — manzanas RM
COLS_2017 = [
    "MANZENT", "CUT",
    "VIV_TIPO_D", "VIV_TIPO_C", "TOTAL_VIV_",
    "TOTAL_PERS", "PERSONAS_0", "PERSONAS_E",
]

gdf_2017_raw = gpd.read_file(RUTA_2017, columns=COLS_2017 + ["geometry"])

# Filtrar RM: CUT empieza con 13
df_2017 = (
    gdf_2017_raw[gdf_2017_raw["CUT"].astype(str).str.startswith("13")]
    .drop(columns="geometry")          # usaremos la geometría del 2024
    .assign(MANZENT=lambda x: x["MANZENT"].astype(str).str.strip())
)

print(f"Manzanas 2017 en RM: {len(df_2017):,}")

# %% Join 2017 + 2024 — inner join por MANZENT
gdf = gdf_2024.merge(df_2017, on="MANZENT", how="inner")

print(f"Manzanas en ambos censos (inner join): {len(gdf):,}")
print(f"Manzanas excluidas (nuevas post-2017): {len(gdf_2024) - len(gdf):,}  ← limitación documentada")

# %% Derivar variables de análisis
# Denominadores con guard contra división por cero
def safe_div(num, den):
    return np.where(den > 0, num / den, np.nan)

gdf = gdf.assign(
    # Variable principal: cambio en proporción de departamentos
    pct_depto_2017=lambda x: safe_div(x["VIV_TIPO_D"], x["TOTAL_VIV_"]),
    pct_depto_2024=lambda x: safe_div(x["n_tipo_viv_depto"], x["n_vp"]),
    pct_casa_2017=lambda x: safe_div(x["VIV_TIPO_C"], x["TOTAL_VIV_"]),
    pct_casa_2024=lambda x: safe_div(x["n_tipo_viv_casa"], x["n_vp"]),

    # Indicadores de presión habitacional 2024
    pct_hacinadas=lambda x: safe_div(x["n_viv_hacinadas"], x["n_vp_ocupada"]),
    pct_allegados=lambda x: safe_div(x["n_hog_allegados"], x["n_vp_ocupada"]),
    pct_deficit=lambda x: safe_div(x["n_deficit_cuantitativo"], x["n_vp"]),

    # Indicadores demográficos
    pct_inmigrantes=lambda x: safe_div(x["n_inmigrantes"], x["n_per"]),

    # Variables sociodemográficas para EDA-3
    pct_jefatura_mujer=lambda x: safe_div(x["n_jefatura_mujer"], x["n_hog"]),
    pct_hog_unipersonales=lambda x: safe_div(x["n_hog_unipersonales"], x["n_hog"]),
    pct_arrendada=lambda x: safe_div(
        x["n_tenencia_arrendada_contrato"] + x["n_tenencia_arrendada_sin_contrato"],
        x["n_vp_ocupada"],
    ),
    pct_transporte_auto=lambda x: safe_div(x["n_transporte_auto"], x["n_per"]),
    pct_ocupado=lambda x: safe_div(x["n_ocupado"], x["n_per"]),
)

gdf["delta_pct_depto"] = gdf["pct_depto_2024"] - gdf["pct_depto_2017"]

# Clip a 0 en 2017 para neutralizar negativos del shapefile (artefactos INE)
_d17 = gdf["VIV_TIPO_D"].clip(lower=0)
_c17 = gdf["VIV_TIPO_C"].clip(lower=0)

# Variable espina: cambio absoluto en cantidad de departamentos (conteos reales)
gdf["delta_deptos"] = gdf["n_tipo_viv_depto"] - _d17
gdf["aumento_deptos"] = gdf["delta_deptos"] > 0  # universo del proyecto

# Clasificación data-driven por terciles de los valores positivos
_pos = gdf.loc[gdf["aumento_deptos"], "delta_deptos"]
_t1, _t2 = _pos.quantile(1 / 3), _pos.quantile(2 / 3)
gdf["grupo_aumento"] = pd.cut(
    gdf["delta_deptos"],
    bins=[-np.inf, 0, _t1, _t2, np.inf],
    labels=["Sin aumento", "Aumento bajo", "Aumento medio", "Aumento alto"],
)

# Clasificación por dirección del cambio (qué pasó con casas mientras subían deptos)
gdf["tipo_cambio"] = np.select(
    [
        (gdf["n_tipo_viv_depto"] > _d17) & (gdf["n_tipo_viv_casa"] < _c17),
        (gdf["n_tipo_viv_depto"] > _d17) & (gdf["n_tipo_viv_casa"] >= _c17),
        (gdf["n_tipo_viv_depto"] <= _d17) & (gdf["n_tipo_viv_casa"] > _c17),
    ],
    ["Densificación pura", "Crecimiento mixto", "Suburbanización"],
    default="Sin señal",
)

# %% Verificación: distribución de las variables espina
print("\n--- Universo del proyecto: manzanas con aumento de departamentos ---")
n_aumento = gdf["aumento_deptos"].sum()
print(f"  Con aumento (delta_deptos > 0): {n_aumento:,}  ({n_aumento/len(gdf)*100:.1f}%)")
print(f"  Sin aumento:                   {len(gdf)-n_aumento:,}  ({(1-gdf['aumento_deptos'].mean())*100:.1f}%)")

print("\n--- Distribución de delta_deptos (solo manzanas con aumento) ---")
print(gdf.loc[gdf["aumento_deptos"], "delta_deptos"].describe().round(1))
print(f"\n  Tercil 1 (corte bajo/medio):  {_t1:.0f} departamentos")
print(f"  Tercil 2 (corte medio/alto):  {_t2:.0f} departamentos")

print("\n--- Manzanas por grupo_aumento ---")
print(gdf["grupo_aumento"].value_counts().reindex(
    ["Sin aumento", "Aumento bajo", "Aumento medio", "Aumento alto"]
))

print("\n--- Manzanas por tipo_cambio ---")
print(gdf["tipo_cambio"].value_counts())

# %% Cargar cartografía comunal para contexto en mapas
carto_stgo = (
    gpd.read_parquet(RUTA_CARTO, filters=[("COD_REGION", "=", 13)])
    .pipe(clip_geodataframe, BBOX)
)
print(f"\nComunas de contexto cargadas: {len(carto_stgo)}")


# %% [markdown]
# ---
# ## Parte 2 — Análisis Exploratorio de Datos (EDA)

# %% Preparación: dataset limpio para EDA (solo manzanas con denominadores válidos)
# Excluimos manzanas vacías (sin viviendas) que generarían divisiones por cero.
# Además cap de outliers al percentil 99 para que los boxplots sean legibles.
import seaborn as sns
from scipy import stats

EDA_COLS = ["delta_deptos", "delta_pct_depto", "aumento_deptos", "grupo_aumento",
            "tipo_cambio", "pct_hacinadas", "pct_allegados", "pct_deficit",
            "pct_depto_2017", "pct_depto_2024", "pct_inmigrantes",
            "prom_escolaridad18", "pct_jefatura_mujer", "pct_hog_unipersonales",
            "pct_arrendada", "pct_transporte_auto", "pct_ocupado"]
eda = gdf[EDA_COLS].dropna(subset=["delta_deptos", "grupo_aumento"])

# Cap al p99 para indicadores de presión habitacional
for col in ["pct_hacinadas", "pct_allegados", "pct_deficit"]:
    p99 = eda[col].quantile(0.99)
    eda[col] = eda[col].clip(upper=p99)

# Colores y orden — grupo_aumento es la variable principal
COLORES_GRUPO = {
    "Sin aumento":   "#b0bec5",
    "Aumento bajo":  "#aec6cf",
    "Aumento medio": "#f9a825",
    "Aumento alto":  "#c62828",
}
ORDEN_GRUPOS = ["Sin aumento", "Aumento bajo", "Aumento medio", "Aumento alto"]
# Subconjunto solo para las manzanas del universo (excluye "Sin aumento" en análisis internos)
ORDEN_AUMENTO = ["Aumento bajo", "Aumento medio", "Aumento alto"]

COLORES_TIPO = {
    "Densificación pura": "#c62828",
    "Crecimiento mixto":  "#f9a825",
    "Suburbanización":    "#1565c0",
    "Sin señal":          "#b0bec5",
}
ORDEN_TIPO = ["Densificación pura", "Crecimiento mixto", "Suburbanización", "Sin señal"]
print(f"Manzanas en EDA (con denominadores válidos): {len(eda):,}")

# %% [markdown]
# ### Fase 0 — Distribuciones de variables crudas
#
# Antes de calcular proporciones o cruzar variables, miramos los datos en bruto.
# Tres grupos de figuras:
# - **0a**: Tipos de vivienda — deptos y casas en ambos censos
# - **0b**: Tamano de manzana — total de viviendas y poblacion
# - **0c**: Grupos de edad, sexo y presion habitacional

# %% Funcion auxiliar: histograma + KDE para variables de conteo
def hist_conteo(ax, serie, titulo, color, bins=50, percentil_clip=99):
    datos = serie.dropna()
    datos = datos[datos >= 0]  # eliminar negativos (artefactos de codificacion en shapefile 2017)
    p_clip = datos.quantile(percentil_clip / 100)
    datos_viz = datos.clip(upper=p_clip)
    pct_cero = (datos == 0).mean() * 100
    mediana = datos.median()

    ax.hist(datos_viz, bins=bins, color=color, alpha=0.65, edgecolor="none", density=True)
    datos_pos = datos_viz[datos_viz > 0]
    if len(datos_pos) > 20:
        try:
            datos_pos.plot.kde(ax=ax, color=color, linewidth=2.2, alpha=0.9)
        except Exception:
            pass

    ax.set_title(titulo, fontsize=10, pad=6)
    ax.set_xlabel("Cantidad por manzana", fontsize=9)
    ax.set_ylabel("Densidad", fontsize=9)
    ax.set_xlim(0, p_clip)  # eje X limitado al rango real de los datos
    ax.text(
        0.97, 0.97,
        f"Mediana: {mediana:.0f}  |  {pct_cero:.0f}% con cero",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=8, color="gray",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7),
    )

# %% Fig Fase0-a — Cantidad de departamentos y casas por manzana (2017 vs 2024)
variables_0a = [
    (gdf["VIV_TIPO_D"],       "Departamentos en la manzana\n(Censo 2017)",  "#5b8db8"),
    (gdf["n_tipo_viv_depto"], "Departamentos en la manzana\n(Censo 2024)",  "#1a3a5c"),
    (gdf["VIV_TIPO_C"],       "Casas en la manzana\n(Censo 2017)",          "#7cb87c"),
    (gdf["n_tipo_viv_casa"],  "Casas en la manzana\n(Censo 2024)",          "#2d6a4f"),
]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle(
    "Cuantos departamentos y casas tiene una manzana tipica?\n"
    "Distribucion bruta de conteos — Censo 2017 y Censo 2024",
    fontsize=13,
)
for ax, (serie, titulo, color) in zip(axes.flat, variables_0a):
    hist_conteo(ax, serie, titulo, color)

plt.tight_layout()
fig.savefig(IMAGES / "hito2-fase0-a-tipos-vivienda.png", dpi=192, bbox_inches="tight")
plt.show()

# %% [markdown]
# #### Guion de presentacion — Fig Fase0-a: Departamentos y casas por manzana
#
# **Tipo de grafico:**


# %% Fig Fase0-b — Total de viviendas y poblacion por manzana (2017 vs 2024)
variables_0b = [
    (gdf["TOTAL_VIV_"], "Total de viviendas particulares\n(Censo 2017)",  "#e07b54"),
    (gdf["n_vp"],        "Total de viviendas particulares\n(Censo 2024)",  "#a04030"),
    (gdf["TOTAL_PERS"],  "Poblacion total de la manzana\n(Censo 2017)",   "#9b59b6"),
    (gdf["n_per"],       "Poblacion total de la manzana\n(Censo 2024)",   "#6c3483"),
]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle(
    "Cuantas viviendas y personas tiene una manzana tipica?\n"
    "Distribucion bruta de totales — Censo 2017 y Censo 2024",
    fontsize=13,
)
for ax, (serie, titulo, color) in zip(axes.flat, variables_0b):
    hist_conteo(ax, serie, titulo, color)

plt.tight_layout()
fig.savefig(IMAGES / "hito2-fase0-b-totales-poblacion.png", dpi=192, bbox_inches="tight")
plt.show()



# %% Fig Fase0-c — Sexo superpuesto y presion habitacional por manzana (Censo 2024)

def _kde_superpuesto(ax, serie, color, label, percentil_clip=99):
    """Histograma semi-transparente + KDE con relleno para comparar dos series."""
    datos = serie.dropna()
    datos = datos[datos >= 0]
    p_clip = datos.quantile(percentil_clip / 100)
    datos_viz = datos.clip(upper=p_clip)
    ax.hist(datos_viz, bins=60, color=color, alpha=0.25, density=True, edgecolor="none")
    datos_pos = datos_viz[datos_viz > 0]
    if len(datos_pos) > 20:
        xs = np.linspace(0, p_clip, 300)
        try:
            kde = stats.gaussian_kde(datos_pos)
            ys = kde(xs)
            ax.plot(xs, ys, color=color, linewidth=2.4, alpha=0.95, label=label)
            ax.fill_between(xs, ys, alpha=0.12, color=color)
        except Exception:
            pass
    mediana = datos.median()
    ax.axvline(mediana, color=color, linewidth=1.5, linestyle="--", alpha=0.8,
               label=f"Mediana {label}: {mediana:.0f}")

fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(2, 3, hspace=0.50, wspace=0.35)
ax_sex = fig.add_subplot(gs[0, :])
ax_hac = fig.add_subplot(gs[1, 0])
ax_all = fig.add_subplot(gs[1, 1])
ax_def = fig.add_subplot(gs[1, 2])

fig.suptitle(
    "Sexo y presion habitacional en cada manzana — Censo 2024\n"
    "Panel superior: distribuciones superpuestas | Fila inferior: indicadores MINVU",
    fontsize=13,
)

# --- Panel superior: hombres vs mujeres superpuestos ---
_kde_superpuesto(ax_sex, gdf["n_hombres"], "#3498db", "Hombres")
_kde_superpuesto(ax_sex, gdf["n_mujeres"], "#e91e8c", "Mujeres")
ax_sex.set_title("Cuantos hombres y mujeres viven en una manzana tipica?", fontsize=11, pad=8)
ax_sex.set_xlabel("Personas por manzana", fontsize=9)
ax_sex.set_ylabel("Densidad", fontsize=9)
ax_sex.legend(fontsize=9, framealpha=0.8)
p_clip_sex = gdf["n_hombres"].dropna().quantile(0.99)
ax_sex.set_xlim(0, p_clip_sex)

# --- Fila inferior: indicadores de presion habitacional ---
for ax, col, titulo, color in [
    (ax_hac, "n_viv_hacinadas",        "Viviendas hacinadas\npor manzana",   "#e74c3c"),
    (ax_all, "n_hog_allegados",        "Hogares allegados\npor manzana",      "#c0392b"),
    (ax_def, "n_deficit_cuantitativo", "Deficit cuantitativo\npor manzana",   "#922b21"),
]:
    datos = gdf[col].dropna()
    datos = datos[datos >= 0]
    p99 = datos.quantile(0.99)
    datos_viz = datos.clip(upper=p99)
    pct_afectadas = (datos > 0).mean() * 100

    ax.hist(datos_viz, bins=50, color=color, alpha=0.60, density=True, edgecolor="none")
    datos_pos = datos_viz[datos_viz > 0]
    if len(datos_pos) > 20:
        try:
            datos_pos.plot.kde(ax=ax, color=color, linewidth=2.2, alpha=0.9)
        except Exception:
            pass
    ax.set_xlim(0, p99)
    ax.set_title(titulo, fontsize=10, pad=6)
    ax.set_xlabel("Cantidad por manzana", fontsize=9)
    ax.set_ylabel("Densidad", fontsize=9)
    ax.text(
        0.97, 0.95,
        f"{pct_afectadas:.0f}% de manzanas\ntienen al menos 1 caso",
        transform=ax.transAxes, ha="right", va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.13, edgecolor=color, linewidth=0.8),
        color=color,
    )

fig.savefig(IMAGES / "hito2-fase0-c-sexo-presion-habitacional.png", dpi=192, bbox_inches="tight")
plt.show()

# %% [markdown]
# #### Guion de presentacion — Fig Fase0-c: Sexo y presion habitacional
#
#

# %% [markdown]
# ---
# ### EDA-1 — ¿Cuántas manzanas y de qué forma?
#
# **Dos preguntas encadenadas:**
# 1. Del total de manzanas del Gran Santiago, ¿cuántas tuvieron aumento de departamentos?
# 2. Dentro de ese universo, ¿cómo se distribuyó ese aumento por tipo e intensidad?
#
# **Por qué este orden:** primero establecemos el universo (cuántas manzanas estudiamos
# y qué porcentaje representan), luego miramos su composición interna.
# Evita que los números del interior parezcan grandes o chicos sin contexto.

# %% EDA-1 — Universo y composición del aumento de departamentos
n_total   = len(eda)
n_aumento = int(eda["aumento_deptos"].sum())
n_sin     = n_total - n_aumento

# Manzanas del universo (solo las que tuvieron aumento de deptos)
eda_universo = eda[eda["aumento_deptos"]].copy()

# Dentro del universo, tipo_cambio solo puede ser:
#   "Densificación pura" (deptos ↑ y casas ↓) o "Crecimiento mixto" (deptos ↑ y casas ↑ o =)
# La "Suburbanización" está fuera del universo por definición (deptos no subieron).
ORDEN_TIPO_UNI = ["Densificación pura", "Crecimiento mixto"]

pivot = (
    eda_universo.groupby(["tipo_cambio", "grupo_aumento"], observed=True)
    .size()
    .unstack(fill_value=0)
    .reindex(index=ORDEN_TIPO_UNI, columns=ORDEN_AUMENTO, fill_value=0)
)

# ── Figura: 2 paneles ──────────────────────────────────────────────────────────
fig, (ax_uni, ax_comp) = plt.subplots(
    1, 2, figsize=(14, 4.5),
    gridspec_kw={"width_ratios": [1, 2.2]},
)
fig.suptitle(
    "¿En cuántas manzanas del Gran Santiago aumentaron los departamentos y de qué forma?",
    fontsize=13,
)

# ── Panel izquierdo: universo vs resto ─────────────────────────────────────────
ax_uni.barh(["Gran\nSantiago"], [n_sin],   color="#b0bec5")
ax_uni.barh(["Gran\nSantiago"], [n_aumento], left=[n_sin], color="#c62828")

ax_uni.text(
    n_sin / 2, 0,
    f"Sin aumento\n{n_sin:,}\n({n_sin/n_total*100:.0f}%)",
    ha="center", va="center", fontsize=8.5, color="white", fontweight="bold",
)
ax_uni.text(
    n_sin + n_aumento / 2, 0,
    f"Con aumento\n{n_aumento:,}\n({n_aumento/n_total*100:.0f}%)",
    ha="center", va="center", fontsize=8.5, color="white", fontweight="bold",
)

ax_uni.set_title("¿Cuántas manzanas tuvieron\naumento de departamentos?", fontsize=10)
ax_uni.set_xlabel("N° de manzanas", fontsize=9)
ax_uni.set_xlim(0, n_total * 1.04)
ax_uni.yaxis.set_visible(False)
ax_uni.spines[["top", "right", "left"]].set_visible(False)

# ── Panel derecho: stacked bars tipo_cambio × grupo_aumento ───────────────────
left = np.zeros(len(ORDEN_TIPO_UNI))
max_val = int(pivot.values.sum(axis=1).max())

for grupo in ORDEN_AUMENTO:
    vals = pivot[grupo].values
    ax_comp.barh(ORDEN_TIPO_UNI, vals, left=left,
                 color=COLORES_GRUPO[grupo], label=grupo,
                 edgecolor="white", linewidth=0.6)
    for i, (v, l) in enumerate(zip(vals, left)):
        if v > max_val * 0.04:
            ax_comp.text(
                l + v / 2, i, f"{int(v):,}",
                ha="center", va="center", fontsize=8, color="white", fontweight="bold",
            )
    left += vals

# Totales al final de cada barra
totales = pivot.values.sum(axis=1)
for i, tot in enumerate(totales):
    ax_comp.text(
        tot + max_val * 0.015, i,
        f"{int(tot):,}  ({tot/n_aumento*100:.0f}%)",
        ha="left", va="center", fontsize=8.5, color="#555",
    )

ax_comp.set_title(
    "Dentro del universo: ¿densificación pura o crecimiento mixto?\n"
    "Densificación pura = deptos ↑ y casas ↓  |  Crecimiento mixto = deptos ↑ y casas ↑",
    fontsize=10,
)
ax_comp.set_xlabel("N° de manzanas", fontsize=9)
ax_comp.set_xlim(0, max_val * 1.28)
ax_comp.invert_yaxis()
ax_comp.spines[["top", "right"]].set_visible(False)
ax_comp.legend(
    loc="lower right", fontsize=8, framealpha=0.85,
    title="Intensidad del aumento", title_fontsize=8,
)

plt.tight_layout()
fig.savefig(IMAGES / "hito2-eda1-universo-composicion.png", dpi=192, bbox_inches="tight")
plt.show()


# %% [INACTIVO] EDA-2 — Hexbin: densidad de departamentos nuevos
if False:
    gdf_universo = gdf[gdf["aumento_deptos"]].copy()
    cx  = gdf_universo.geometry.centroid.x.values
    cy  = gdf_universo.geometry.centroid.y.values
    vals = gdf_universo["delta_deptos"].values
    fig, ax = plt.subplots(1, 1, figsize=(10, 10), layout="constrained")
    fig.suptitle("EDA-2: ¿Dónde se concentró el aumento de departamentos?", fontsize=13)
    gdf.plot(ax=ax, color="#e8e8e8", linewidth=0)
    from matplotlib.colors import LogNorm
    hb = ax.hexbin(cx, cy, C=vals, reduce_C_function=np.sum, gridsize=80, cmap="YlOrRd",
                   mincnt=1, norm=LogNorm(), alpha=0.88, linewidths=0.0)
    carto_stgo.boundary.plot(ax=ax, color="#444444", linewidth=0.6, alpha=0.7)
    ax.set_xlim(-70.85, -70.45); ax.set_ylim(-33.65, -33.30); ax.axis("off")
    cbar = fig.colorbar(hb, ax=ax, shrink=0.45, pad=0.02)
    cbar.set_label("Departamentos nuevos sumados por zona", fontsize=9)
    fig.savefig(IMAGES / "hito2-eda2-hexbin-densidad.png", dpi=192, bbox_inches="tight")
    plt.show()



# %% [INACTIVO] EDA-3 — Correlaciones Spearman: variables sociodemográficas
if False:
    CANDIDATAS = {
        "prom_escolaridad18":    "Escolaridad promedio (años)",
        "pct_inmigrantes":       "% inmigrantes",
        "pct_jefatura_mujer":    "% hogares con jefatura femenina",
        "pct_hog_unipersonales": "% hogares unipersonales",
        "pct_arrendada":         "% viviendas en arriendo",
        "pct_transporte_auto":   "% uso auto privado",
        "pct_ocupado":           "% ocupados laboralmente",
    }
    eda_corr = eda.dropna(subset=list(CANDIDATAS.keys()) + ["delta_deptos"])
    correlaciones = {
        col: stats.spearmanr(eda_corr["delta_deptos"], eda_corr[col]).statistic
        for col in CANDIDATAS
    }
    corr_s = (pd.Series(correlaciones, name="spearman_r").rename(index=CANDIDATAS).sort_values())
    print("Correlaciones Spearman — delta_deptos vs variables sociodemográficas:")
    print(corr_s.round(3).to_string())

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle("¿Qué características tenían las zonas donde más aumentaron los departamentos?", fontsize=12)
    bars = ax.barh(corr_s.index, corr_s.values, color="#1565c0", alpha=0.75, edgecolor="none")
    for bar, val in zip(bars, corr_s.values):
        x_pos = val + 0.004 if val >= 0 else val - 0.004
        ha = "left" if val >= 0 else "right"
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2, f"r = {val:.3f}", va="center", ha=ha, fontsize=8.5, color="#333")
    ax.axvline(0, color="black", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Correlación de Spearman (r)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=9)
    ax.set_xlim(corr_s.min() - 0.08, corr_s.max() + 0.12)
    plt.tight_layout()
    fig.savefig(IMAGES / "hito2-eda3-correlaciones-spearman.png", dpi=192, bbox_inches="tight")
    plt.show()

# %% EDA-5 — Slopegraph: calidad de vida por grupo de aumento de departamentos
INDICADORES_CV = {
    "pct_hacinadas": ("Hacinamiento",          "#e74c3c"),
    "pct_allegados": ("Allegamiento",           "#c0392b"),
    "pct_deficit":   ("Déficit cuantitativo",   "#922b21"),
}

medianas_cv = (
    eda.groupby("grupo_aumento", observed=True)[list(INDICADORES_CV.keys())]
    .median()
    .reindex(ORDEN_GRUPOS)
)

x_vals = list(range(len(ORDEN_GRUPOS)))

fig, ax = plt.subplots(figsize=(10, 5.5))
fig.suptitle(
    "¿Las zonas más densificadas tienen peor calidad de vida habitacional?\n"
    "Mediana del indicador por grupo de intensidad de aumento — Gran Santiago 2024",
    fontsize=12,
)

for col, (label, color) in INDICADORES_CV.items():
    y_vals = medianas_cv[col].values * 100
    ax.plot(x_vals, y_vals, color=color, linewidth=2.5, marker="o", markersize=9, alpha=0.9)
    ax.text(-0.12, y_vals[0], f"{label}\n{y_vals[0]:.1f}%",
            ha="right", va="center", fontsize=8.5, color=color)
    ax.text(len(x_vals) - 1 + 0.12, y_vals[-1], f"{y_vals[-1]:.1f}%",
            ha="left", va="center", fontsize=8.5, color=color)

ax.set_xticks(x_vals)
ax.set_xticklabels(ORDEN_GRUPOS, fontsize=10)
ax.set_ylabel("Mediana del indicador (%)", fontsize=9)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_xlim(-1.8, len(x_vals) - 1 + 1.8)

plt.tight_layout()
fig.savefig(IMAGES / "hito2-eda5-slopegraph-calidad-vida.png", dpi=192, bbox_inches="tight")
plt.show()

# %% [markdown]
# #### Guion — EDA-5: slopegraph calidad de vida
#
# **Tipo de gráfico:** Slopegraph — cada línea es un indicador habitacional,
# el eje X son los 4 grupos de intensidad de aumento (de izquierda a derecha:
# sin cambio → aumento alto). Se lee siguiendo si la línea sube o baja.
#
# **Variables medidas:**
# - Hacinamiento: % de viviendas con más personas de las que caben cómodamente
# - Allegamiento: % de hogares que comparten vivienda con otra familia
# - Déficit cuantitativo: % de viviendas en tan mal estado que deben reemplazarse
#
# **Cómo leer el resultado:**
# - Línea que **sube** de izq. a der. → más densificación = peor indicador
# - Línea **plana** → la densificación no se asocia con ese deterioro
# - Línea que **baja** → las zonas más densificadas tienen MEJOR indicador (ej: eran ya barrios mejor equipados)
#
# **Interpretación correcta:** NO mide si empeoró con el tiempo — solo compara
# qué condiciones tienen HOY (2024) los distintos grupos. Si "Aumento alto"
# tiene más hacinamiento, significa que la densificación se concentró en
# zonas que ya tenían peores condiciones, o que la nueva población comparte espacios reducidos.
#
# **Por qué es relevante:** Conecta la primera pregunta (¿dónde se densificó?)
# con la segunda (¿vino con deterioro?). Si las líneas suben, el proyecto tiene
# un argumento sólido para recomendar regulación diferenciada por MINVU.

# %% [markdown]
# ---
# ## Parte 3 — ESDA: Análisis Espacial Exploratorio
#
# ### ESDA-1 — LISA sobre `delta_deptos`
#
# LISA (Local Indicators of Spatial Association) identifica dónde se agrupan
# manzanas con valores similares entre sí. Para `delta_deptos`:
# - **HH (rojo):** zona donde aumentaron muchos deptos, rodeada de zonas similares → corredor de densificación
# - **LL (azul):** zona sin aumento, rodeada de zonas sin aumento → sectores estables
# - **HL/LH (colores intermedios):** outliers espaciales — una manzana distinta a sus vecinas
# - **NS (gris):** sin patrón significativo
#
# El índice de Moran's I mide si hay autocorrelación espacial global:
# - I > 0 y p < 0.05 → el fenómeno tiene estructura espacial (los "donde" no son aleatorios)
# - I ≈ 0 → el fenómeno está distribuido al azar en el espacio

# %% ESDA-1 — LISA sobre delta_deptos
import warnings
from libpysal.weights import Queen

# Construir pesos Queen silenciando warnings de islas
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    W_test = Queen.from_dataframe(gdf.reset_index(drop=True))

# W.islands devuelve los índices de manzanas sin vecinos — eliminarlas antes de LISA
island_idx = W_test.islands
gdf_lisa   = gdf.reset_index(drop=True).drop(index=island_idx).reset_index(drop=True)

print(f"Manzanas en análisis: {len(gdf_lisa):,}")
print(f"Islas excluidas:      {len(island_idx):,}")

lisa, moran = calcular_lisa(gdf_lisa, "delta_deptos")

print(f"\nMoran's I: {moran.I:.4f}")
print(f"p-valor:   {moran.p_norm:.4f}")
print(f"→ {'Autocorrelación espacial significativa ✓' if moran.p_norm < 0.05 else 'Sin autocorrelación significativa'}")
print("\nDistribución de clusters LISA:")
print(lisa["lisa_cluster"].value_counts())

# ── Figura: dos paneles ────────────────────────────────────────────────────────
# Izquierda: mapa LISA completo (técnico)
# Derecha:   solo HH resaltados sobre fondo gris (comunicacional)
fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(18, 9), layout="constrained")
fig.suptitle(
    f"Clusters espaciales de aumento de departamentos — Moran's I = {moran.I:.3f}  (p = {moran.p_norm:.4f})",
    fontsize=13,
)

# ── Panel izquierdo: LISA completo ─────────────────────────────────────────────
graficar_lisa(lisa, ax_l, "Todos los clusters LISA", carto_stgo)
ax_l.set_xlim(-70.85, -70.45)
ax_l.set_ylim(-33.65, -33.30)
ax_l.axis("off")

# ── Panel derecho: solo HH (corredores de densificación) ──────────────────────
gdf_hh = gdf_lisa[lisa["lisa_cluster"] == "HH"].copy()

gdf.plot(ax=ax_r, color="#e8e8e8", linewidth=0)          # fondo: todas las manzanas
gdf_hh.plot(ax=ax_r, color="#c62828", linewidth=0, alpha=0.9)  # HH en rojo
carto_stgo.boundary.plot(ax=ax_r, color="#444", linewidth=0.6, alpha=0.7)

ax_r.set_xlim(-70.85, -70.45)
ax_r.set_ylim(-33.65, -33.30)
ax_r.axis("off")
ax_r.set_title(
    f"Corredores de densificación (HH significativos)\n"
    f"N = {len(gdf_hh):,} manzanas",
    fontsize=10,
)

patches_r = [
    mpatches.Patch(color="#c62828", label="HH — alta densificación agrupada"),
    mpatches.Patch(color="#e8e8e8", label="Resto del Gran Santiago"),
]
ax_r.legend(handles=patches_r, loc="lower left", fontsize=9, framealpha=0.88)

fig.savefig(IMAGES / "hito2-esda1-lisa-delta-deptos.png", dpi=192, bbox_inches="tight")
plt.show()

# %% [markdown]
# #### Guion de presentación — ESDA-1: LISA sobre delta_deptos
#
# **Tipo de gráfico:** Mapa de clusters LISA — cada manzana recibe un color según
# si su valor de delta_deptos se agrupa significativamente con sus vecinos o no.
# Rojo (HH) = corredor de densificación. Azul (LL) = zona estable. Gris = sin patrón claro.
#
# **Qué es Moran's I:** Un número entre -1 y 1 que mide si el fenómeno tiene
# estructura espacial. I positivo y significativo (p < 0.05) significa que
# las manzanas que más crecieron tienden a estar cerca de otras que también crecieron
# — el fenómeno NO está disperso al azar, tiene geografía propia.
#
# **Qué descubrimos:** [rellenar con el valor de I y la distribución de clusters al ejecutar]
#
# **Por qué es relevante:** Si hay clusters HH significativos, podemos identificar
# exactamente qué sectores de Santiago concentraron el fenómeno — esas son las zonas
# prioritarias para la política pública. Si el patrón fuera aleatorio, no habría dónde
# focalizar la intervención.

# %% [markdown]
# ---
# ### ESDA-1b — LISA a escala DISTRITAL (problema de escala / MAUP)
#
# El LISA a escala manzana mostró autocorrelación moderada (I ≈ 0.30) y solo 32 manzanas
# HH dispersas. La razón es metodológica: un edificio ocupa **una sola manzana** rodeada
# de calles anchas, comercio o casas antiguas — el LISA a escala manzana penaliza los
# focos puntuales aunque haya muchos edificios en el barrio.
#
# Los **distritos censales** (~250 en Gran Santiago) son una unidad intermedia entre
# manzana y comuna. A esta escala, un barrio densificado mantiene el patrón aunque sus
# edificios estén separados por calles. Es la escala adecuada para detectar
# "corredores de densificación" reales.
#
# Esto es el efecto **MAUP** (Modifiable Areal Unit Problem): los resultados de LISA
# dependen de la unidad espacial elegida. Mostrar ambas escalas es metodológicamente
# riguroso.

# %% ESDA-1b — LISA a escala distrital (versión final con etiquetas de comuna)
RUTA_DISTRITAL = Path("data/censo2024-cartografia/Cartografia_censo2024_Pais_Distrital.parquet")

distritos = (
    gpd.read_parquet(RUTA_DISTRITAL, filters=[("COD_REGION", "=", 13)])
    .assign(geometry=lambda x: x.geometry.clip_by_rect(*BBOX))
    .set_geometry("geometry")
    .pipe(lambda x: x[~x.is_empty])
    .drop(columns=["SHAPE"], errors="ignore")
    .reset_index(drop=True)
)
distritos["distrito_id"] = distritos.index

print(f"Distritos en Gran Santiago (RM, BBOX): {len(distritos):,}")

# Agregar manzanas a distritos vía sjoin de centroides (UTM para precisión)
centroides_geom = gdf.to_crs("EPSG:32719").geometry.centroid.to_crs("EPSG:4326")
gdf_centroides = gpd.GeoDataFrame(
    gdf[["delta_deptos"]], geometry=centroides_geom, crs="EPSG:4326"
)

joined = gpd.sjoin(
    gdf_centroides, distritos[["distrito_id", "geometry"]],
    how="left", predicate="within",
)

agg = (
    joined.dropna(subset=["distrito_id"])
    .groupby("distrito_id")
    .agg(delta_deptos=("delta_deptos", "sum"),
         n_manzanas=("delta_deptos", "size"))
    .reset_index()
)

gdf_dist = (
    distritos.merge(agg, on="distrito_id", how="left")
    .assign(delta_deptos=lambda x: x["delta_deptos"].fillna(0),
            n_manzanas=lambda x: x["n_manzanas"].fillna(0).astype(int))
    .pipe(lambda x: x[x["n_manzanas"] > 0].copy())
    .reset_index(drop=True)
)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    W_dist = Queen.from_dataframe(gdf_dist)

islas_dist = W_dist.islands
gdf_dist_lisa = gdf_dist.drop(index=islas_dist).reset_index(drop=True)
lisa_dist, moran_dist = calcular_lisa(gdf_dist_lisa, "delta_deptos")

print(f"\nMoran's I (distrital): {moran_dist.I:.4f}  p = {moran_dist.p_norm:.4f}")
print(lisa_dist["lisa_cluster"].value_counts())

# Identificar comuna de cada distrito HH (sjoin centroide → comuna)
gdf_hh_dist = gdf_dist_lisa[lisa_dist["lisa_cluster"] == "HH"].copy()
hh_centro = gdf_hh_dist.copy()
hh_centro["geometry"] = hh_centro.to_crs("EPSG:32719").geometry.centroid.to_crs("EPSG:4326")
hh_con_comuna = gpd.sjoin(
    hh_centro[["geometry"]], carto_stgo[["COMUNA", "geometry"]],
    how="left", predicate="within",
)
gdf_hh_dist = gdf_hh_dist.assign(COMUNA=hh_con_comuna["COMUNA"].values)

# Disolver HH por comuna para obtener una etiqueta por comuna
hh_por_comuna = gdf_hh_dist.dissolve(by="COMUNA").reset_index()

print(f"\nComunas con distritos HH: {len(hh_por_comuna)}")
print(gdf_hh_dist["COMUNA"].value_counts())

# ── Figura: 2 paneles ─────────────────────────────────────────────────────────
fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(18, 9), layout="constrained")
fig.suptitle(
    f"Clusters de densificación a escala DISTRITAL — "
    f"Moran's I = {moran_dist.I:.3f}  (p = {moran_dist.p_norm:.4f})",
    fontsize=13,
)

# Panel izquierdo: LISA completo + etiqueta en todas las comunas
graficar_lisa(lisa_dist, ax_l, "Todos los clusters LISA — distritos", carto_stgo)
for _, row in carto_stgo.iterrows():
    cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
    ax_l.text(
        cx, cy, row["COMUNA"], fontsize=6.5, ha="center", va="center",
        color="#111", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                  alpha=0.72, edgecolor="none"),
    )
ax_l.set_xlim(-70.85, -70.45); ax_l.set_ylim(-33.65, -33.30); ax_l.axis("off")

# Panel derecho: HH distritos resaltados + etiquetas de todas las comunas
gdf_dist.plot(ax=ax_r, color="#e8e8e8", linewidth=0.3, edgecolor="white")
gdf_hh_dist.plot(ax=ax_r, color="#c62828", linewidth=0.4, edgecolor="white", alpha=0.92)
carto_stgo.boundary.plot(ax=ax_r, color="#444", linewidth=0.8, alpha=0.9)

# Etiquetas de todas las comunas: blanco con borde rojo si es HH, gris si no
comunas_hh = set(hh_por_comuna["COMUNA"].tolist())
for _, row in carto_stgo.iterrows():
    cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
    es_hh = row["COMUNA"] in comunas_hh
    ax_r.text(
        cx, cy, row["COMUNA"],
        fontsize=7.5 if es_hh else 6,
        ha="center", va="center",
        color="#c62828" if es_hh else "#555",
        fontweight="bold" if es_hh else "normal",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                  alpha=0.90 if es_hh else 0.65,
                  edgecolor="#c62828" if es_hh else "none",
                  linewidth=0.8 if es_hh else 0),
    )

ax_r.set_xlim(-70.85, -70.45); ax_r.set_ylim(-33.65, -33.30); ax_r.axis("off")
ax_r.set_title(
    f"Corredores de densificación (HH significativos)\n"
    f"N = {len(gdf_hh_dist):,} distritos en {len(hh_por_comuna)} comunas",
    fontsize=10,
)
patches_dist = [
    mpatches.Patch(color="#c62828", label="HH — alta densificación agrupada"),
    mpatches.Patch(color="#e8e8e8", label="Resto de distritos"),
]
ax_r.legend(handles=patches_dist, loc="lower left", fontsize=9, framealpha=0.88)

fig.savefig(IMAGES / "hito2-esda1b-lisa-distrital.png", dpi=192, bbox_inches="tight")
plt.show()

# %% [INACTIVO] ESDA-1b — LISA a escala COMUNAL (referencia para discusión MAUP)
# Resultado: Moran's I = 0.085, p = 0.2313 → NO significativo a escala comunal.
# Por eso priorizamos la versión distrital arriba. Conservado para mencionar el
# efecto MAUP en presentación: a escala manzana muy disperso (32 HH), comunal sin
# significancia (N=34 muy chico), distrital es el punto óptimo (31 HH, p<0.05).
"""
joined_com = gpd.sjoin(
    gdf_centroides, carto_stgo[["COMUNA", "geometry"]],
    how="left", predicate="within",
)
agg_com = (
    joined_com.dropna(subset=["COMUNA"])
    .groupby("COMUNA")
    .agg(delta_deptos=("delta_deptos", "sum"),
         n_manzanas=("delta_deptos", "size"))
    .reset_index()
)
gdf_com = (
    carto_stgo.merge(agg_com, on="COMUNA", how="left")
    .assign(delta_deptos=lambda x: x["delta_deptos"].fillna(0),
            n_manzanas=lambda x: x["n_manzanas"].fillna(0).astype(int))
    .reset_index(drop=True)
)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    W_com = Queen.from_dataframe(gdf_com)
islas_com = W_com.islands
gdf_com_lisa = gdf_com.drop(index=islas_com).reset_index(drop=True)
lisa_com, moran_com = calcular_lisa(gdf_com_lisa, "delta_deptos")
EDA
fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(18, 9), layout="constrained")
fig.suptitle(
    f"Clusters de densificación a escala COMUNAL — "
    f"Moran's I = {moran_com.I:.3f}  (p = {moran_com.p_norm:.4f})",
    fontsize=13,
)
graficar_lisa(lisa_com, ax_l, "Todos los clusters LISA — comunas", carto_stgo)
for _, row in gdf_com_lisa.iterrows():
    cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
    ax_l.text(cx, cy, row["COMUNA"], fontsize=5.5, ha="center", va="center", color="#333")
ax_l.set_xlim(-70.85, -70.45); ax_l.set_ylim(-33.65, -33.30); ax_l.axis("off")

gdf_hh_com = gdf_com_lisa[lisa_com["lisa_cluster"] == "HH"].copy()
gdf_com.plot(ax=ax_r, color="#e8e8e8", linewidth=0.5, edgecolor="white")
gdf_hh_com.plot(ax=ax_r, color="#c62828", linewidth=0.5, edgecolor="white", alpha=0.92)
carto_stgo.boundary.plot(ax=ax_r, color="#222", linewidth=0.8, alpha=0.85)
for _, row in gdf_hh_com.iterrows():
    cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
    ax_r.text(cx, cy, row["COMUNA"], fontsize=7, ha="center", va="center",
              color="white", fontweight="bold")
ax_r.set_xlim(-70.85, -70.45); ax_r.set_ylim(-33.65, -33.30); ax_r.axis("off")
ax_r.set_title(f"Corredores HH\nN = {len(gdf_hh_com):,} comunas", fontsize=10)
fig.savefig(IMAGES / "hito2-esda1b-lisa-comunal.png", dpi=192, bbox_inches="tight")
plt.show()
"""

# %% [markdown]
# #### Guion de presentación — ESDA-1b: LISA a escala distrital
#
# **Tipo de gráfico:** Mapa de clusters LISA agregado por distrito censal
# (~250 unidades en Gran Santiago). Cada distrito recibe la suma de departamentos
# nuevos de las manzanas que contiene, y se evalúa si esa suma se agrupa
# espacialmente con la de sus distritos vecinos.
#
# **Por qué cambiar de escala:** A escala manzana (ESDA-1) los edificios
# aparecen como islas estadísticas — sus vecinas inmediatas suelen ser comercio
# o casas, lo que oculta el patrón de barrio. A escala distrital, los corredores
# reales de densificación emergen.
#
# **Qué descubrimos:** [rellenar tras ejecutar — esperamos Moran's I más alto y
# clusters HH visibles en zonas reconocibles: Estación Central, Ñuñoa-Macul,
# Santiago Centro, La Florida, Las Condes/Vitacura]
#
# **Por qué es relevante:** Los distritos HH son las **unidades territoriales
# concretas** donde MINVU y municipios deberían focalizar política habitacional
# de mitigación. Es información accionable a nivel administrativo.

# %% ESDA-3 — LISA sobre hacinamiento a escala distrital
# Agregar n_viv_hacinadas y n_vp_ocupada por distrito para calcular pct distrital
gdf_hac_centro = gpd.GeoDataFrame(
    gdf[["n_viv_hacinadas", "n_vp_ocupada"]],
    geometry=gdf.to_crs("EPSG:32719").geometry.centroid.to_crs("EPSG:4326"),
    crs="EPSG:4326",
)

joined_hac = gpd.sjoin(
    gdf_hac_centro,
    distritos[["distrito_id", "geometry"]],
    how="left", predicate="within",
)

agg_hac = (
    joined_hac.dropna(subset=["distrito_id"])
    .groupby("distrito_id")
    .agg(n_viv_hacinadas=("n_viv_hacinadas", "sum"),
         n_vp_ocupada=("n_vp_ocupada", "sum"))
    .reset_index()
)
agg_hac["pct_hacinadas_dist"] = safe_div(
    agg_hac["n_viv_hacinadas"], agg_hac["n_vp_ocupada"]
)

# Incorporar al GDF distrital y filtrar islas igual que ESDA-1b
gdf_dist2 = (
    gdf_dist.merge(agg_hac[["distrito_id", "pct_hacinadas_dist"]], on="distrito_id", how="left")
    .assign(pct_hacinadas_dist=lambda x: x["pct_hacinadas_dist"].fillna(0))
)
gdf_dist2_lisa = gdf_dist2.drop(index=islas_dist).reset_index(drop=True)

lisa_hac, moran_hac = calcular_lisa(gdf_dist2_lisa, "pct_hacinadas_dist")

print(f"Moran's I (hacinamiento distrital): {moran_hac.I:.4f}  p = {moran_hac.p_norm:.4f}")
print(lisa_hac["lisa_cluster"].value_counts())

# Identificar comuna de cada distrito HH hacinamiento
gdf_hh_hac = gdf_dist2_lisa[lisa_hac["lisa_cluster"] == "HH"].copy()
hh_hac_centro = gdf_hh_hac.copy()
hh_hac_centro["geometry"] = hh_hac_centro.to_crs("EPSG:32719").geometry.centroid.to_crs("EPSG:4326")
hh_hac_con_comuna = gpd.sjoin(
    hh_hac_centro[["geometry"]], carto_stgo[["COMUNA", "geometry"]],
    how="left", predicate="within",
)
gdf_hh_hac = gdf_hh_hac.assign(COMUNA=hh_hac_con_comuna["COMUNA"].values)
hh_hac_por_comuna = gdf_hh_hac.dissolve(by="COMUNA").reset_index()

print(f"\nComunas con distritos HH hacinamiento: {len(hh_hac_por_comuna)}")
print(gdf_hh_hac["COMUNA"].value_counts())

# ── Figura ────────────────────────────────────────────────────────────────────
fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(18, 9), layout="constrained")
fig.suptitle(
    f"Clusters espaciales de hacinamiento a escala DISTRITAL — "
    f"Moran's I = {moran_hac.I:.3f}  (p = {moran_hac.p_norm:.4f})",
    fontsize=13,
)

# Panel izquierdo: todos los clusters LISA + etiquetas comunales
graficar_lisa(lisa_hac, ax_l, "Todos los clusters LISA — hacinamiento", carto_stgo)
for _, row in carto_stgo.iterrows():
    cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
    ax_l.text(cx, cy, row["COMUNA"], fontsize=6.5, ha="center", va="center",
              color="#111", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                        alpha=0.72, edgecolor="none"))
ax_l.set_xlim(-70.85, -70.45); ax_l.set_ylim(-33.65, -33.30); ax_l.axis("off")

# Panel derecho: solo HH con etiquetas por comuna
comunas_hh_hac = set(hh_hac_por_comuna["COMUNA"].tolist())
gdf_dist2.plot(ax=ax_r, color="#e8e8e8", linewidth=0.3, edgecolor="white")
gdf_hh_hac.plot(ax=ax_r, color="#e74c3c", linewidth=0.4, edgecolor="white", alpha=0.92)
carto_stgo.boundary.plot(ax=ax_r, color="#444", linewidth=0.8, alpha=0.9)

for _, row in carto_stgo.iterrows():
    cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
    es_hh = row["COMUNA"] in comunas_hh_hac
    ax_r.text(cx, cy, row["COMUNA"],
              fontsize=7.5 if es_hh else 6, ha="center", va="center",
              color="#c0392b" if es_hh else "#555",
              fontweight="bold" if es_hh else "normal",
              bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                        alpha=0.90 if es_hh else 0.65,
                        edgecolor="#c0392b" if es_hh else "none",
                        linewidth=0.8 if es_hh else 0))

ax_r.set_xlim(-70.85, -70.45); ax_r.set_ylim(-33.65, -33.30); ax_r.axis("off")
ax_r.set_title(
    f"Distritos con hacinamiento concentrado (HH significativos)\n"
    f"N = {len(gdf_hh_hac):,} distritos en {len(hh_hac_por_comuna)} comunas",
    fontsize=10,
)
patches_hac = [
    mpatches.Patch(color="#e74c3c", label="HH — hacinamiento concentrado"),
    mpatches.Patch(color="#e8e8e8", label="Resto de distritos"),
]
ax_r.legend(handles=patches_hac, loc="lower left", fontsize=9, framealpha=0.88)

fig.savefig(IMAGES / "hito2-esda3-lisa-hacinamiento.png", dpi=192, bbox_inches="tight")
plt.show()

# %% ESDA-4 — Mapa de coincidencia: zonas de alerta MINVU
# Cruce: HH densificación (lisa_dist, ESDA-1b) × HH hacinamiento (lisa_hac, ESDA-3)
# Ambos LISA corren sobre el mismo conjunto de distritos (M filas, mismas islas eliminadas)

gdf_alerta = gdf_dist2_lisa.copy()
gdf_alerta["hh_densif"] = (lisa_dist["lisa_cluster"] == "HH").values
gdf_alerta["hh_hacin"]  = (lisa_hac["lisa_cluster"] == "HH").values

gdf_alerta["categoria"] = np.select(
    [
        gdf_alerta["hh_densif"] & gdf_alerta["hh_hacin"],
        gdf_alerta["hh_densif"] & ~gdf_alerta["hh_hacin"],
        ~gdf_alerta["hh_densif"] & gdf_alerta["hh_hacin"],
    ],
    ["Alerta", "Solo densificación", "Solo hacinamiento"],
    default="Sin señal",
)

print("Distribución de categorías de coincidencia:")
print(gdf_alerta["categoria"].value_counts())

COLORES_ALERTA = {
    "Alerta":             "#880e4f",  # magenta oscuro — máxima prioridad
    "Solo densificación": "#c62828",  # rojo — densificación sin hacinamiento crítico
    "Solo hacinamiento":  "#e65100",  # naranja oscuro — hacinamiento sin densificación reciente
    "Sin señal":          "#eeeeee",  # gris neutro
}
ORDEN_ALERTA = ["Alerta", "Solo densificación", "Solo hacinamiento", "Sin señal"]

# Identificar comunas con zonas de alerta
hh_alerta = gdf_alerta[gdf_alerta["categoria"] == "Alerta"].copy()
hh_alerta_centro = hh_alerta.copy()
hh_alerta_centro["geometry"] = (
    hh_alerta_centro.to_crs("EPSG:32719").geometry.centroid.to_crs("EPSG:4326")
)
hh_alerta_con_comuna = gpd.sjoin(
    hh_alerta_centro[["geometry"]], carto_stgo[["COMUNA", "geometry"]],
    how="left", predicate="within",
)
hh_alerta = hh_alerta.assign(COMUNA=hh_alerta_con_comuna["COMUNA"].values)
comunas_alerta = set(hh_alerta["COMUNA"].dropna().tolist())

print(f"\nComunas con zonas de ALERTA: {sorted(comunas_alerta)}")
print(f"Distritos en alerta: {len(hh_alerta)}")

# ── Figura ─────────────────────────────────────────────────────────────────────
fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(18, 9), layout="constrained")
fig.suptitle(
    "Zonas de alerta habitacional — coincidencia densificación × hacinamiento\n"
    "Gran Santiago · Distritos censales 2024",
    fontsize=12,
)

# Panel izquierdo: 4 categorías completas con etiquetas comunales
for cat in reversed(ORDEN_ALERTA):
    subset = gdf_alerta[gdf_alerta["categoria"] == cat]
    subset.plot(ax=ax_l, color=COLORES_ALERTA[cat], linewidth=0.3, edgecolor="white", alpha=0.92)
carto_stgo.boundary.plot(ax=ax_l, color="#333", linewidth=0.8, alpha=0.85)

for _, row in carto_stgo.iterrows():
    cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
    es_alerta = row["COMUNA"] in comunas_alerta
    ax_l.text(cx, cy, row["COMUNA"],
              fontsize=7.5 if es_alerta else 5.5, ha="center", va="center",
              color="#880e4f" if es_alerta else "#555",
              fontweight="bold" if es_alerta else "normal",
              bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                        alpha=0.85 if es_alerta else 0.55, edgecolor="none"))

patches_alerta = [mpatches.Patch(color=COLORES_ALERTA[k], label=k) for k in ORDEN_ALERTA]
ax_l.legend(handles=patches_alerta, loc="lower left", fontsize=8.5, framealpha=0.9)
ax_l.set_title("Categorías de coincidencia — todos los distritos", fontsize=10)
ax_l.set_xlim(-70.85, -70.45); ax_l.set_ylim(-33.65, -33.30); ax_l.axis("off")

# Panel derecho: solo zonas de alerta resaltadas + etiquetas diferenciales
gdf_alerta.plot(ax=ax_r, color="#eeeeee", linewidth=0.3, edgecolor="white")
hh_alerta.plot(ax=ax_r, color="#880e4f", linewidth=0.5, edgecolor="white", alpha=0.92)
carto_stgo.boundary.plot(ax=ax_r, color="#333", linewidth=0.8, alpha=0.85)

for _, row in carto_stgo.iterrows():
    cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
    es_alerta = row["COMUNA"] in comunas_alerta
    ax_r.text(cx, cy, row["COMUNA"],
              fontsize=8.5 if es_alerta else 6, ha="center", va="center",
              color="#880e4f" if es_alerta else "#666",
              fontweight="bold" if es_alerta else "normal",
              bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                        alpha=0.92 if es_alerta else 0.6,
                        edgecolor="#880e4f" if es_alerta else "none",
                        linewidth=1 if es_alerta else 0))

ax_r.set_title(
    f"Zonas de ALERTA: densificación + hacinamiento concentrados\n"
    f"N = {len(hh_alerta):,} distritos en {len(comunas_alerta)} comunas",
    fontsize=10,
)
patches_r = [
    mpatches.Patch(color="#880e4f", label="ALERTA — ambos HH"),
    mpatches.Patch(color="#eeeeee", label="Sin coincidencia crítica"),
]
ax_r.legend(handles=patches_r, loc="lower left", fontsize=9, framealpha=0.9)
ax_r.set_xlim(-70.85, -70.45); ax_r.set_ylim(-33.65, -33.30); ax_r.axis("off")

fig.savefig(IMAGES / "hito2-esda4-zonas-alerta.png", dpi=192, bbox_inches="tight")
plt.show()

# %% [markdown]
# #### Guion de presentación — ESDA-4: Zonas de alerta MINVU
#
# **Tipo de gráfico:** Mapa de coincidencia distrital con 4 categorías.
# Cada distrito del Gran Santiago recibe una de estas etiquetas según si
# aparece como HH (cluster significativo de valores altos) en el LISA de
# densificación (ESDA-1b), en el LISA de hacinamiento (ESDA-3), en ambos,
# o en ninguno.
#
# **Variables cruzadas:**
# - `delta_deptos` agregado a distrito → identifica corredores de densificación
# - `pct_hacinadas_dist` = viviendas hacinadas / viviendas ocupadas por distrito
#
# **Qué descubrimos:** [rellenar tras ejecutar — comunas de alerta esperadas:
# Santiago, Estación Central; validar si Conchali/Independencia también aparecen]
#
# **Por qué es relevante:** Las zonas de "Alerta" son los distritos donde la
# densificación de la última década ocurrió sobre territorios que YA tenían
# hacinamiento concentrado. Eso significa que el crecimiento en altura no
# alivió la presión habitacional — llegó a zonas ya saturadas. Estas son las
# manzanas que MINVU y los municipios deben priorizar para política de
# mejoramiento habitacional y fiscalización de normas de habitabilidad.

# %% [markdown]
# ---
# ## Conclusión
#
# Entre 2017 y 2024, el Gran Santiago experimentó una ola de departamentización
# concentrada y espacialmente estructurada (Moran's I = 0.217, p < 0.001).
# El análisis reveló tres hallazgos encadenados:
#
# **1. La densificación no llegó donde más se necesitaba.**
# Las comunas con mayor hacinamiento concentrado (Cerro Navia, Lo Prado,
# Independencia, Recoleta) quedaron prácticamente fuera del boom inmobiliario.
# El mercado priorizó zonas con mejor conectividad o suelo más barato,
# no las de mayor déficit habitacional.
#
# **2. Donde sí llegó, lo hizo sobre territorios ya saturados.**
# Santiago, Estación Central y Quinta Normal concentran los 6 distritos de
# alerta: zonas donde la densificación se superpuso a hacinamiento preexistente
# (Moran's I hacinamiento = 0.565, p < 0.001). El crecimiento en altura no
# alivió la presión habitacional — la intensificó en comunidades ya frágiles.
#
# **3. Las zonas densificadas no presentan peores indicadores promedio,
# pero eso oculta la heterogeneidad interna.**
# El slopegraph (EDA-5) mostró que las manzanas con aumento alto tienen
# medianas de hacinamiento y allegamiento similares al resto — lo que sugiere
# que los nuevos departamentos llegaron a un perfil distinto de hogares,
# sin resolver el déficit de los que ya estaban.
#
# ---
# ### Puente al Hito 3
#
# Los hallazgos del Hito 2 definen la pregunta del Hito 3:
# **¿Qué manzanas sin aumento de departamentos tienen el perfil sociodemográfico
# de las zonas de alerta — y por tanto están en riesgo de densificarse
# sin regulación suficiente?**
#
# Variables candidatas a features del modelo predictivo:
# - `pct_hacinadas` — presión habitacional actual
# - `prom_escolaridad18` — nivel socioeconómico del entorno
# - `pct_inmigrantes` — vulnerabilidad de la población
# - `n_tenencia_arrendada / n_vp_ocupada` — mercado de arriendo activo
# - Coordenadas UTM (x, y) — capturan renta de suelo urbana
#
# La variable objetivo: clasificar manzanas como "en riesgo de densificación
# no regulada" usando los clusters LISA del ESDA-4 como etiqueta de entrenamiento.
