# %%
"""Demostración interactiva: zonas de alerta del Hito 3, manipulables en vivo.

Toma los insumos que exporta `proyecto_hito3.py` y produce un HTML autónomo que
recalcula en el navegador la predicción del modelo Lag y su cruce con el
hacinamiento, mientras se mueven tres controles:

  1. rho     — cuánto pesa el contagio entre distritos vecinos
  2. percentil de densificación esperada — dónde cortar "alta densificación"
  3. percentil de hacinamiento           — dónde cortar "hacinamiento crítico"

El modelo se ajusta UNA vez en Python. En el navegador solo se recalcula
`predy = rho * Wy + Xb` (Wy y Xb son fijos: no dependen de rho), los cuantiles y
la clasificación en 4 categorías. Los coeficientes quedan congelados: mover rho
es un contrafactual, no un reajuste.

Requiere haber corrido antes:

    PYTHONPATH=. uv run python hitos/proyecto_hito3.py

Servir y abrir:

    uv run python -m http.server -d images 8000
    # http://localhost:8000/hito3-alerta-demo.html
"""

# %%
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import mapping

CRS_UTM_19S = "EPSG:32719"
IMAGES = Path("images")
IMAGES.mkdir(exist_ok=True)
DERIVADOS = Path("data/derivados")
TEMPLATE = Path("hitos/templates/alerta.html")

Q_HITO3 = 2 / 3  # el tercil superior que usa la figura del Hito 3
TOL_SIMPLIFY_M = 20  # simplificación de la geometría, en metros (UTM)

# %%
# ========================================================================
# PARTE 1. Cargar los insumos del análisis
# ========================================================================
dist = gpd.read_parquet(DERIVADOS / "hito3-distritos-demo.parquet")
comunas = gpd.read_parquet(DERIVADOS / "hito3-comunas-demo.parquet")
modelo = np.load(DERIVADOS / "hito3-modelo-demo.npz")
RHO = float(modelo["rho"])

print(f"Distritos: {len(dist):,}   Comunas: {len(comunas):,}   rho ajustado: {RHO:.6f}")

# %%
# ========================================================================
# PARTE 2. Payload — geometría liviana + atributos en arrays paralelos
# ========================================================================
# La geometría va como GeoJSON porque es el único formato que acepta GeoJsonLayer,
# pero cada feature lleva solo un `id` entero; los atributos viajan en arrays
# paralelos indexados por ese id. Se simplifica en UTM (tolerancia en metros) y se
# redondean las coordenadas a 5 decimales (~1 m), que es de sobra para dibujar.


def redondear(obj, nd=5):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, (list, tuple)):
        return [redondear(o, nd) for o in obj]
    return obj


def a_geojson(gdf, con_id=True):
    geoms = (
        gdf.to_crs(CRS_UTM_19S)
        .geometry.simplify(TOL_SIMPLIFY_M)
        .to_crs("EPSG:4326")
    )
    feats = []
    for i, geom in enumerate(geoms):
        if geom.is_empty:
            continue
        m = mapping(geom)
        feats.append({
            "type": "Feature",
            "properties": {"id": i} if con_id else {},
            "geometry": {"type": m["type"], "coordinates": redondear(m["coordinates"])},
        })
    return {"type": "FeatureCollection", "features": feats}


geojson_dist = a_geojson(dist)
geojson_com = a_geojson(comunas, con_id=False)

# Etiquetas de comuna: mismo criterio de posición que las figuras del Hito 2/3
# (centroide del polígono). Son 43, así que van como objetos y no como arrays
# paralelos — la regla de arrays existe para miles de puntos, no para esto.
cent_com = comunas.to_crs(CRS_UTM_19S).geometry.centroid.to_crs("EPSG:4326")
etiquetas = [
    {"nombre": nom, "lon": round(p.x, 5), "lat": round(p.y, 5)}
    for nom, p in zip(comunas["COMUNA"], cent_com)
]

datos = {
    "Wy": dist["Wy"].round(6).tolist(),
    "Xb": dist["Xb"].round(6).tolist(),
    # None (no NaN) para que JSON sea válido: los distritos sin hacinamiento
    # calculable deben caer a "sin señal", igual que en la figura estática.
    "hac": [None if pd.isna(v) else round(float(v), 6) for v in dist["pct_hacinadas"]],
    "comuna": dist["COMUNA"].fillna("").tolist(),
    "id": dist["distrito_id"].astype(int).tolist(),
    "delta": dist["delta_deptos"].astype(int).tolist(),
}
print(f"Features: {len(geojson_dist['features'])} distritos, {len(geojson_com['features'])} comunas")

# %%
# ========================================================================
# PARTE 3. Rellenar el template y escribir el HTML
# ========================================================================
html = (
    TEMPLATE.read_text(encoding="utf-8")
    .replace("__TITLE__", "Zonas de alerta habitacional — Gran Santiago")
    .replace("__PANEL_TITULO__", "¿Dónde puede aparecer la próxima zona de presión habitacional?")
    .replace("__BASEMAP_URL__", "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json")
    .replace("__CENTER_LON__", "-70.65")
    .replace("__CENTER_LAT__", "-33.47")
    .replace("__ZOOM__", "10.2")
    .replace("__DISTRITOS_GEOJSON__", json.dumps(geojson_dist))
    .replace("__COMUNAS_GEOJSON__", json.dumps(geojson_com))
    .replace("__ETIQUETAS__", json.dumps(etiquetas))
    .replace("__DATOS__", json.dumps(datos))
    .replace("__RHO_AJUSTADO__", repr(RHO))
    .replace("__Q_HITO3__", repr(Q_HITO3))
)

ruta = IMAGES / "hito3-alerta-demo.html"
ruta.write_text(html, encoding="utf-8")
print(f"Guardado: {ruta} ({len(html) / 1024:.0f} KB)")
print("Servir: uv run python -m http.server -d images 8000")
print("Abrir:  http://localhost:8000/hito3-alerta-demo.html")

# %%
# ========================================================================
# PARTE 4. Verificar que el cómputo del navegador coincide con el análisis
# ========================================================================
# Regla central del patrón: el código que corre en el navegador no se confía, se
# verifica. Se replica aquí la lógica exacta del JavaScript y se compara contra
# pandas/numpy. La trampa concreta es el cuantil: pandas interpola linealmente por
# defecto, y un `sorted[floor(q*n)]` daría otro corte sin avisar.
Wy = dist["Wy"].to_numpy()
Xb = dist["Xb"].to_numpy()
hac = dist["pct_hacinadas"].to_numpy()


def cuantil_js(ordenado, q):
    """Réplica exacta de cuantil() del template."""
    n = len(ordenado)
    if n == 0:
        return np.nan
    if n == 1:
        return float(ordenado[0])
    pos = (n - 1) * q
    lo, hi = int(np.floor(pos)), int(np.ceil(pos))
    if lo == hi:
        return float(ordenado[lo])
    return float(ordenado[lo] + (pos - lo) * (ordenado[hi] - ordenado[lo]))


def clasificar_js(rho, q_pred, q_hac):
    """Réplica exacta de recalcular() del template."""
    predy = rho * Wy + Xb
    t_pred = cuantil_js(np.sort(predy[np.isfinite(predy)]), q_pred)
    t_hac = cuantil_js(np.sort(hac[np.isfinite(hac)]), q_hac)
    with np.errstate(invalid="ignore"):
        alto_pred = predy > t_pred
        alto_hac = hac > t_hac  # NaN > x → False, igual que en JS
    return predy, np.where(alto_pred & alto_hac)[0]


def clasificar_pandas(rho, q_pred, q_hac):
    """El criterio del análisis: pandas .quantile() + la lógica de np.select."""
    predy = pd.Series(rho * Wy + Xb)
    t_pred = predy.quantile(q_pred)
    t_hac = pd.Series(hac).quantile(q_hac)
    with np.errstate(invalid="ignore"):
        alto = (predy.to_numpy() > t_pred) & (hac > t_hac)
    return np.where(alto)[0]


print("\n1. Test crítico — reproducir la figura publicada del Hito 3")
predy_js, alerta_js = clasificar_js(RHO, Q_HITO3, Q_HITO3)
dif_predy = np.abs(predy_js - dist["densif_pred"].to_numpy()).max()
comunas_js = sorted(set(dist.loc[alerta_js, "COMUNA"].dropna()))
print(f"   predy del navegador vs. lag.predy — max |dif|: {dif_predy:.2e}")
print(f"   distritos en próxima alerta: {len(alerta_js)}  (la figura dice 38)")
print(f"   comunas: {len(comunas_js)}  (la figura dice 7)")
print(f"   {comunas_js}")
assert dif_predy < 1e-9, "predy del navegador no reproduce lag.predy"
assert len(alerta_js) == 38, f"esperaba 38 distritos, obtuve {len(alerta_js)}"
assert len(comunas_js) == 7, f"esperaba 7 comunas, obtuve {len(comunas_js)}"
print("   OK — la demo arranca mostrando exactamente lo que dice el Hito 3")

print("\n2. Grilla de parámetros — conjunto exacto de distritos, JS vs pandas")
todo_ok = True
for rho in [0.0, 0.15, RHO, 0.45]:
    for q in [0.50, Q_HITO3, 0.90]:
        a_js = set(clasificar_js(rho, q, q)[1].tolist())
        a_pd = set(clasificar_pandas(rho, q, q).tolist())
        ok = a_js == a_pd
        todo_ok &= ok
        print(
            f"   rho={rho:.3f} q={q * 100:5.1f}%: {len(a_js):3d} distritos "
            f"[{'OK' if ok else 'DIFERENTE'}]"
        )
assert todo_ok, "el cuantil del JS no coincide con pandas"
print("   OK — el navegador y el análisis clasifican los mismos distritos")

print("\n3. Efecto del contagio — qué cambia entre rho=0 y el rho ajustado")
for rho, etiqueta in [(0.0, "sin contagio"), (RHO, "rho ajustado")]:
    idx = clasificar_js(rho, Q_HITO3, Q_HITO3)[1]
    coms = sorted(set(dist.loc[idx, "COMUNA"].dropna()))
    print(f"   rho={rho:.3f} ({etiqueta}): {len(idx)} distritos, {len(coms)} comunas")
    print(f"      {coms}")
