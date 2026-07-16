# Identificación preventiva de territorios con presión habitacional en Santiago

Análisis espacial del boom de departamentos en el Gran Santiago entre los censos
de 2017 y 2024, con el fin de detectar **zonas de alerta**: territorios donde la
presión inmobiliaria coincide con hacinamiento crítico.


Proyecto del curso CC5216 — Ciencia de Datos Geográficos, Universidad de Chile.
Mariela Cornejo.

---

## El problema

Santiago se densificó fuertemente en las últimas décadas, con un auge de
construcción de edificios de departamentos. El Estado, sin embargo, ha regulado
de forma **reactiva**: el caso de Estación Central es el emblema — la normativa
llegó recién después de que colapsaran los servicios básicos y la calidad de
vida de los vecinos.

La pregunta del proyecto es si esa evidencia se puede generar **antes**: ¿dónde
va a aparecer la próxima zona de presión habitacional?

## Datos

- **Censo 2017** (INE) — cartografía censal a nivel de manzana.
- **Censo 2024** (INE) — cartografía censal a nivel de manzana, distrito y comuna.

Ambos censos se cruzan por manzana (`MANZENT`) para construir la variable espina
del proyecto, `delta_deptos`: el cambio neto de departamentos por manzana entre
2017 y 2024. Los valores negativos del Censo 2017 son artefactos de digitación
del INE, así que se neutralizan antes de operar.

El análisis corre a **escala distrital** (354 distritos). No es una elección de
comodidad: a escala de manzana el patrón aparecía disperso, y a escala comunal el
Moran's I caía a 0.085 (p = 0.231, no significativo — con solo 34 comunas la
muestra es demasiado chica). La escala distrital es la única donde la
autocorrelación resultó estadísticamente robusta. Es un ejemplo concreto del
**MAUP** (Modifiable Areal Unit Problem).

## Hallazgos

**Solo el 11% de las manzanas** del Gran Santiago aumentó su cantidad de
departamentos: la densificación es concentrada, no general.

Tanto la densificación como el hacinamiento tienen estructura espacial real y no
azarosa, medida a escala distrital:

| Variable | Moran's I | Lectura |
|---|---|---|
| Densificación (`delta_deptos`) | **0.217** | Corredor desde Santiago Centro hacia el sur por la Línea 5 |
| Hacinamiento (% viviendas hacinadas) | **0.565** | Concentración aún más fuerte: Recoleta, Independencia, Quinta Normal |

Cruzando ambos mapas de clusters LISA se obtienen **6 distritos de alerta** en
Santiago, Estación Central y Quinta Normal. Pero ese resultado es descriptivo:
muestra *dónde* ya coincidieron los dos fenómenos, no *qué los explica* ni *hacia
dónde siguen*.

### Modelo de regresión espacial

| Modelo | Estadístico | Valor | Lectura |
|---|---|---|---|
| OLS | R² | 0.107 | Lo sociodemográfico explica poco |
| OLS | Moran's I de residuos | 0.136 (p < 0.001) | Supuesto de independencia **violado** |
| Spatial Lag | rho | **0.273** (p < 0.001) | Contagio espacial confirmado |
| Spatial Lag | Moran's I de residuos | 0.015 (p = 0.561) | Dependencia ya absorbida |
| Spatial Error | lambda | 0.332 (p < 0.001) | Modelo de contraste |

**1. La densificación no se explica por quién vive ahí hoy.** Un modelo con
arriendo, ocupación, escolaridad, inmigración y ubicación explica solo el 10.7%
de la varianza. El único predictor robusto es el **% de inmigrantes**
(coef. = 21.9, p < 0.001). Sugiere que la densificación responde más al mercado
inmobiliario y la normativa que al perfil social del barrio.

**2. La densificación se contagia entre distritos vecinos.** El chequeo de
supuesto mostró que el modelo simple no bastaba: sus residuos seguían agrupados
en el espacio. Al incorporar el término espacial, **rho = 0.273** — un distrito
con vecinos densificados tiene, en sí mismo, mayor densificación esperada — y esa
dependencia desaparece de los residuos.

**3. El modelo extiende el mapa de alerta.** Cruzando la densificación esperada
con el hacinamiento actual (tercil superior de cada uno) se obtienen **38
distritos en 7 comunas**: Santiago, Estación Central y Quinta Normal, más
Independencia, Recoleta, San Bernardo y San Joaquín.

### Qué aporta el contagio, exactamente

La demo permite aislarlo apagando el término espacial:

| Peso del vecindario | Distritos | Comunas |
|---|---|---|
| `0` (cada distrito solo) | 35 | 5 — Estación Central, Independencia, Quinta Normal, Recoleta, Santiago |
| `0.273` (valor estimado) | 38 | 7 — **+ San Bernardo, San Joaquín** |

El contagio espacial es lo que trae a **San Bernardo y San Joaquín** al mapa de
alerta. Independencia y Recoleta, en cambio, aparecen incluso ignorando a los
vecinos: entran por el cruce con hacinamiento, no por el efecto del modelo.

## La demo interactiva

El modelo se ajusta una vez en Python; la demo recalcula en el navegador la
predicción y su cruce con el hacinamiento. Tres controles:

1. **Cuánto pesa el vecindario** — la identidad del modelo es
   `construcción esperada = rho × (promedio de los vecinos) + aporte de las
   características propias`. Mover este control cambia `rho`. Los coeficientes
   quedan fijos: es un contrafactual, no un reajuste del modelo.
2. **Cuánta construcción cuenta como "mucha"** — dónde cortar la densificación esperada.
3. **Cuánto hacinamiento cuenta como "crítico"** — dónde cortar el hacinamiento actual.

Los dos últimos son percentiles y no valores absolutos, a propósito: no existe un
corte "correcto", y poder moverlo muestra qué comunas son un hallazgo robusto y
cuáles dependen de dónde se puso la raya.

## Estructura

```
index.html          la demo (autocontenida: los datos van embebidos)
figuras/            figuras del análisis
codigo/
  proyecto_hito2.py       EDA + ESDA (LISA, Moran's I, mapa de alerta)
  proyecto_hito3.py       regresión espacial (OLS → spatial lag/error)
  proyecto_hito3_demo.py  genera index.html + verifica el cómputo del navegador
  templates/alerta.html   plantilla de la demo
```

Los scripts se ejecutan dentro del repositorio del curso: dependen de `gdsutils`
(librería del curso) y de los datos censales, que se descargan aparte y no se
versionan por tamaño (~3 GB). Se incluyen aquí como respaldo del análisis, no
como paquete ejecutable.

El cómputo que corre en el navegador está verificado contra el análisis en
Python: en los valores por defecto, la demo reproduce exactamente los mismos 38
distritos y 7 comunas de la figura estática, y a lo largo de una grilla de
parámetros clasifica el mismo conjunto de distritos que `pandas`.

## Herramientas

`geopandas`, `libpysal` (pesos espaciales), `esda` (autocorrelación —
Anselin, 1995), `spreg` (econometría espacial — Anselin & Rey, 2014),
`chiricoca` (visualización del curso), `deck.gl` + `maplibre` (demo).
