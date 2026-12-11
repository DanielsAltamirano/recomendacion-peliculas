# Pelis-CienciaDatos: análisis exploratorio

**Análisis ejecutado sobre los datos procesados.**

Edición histórica: The Movies Dataset v7 (2017-11-10); contrato 2.0.0; EDA 3.0.0. Todos los resultados de este informe se calculan desde los CSV limpios. Las tablas detalladas y las huellas de entrada/salida acompañan el informe.

## 1. Qué se analizó

| Indicador | Resultado |
|---|---|
| Películas únicas TMDB | 45,433 |
| Valoraciones individuales MovieLens | 99,810 |
| Usuarios | 671 |
| Películas con alguna valoración MovieLens | 9,025 |
| Películas sin valoración MovieLens | 36,408 |
| Correspondencias MovieLens → TMDB | 9,082 |
| Géneros históricos | 20 |

Fuente de las cifras: `metricas_eda.json`, `tablas/actividad_peliculas.csv` y `tablas/cobertura_contenido.csv`. Los metadatos son un snapshot de 2017; las valoraciones abarcan un periodo anterior. No representan el catálogo o los gustos actuales.

## 2. Disponibilidad y calidad

| Campo | Desconocidos | % del catálogo |
|---|---|---|
| overview | 959 | 2.11% |
| release_date | 84 | 0.18% |
| runtime | 1,815 | 3.99% |
| vote_average | 2,896 | 6.37% |
| budget | 36,553 | 80.45% |
| revenue | 38,035 | 83.72% |
| original_language | 11 | 0.02% |

Presupuesto e ingresos están disponibles a la vez en **5,375 películas (11.83%)**. Las relaciones financieras describen ese subconjunto, que puede tener un patrón de selección diferente del resto. No se interpretan los valores desconocidos como cero.

Hay **2,442 listas de géneros vacías**. Una lista vacía no cuenta como nulo escalar en `faltantes_catalogo.csv`; su ausencia de información sí queda registrada en `cobertura_contenido.csv`. Las rutas de póster indican disponibilidad en los metadatos, no verificación HTTP.

![Campos faltantes](figuras/01_faltantes.png)

## 3. Las dos escalas de calificación

| Fuente | Escala | Unidad | n | Media | Mediana |
|---|---|---|---|---|---|
| TMDB | 0–10 | Película con promedio informado | 42,537 | 6.001 | 6.1 |
| MovieLens | 0.5–5 | Valoración usuario/película | 99,810 | 3.543 | 4.0 |

El ETL dejó sin nota TMDB a las **2,896 películas con cero votos**. Hay **99 promedios iguales a cero con votos positivos**, que se conservaron y se marcaron para revisión. La media TMDB es una media simple de promedios; la de MovieLens pondera implícitamente más a los usuarios que valoraron más películas. No se convierten las dos escalas para tratarlas como la misma variable.

![Distribución de notas](figuras/02_calificaciones.png)

## 4. Géneros, fechas, idiomas y duración

| Género | Películas | % catálogo | n notas TMDB | Media TMDB |
|---|---|---|---|---|
| Drama | 20,244 | 44.56% | 19,372 | 6.17 |
| Comedy | 13,176 | 29.00% | 12,623 | 5.97 |
| Thriller | 7,619 | 16.77% | 7,463 | 5.73 |
| Romance | 6,730 | 14.81% | 6,476 | 6.03 |
| Action | 6,592 | 14.51% | 6,408 | 5.75 |
| Horror | 4,671 | 10.28% | 4,600 | 5.31 |
| Crime | 4,304 | 9.47% | 4,149 | 6.10 |
| Documentary | 3,930 | 8.65% | 3,440 | 6.65 |

Hay **91,015 pertenencias** a géneros. Una película puede aparecer en varias filas; los porcentajes por género no suman 100%. Las medias por género no se ponderan por votos ni prueban preferencias de todos los usuarios. Se conserva la taxonomía histórica, incluido `Foreign`.

El idioma original `en` aparece en **32,251 películas (70.99%)**. Ese campo no permite inferir el idioma del texto de cada sinopsis. Los estrenos y los idiomas describen la composición de esta muestra, no la producción mundial.

Las fechas registradas van de **1874-12-09** a **2020-12-16**; **13** son posteriores a la fecha de la versión. Se preservan como datos históricos, que pueden incluir fechas previstas. No se corrigen usando el catálogo actual.

La mediana de duración es **95 minutos** y el máximo es **1256 minutos**. Los **108** valores mayores de 300 minutos quedan fuera de la ventana de la gráfica, pero permanecen en las tablas y estadísticas. Algunos títulos corresponden a miniseries u otros formatos; la duración por sí sola no basta para descartarlos.

![Géneros](figuras/03_generos.png)

![Años e idiomas](figuras/04_anios_idiomas.png)

![Duración, popularidad y votos](figuras/05_duracion_popularidad_votos.png)

## 5. Cobertura y concentración de MovieLens

Las **9,025 películas valoradas cubren el 19.86% del catálogo**. La ausencia de una valoración no expresa rechazo, desinterés ni una puntuación de cero.

La matriz de **671 usuarios × 9,025 películas observadas** tiene **1.6482%** de celdas valoradas, es decir, **98.3518%** sin observar. Al usar todo el catálogo (45,433 películas), la densidad es **0.3274%**. Ambas cifras usan el mismo numerador y denominadores distintos, declarados explícitamente.

La mediana es **71 valoraciones por usuario** y **3 por película valorada**. Hay **3,042 películas con un solo rating**. Las **903 películas más valoradas** (10% de las observadas, redondeado hacia arriba) concentran **59.92%** de las valoraciones.

Después del enlace y los rechazos de la ETL, el mínimo es **19 ratings por usuario**, con **1 usuario(s)** por debajo de 20. El mínimo de la fuente original no se asume automáticamente válido después del ETL.

Periodo de los ratings, en UTC: `1995-01-09T11:46:49+00:00` a `2016-10-16T17:57:24+00:00`. El número anual de valoraciones corresponde a este extracto y no estima la actividad total de MovieLens.

![Actividad](figuras/06_actividad.png)

![Concentración y fechas](figuras/07_concentracion_tiempo.png)

## 6. Relaciones exploratorias y sensibilidad

La correlación Spearman entre votos TMDB y popularidad es **0.894**, con **45,433 pares completos**. Entre presupuesto e ingresos es **0.710**, con **5,375 pares**. Cada pareja se calcula con sus datos disponibles, sin imputar y sin mezclar IDs con variables explicativas. Se usa Spearman para describir asociaciones monotónicas; este análisis no proporciona causalidad, pruebas de significancia ni evaluación predictiva.

![Correlaciones](figuras/08_correlaciones.png)

| Mínimo hipotético de votos | Películas | % catálogo | Media TMDB |
|---|---|---|---|
| 1 | 42,537 | 93.63% | 6.001 |
| 5 | 30,881 | 67.97% | 6.091 |
| 10 | 22,917 | 50.44% | 6.174 |
| 20 | 15,746 | 34.66% | 6.261 |
| 50 | 9,142 | 20.12% | 6.361 |
| 100 | 6,050 | 13.32% | 6.423 |
| 500 | 2,056 | 4.53% | 6.628 |

Exigir 50 votos conservaría **9,142 películas (20.12%)**. La tabla describe el costo de cobertura sin filtrar el catálogo. El módulo probabilístico define aparte sus criterios de votos, fecha y objetivo; por eso su cohorte puede ser menor que el conteo de esta tabla.

![Sensibilidad de votos](figuras/09_sensibilidad_votos.png)

## 7. Decisiones que orienta este EDA

- Conservar un camino basado en contenido o un respaldo para las películas sin interacciones; los algoritmos colaborativos no tendrán historial para todo el catálogo.
- Mantener separados los agregados TMDB y los ratings individuales MovieLens, con sus escalas, muestras y claves.
- Evaluar el sesgo hacia títulos muy valorados y reportar cobertura junto a la calidad de las recomendaciones.
- Evitar depender inicialmente de presupuesto e ingresos sin justificar la pérdida de cobertura y el tratamiento de los faltantes.
- Consultar la configuración y metodología del modelo probabilístico para conocer su objetivo, umbrales y variables, fijados antes de evaluar el conjunto de prueba.
- Revisar fuga temporal: popularidad, votos y promedio TMDB pertenecen a un snapshot posterior a los ratings. No son automáticamente predictores históricos disponibles en la fecha de cada valoración.

**Pendiente:** distribuciones probabilísticas, pruebas de hipótesis, probabilidades condicionales, Naive Bayes, particiones y evaluación de modelos. Tampoco se implementa aquí el recomendador de Juan Manuel ni el frontend o FastAPI de Daniels.

## 8. Reproducibilidad y fuentes

`backend/eda.py` valida las huellas de los CSV contra `reports/etl/etl_manifest.json`, calcula las tablas, genera nueve figuras y escribe el manifiesto EDA al final. No cambia `data/raw`, `data/processed` ni el contrato. `metricas_eda.json` no contiene timestamps de ejecución ni rutas locales y usa JSON estricto; las fechas de ejecución y versiones de herramientas se registran por separado en `eda_manifest.json`. Las tablas usan nulos vacíos y terminadores LF.

Las métricas y las tablas son deterministas para las mismas entradas y versiones. Las imágenes pueden variar a nivel de bytes entre plataformas por las fuentes y el renderizador. El notebook ejecuta el mismo módulo y presenta las salidas; no mantiene una segunda implementación del análisis.

Fuentes de datos y documentación:

- [The Movies Dataset, Rounak Banik](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset), versión 7 fijada en `data/sources.lock.json`.
- `docs/sources/MovieLens_README_2016_copia_historica.txt` y `docs/data_sources.md`, para las condiciones y la cohorte histórica usada aquí.
- [pandas 2.2: correlaciones y casos completos por pareja](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.DataFrame.corr.html).
- [Matplotlib 3.10.8: exportación de figuras](https://matplotlib.org/3.10.8/api/_as_gen/matplotlib.figure.Figure.savefig.html).
