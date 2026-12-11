# Metodología del ETL

## 1. Objetivo y alcance

El ETL transforma los originales en un catálogo consistente y en calificaciones vinculadas con películas identificables. El punto de entrada es `backend/etl_eda.py`; la implementación utiliza pandas 2.2.3 y el contrato de `backend/data_contract.py`. La limpieza conserva la información suficiente para el recomendador, la interfaz y el análisis posterior. Las reglas son decisiones del proyecto, no requisitos impuestos por el catálogo académico.

La fuente continúa siendo [The Movies Dataset, versión 7](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset), publicado por Rounak Banik. Se usan los mismos tres CSV de la validación de fuentes. Antes de transformarlos, se comprueban sus SHA-256 contra el archivo de fuentes fijadas; los resultados se escriben fuera de `data/raw/`. Las condiciones y atribuciones permanecen documentadas en `data_sources.md`.

## 2. Reparación estructural verificable

El CSV principal tiene 45,466 registros: 45,460 completos y seis fragmentos correspondientes a tres sinopsis partidas. `raw_movies.py` reconstruye exclusivamente los pares previamente comprobados: Midnight Man, Mardock Scramble: The Third Exhaust y Avalanche Sharks. Cada reparación exige ordinales, anchos 10+15, identificadores, campos clave y hash del contenido del par. La continuación se une a la sinopsis; los otros campos se conservan.

Los recibos registran los campos anteriores, los reconstruidos y los registros fuente. El resultado comprobado de esta lectura es 45,463 filas lógicas. Cualquier irregularidad distinta se registra como rechazo, sin una reparación inferida. Los ordinales identifican registros CSV con cabecera igual a uno; no son números de líneas físicas.

## 3. Identidad y deduplicación

La clave del catálogo es el ID positivo de TMDB. Los títulos se conservan como texto Unicode y no determinan unicidad: películas diferentes pueden compartir nombre.

Para un ID repetido se selecciona una fila completa según la mayor completitud de sus campos descriptivos. Un empate se resuelve conservando el menor ordinal de origen. No se selecciona por mayor calificación, votos o popularidad, ni se combinan valores de distintas filas para inventar un registro híbrido. La inspección de los 29 grupos repetidos encontró empates de completitud; la regla elimina 30 filas adicionales. El catálogo generado contiene **45,433 IDs únicos**. Se conserva el registro de qué fila se eligió y cuáles se sustituyeron.

## 4. Normalización y valores ausentes

Los campos originales se leen como texto para impedir conversiones implícitas de códigos o identificadores. Los enteros que admiten ausencias utilizan `Int64`, que permite representar valores faltantes sin convertir los identificadores a números decimales. La documentación de [pandas sobre enteros anulables](https://pandas.pydata.org/pandas-docs/version/2.2/user_guide/integer_na.html) explica esta distinción y recomienda declarar el tipo explícitamente.

| Situación | Regla aplicada |
|---|---|
| Presupuesto, ingresos o duración iguales a cero | Convertir a nulo y registrar indicador de calidad. |
| Conteo de votos igual a cero | Conservar el conteo cero y dejar el promedio de calificación nulo. |
| Promedio cero con votos positivos | Conservar el valor y marcarlo para revisión; se conservaron 99 casos. |
| Texto o idioma ausente | Conservar ausencia; no asignar otro idioma ni inventar sinopsis. |
| Duración positiva extrema | Conservar para el EDA; no recortar automáticamente ni aplicar un umbral de atipicidad en este análisis. |
| Fecha posterior al 10 de noviembre de 2017 | Conservar la fecha válida y marcarla respecto de la publicación de la captura. |

Interpretar importes cero como desconocidos es una decisión conservadora: el cero del archivo no basta para demostrar presupuesto o recaudación reales nulos. Los originales y las marcas permiten revisar esta decisión. Las fechas no se actualizan con consultas externas y tampoco se generan fechas completas a partir del año contenido en un título.

Los géneros se interpretan mediante JSON o `ast.literal_eval`, validando la estructura. [Python documenta](https://docs.python.org/3.12/library/ast.html#ast.literal_eval) que este último interpreta literales y no ejecuta llamadas arbitrarias; también advierte sobre límites de recursos. Se trabaja con la fuente fijada, sin usar `eval`. Se preservan los 20 géneros históricos observados, incluido `Foreign`, sin sustituir la taxonomía por una versión actual.

## 5. Integración de calificaciones

La unión sigue `ratings.movieId → links.movieId → links.tmdbId = movies.id`. El identificador MovieLens no sustituye la clave TMDB. Los enlaces incompletos o ajenos al catálogo se conservan en los registros de rechazo, con su causa.

La unión utiliza `validate="many_to_one"` y comprueba que no aumente el número de calificaciones. Según la [documentación de merge en pandas](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.DataFrame.merge.html), esta validación exige claves únicas en la tabla derecha. Así se evita multiplicar interacciones por duplicados del catálogo. `rating` conserva su escala individual de 0.5–5, distinta del promedio agregado TMDB de 0–10.

## 6. Salidas y conciliación

El contrato define **26 columnas** para películas, con `release_year`, `genre_count`, `poster_url` y procedencia. Los arrays se exportan como JSON válido dentro del CSV. Los nulos escalares se escriben vacíos en CSV y como `None`/`null` al preparar respuestas JSON; no se exponen `NaN` ni infinitos. La URL de carátula es derivada; su existencia remota no queda garantizada.

| Salida | Conciliación comprobada en la ejecución |
|---|---:|
| Películas limpias | 45,463 filas lógicas − 30 duplicadas = 45,433 |
| Calificaciones limpias | 100,004 − 194 rechazadas = 99,810 |
| Motivos de rechazo de calificaciones | 71 sin TMDB ID + 123 fuera del catálogo |
| Enlaces limpios | 9,125 − 43 rechazados = 9,082 |

Estas cifras fueron confirmadas por `reports/etl/etl_audit.json`. Cada original concilia con registros aceptados, reparados o rechazados; el detalle por fila queda en los recibos y archivos de rechazo.

## 7. Límites para el modelado

El ETL prepara datos y trazabilidad. Las particiones de entrenamiento y evaluación, la relevancia Top-K, el umbral de alta calificación y el mínimo de votos se definirán después. Tampoco se calcula una imputación estadística global. `quality_flags`, procedencia e indicadores derivados del objetivo son metadatos de calidad y no deben incorporarse automáticamente como predictores. La popularidad y los votos pertenecen a una captura histórica; su disponibilidad antes del estreno no está demostrada.
