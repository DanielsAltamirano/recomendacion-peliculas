# Metodología del análisis exploratorio

## 1. Pregunta y alcance

El análisis describe qué información ofrece el catálogo de películas, cómo se distribuyen sus variables y qué cobertura tienen las calificaciones de usuarios. Su propósito es fundamentar las decisiones del módulo probabilístico y la integración del recomendador.

El código se encuentra en `backend/eda.py`. El punto de entrada `run_eda(root)` recibe la raíz del proyecto y produce los resultados en `reports/eda`. El notebook `notebooks/exploratory_analysis.ipynb` utiliza esa misma implementación para mantener una única definición de los cálculos. El informe generado contiene las cifras concretas de la ejecución; este documento explica cómo interpretarlas.

## 2. Fuentes y unidades de observación

El análisis utiliza los archivos limpios del contrato 2.0.0, derivados de **The Movies Dataset, versión 7**. La procedencia, la edición fijada y las condiciones de uso se documentan en [data_sources.md](data_sources.md). Las reglas del ETL permanecen en [data_methodology.md](data_methodology.md).

| Tabla | Unidad de observación | Identificación |
|---|---|---|
| `movies_clean.csv` | Una película del catálogo. | `id`: identificador TMDB. |
| `ratings_clean.csv` | Una calificación individual MovieLens vinculada a una película TMDB. | `user_id`, `tmdb_id`; también conserva el identificador MovieLens. |
| `links_clean.csv` | Correspondencia entre identificadores de las fuentes. | `movielens_movie_id`, `tmdb_id`. |

El catálogo completo y el subconjunto con calificaciones de usuarios son universos distintos. Una película sin calificaciones MovieLens puede seguir teniendo información descriptiva o votos agregados de TMDB. De igual modo, contar calificaciones no equivale a contar usuarios ni películas.

La captura es histórica. Los años, votos, ingresos y popularidad representan lo que registró esa edición; el programa no consulta la situación actual de una película. La fecha de referencia para revisar estrenos posteriores a la captura es el **10 de noviembre de 2017**, documentada en la fijación de fuentes.

## 3. Faltantes y denominadores

Cada porcentaje se interpreta junto con su denominador. Para la disponibilidad de un campo del catálogo se divide el número de valores presentes o ausentes entre el total de películas. Las estadísticas de una variable numérica se calculan sobre sus valores observados; el conteo válido acompaña el resumen.

Las decisiones del ETL siguen vigentes: presupuesto, recaudación y duración iguales a cero en la fuente se representan como desconocidos; una película con cero votos tiene su promedio TMDB vacío. El EDA conserva esas ausencias. No las sustituye por cero ni por una media global. El número cero de votos sí es un conteo válido.

Una lista de géneros vacía es diferente de un nulo escalar. Se cuenta explícitamente como película sin género registrado. Los indicadores de calidad y la procedencia sirven para auditar el conjunto y no se convierten automáticamente en características del modelo.

## 4. Resúmenes y distribuciones

Las variables numéricas se describen mediante su cantidad de observaciones, media, desviación, mínimo, máximo y cuantiles. La mediana y los cuantiles ayudan a interpretar distribuciones con valores muy grandes sin limitarse a la media. Los cuantiles utilizan la interpolación lineal de pandas, documentada en [Series.quantile](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.Series.quantile.html).

Los histogramas y las tablas conservan las unidades de la variable. Cuando una gráfica utiliza una transformación logarítmica o una ventana de visualización, el eje o la nota correspondiente lo indica. Una ventana de la gráfica no cambia el CSV ni implica eliminar observaciones del análisis. Los valores extremos conservados pueden corresponder a formatos como miniseries y requieren interpretación antes de decidir un filtro.

Las gráficas se exportan como archivos independientes mediante Matplotlib; [Figure.savefig](https://matplotlib.org/3.10.8/api/_as_gen/matplotlib.figure.Figure.savefig.html) documenta la escritura de imágenes y formatos vectoriales. El informe y el notebook reutilizan los archivos generados.

## 5. Dos fuentes de calificación

Se describen por separado:

- **`vote_average` de TMDB**, en escala de 0 a 10: promedio agregado registrado para cada película. Su unidad es una película; `vote_count` muestra cuántos votos respalda ese agregado.
- **`rating` de MovieLens**, en escala de 0.5 a 5: valoración de un usuario sobre una película. Su unidad es una interacción.

El promedio de promedios TMDB da el mismo peso a cada película con dato observado. El promedio de MovieLens da el mismo peso a cada interacción, de modo que los usuarios más activos aportan más observaciones. Ninguna de esas medidas equivale automáticamente a la satisfacción media de toda la población.

Las escalas no se fusionan. Multiplicar una nota MovieLens por dos igualaría el rango numérico, pero no resolvería las diferencias entre fuentes, poblaciones y unidades de análisis. Un valor alto con muy pocos votos se interpreta con su soporte; el análisis no lo convierte directamente en una recomendación confiable.

## 6. Géneros y composición del catálogo

Una película puede pertenecer a varios géneros. El cálculo expande la lista de géneros y cuenta la película una vez dentro de cada género que tiene. El porcentaje de un género utiliza el catálogo completo como denominador, incluyendo las películas sin género. Por tanto, la suma de porcentajes entre géneros puede exceder el 100 %.

Una media de calificación por género usa únicamente las películas del género que tienen una nota observada. Se distingue ese conteo del total de películas del género. Comparar esos promedios no demuestra que el género cause mejores calificaciones; existen diferencias de fecha, público, disponibilidad y cantidad de votos. Además, las categorías se solapan.

Las frecuencias de idioma y año describen la composición de esta colección. Un idioma original registrado no garantiza que la sinopsis esté escrita en ese idioma. Las diferencias de tamaño entre grupos deben revisarse antes de utilizarlos en una comparación formal.

## 7. Correlaciones descriptivas

Las relaciones entre variables numéricas se exploran con **Spearman**, una correlación basada en rangos. Se utiliza como descripción de asociación monótona y no como una prueba de causalidad.

Cada par de variables usa las filas que tienen ambos valores presentes. Esta es la política de observaciones completas por pares documentada en [DataFrame.corr](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.DataFrame.corr.html). El número de pares válidos se informa junto con la asociación para que se vea cuándo dos resultados describen subconjuntos diferentes. Una correlación con importes financieros puede depender de una selección mucho menor que una correlación con votos.

Los identificadores y las marcas de procedencia no se interpretan como magnitudes explicativas. Una asociación entre popularidad y votos tampoco permite suponer que ambas variables estén disponibles antes del estreno. Su incorporación al modelo dependerá de la pregunta de predicción y del momento en que se pretenda utilizarlo.

## 8. Cobertura y actividad de MovieLens

La cobertura de películas con interacciones es:

`películas TMDB con al menos una calificación MovieLens / películas del catálogo`.

La densidad de una matriz usuario–película es:

`interacciones observadas / (usuarios distintos × películas consideradas)`.

Se distingue el cálculo sobre el catálogo completo del cálculo sobre las películas que recibieron alguna calificación. En cada caso, la fracción sin observaciones es `1 − densidad`. Esa fracción describe ausencia de interacciones observadas, no rechazo ni una nota cero de los usuarios.

Los conteos por usuario y por película muestran la concentración de actividad. Las películas más calificadas pueden influir más en un resultado global; será necesario considerar esa concentración al definir particiones y evaluar recomendaciones. La cobertura del enlace entre fuentes es una comprobación de datos y no una métrica de calidad predictiva.

## 9. Sensibilidad y casos para revisión

El análisis compara varios mínimos de `vote_count` y muestra cuántas películas conserva cada uno. Es una tabla para decidir el compromiso entre soporte de la nota y tamaño del catálogo. **No selecciona todavía un umbral definitivo**, no define la etiqueta “alta calificación” y no calcula probabilidades entrenadas.

Las duraciones extremas, fechas posteriores a la captura y notas cero con votos positivos se documentan para revisión. Su aparición no basta para eliminar filas. Cualquier cambio posterior deberá tener una regla explícita y trazable, separada del dato original.

## 10. Reproducibilidad y límites

La ejecución se apoya en archivos locales fijados y en dependencias declaradas. El manifiesto de el análisis registra entradas y salidas. Para contrastar resultados, deben compararse los datos usados, el código y el entorno; una fecha de ejecución o un cambio de renderizado entre sistemas puede variar sin alterar una estadística.

Las cifras describen el conjunto disponible. No se trata de una muestra aleatoria de toda la historia del cine ni de todos los espectadores. La ausencia de presupuestos, la mayor presencia de algunos idiomas y la concentración de calificaciones limitan las generalizaciones.

La modelado probabilístico deberá definir el objetivo probabilístico, la relevancia de cada variable, los umbrales y las particiones de entrenamiento y evaluación. Si alguna transformación aprende parámetros de datos, deberá ajustarse usando el conjunto de entrenamiento. Los contrastes de hipótesis y los modelos previstos en el plan del proyecto se implementarán en el módulo probabilístico; este análisis aporta la exploración que permite justificarlos.
