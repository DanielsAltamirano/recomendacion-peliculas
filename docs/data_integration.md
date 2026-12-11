# Integración de datos procesados

## Archivos y claves

| Tabla | Clave | Relación |
|---|---|---|
| movies_clean | id, único | Identificador TMDB del catálogo |
| ratings_clean | user_id + movielens_movie_id | tmdb_id referencia movies_clean.id |
| links_clean | movielens_movie_id, único | tmdb_id referencia movies_clean.id |

Los números de película de MovieLens no se deben enviar como IDs TMDB al endpoint de recomendación. Los códigos IMDb permanecen como texto; en el catálogo incluyen `tt`, mientras que en la tabla links conservan el formato numérico textual original con ceros iniciales.

## Carga para el backend

Desde la raíz del repositorio:

```python
from backend.etl_eda import load_clean_movies, to_api_records

movies = load_clean_movies()
response = to_api_records(movies, limit=20)
```

`load_clean_movies` declara los tipos y valida el contrato. Los campos de listas siguen como JSON serializado en el DataFrame. `to_api_records` los convierte a arrays nativos y convierte los valores ausentes a `None`, serializable como `null`; nunca devuelve `NaN` ni `Infinity`.

El backend puede conectar `response` a su endpoint. El helper incluye columnas de diagnóstico; la API puede seleccionar las columnas de presentación que necesite:

```python
public_fields = [
    "id", "title", "genres", "vote_average", "vote_count",
    "release_date", "overview", "poster_url", "runtime",
]
cards = [{key: item[key] for key in public_fields} for item in response]
```

`poster_url` es nulo cuando falta la ruta. Si existe, sigue siendo una referencia histórica: la interfaz debe manejar respuestas de imagen fallidas. Los géneros mantienen los nombres observados, por ejemplo `Science Fiction`; el texto de interfaz puede traducirse sin modificar los valores internos del contrato.

## Carga para recomendación

```python
import json
import pandas as pd
from backend.etl_eda import load_clean_movies

movies = load_clean_movies()
genre_lists = movies["genres"].map(json.loads)
text_features = movies["overview"].fillna("") + " " + genre_lists.map(" ".join)

ratings = pd.read_csv(
    "data/processed/ratings_clean.csv",
    dtype={
        "user_id": "int64", "movielens_movie_id": "int64",
        "tmdb_id": "int64", "rating": "float64",
        "timestamp": "int64", "source_record": "int64",
    },
)
```

El ejemplo solo prepara texto a partir de información disponible. La vectorización, el entrenamiento y la evaluación pertenecen al módulo de recomendación. Las calificaciones individuales tienen escala 0.5–5; `vote_average` tiene escala 0–10 y es un promedio de otro sistema. No son etiquetas intercambiables.

Para agregar títulos a las interacciones sin multiplicarlas:

```python
ratings_with_titles = ratings.merge(
    movies[["id", "title"]],
    left_on="tmdb_id", right_on="id", how="left", validate="many_to_one",
)
```

## Reglas pendientes para los modelos de recomendación

El catálogo completo contiene 45,433 películas, mientras que 9,025 tienen calificaciones en la muestra enlazada. El conjunto de candidatos para evaluación debe quedar definido y mantener esa distinción. La ausencia de una valoración no demuestra desagrado del usuario.

Antes de ajustar modelos de recomendación, definir particiones, películas vistas, relevancia Top-K y manejo de usuarios nuevos. Los agregados que utilicen ratings, las imputaciones estadísticas y el escalado se deben aprender sobre el conjunto de entrenamiento correspondiente. La calidad de los modelos de recomendación todavía debe evaluarse. El modelo probabilístico de calificación sí cuenta con una evaluación reservada, documentada en [su metodología](probabilistic_model.md); su objetivo es distinto del ranking personalizado.

Si se define la clase a partir de `vote_average`, esa variable y derivados equivalentes del objetivo deben excluirse de las entradas. `quality_flags`, `source_records` y otros diagnósticos tampoco se añaden automáticamente como predictores. Los valores de popularidad y votos son contemporáneos a una captura histórica y no acreditan predicción antes del estreno.

## Condiciones de las salidas

Los nulos son deliberados. Faltan presupuestos, ingresos y duración para parte del catálogo; no se imputaron medias globales ni se borraron todas esas películas. La metodología explica cómo seleccionar posteriormente un subconjunto válido para cada análisis sin reducir por defecto el catálogo de recomendaciones.

Referencias: [Pandas: merge y validate](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.merge.html), [fuente del dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) y contrato incluido en `data/processed/schema.json`.
