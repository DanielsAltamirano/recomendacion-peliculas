# Contratos para integrar datos y probabilidades

## Componentes disponibles

El subsistema se consume mediante funciones Python. Los datos procesados y el modelo se cargan desde la raíz del repositorio. No se inicia un servidor HTTP al importar los módulos.

| Necesidad | Entrada de código |
|---|---|
| Catálogo tipado y validado | `backend.etl_eda.load_clean_movies(root)` |
| Registros serializables como JSON | `backend.etl_eda.to_api_records(frame, limit=...)` |
| Predictor reutilizable | `backend.probabilistic_model.ProbabilisticPredictor.load(root)` |
| Consulta puntual | `backend.probabilistic_model.predict_probability(payload, root)` |
| Métricas y estadísticas | `backend.probabilistic_model.get_model_summary(root)` |

`examples/team_integration.py` ejecuta una consulta de catálogo y del predictor con estos mismos contratos. Su salida se puede estudiar antes de construir un endpoint.

## Cargar el catálogo

```python
from pathlib import Path
from backend.etl_eda import load_clean_movies, to_api_records

root = Path(__file__).resolve().parents[1]  # Si este archivo está en backend/.
movies = load_clean_movies(root)
fields = ["id", "title", "genres", "release_date", "runtime", "vote_average", "vote_count", "poster_url"]
records = to_api_records(movies, limit=20)
cards = [{field: movie[field] for field in fields} for movie in records]
```

El helper convierte listas serializadas en arrays y ausencias en `None`, que JSON expresa como `null`. No convierte datos desconocidos en valores inventados. Las URL de carteles son referencias históricas; la interfaz debe admitir una imagen ausente o una URL que ya no responda.

## Consultar el modelo

Carga un predictor al iniciar el servicio y reutiliza la instancia:

```python
from backend.probabilistic_model import ProbabilisticPredictor

predictor = ProbabilisticPredictor.load(root)
result = predictor.predict({
    "genre": "Sci-Fi",
    "runtime": 120,
    "popularity": 10,
    "budget": None,
})
```

Para varios géneros, usa `"genres": ["Science Fiction", "Adventure"]` en lugar de `genre`. No envíes ambos campos a la vez. La entrada debe incluir `runtime` y `popularity`; pueden valer `null` cuando se desconozcan. `budget` es opcional. Los géneros deben pertenecer al vocabulario del modelo; `Sci-Fi` se normaliza a `Science Fiction`.

La respuesta incluye `probability_high_rating` en escala 0–1, `probability_percent` en porcentaje, `predicted_high_rating`, la entrada normalizada, definición del objetivo, condiciones de la cohorte, estadísticas de los géneros y advertencias. La clase se decide con umbral 0.5; la nota alta se define con umbral 7. Son dos umbrales distintos.

Los ceros de duración y presupuesto se interpretan como desconocidos, igual que en la limpieza. Los negativos, booleanos, cadenas numéricas, infinitos, NaN, campos inesperados o géneros no admitidos producen un `ValueError`. Los valores numéricos fuera del intervalo observado y las ausencias se señalan mediante advertencias.

La carga comprueba las huellas del modelo, sus datos y las evidencias. Una alteración exige revisar y regenerar los resultados. No vuelvas a entrenar dentro de una petición HTTP; el entrenamiento es una tarea explícita y separada.

## Manejar errores en la aplicación

El adaptador HTTP puede traducir los errores de entrada a una respuesta de validación, por ejemplo 422, según el framework del equipo. Una falta de artefactos o un manifiesto incoherente debe tratarse como un problema de preparación del servicio. No ocultes una falla devolviendo una probabilidad inventada.

Los diccionarios de salida contienen valores compatibles con JSON. Antes de conectar la interfaz, define qué campos debe mostrar y conserva la explicación del objetivo: la probabilidad se refiere a calificación agregada histórica, no a afinidad de un usuario ni a éxito comercial.

## Usar las valoraciones para recomendaciones

`data/processed/ratings_clean.csv` utiliza `user_id`, `movielens_movie_id` y `tmdb_id`. El identificador del catálogo es `movies_clean.id`, que corresponde a TMDB. Para unirlos usa `ratings.tmdb_id = movies.id` y valida una relación muchos-a-uno.

Las valoraciones individuales de MovieLens están en escala 0.5–5; `vote_average` de TMDB está en escala 0–10. No son la misma etiqueta. Antes de evaluar un ranking, el módulo de recomendación debe definir particiones por usuario, películas ya vistas, relevancia y métricas Top-K.

El [contrato de datos](data_integration.md) desarrolla estos detalles. La [metodología probabilística](probabilistic_model.md) explica cómo se entrenó y evaluó el predictor existente.
