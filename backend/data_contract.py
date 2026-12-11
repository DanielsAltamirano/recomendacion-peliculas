"""Contrato explícito de salidas del ETL (versión 2.0.0)."""
from __future__ import annotations

CONTRACT_VERSION = "2.0.0"

# name, pandas dtype, nullable, description, source, unit/representation
MOVIE_FIELDS = [
    ("id", "Int64", False, "Identificador único TMDB; no es movieId de MovieLens", "id", "entero positivo"),
    ("title", "string", False, "Título de la película, Unicode preservado", "title; original_title si falta title", "texto"),
    ("original_title", "string", True, "Título original", "original_title", "texto"),
    ("overview", "string", True, "Sinopsis; espacios normalizados", "overview", "texto"),
    ("genres", "string", False, "Nombres de géneros únicos; taxonomía histórica preservada", "genres", "array JSON de strings en CSV; array en API"),
    ("genre_ids", "string", False, "IDs de género alineados con genres", "genres.id", "array JSON de enteros"),
    ("release_date", "string", True, "Fecha válida del snapshot, sin actualización externa", "release_date", "YYYY-MM-DD"),
    ("release_year", "Int64", True, "Año derivado de release_date", "release_date", "año"),
    ("runtime", "Float64", True, "Duración positiva; cero se interpreta como desconocido", "runtime", "minutos"),
    ("vote_average", "Float64", True, "Promedio TMDB; nulo cuando vote_count es cero o desconocido", "vote_average + validación de vote_count", "0 a 10"),
    ("vote_count", "Int64", True, "Número de votos; cero es un conteo válido", "vote_count", "votos"),
    ("popularity", "Float64", True, "Puntuación histórica de popularidad, sin máximo fijo", "popularity", "score TMDB"),
    ("budget", "Int64", True, "Presupuesto positivo informado; cero pasa a desconocido", "budget", "importe reportado por la fuente; sin ajuste monetario"),
    ("revenue", "Int64", True, "Ingresos positivos informados; cero pasa a desconocido", "revenue", "importe reportado por la fuente; sin ajuste monetario"),
    ("poster_path", "string", True, "Ruta relativa válida de carátula", "poster_path", "ruta TMDB"),
    ("poster_url", "string", True, "URL derivada; disponibilidad remota no comprobada", "poster_path", "https://image.tmdb.org/t/p/w500 + ruta"),
    ("original_language", "string", True, "Código de idioma de origen; conserva códigos históricos", "original_language", "código, sin imputación"),
    ("imdb_id", "string", True, "Identificador IMDb, con prefijo tt y ceros iniciales", "imdb_id", "texto"),
    ("adult", "boolean", True, "Indicador original del proveedor", "adult", "True/False en CSV, boolean/null en API"),
    ("status", "string", True, "Estado de producción/estreno observado en el snapshot", "status", "texto"),
    ("genre_count", "Int64", False, "Cantidad de géneros después de normalizar", "genres", "conteo"),
    ("has_overview", "boolean", False, "Indica si hay sinopsis utilizable", "overview", "boolean"),
    ("has_poster", "boolean", False, "Indica ruta de carátula válida; no verifica HTTP", "poster_path", "boolean"),
    ("has_votes", "boolean", False, "Indica vote_count mayor que cero", "vote_count", "boolean"),
    ("quality_flags", "string", False, "Diagnóstico de limpieza; no predictor automático", "reglas ETL", "array JSON de strings"),
    ("source_records", "string", False, "Registros CSV de la fila seleccionada; cabecera = 1", "procedencia", "array JSON de enteros; no líneas físicas"),
]

RATING_FIELDS = [
    ("user_id", "int64", False, "Usuario anonimizado MovieLens", "userId", "entero positivo"),
    ("movielens_movie_id", "int64", False, "Película en MovieLens", "movieId", "entero positivo"),
    ("tmdb_id", "int64", False, "Clave foránea de movies_clean.id", "links_small.tmdbId", "entero positivo"),
    ("rating", "float64", False, "Calificación individual; no es vote_average", "rating", "0.5 a 5 en pasos de 0.5"),
    ("timestamp", "int64", False, "Instante de valoración, sin alterar", "timestamp", "segundos Unix UTC"),
    ("source_record", "int64", False, "Registro CSV en ratings_small, cabecera = 1", "procedencia", "entero"),
]

LINK_FIELDS = [
    ("movielens_movie_id", "int64", False, "Clave MovieLens única", "movieId", "entero positivo"),
    ("imdb_id", "string", True, "Número IMDb original, con ceros; sin agregar tt", "imdbId", "texto"),
    ("tmdb_id", "int64", False, "Clave foránea de movies_clean.id", "tmdbId", "entero positivo"),
    ("source_record", "int64", False, "Registro CSV en links_small, cabecera = 1", "procedencia", "entero"),
]

TABLE_FIELDS = {"movies_clean.csv": MOVIE_FIELDS, "ratings_clean.csv": RATING_FIELDS,
                "links_clean.csv": LINK_FIELDS}
MOVIE_COLUMNS = [spec[0] for spec in MOVIE_FIELDS]
MOVIE_DTYPES = {spec[0]: spec[1] for spec in MOVIE_FIELDS}
JSON_COLUMNS = {"genres", "genre_ids", "quality_flags", "source_records"}


def dictionary_rows() -> list[dict]:
    return [{"archivo": table, "campo": name, "dtype_pandas": dtype,
             "permite_nulos": nullable, "descripcion": description, "origen": source,
             "unidad_formato": unit}
            for table, fields in TABLE_FIELDS.items()
            for name, dtype, nullable, description, source, unit in fields]


def contract_document() -> dict:
    return {
        "contract_version": CONTRACT_VERSION,
        "status": "implemented_and_validated",
        "source": {"dataset": "rounakbanik/the-movies-dataset", "version": 7},
        "tables": {table: [dict(name=n, dtype=d, nullable=nullable, description=desc,
                                source=src, representation=unit)
                            for n, d, nullable, desc, src, unit in fields]
                   for table, fields in TABLE_FIELDS.items()},
        "csv": {"encoding": "UTF-8", "delimiter": ",", "null": "empty scalar field",
                "json_arrays": "valid JSON strings, never Python repr", "line_ending": "LF"},
        "api": {"null": None, "arrays": "native arrays", "nonfinite_numbers": "forbidden"},
        "primary_keys": {"movies_clean.csv": ["id"],
                         "ratings_clean.csv": ["user_id", "movielens_movie_id"],
                         "links_clean.csv": ["movielens_movie_id"]},
        "foreign_keys": ["ratings_clean.tmdb_id -> movies_clean.id", "links_clean.tmdb_id -> movies_clean.id"],
        "deduplication": "Movie row with most complete descriptive fields; tie: earliest CSV record. Keep whole row.",
        "not_training_features_by_default": ["id", "imdb_id", "source_records", "quality_flags", "has_votes"],
        "modeling_pending": ["train/validation/test partition", "high-rating threshold", "minimum votes",
                             "statistical imputation", "scaling", "Top-K relevance and candidates"],
    }
