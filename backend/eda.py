#!/usr/bin/env python3
"""EDA: EDA descriptivo reproducible; lee el contrato 2.0.0 sin modificarlo.

Ejecutar desde cualquier carpeta:
    python /ruta/proyecto/backend/eda.py --root /ruta/proyecto
    python /ruta/proyecto/backend/eda.py --root /ruta/proyecto --verify
No entrena modelos, aplica umbrales de selección ni transforma las entradas.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .data_contract import CONTRACT_VERSION, RATING_FIELDS, LINK_FIELDS
    from .etl_eda import load_clean_movies, validate_movies
else:
    from data_contract import CONTRACT_VERSION, RATING_FIELDS, LINK_FIELDS
    from etl_eda import load_clean_movies, validate_movies

ROOT = Path(__file__).resolve().parents[1]
EDA_VERSION = "3.0.0"
SNAPSHOT_DATE = "2017-11-10"
INPUTS = ["data/processed/movies_clean.csv", "data/processed/ratings_clean.csv",
          "data/processed/links_clean.csv", "data/processed/schema.json"]
NUMERIC = ["release_year", "runtime", "vote_average", "vote_count", "popularity", "budget", "revenue"]
LABELS = {"release_year": "Año", "runtime": "Duración", "vote_average": "Nota TMDB",
          "vote_count": "Votos TMDB", "popularity": "Popularidad", "budget": "Presupuesto", "revenue": "Ingresos"}
VOTE_THRESHOLDS = (1, 5, 10, 20, 50, 100, 500)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def native(value):
    """JSON estricto: None para ausencias, nunca NaN ni Infinity."""
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    if value is None or value is pd.NA or pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(native(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def percentage(numerator: int | float, denominator: int | float) -> float | None:
    return 100.0 * numerator / denominator if denominator else None


def describe(values: pd.Series) -> dict:
    x = values.dropna().astype("float64")
    q = x.quantile([0, .01, .25, .5, .75, .95, .99, 1])
    return native({"n_validos": len(x), "n_faltantes": int(values.isna().sum()),
                   "media": x.mean(), "desviacion_muestral": x.std(ddof=1),
                   "minimo": q.loc[0], "p01": q.loc[.01], "p25": q.loc[.25],
                   "mediana": q.loc[.5], "p75": q.loc[.75], "p95": q.loc[.95],
                   "p99": q.loc[.99], "maximo": q.loc[1]})


def verify_inputs(root: Path) -> dict:
    """Comprueba los CSV contra el manifiesto ETL antes de generar resultados."""
    manifest_path = root / "reports/etl/etl_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError("Falta el manifiesto ETL. Ejecuta primero backend/etl_eda.py.") from exc
    if manifest.get("contract_version") != CONTRACT_VERSION:
        raise ValueError(f"Se requiere contrato ETL {CONTRACT_VERSION}")
    result = {}
    for relative in INPUTS:
        path = root / relative
        expected = manifest.get("outputs", {}).get(relative)
        if not expected or not path.is_file():
            raise ValueError(f"Falta entrada procesada o huella ETL: {relative}")
        observed = {"sha256": sha256(path), "bytes": path.stat().st_size}
        if any(observed[k] != expected.get(k) for k in observed):
            raise ValueError(f"Integridad distinta del ETL: {relative}. Revisa los cambios o regenera la ETL.")
        result[relative] = observed
    schema = json.loads((root / "data/processed/schema.json").read_text(encoding="utf-8"))
    if schema.get("contract_version") != CONTRACT_VERSION or schema.get("source") != {
        "dataset": "rounakbanik/the-movies-dataset", "version": 7
    }:
        raise ValueError("Esquema o edición de datos inesperados")
    return result


def validate_interactions(movies: pd.DataFrame, ratings: pd.DataFrame, links: pd.DataFrame) -> None:
    if movies.empty or ratings.empty or links.empty:
        raise ValueError("El EDA requiere catálogo, ratings y links no vacíos")
    for frame, specs, label in [(ratings, RATING_FIELDS, "ratings"), (links, LINK_FIELDS, "links")]:
        if list(frame.columns) != [x[0] for x in specs]:
            raise ValueError(f"Columnas inesperadas: {label}")
        for name, _, nullable, *_ in specs:
            if not nullable and frame[name].isna().any():
                raise ValueError(f"Nulos inesperados en {label}.{name}")
        if not frame["tmdb_id"].isin(movies["id"]).all():
            raise ValueError(f"Clave TMDB fuera del catálogo: {label}")
        for field in ["movielens_movie_id", "tmdb_id", "source_record"]:
            if not frame[field].gt(0).all():
                raise ValueError(f"Identificador no positivo: {label}.{field}")
    if not ratings["user_id"].gt(0).all():
        raise ValueError("Usuario no positivo")
    if links["movielens_movie_id"].duplicated().any():
        raise ValueError("Correspondencias MovieLens duplicadas")
    if ratings.duplicated(["user_id", "movielens_movie_id"]).any() or ratings.duplicated(["user_id", "tmdb_id"]).any():
        raise ValueError("Parejas usuario-película repetidas: no se puede estimar densidad con conteo de filas")
    if not (ratings["rating"].between(.5, 5) & (ratings["rating"] * 2).mod(1).eq(0)).all():
        raise ValueError("Rating fuera de la escala individual 0.5–5, paso 0.5")
    if not ratings["timestamp"].ge(0).all():
        raise ValueError("Timestamp negativo")
    pd.to_datetime(ratings["timestamp"], unit="s", utc=True, errors="raise")
    check = ratings[["movielens_movie_id", "tmdb_id"]].merge(
        links[["movielens_movie_id", "tmdb_id"]], on="movielens_movie_id", how="left",
        validate="many_to_one", suffixes=("_rating", "_link"))
    if check["tmdb_id_link"].isna().any() or not check["tmdb_id_rating"].eq(check["tmdb_id_link"]).all():
        raise ValueError("Los ratings no coinciden con links_clean")


def load_inputs(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    fingerprints = verify_inputs(root)
    movies = load_clean_movies(root)
    frames = []
    for name, specs in [("ratings_clean.csv", RATING_FIELDS), ("links_clean.csv", LINK_FIELDS)]:
        frames.append(pd.read_csv(root / "data/processed" / name,
                                  dtype={s[0]: s[1] for s in specs}, keep_default_na=False))
    ratings, links = frames
    validate_interactions(movies, ratings, links)
    return movies, ratings, links, fingerprints


def correlation_tables(movies: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    values = movies[NUMERIC].astype("float64")
    rho = values.corr(method="spearman", min_periods=3)
    valid = values.notna().astype("int64")
    counts = valid.T.dot(valid)
    pairs = [{"campo_a": a, "campo_b": b, "n_pares": int(counts.loc[a, b]),
              "rho_spearman": rho.loc[a, b]} for i, a in enumerate(NUMERIC) for b in NUMERIC[i + 1:]]
    return rho, counts, pd.DataFrame(pairs)


def analyze(movies: pd.DataFrame, ratings: pd.DataFrame, links: pd.DataFrame) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Calcula métricas y tablas sin cambiar los DataFrames recibidos."""
    validate_movies(movies)
    validate_interactions(movies, ratings, links)
    total = len(movies)
    genres = movies["genres"].map(json.loads)
    flags = movies["quality_flags"].map(json.loads)
    users = ratings.groupby("user_id", sort=True).agg(
        n_valoraciones=("rating", "size"), media_rating=("rating", "mean"),
        primer_timestamp=("timestamp", "min"), ultimo_timestamp=("timestamp", "max")).reset_index()
    items = ratings.groupby("tmdb_id", sort=True).agg(
        n_valoraciones=("rating", "size"), media_rating=("rating", "mean"),
        mediana_rating=("rating", "median")).reset_index()
    rated_ids = set(items["tmdb_id"].tolist())
    catalog_activity = movies[["id", "title"]].rename(columns={"id": "tmdb_id"}).merge(
        items, on="tmdb_id", how="left", validate="one_to_one")
    catalog_activity["n_valoraciones"] = catalog_activity["n_valoraciones"].fillna(0).astype("int64")
    catalog_activity = catalog_activity.sort_values(["n_valoraciones", "tmdb_id"], ascending=[False, True])
    genre_frame = movies[["id", "vote_average"]].assign(genero=genres).explode("genero")
    genre_frame = genre_frame[genre_frame["genero"].notna()].copy()
    genre_frame["tiene_rating_movielens"] = genre_frame["id"].isin(rated_ids)
    genre_stats = genre_frame.groupby("genero", sort=True).agg(
        peliculas=("id", "size"), n_notas_tmdb=("vote_average", "count"),
        media_tmdb=("vote_average", "mean"), mediana_tmdb=("vote_average", "median"),
        peliculas_con_rating_movielens=("tiene_rating_movielens", "sum")).reset_index()
    genre_stats["porcentaje_catalogo"] = 100 * genre_stats["peliculas"] / total
    genre_stats["porcentaje_con_rating_en_genero"] = 100 * genre_stats["peliculas_con_rating_movielens"] / genre_stats["peliculas"]
    genre_stats = genre_stats.sort_values(["peliculas", "genero"], ascending=[False, True]).reset_index(drop=True)
    missing = pd.DataFrame([{"campo": c, "n_faltantes": int(movies[c].isna().sum()),
                             "n_validos": int(movies[c].notna().sum()),
                             "porcentaje_faltante": percentage(int(movies[c].isna().sum()), total)} for c in movies])
    descriptives = {c: describe(movies[c]) for c in NUMERIC}
    languages = (movies["original_language"].fillna("SIN_DATO").value_counts()
                 .rename_axis("idioma").reset_index(name="peliculas"))
    languages["porcentaje_catalogo"] = 100 * languages["peliculas"] / total
    languages = languages.sort_values(["peliculas", "idioma"], ascending=[False, True])
    release_year = movies["release_year"].dropna().value_counts().sort_index().rename_axis("anio").reset_index(name="peliculas")
    rating_year = pd.to_datetime(ratings["timestamp"], unit="s", utc=True).dt.year
    rating_year = rating_year.value_counts().sort_index().rename_axis("anio_utc").reset_index(name="valoraciones")
    ml_distribution = (ratings["rating"].value_counts().reindex(np.arange(.5, 5.01, .5), fill_value=0)
                       .rename_axis("rating").reset_index(name="valoraciones"))
    ml_distribution["porcentaje_valoraciones"] = 100 * ml_distribution["valoraciones"] / len(ratings)
    bins = np.linspace(0, 10, 21)
    hist, edges = np.histogram(movies["vote_average"].dropna().astype(float), bins=bins)
    tmdb_distribution = pd.DataFrame({"limite_inferior_inclusivo": edges[:-1], "limite_superior": edges[1:],
                                      "superior_inclusivo": [False] * 19 + [True], "peliculas": hist})
    tmdb_distribution["porcentaje_notas_validas"] = 100 * hist / movies["vote_average"].notna().sum()
    sensitivity = []
    for cutoff in VOTE_THRESHOLDS:
        eligible = movies.loc[movies["vote_count"].ge(cutoff).fillna(False)]
        sensitivity.append({"minimo_votos_tmdb": cutoff, "peliculas": len(eligible),
                            "porcentaje_catalogo": percentage(len(eligible), total),
                            "n_notas_validas": int(eligible["vote_average"].count()),
                            "media_tmdb": eligible["vote_average"].mean(),
                            "mediana_tmdb": eligible["vote_average"].median()})
    rho, correlation_n, pairs = correlation_tables(movies)
    flag_counts = flags.explode().dropna().value_counts().rename_axis("bandera").reset_index(name="peliculas")
    flag_counts["porcentaje_catalogo"] = 100 * flag_counts["peliculas"] / total
    flag_counts = flag_counts.sort_values(["peliculas", "bandera"], ascending=[False, True])
    n_users, n_items = len(users), len(items)
    ranks = items.sort_values(["n_valoraciones", "tmdb_id"], ascending=[False, True]).reset_index(drop=True)
    concentration = ranks[["tmdb_id", "n_valoraciones"]].copy()
    concentration["rango"] = np.arange(1, len(ranks) + 1)
    concentration["porcentaje_peliculas_observadas"] = 100 * concentration["rango"] / n_items
    concentration["porcentaje_acumulado_valoraciones"] = 100 * concentration["n_valoraciones"].cumsum() / len(ratings)
    top10_n = math.ceil(.1 * n_items)
    future_dates = movies.loc[movies["release_date"].gt(SNAPSHOT_DATE).fillna(False),
                              ["id", "title", "release_date", "status"]].sort_values(["release_date", "id"])
    longest = movies[["id", "title", "runtime"]].dropna(subset=["runtime"]).sort_values(
        ["runtime", "id"], ascending=[False, True]).head(20)
    finance_n = int(movies[["budget", "revenue"]].notna().all(axis=1).sum())
    coverage_masks = {"sinopsis": movies["has_overview"], "generos": movies["genre_count"].gt(0),
                      "sinopsis_y_generos": movies["has_overview"] & movies["genre_count"].gt(0),
                      "poster_ruta": movies["has_poster"], "nota_tmdb_valida": movies["vote_average"].notna(),
                      "ambos_datos_financieros": movies[["budget", "revenue"]].notna().all(axis=1),
                      "al_menos_un_rating_movielens": movies["id"].isin(rated_ids)}
    coverage = pd.DataFrame([{"recurso": k, "peliculas": int(v.sum()), "porcentaje_catalogo": percentage(int(v.sum()), total)}
                            for k, v in coverage_masks.items()])
    metrics = native({
        "eda_version": EDA_VERSION, "contract_version": CONTRACT_VERSION,
        "fuente": {"dataset": "rounakbanik/the-movies-dataset", "version": 7, "fecha_version": SNAPSHOT_DATE},
        "catalogo": {"peliculas": total, "generos_distintos": len(genre_stats),
                      "pertenencias_genero": len(genre_frame), "sin_generos": int(genres.map(len).eq(0).sum()),
                      "sinopsis_disponibles": int(movies["has_overview"].sum()), "peliculas_con_votos": int(movies["has_votes"].sum()),
                      "sin_votos": int(movies["vote_count"].eq(0).sum()),
                      "nota_cero_con_votos": int((movies["vote_count"].gt(0) & movies["vote_average"].eq(0)).sum()),
                      "idioma_original_en": int(movies["original_language"].eq("en").sum()),
                      "porcentaje_idioma_en": percentage(int(movies["original_language"].eq("en").sum()), total)},
        "tmdb": {"escala": "0–10; un promedio por película", "descriptivos": descriptives},
        "movielens": {"escala": "0.5–5, pasos de 0.5; una valoración por usuario/película", "valoraciones": len(ratings),
                      "usuarios": n_users, "peliculas_valoradas": n_items, "links": len(links),
                      "peliculas_sin_valoracion": total - n_items, "cobertura_catalogo_pct": percentage(n_items, total),
                      "densidad_matriz_observada_pct": percentage(len(ratings), n_users * n_items),
                      "esparsidad_matriz_observada_pct": 100 - percentage(len(ratings), n_users * n_items),
                      "densidad_catalogo_completo_pct": percentage(len(ratings), n_users * total),
                      "rating": describe(ratings["rating"]), "actividad_usuario": describe(users["n_valoraciones"]),
                      "actividad_pelicula_observada": describe(items["n_valoraciones"]),
                      "peliculas_con_un_solo_rating": int(items["n_valoraciones"].eq(1).sum()),
                      "usuarios_menos_20_ratings": int(users["n_valoraciones"].lt(20).sum()),
                      "top10_pct_peliculas_n": top10_n,
                      "top10_pct_peliculas_cuota_ratings_pct": percentage(int(ranks.head(top10_n)["n_valoraciones"].sum()), len(ratings)),
                      "primer_rating_utc": pd.to_datetime(ratings["timestamp"].min(), unit="s", utc=True).isoformat(),
                      "ultimo_rating_utc": pd.to_datetime(ratings["timestamp"].max(), unit="s", utc=True).isoformat()},
        "cobertura": coverage.to_dict("records"), "faltantes": missing.to_dict("records"),
        "sensibilidad_votos": sensitivity, "generos": genre_stats.to_dict("records"),
        "correlaciones": pairs.to_dict("records"),
        "alertas": {"fechas_posteriores_version": len(future_dates),
                    "fecha_minima": movies["release_date"].dropna().min(), "fecha_maxima": movies["release_date"].dropna().max(),
                    "duraciones_mayores_300_min": int(movies["runtime"].gt(300).sum()),
                    "finanzas_ambas_disponibles": finance_n, "finanzas_ambas_pct": percentage(finance_n, total)},
        "metodo": {"imputacion": "ninguna", "desviacion": "muestral, ddof=1", "cuantiles": "interpolación lineal",
                   "correlacion": "Spearman, casos completos por pareja, mínimo 3 observaciones; constantes = null",
                   "nota_tmdb_media": "media simple de promedios por película, sin ponderar por vote_count",
                   "nota_movielens_media": "media de valoraciones individuales; usuarios activos aportan más filas",
                   "porcentajes_genero": "denominador: catálogo completo; pertenencias múltiples, no suman 100%",
                   "top10_concentracion": "ceil(10% × películas con ratings), orden por número de ratings y TMDB id",
                   "umbral_modelado": "se define por separado en la configuración del modelo; este EDA no filtra el catálogo"}
    })
    tables = {"faltantes_catalogo": missing, "descriptivos_catalogo": pd.DataFrame([{"campo": c, **v} for c, v in descriptives.items()]),
              "generos": genre_stats, "idiomas": languages, "estrenos_por_anio": release_year,
              "calificaciones_tmdb": tmdb_distribution, "calificaciones_movielens": ml_distribution,
              "actividad_usuarios": users, "actividad_peliculas": catalog_activity,
              "calificaciones_por_anio": rating_year, "sensibilidad_votos": pd.DataFrame(sensitivity),
              "correlaciones_spearman": rho.rename_axis("campo").reset_index(),
              "correlaciones_n": correlation_n.rename_axis("campo").reset_index(), "correlaciones_pares": pairs,
              "banderas_calidad": flag_counts, "duraciones_extremas": longest,
              "fechas_posteriores_snapshot": future_dates, "concentracion_valoraciones": concentration, "cobertura_contenido": coverage}
    return metrics, tables


def make_figures(movies: pd.DataFrame, ratings: pd.DataFrame, metrics: dict, tables: dict, destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "axes.labelcolor": "#334155",
                         "text.color": "#142d42", "axes.titlepad": 12, "figure.facecolor": "white",
                         "axes.facecolor": "#f7fafc", "savefig.facecolor": "white"})
    blue, teal, orange = "#2563a6", "#168577", "#c25b20"
    comma = FuncFormatter(lambda v, _: f"{v:,.0f}")

    def save(fig, name, note):
        fig.text(.5, .018, note, ha="center", va="bottom", fontsize=9, color="#475569")
        fig.tight_layout(rect=(0, .07, 1, .96))
        fig.savefig(destination / f"{name}.png", dpi=160, metadata={"Software": f"Pelis-CienciaDatos EDA {EDA_VERSION}"})
        plt.close(fig)

    miss = tables["faltantes_catalogo"].query("n_faltantes > 0").sort_values("porcentaje_faltante")
    fig, ax = plt.subplots(figsize=(10, 6.2))
    bars = ax.barh(miss["campo"], miss["porcentaje_faltante"], color=blue)
    ax.bar_label(bars, labels=[f"{p:.2f}% · n={n:,}" for p, n in zip(miss["porcentaje_faltante"], miss["n_faltantes"])], padding=5, fontsize=9)
    ax.set(xlim=(0, 110), xlabel="Porcentaje de películas con valor desconocido", title="Disponibilidad: presupuesto e ingresos son los campos más incompletos")
    ax.grid(axis="x", alpha=.15); ax.set_axisbelow(True)
    save(fig, "01_faltantes", f"Denominador: {len(movies):,} películas. En finanzas y duración, los ceros ya fueron tratados como desconocidos por el ETL.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))
    tmdb = movies["vote_average"].dropna().astype(float)
    axes[0].hist(tmdb, bins=np.linspace(0, 10, 21), weights=np.full(len(tmdb), 100 / len(tmdb)), color=blue, edgecolor="white")
    axes[0].axvline(tmdb.median(), color=orange, ls="--", label=f"Mediana {tmdb.median():.1f}")
    axes[0].set(title=f"TMDB · {len(tmdb):,} promedios de película", xlabel="Nota TMDB (0–10)", ylabel="% de notas TMDB válidas", xlim=(0, 10))
    axes[0].legend(frameon=False)
    ml = tables["calificaciones_movielens"]
    axes[1].bar(ml["rating"], ml["porcentaje_valoraciones"], width=.38, color=teal)
    axes[1].set(title=f"MovieLens · {len(ratings):,} valoraciones", xlabel="Rating individual (0.5–5)", ylabel="% de valoraciones", xticks=np.arange(.5, 5.01, .5))
    save(fig, "02_calificaciones", "Fuentes, escalas y unidades distintas. No se combinan ni se convierten automáticamente.")

    g = tables["generos"].sort_values(["peliculas", "genero"])
    fig, ax = plt.subplots(figsize=(10, 7.7))
    bars = ax.barh(g["genero"], g["peliculas"], color=teal)
    ax.bar_label(bars, labels=[f"{n:,} · {p:.1f}%" for n, p in zip(g["peliculas"], g["porcentaje_catalogo"])], padding=5, fontsize=9)
    ax.set(xlim=(0, g["peliculas"].max() * 1.3), xlabel="Películas que pertenecen al género", title="Composición del catálogo por género")
    ax.xaxis.set_major_formatter(comma)
    save(fig, "03_generos", f"Géneros múltiples: porcentajes sobre {len(movies):,} películas. {metrics['catalogo']['sin_generos']:,} películas no tienen género informado.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    years = tables["estrenos_por_anio"]
    axes[0].bar(years["anio"], years["peliculas"], color=blue, width=1)
    axes[0].set(title="Estrenos registrados por año", xlabel="Año en el snapshot", ylabel="Películas")
    axes[0].yaxis.set_major_formatter(comma)
    languages = tables["idiomas"].head(10).iloc[::-1]
    axes[1].barh(languages["idioma"], languages["peliculas"], color=teal)
    axes[1].set(title="Diez idiomas originales más frecuentes", xlabel="Películas", ylabel="Código del idioma original")
    axes[1].xaxis.set_major_formatter(comma)
    save(fig, "04_anios_idiomas", "Los años describen esta muestra histórica; las fechas futuras son las registradas en 2017. El idioma original no identifica el idioma de la sinopsis.")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4))
    runtime = movies["runtime"].dropna().astype(float)
    axes[0].hist(runtime[runtime <= 300], bins=np.arange(0, 310, 10), color=blue, edgecolor="white")
    axes[0].set(title="Duración · ventana hasta 300 min", xlabel="Minutos", ylabel="Películas")
    axes[1].hist(np.log1p(movies["popularity"].dropna().astype(float)), bins=45, color=teal, edgecolor="white")
    axes[1].set(title="Popularidad histórica", xlabel="ln(1 + popularidad)", ylabel="Películas")
    axes[2].hist(np.log1p(movies["vote_count"].dropna().astype(float)), bins=45, color=blue, edgecolor="white")
    axes[2].set(title="Votos TMDB", xlabel="ln(1 + número de votos)", ylabel="Películas")
    save(fig, "05_duracion_popularidad_votos", f"Duración: {int((runtime > 300).sum()):,} valores >300 min fuera de la ventana, conservados en tablas. Logaritmos solo para visualizar; no alteran los datos.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, series, label, color in [
        (axes[0], tables["actividad_usuarios"]["n_valoraciones"], "Actividad de usuarios", blue),
        (axes[1], tables["actividad_peliculas"].query("n_valoraciones > 0")["n_valoraciones"], "Actividad de películas valoradas", teal)]:
        upper = max(2, int(series.max()) + 1)
        edges = np.unique(np.round(np.geomspace(1, upper, 25)).astype(int))
        ax.hist(series, bins=edges, color=color, edgecolor="white")
        ax.set_xscale("log")
        ax.set(title=f"{label} · n={len(series):,}", xlabel="Valoraciones por entidad (eje logarítmico)", ylabel="Entidades")
    save(fig, "06_actividad", f"Películas: se muestran {metrics['movielens']['peliculas_valoradas']:,} con ratings; {metrics['movielens']['peliculas_sin_valoracion']:,} del catálogo no tienen ninguno. Barras: conteos, intervalos de distinto ancho.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    c = tables["concentracion_valoraciones"]
    axes[0].plot(np.r_[0, c["porcentaje_peliculas_observadas"]], np.r_[0, c["porcentaje_acumulado_valoraciones"]], color=blue, lw=2)
    axes[0].plot([0, 100], [0, 100], color="#94a3b8", ls="--", label="Reparto uniforme")
    axes[0].set(title="Concentración de valoraciones", xlabel="% de películas valoradas, de mayor a menor actividad", ylabel="% acumulado de valoraciones", xlim=(0, 100), ylim=(0, 100))
    axes[0].legend(frameon=False)
    ry = tables["calificaciones_por_anio"]
    axes[1].bar(ry["anio_utc"], ry["valoraciones"], color=teal)
    axes[1].set(title="Fechas de valoración MovieLens", xlabel="Año UTC", ylabel="Valoraciones")
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    save(fig, "07_concentracion_tiempo", "Las barras temporales describen este registro de actividad; no representan toda la actividad de la plataforma. Años extremos parciales.")

    rho = tables["correlaciones_spearman"].set_index("campo")[NUMERIC]
    counts = tables["correlaciones_n"].set_index("campo")[NUMERIC]
    fig, ax = plt.subplots(figsize=(11, 9))
    img = ax.imshow(rho.to_numpy(dtype=float), cmap="RdBu", vmin=-1, vmax=1)
    ax.set(xticks=range(len(NUMERIC)), yticks=range(len(NUMERIC)),
           xticklabels=[LABELS[x] for x in NUMERIC], yticklabels=[LABELS[x] for x in NUMERIC],
           title="Correlaciones Spearman y tamaño de muestra por pareja")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    for i, a in enumerate(NUMERIC):
        for j, b in enumerate(NUMERIC):
            val = rho.loc[a, b]
            text = f"{val:.2f}" if pd.notna(val) else "sin estimar"
            ax.text(j, i, f"{text}\nn={int(counts.loc[a, b]):,}", ha="center", va="center", fontsize=9,
                    color="white" if pd.notna(val) and abs(val) > .6 else "#172b4d")
    fig.colorbar(img, ax=ax, shrink=.8, label="rho de Spearman")
    save(fig, "08_correlaciones", "Casos completos por pareja; sin imputar. Las correlaciones son descriptivas, no pruebas de causalidad ni validación predictiva.")

    s = tables["sensibilidad_votos"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    x = np.arange(len(s))
    bars = axes[0].bar(x, s["porcentaje_catalogo"], color=blue)
    axes[0].bar_label(bars, labels=[f"{v:.1f}%" for v in s["porcentaje_catalogo"]], padding=4, fontsize=9)
    axes[0].set(ylim=(0, 105), title="Catálogo que permanecería", ylabel="% del catálogo")
    axes[1].plot(x, s["media_tmdb"], color=teal, marker="o", label="Media simple")
    axes[1].plot(x, s["mediana_tmdb"], color=orange, marker="s", label="Mediana")
    axes[1].set(ylim=(0, 10), title="Notas entre las películas elegibles", ylabel="Nota TMDB (0–10)")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set(xticks=x, xticklabels=s["minimo_votos_tmdb"], xlabel="Mínimo hipotético de votos TMDB")
    save(fig, "09_sensibilidad_votos", "Este EDA conserva el catálogo completo. Los criterios del modelo se definen por separado en su configuración.")


def markdown_table(rows, headers):
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(cell, headers)) + " |", "|" + "---|" * len(headers)] +
                      ["| " + " | ".join(map(cell, row)) + " |" for row in rows])


def report_text(m: dict, tables: dict) -> str:
    c, ml, a = m["catalogo"], m["movielens"], m["alertas"]
    missing = tables["faltantes_catalogo"].set_index("campo")
    s50 = next(x for x in m["sensibilidad_votos"] if x["minimo_votos_tmdb"] == 50)
    pair = lambda x, y: next(p for p in m["correlaciones"] if {p["campo_a"], p["campo_b"]} == {x, y})
    vp, br = pair("vote_count", "popularity"), pair("budget", "revenue")
    def fmt(value, digits=3):
        return "no estimable" if value is None else f"{value:.{digits}f}"
    lines = ["# Pelis-CienciaDatos: análisis exploratorio", "",
        "**Análisis ejecutado sobre los datos procesados.**", "",
        f"Edición histórica: The Movies Dataset v7 ({SNAPSHOT_DATE}); contrato {CONTRACT_VERSION}; EDA {EDA_VERSION}. "
        "Todos los resultados de este informe se calculan desde los CSV limpios. Las tablas detalladas y las huellas de entrada/salida acompañan el informe.", "",
        "## 1. Qué se analizó", "",
        markdown_table([("Películas únicas TMDB", f"{c['peliculas']:,}"), ("Valoraciones individuales MovieLens", f"{ml['valoraciones']:,}"),
            ("Usuarios", f"{ml['usuarios']:,}"), ("Películas con alguna valoración MovieLens", f"{ml['peliculas_valoradas']:,}"),
            ("Películas sin valoración MovieLens", f"{ml['peliculas_sin_valoracion']:,}"), ("Correspondencias MovieLens → TMDB", f"{ml['links']:,}"),
            ("Géneros históricos", c['generos_distintos'])], ["Indicador", "Resultado"]), "",
        "Fuente de las cifras: `metricas_eda.json`, `tablas/actividad_peliculas.csv` y `tablas/cobertura_contenido.csv`. "
        "Los metadatos son un snapshot de 2017; las valoraciones abarcan un periodo anterior. No representan el catálogo o los gustos actuales.", "",
        "## 2. Disponibilidad y calidad", "",
        markdown_table([(f, f"{int(missing.loc[f, 'n_faltantes']):,}", f"{missing.loc[f, 'porcentaje_faltante']:.2f}%")
                         for f in ["overview", "release_date", "runtime", "vote_average", "budget", "revenue", "original_language"]],
                        ["Campo", "Desconocidos", "% del catálogo"]), "",
        f"Presupuesto e ingresos están disponibles a la vez en **{a['finanzas_ambas_disponibles']:,} películas ({a['finanzas_ambas_pct']:.2f}%)**. "
        "Las relaciones financieras describen ese subconjunto, que puede tener un patrón de selección diferente del resto. No se interpretan los valores desconocidos como cero.", "",
        f"Hay **{c['sin_generos']:,} listas de géneros vacías**. Una lista vacía no cuenta como nulo escalar en `faltantes_catalogo.csv`; "
        "su ausencia de información sí queda registrada en `cobertura_contenido.csv`. Las rutas de póster indican disponibilidad en los metadatos, no verificación HTTP.", "",
        "![Campos faltantes](figuras/01_faltantes.png)", "",
        "## 3. Las dos escalas de calificación", "",
        markdown_table([("TMDB", "0–10", "Película con promedio informado", f"{m['tmdb']['descriptivos']['vote_average']['n_validos']:,}",
                           f"{m['tmdb']['descriptivos']['vote_average']['media']:.3f}", f"{m['tmdb']['descriptivos']['vote_average']['mediana']:.1f}"),
                          ("MovieLens", "0.5–5", "Valoración usuario/película", f"{ml['rating']['n_validos']:,}", f"{ml['rating']['media']:.3f}", f"{ml['rating']['mediana']:.1f}")],
                         ["Fuente", "Escala", "Unidad", "n", "Media", "Mediana"]), "",
        f"El ETL dejó sin nota TMDB a las **{c['sin_votos']:,} películas con cero votos**. Hay **{c['nota_cero_con_votos']:,} promedios iguales a cero con votos positivos**, "
        "que se conservaron y se marcaron para revisión. La media TMDB es una media simple de promedios; la de MovieLens pondera implícitamente más a los usuarios que valoraron más películas. "
        "No se convierten las dos escalas para tratarlas como la misma variable.", "",
        "![Distribución de notas](figuras/02_calificaciones.png)", "",
        "## 4. Géneros, fechas, idiomas y duración", "",
        markdown_table([(r['genero'], f"{r['peliculas']:,}", f"{r['porcentaje_catalogo']:.2f}%", f"{r['n_notas_tmdb']:,}", f"{r['media_tmdb']:.2f}")
                         for r in m['generos'][:8]], ["Género", "Películas", "% catálogo", "n notas TMDB", "Media TMDB"]), "",
        f"Hay **{c['pertenencias_genero']:,} pertenencias** a géneros. Una película puede aparecer en varias filas; los porcentajes por género no suman 100%. "
        "Las medias por género no se ponderan por votos ni prueban preferencias de todos los usuarios. Se conserva la taxonomía histórica, incluido `Foreign`.", "",
        f"El idioma original `en` aparece en **{c['idioma_original_en']:,} películas ({c['porcentaje_idioma_en']:.2f}%)**. "
        "Ese campo no permite inferir el idioma del texto de cada sinopsis. Los estrenos y los idiomas describen la composición de esta muestra, no la producción mundial.", "",
        f"Las fechas registradas van de **{a['fecha_minima']}** a **{a['fecha_maxima']}**; **{a['fechas_posteriores_version']}** son posteriores a la fecha de la versión. "
        "Se preservan como datos históricos, que pueden incluir fechas previstas. No se corrigen usando el catálogo actual.", "",
        f"La mediana de duración es **{m['tmdb']['descriptivos']['runtime']['mediana']:.0f} minutos** y el máximo es "
        f"**{m['tmdb']['descriptivos']['runtime']['maximo']:.0f} minutos**. Los **{a['duraciones_mayores_300_min']}** valores mayores de 300 minutos "
        "quedan fuera de la ventana de la gráfica, pero permanecen en las tablas y estadísticas. Algunos títulos corresponden a miniseries u otros formatos; "
        "la duración por sí sola no basta para descartarlos.", "",
        "![Géneros](figuras/03_generos.png)", "", "![Años e idiomas](figuras/04_anios_idiomas.png)", "",
        "![Duración, popularidad y votos](figuras/05_duracion_popularidad_votos.png)", "",
        "## 5. Cobertura y concentración de MovieLens", "",
        f"Las **{ml['peliculas_valoradas']:,} películas valoradas cubren el {ml['cobertura_catalogo_pct']:.2f}% del catálogo**. "
        "La ausencia de una valoración no expresa rechazo, desinterés ni una puntuación de cero.", "",
        f"La matriz de **{ml['usuarios']:,} usuarios × {ml['peliculas_valoradas']:,} películas observadas** tiene "
        f"**{ml['densidad_matriz_observada_pct']:.4f}%** de celdas valoradas, es decir, **{ml['esparsidad_matriz_observada_pct']:.4f}%** sin observar. "
        f"Al usar todo el catálogo ({c['peliculas']:,} películas), la densidad es **{ml['densidad_catalogo_completo_pct']:.4f}%**. "
        "Ambas cifras usan el mismo numerador y denominadores distintos, declarados explícitamente.", "",
        f"La mediana es **{ml['actividad_usuario']['mediana']:.0f} valoraciones por usuario** y **{ml['actividad_pelicula_observada']['mediana']:.0f} por película valorada**. "
        f"Hay **{ml['peliculas_con_un_solo_rating']:,} películas con un solo rating**. Las **{ml['top10_pct_peliculas_n']:,} películas más valoradas** "
        f"(10% de las observadas, redondeado hacia arriba) concentran **{ml['top10_pct_peliculas_cuota_ratings_pct']:.2f}%** de las valoraciones.", "",
        f"Después del enlace y los rechazos de la ETL, el mínimo es **{ml['actividad_usuario']['minimo']:.0f} ratings por usuario**, "
        f"con **{ml['usuarios_menos_20_ratings']} usuario(s)** por debajo de 20. El mínimo de la fuente original no se asume automáticamente válido después del ETL.", "",
        f"Periodo de los ratings, en UTC: `{ml['primer_rating_utc']}` a `{ml['ultimo_rating_utc']}`. "
        "El número anual de valoraciones corresponde a este extracto y no estima la actividad total de MovieLens.", "",
        "![Actividad](figuras/06_actividad.png)", "", "![Concentración y fechas](figuras/07_concentracion_tiempo.png)", "",
        "## 6. Relaciones exploratorias y sensibilidad", "",
        f"La correlación Spearman entre votos TMDB y popularidad es **{fmt(vp['rho_spearman'])}**, con **{vp['n_pares']:,} pares completos**. "
        f"Entre presupuesto e ingresos es **{fmt(br['rho_spearman'])}**, con **{br['n_pares']:,} pares**. "
        "Cada pareja se calcula con sus datos disponibles, sin imputar y sin mezclar IDs con variables explicativas. "
        "Se usa Spearman para describir asociaciones monotónicas; este análisis no proporciona causalidad, pruebas de significancia ni evaluación predictiva.", "",
        "![Correlaciones](figuras/08_correlaciones.png)", "",
        markdown_table([(s['minimo_votos_tmdb'], f"{s['peliculas']:,}", f"{s['porcentaje_catalogo']:.2f}%", fmt(s['media_tmdb'])) for s in m['sensibilidad_votos']],
                        ["Mínimo hipotético de votos", "Películas", "% catálogo", "Media TMDB"]), "",
        f"Exigir 50 votos conservaría **{s50['peliculas']:,} películas ({s50['porcentaje_catalogo']:.2f}%)**. "
        "La tabla describe el costo de cobertura sin filtrar el catálogo. El módulo probabilístico define aparte sus criterios de votos, fecha y objetivo; por eso su cohorte puede ser menor que el conteo de esta tabla.", "",
        "![Sensibilidad de votos](figuras/09_sensibilidad_votos.png)", "",
        "## 7. Decisiones que orienta este EDA", "",
        "- Conservar un camino basado en contenido o un respaldo para las películas sin interacciones; los algoritmos colaborativos no tendrán historial para todo el catálogo.",
        "- Mantener separados los agregados TMDB y los ratings individuales MovieLens, con sus escalas, muestras y claves.",
        "- Evaluar el sesgo hacia títulos muy valorados y reportar cobertura junto a la calidad de las recomendaciones.",
        "- Evitar depender inicialmente de presupuesto e ingresos sin justificar la pérdida de cobertura y el tratamiento de los faltantes.",
        "- Consultar la configuración y metodología del modelo probabilístico para conocer su objetivo, umbrales y variables, fijados antes de evaluar el conjunto de prueba.",
        "- Revisar fuga temporal: popularidad, votos y promedio TMDB pertenecen a un snapshot posterior a los ratings. No son automáticamente predictores históricos disponibles en la fecha de cada valoración.", "",
        "**Pendiente:** distribuciones probabilísticas, pruebas de hipótesis, probabilidades condicionales, Naive Bayes, particiones y evaluación de modelos. "
        "Tampoco se implementa aquí el recomendador de Juan Manuel ni el frontend o FastAPI de Daniels.", "",
        "## 8. Reproducibilidad y fuentes", "",
        "`backend/eda.py` valida las huellas de los CSV contra `reports/etl/etl_manifest.json`, calcula las tablas, genera nueve figuras y escribe el manifiesto EDA al final. "
        "No cambia `data/raw`, `data/processed` ni el contrato. `metricas_eda.json` no contiene timestamps de ejecución ni rutas locales y usa JSON estricto; "
        "las fechas de ejecución y versiones de herramientas se registran por separado en `eda_manifest.json`. Las tablas usan nulos vacíos y terminadores LF.", "",
        "Las métricas y las tablas son deterministas para las mismas entradas y versiones. Las imágenes pueden variar a nivel de bytes entre plataformas por las fuentes y el renderizador. "
        "El notebook ejecuta el mismo módulo y presenta las salidas; no mantiene una segunda implementación del análisis.", "",
        "Fuentes de datos y documentación:", "",
        "- [The Movies Dataset, Rounak Banik](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset), versión 7 fijada en `data/sources.lock.json`.",
        "- `docs/sources/MovieLens_README_2016_copia_historica.txt` y `docs/data_sources.md`, para las condiciones y la cohorte histórica usada aquí.",
        "- [pandas 2.2: correlaciones y casos completos por pareja](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.DataFrame.corr.html).",
        "- [Matplotlib 3.10.8: exportación de figuras](https://matplotlib.org/3.10.8/api/_as_gen/matplotlib.figure.Figure.savefig.html).", ""]
    return "\n".join(lines)


def check_outputs(root: Path = ROOT) -> dict:
    root = Path(root).expanduser().resolve()
    inputs = verify_inputs(root)
    destination = root / "reports/eda"
    manifest = json.loads((destination / "eda_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("eda_version") != EDA_VERSION or manifest.get("inputs") != inputs:
        raise ValueError("Las entradas o la versión EDA cambiaron; regenera el análisis")
    for relative, spec in manifest["outputs"].items():
        path = destination / relative
        if Path(relative).is_absolute() or ".." in Path(relative).parts or not path.is_file():
            raise ValueError(f"Salida EDA ausente o ruta inválida: {relative}")
        if sha256(path) != spec["sha256"] or path.stat().st_size != spec["bytes"]:
            raise ValueError(f"Salida EDA modificada: {relative}; revisa el cambio antes de regenerar")
    return manifest


def run_eda(root: Path = ROOT) -> dict:
    root = Path(root).expanduser().resolve()
    movies, ratings, links, fingerprints = load_inputs(root)
    metrics, tables = analyze(movies, ratings, links)
    reports = root / "reports"
    destination = reports / "eda"
    if reports.is_symlink() or destination.is_symlink():
        raise ValueError("reports y reports/eda deben ser directorios locales, no enlaces")
    reports.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".eda_tmp_", dir=reports) as temporary:
        stage = Path(temporary) / "new"
        (stage / "tablas").mkdir(parents=True)
        for name, table in tables.items():
            table.to_csv(stage / "tablas" / f"{name}.csv", index=False, encoding="utf-8", lineterminator="\n", float_format="%.10g")
        write_json(stage / "metricas_eda.json", metrics)
        make_figures(movies, ratings, metrics, tables, stage / "figuras")
        (stage / "eda_report.md").write_text(report_text(metrics, tables), encoding="utf-8", newline="\n")
        outputs = {str(p.relative_to(stage)).replace(os.sep, "/"): {"sha256": sha256(p), "bytes": p.stat().st_size}
                   for p in sorted(stage.rglob("*")) if p.is_file()}
        import matplotlib
        manifest = {"eda_version": EDA_VERSION, "contract_version": CONTRACT_VERSION,
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(), "inputs": fingerprints,
                    "implementation": {"backend/eda.py": sha256(Path(__file__).resolve())},
                    "runtime": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
                    "outputs": outputs}
        write_json(stage / "eda_manifest.json", manifest)
        # Guardar los originales permite revertir una excepción de publicación. El manifiesto se publica al final.
        names = list(outputs) + ["eda_manifest.json"]
        for relative in names:
            target = destination / relative
            if any(p.is_symlink() for p in [target, *target.parents] if p != root.parent):
                raise ValueError(f"Salida enlazada no admitida: {target}")
            if target.exists() and not target.is_file():
                raise ValueError(f"Se esperaba un archivo: {target}")
        previous, changed = {}, []
        try:
            for relative in names:
                target = destination / relative
                previous[relative] = target.read_bytes() if target.is_file() else None
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage / relative, target)
                changed.append(relative)
        except BaseException:
            for relative in reversed(changed):
                target = destination / relative
                if previous[relative] is None:
                    target.unlink(missing_ok=True)
                else:
                    target.write_bytes(previous[relative])
            raise
    check_outputs(root)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT, help="Raíz del proyecto; por defecto se deduce desde este archivo")
    parser.add_argument("--verify", action="store_true", help="Comprobar huellas EDA existentes sin regenerar archivos")
    args = parser.parse_args()
    try:
        if args.verify:
            manifest = check_outputs(args.root)
            print(f"EDA verificado: {len(manifest['outputs'])} salidas y {len(manifest['inputs'])} entradas íntegras.")
        else:
            metrics = run_eda(args.root)
            print(f"EDA completo: {metrics['catalogo']['peliculas']:,} películas, {metrics['movielens']['valoraciones']:,} ratings.")
            print(f"Informe: {args.root.resolve() / 'reports/eda/eda_report.md'}")
            print("Los CSV procesados se conservaron sin cambios.")
        return 0
    except (ValueError, OSError, KeyError, TypeError, pd.errors.ParserError) as exc:
        print(f"ERROR EDA: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
