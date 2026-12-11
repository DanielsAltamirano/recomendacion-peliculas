"""Estadística probabilística descriptiva e inferencial del conjunto de entrenamiento.

El módulo no recibe datos de validación o prueba, no escribe archivos y no altera
las entradas. Las inferencias describen la cohorte histórica seleccionada; no
demuestran causalidad, representatividad poblacional ni rendimiento predictivo.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
MONTE_CARLO_SAMPLES = 499
BINOMIAL_TRIALS = 10
POISSON_START = "2000-01"
POISSON_END = "2016-12"


def _json_native(value):
    if isinstance(value, dict):
        return {str(k): _json_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_native(v) for v in value]
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _genres(value) -> tuple[str, ...]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("genres debe contener listas o arrays JSON válidos") from exc
    if not isinstance(value, (list, tuple)) or any(not isinstance(g, str) or not g.strip() for g in value):
        raise ValueError("Cada género debe ser un nombre no vacío")
    if len(set(value)) != len(value):
        raise ValueError("No se admiten géneros repetidos dentro de una película")
    return tuple(value)


def _describe(values) -> dict:
    x = pd.Series(values).dropna().to_numpy(dtype=float)
    if len(x) and not np.isfinite(x).all():
        raise ValueError("No se admiten valores numéricos infinitos")
    if not len(x):
        return {"n": 0, "mean": None, "median": None, "std_sample": None, "min": None,
                "q25": None, "q75": None, "max": None}
    return _json_native({"n": len(x), "mean": np.mean(x), "median": np.median(x),
                         "std_sample": np.std(x, ddof=1) if len(x) > 1 else None,
                         "min": np.min(x), "q25": np.quantile(x, .25),
                         "q75": np.quantile(x, .75), "max": np.max(x)})


def holm_adjust(p_values: list[float]) -> list[float]:
    """Ajuste Holm de una familia de contrastes, conservando el orden original."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Los valores p deben ser finitos y estar entre cero y uno")
    order = np.argsort(p, kind="stable")
    sorted_adjusted = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    result = np.empty_like(p)
    result[order] = sorted_adjusted
    return result.tolist()


def fit_normal(values: np.ndarray, *, seed: int) -> dict:
    """KS paramétrico con reajuste de media y desviación en cada simulación."""
    x = np.asarray(values, dtype=float)
    counts, edges = np.histogram(x, bins=np.linspace(0, 10, 21))
    result = {
        "variable": "vote_average", "n": len(x), "status": "not_estimable",
        "mean": float(np.mean(x)) if len(x) else None, "sigma": None,
        "fitting": "Media y desviación muestral ddof=1, según goodness_of_fit para Normal",
        "histogram": {"counts": counts.tolist(), "edges": edges.tolist()},
        "grid": {"x": [], "pdf": []}, "goodness_of_fit": None,
        "limitations": [
            "La nota TMDB está acotada entre 0 y 10 y redondeada; una Normal continua es una aproximación candidata.",
            "La prueba puede detectar el redondeo y pequeñas desviaciones con muestras grandes; no prueba normalidad cuando no rechaza.",
            "El ajuste usa promedios por película del entrenamiento, no ratings individuales ni observaciones independientes de todos los espectadores."
        ],
    }
    if len(x) < 3 or np.std(x, ddof=1) <= 0:
        result["reason"] = "Se requieren al menos tres notas y variación positiva."
        return result
    test = stats.goodness_of_fit(stats.norm, x, statistic="ks", n_mc_samples=MONTE_CARLO_SAMPLES,
                                 rng=np.random.default_rng(seed))
    mu, sigma = float(test.fit_result.params.loc), float(test.fit_result.params.scale)
    grid = np.linspace(0, 10, 201)
    result.update({"status": "estimated", "mean": mu, "sigma": sigma,
                   "grid": {"x": grid.tolist(), "pdf": stats.norm.pdf(grid, loc=mu, scale=sigma).tolist()},
                   "probability_outside_rating_scale": float(stats.norm.cdf(0, loc=mu, scale=sigma) + stats.norm.sf(10, loc=mu, scale=sigma)),
                   "goodness_of_fit": {"method": "KS con bootstrap paramétrico y reajuste de parámetros",
                                       "statistic": float(test.statistic), "p_value": float(test.pvalue),
                                       "resamples": MONTE_CARLO_SAMPLES, "minimum_p_value": 1 / (MONTE_CARLO_SAMPLES + 1),
                                       "seed": seed, "alpha": ALPHA, "reject_at_alpha": bool(test.pvalue < ALPHA)}})
    return result


def fit_binomial(target: np.ndarray) -> dict:
    """Escenario hipotético de diez selecciones independientes con reemplazo."""
    target = np.asarray(target, dtype=int)
    n, successes = len(target), int(target.sum())
    if not n:
        raise ValueError("Se requiere al menos una observación para estimar la prevalencia")
    p = successes / n
    interval = stats.binomtest(successes, n).proportion_ci(confidence_level=.95, method="wilson")
    k = np.arange(BINOMIAL_TRIALS + 1)
    return {
        "variable": "Número de películas con nota alta en diez selecciones independientes hipotéticas",
        "n_training": n, "successes_training": successes, "trials": BINOMIAL_TRIALS,
        "p": p, "p_wilson_95": [float(interval.low), float(interval.high)],
        "expected_successes": BINOMIAL_TRIALS * p, "variance": BINOMIAL_TRIALS * p * (1 - p),
        "pmf": {"k": k.tolist(), "probability": stats.binom.pmf(k, BINOMIAL_TRIALS, p).tolist()},
        "probability_at_least_one": float(stats.binom.sf(0, BINOMIAL_TRIALS, p)),
        "probability_at_least_five": float(stats.binom.sf(4, BINOMIAL_TRIALS, p)),
        "interpretation": "Escenario Binomial(10,p) con p estimada en entrenamiento. No es un ajuste a listas Top-K ni una evaluación del recomendador.",
        "limitations": [
            "El escenario supone selecciones independientes con reemplazo y probabilidad común; una lista personalizada sin reemplazo no satisface automáticamente esas condiciones.",
            "El intervalo Wilson expresa incertidumbre binomial bajo un supuesto de muestreo; la cohorte histórica no garantiza representatividad de películas futuras."
        ],
    }


def fit_poisson(release_dates: pd.Series, *, seed: int) -> dict:
    """Conteos mensuales de entrenamiento, con exposición por días del calendario."""
    parsed = pd.to_datetime(release_dates, format="%Y-%m-%d", errors="raise")
    periods = pd.period_range(POISSON_START, POISSON_END, freq="M")
    observed = parsed.dropna().dt.to_period("M").value_counts().reindex(periods, fill_value=0).astype(int)
    counts = observed.to_numpy(dtype=float)
    days = periods.days_in_month.to_numpy(dtype=float)
    rate = float(counts.sum() / days.sum())
    expected = rate * days
    mean = float(counts.mean())
    variance = float(counts.var(ddof=1))
    month_rows = [{"month": str(period), "days": int(day), "observed": int(value), "expected": float(exp)}
                  for period, day, value, exp in zip(periods, days, counts, expected)]
    max_k = int(stats.poisson.ppf(.999, mean)) if mean else 0
    k = np.arange(max_k + 1)
    result = {
        "variable": "Estrenos mensuales representados en el subconjunto de entrenamiento",
        "period_start": POISSON_START, "period_end": POISSON_END, "months": len(periods),
        "observed_movies_in_window": int(counts.sum()), "training_movies_outside_window_or_missing_date": int(len(parsed) - counts.sum()),
        "missing_dates": int(parsed.isna().sum()), "zero_months": int(np.count_nonzero(counts == 0)),
        "mean_per_month": mean, "variance_sample": variance, "variance_to_mean": variance / mean if mean else None,
        "rate_per_day": rate, "month_series": month_rows,
        "reference_pmf": {"interpretation": "Mes de duración media: Poisson(lambda media mensual)",
                          "lambda": mean, "k": k.tolist(), "probability": stats.poisson.pmf(k, mean).tolist(),
                          "tail_probability_above_max_k": float(stats.poisson.sf(max_k, mean))},
        "status": "estimated" if counts.sum() else "zero_counts",
        "goodness_of_fit": None,
        "limitations": [
            "Solo se cuentan películas del entrenamiento y de la cohorte seleccionada. No es producción mundial ni demanda de usuarios.",
            "Se incluyen los 204 meses de 2000–2016, incluso meses con cero observaciones. No se incluye el año parcial 2017.",
            "La tasa constante por día corrige la duración de los meses, pero no tendencias, estacionalidad, dependencia o selección del catálogo.",
            "La simulación contrasta una Poisson con tasa constante; sirve como diagnóstico exploratorio y no como pronóstico."
        ],
    }
    if not counts.sum():
        return result
    pearson = float(np.sum((counts - expected) ** 2 / expected))
    simulations = np.random.default_rng(seed).poisson(expected, size=(MONTE_CARLO_SAMPLES, len(periods)))
    fitted_rates = simulations.sum(axis=1) / days.sum()
    fitted_means = fitted_rates[:, None] * days
    simulation_stat = np.divide((simulations - fitted_means) ** 2, fitted_means,
                                 out=np.zeros_like(fitted_means), where=fitted_means > 0).sum(axis=1)
    p_value = (1 + int(np.count_nonzero(simulation_stat >= pearson))) / (MONTE_CARLO_SAMPLES + 1)
    result["goodness_of_fit"] = {
        "method": "Pearson con bootstrap paramétrico Poisson y tasa diaria reajustada en cada réplica",
        "statistic": pearson, "dispersion_statistic_over_df": pearson / (len(periods) - 1),
        "nominal_df": len(periods) - 1, "p_value": p_value, "resamples": MONTE_CARLO_SAMPLES,
        "minimum_p_value": 1 / (MONTE_CARLO_SAMPLES + 1), "seed": seed,
        "alpha": ALPHA, "reject_at_alpha": p_value < ALPHA,
    }
    return result


def welch_action_drama(ratings: np.ndarray, genres: list[tuple[str, ...]]) -> dict:
    mask_action = np.array(["Action" in g and "Drama" not in g for g in genres])
    mask_drama = np.array(["Drama" in g and "Action" not in g for g in genres])
    x, y = np.asarray(ratings)[mask_action], np.asarray(ratings)[mask_drama]
    result = {
        "hypothesis_null": "Igualdad de medias TMDB entre Action sin Drama y Drama sin Action",
        "alternative": "two-sided", "group_a": "Contiene Action y no Drama",
        "group_b": "Contiene Drama y no Action", "group_a_summary": _describe(x), "group_b_summary": _describe(y),
        "overlapping_movies_excluded": sum("Action" in g and "Drama" in g for g in genres),
        "other_movies_excluded": sum("Action" not in g and "Drama" not in g for g in genres),
        "status": "not_estimable", "mean_difference_a_minus_b": None,
        "mean_difference_ci95": None, "statistic_t": None, "degrees_of_freedom": None,
        "p_value": None, "hedges_g_descriptive": None, "alpha": ALPHA,
        "reject_at_alpha": None, "multiplicity": "Contraste principal único predefinido; familia distinta de las pruebas por género",
        "limitations": [
            "Las películas de ambos géneros se excluyen para que los grupos no se solapen; pueden conservar otros géneros.",
            "Welch no exige varianzas iguales. La selección de la cohorte y posibles dependencias entre obras limitan una inferencia poblacional.",
            "Una diferencia observada no prueba un efecto causal del género sobre la calificación."
        ],
    }
    if min(len(x), len(y)) < 2:
        result["reason"] = "Se requieren al menos dos observaciones por grupo."
        return result
    if x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y) <= 0:
        result["reason"] = "No hay variación suficiente para estimar el error estándar."
        return result
    test = stats.ttest_ind(x, y, equal_var=False, alternative="two-sided")
    ci = test.confidence_interval(confidence_level=.95)
    difference = float(x.mean() - y.mean())
    pooled_sd = math.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    correction = 1 - 3 / (4 * (len(x) + len(y)) - 9)
    result.update({"status": "estimated", "mean_difference_a_minus_b": difference,
                   "mean_difference_ci95": [float(ci.low), float(ci.high)],
                   "statistic_t": float(test.statistic), "degrees_of_freedom": float(test.df),
                   "p_value": float(test.pvalue), "reject_at_alpha": bool(test.pvalue < ALPHA),
                   "hedges_g_descriptive": correction * difference / pooled_sd if pooled_sd else None})
    return result


def conditional_genre_analysis(target: np.ndarray, genres: list[tuple[str, ...]]) -> tuple[list[dict], list[dict]]:
    labels = sorted({g for names in genres for g in names})
    target = np.asarray(target, dtype=int)
    conditional, tests = [], []
    for genre in labels:
        present = np.array([genre in row for row in genres])
        n, high = int(present.sum()), int(target[present].sum())
        low, absent_high = n - high, int(target[~present].sum())
        absent_low = int((~present).sum()) - absent_high
        posterior_a, posterior_b = high + 1, low + 1
        ci = stats.beta.ppf([.025, .975], posterior_a, posterior_b)
        conditional.append({"genre": genre, "n": n, "high_rating": high, "other_rating": low,
                            "frequency": high / n, "beta_prior": [1, 1],
                            "beta_posterior": [posterior_a, posterior_b],
                            "posterior_mean": posterior_a / (n + 2),
                            "credible_interval_95": [float(ci[0]), float(ci[1])],
                            "sample_share": n / len(target)})
        table = np.array([[high, low], [absent_high, absent_low]], dtype=int)
        row = {"genre": genre, "table": table.tolist(),
               "row_labels": ["genre_present", "genre_absent"], "column_labels": ["high_rating", "other_rating"],
               "n": len(target), "method": "not_estimable", "statistic": None,
               "p_value": None, "p_value_holm": None, "reject_after_holm": None,
               "expected_counts": None, "minimum_expected": None, "cramers_v": None,
               "interpretation": "Asociación entre pertenencia al género y nota alta; no causalidad"}
        if (table.sum(axis=0) == 0).any() or (table.sum(axis=1) == 0).any():
            row["reason"] = "Al menos una fila o columna tiene total cero."
            tests.append(row)
            continue
        expected = stats.contingency.expected_freq(table)
        pearson = float(np.sum((table - expected) ** 2 / expected))
        row.update({"expected_counts": expected.tolist(), "minimum_expected": float(expected.min()),
                    "cramers_v": math.sqrt(pearson / len(target))})
        if expected.min() >= 5 and table.min() >= 5:
            test = stats.chi2_contingency(table, correction=False)
            row.update(method="pearson_chi_square", statistic=float(test.statistic), p_value=float(test.pvalue), degrees_of_freedom=int(test.dof))
        else:
            test = stats.fisher_exact(table, alternative="two-sided")
            # Odds ratios infinitas no se serializan como Infinity; el conteo completo queda disponible.
            row.update(method="fisher_exact", statistic=None if not math.isfinite(float(test.statistic)) else float(test.statistic),
                       statistic_name="odds_ratio", odds_ratio_infinite=math.isinf(float(test.statistic)), p_value=float(test.pvalue))
        tests.append(row)
    estimable = [row for row in tests if row["p_value"] is not None]
    adjusted = holm_adjust([row["p_value"] for row in estimable])
    for row, p in zip(estimable, adjusted):
        row.update(p_value_holm=p, reject_after_holm=p < ALPHA, holm_family_size=len(estimable))
    return conditional, tests


def analyze_statistics(train: pd.DataFrame, *, threshold: float = 7.0, seed: int = 42) -> dict:
    """Devuelve estadísticas JSON compatibles con informes y un consumidor API.

    Se requiere una fila por película, con vote_average, genres y release_date.
    La selección de cohorte y la partición se realizan antes de llamar a esta
    función. Si existe is_high_rating, se verifica contra el umbral declarado.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 10:
        raise ValueError("threshold debe ser un número finito entre 0 y 10")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed debe ser un entero no negativo")
    if not isinstance(train, pd.DataFrame) or train.empty:
        raise ValueError("El entrenamiento debe ser un DataFrame no vacío")
    missing = {"vote_average", "genres", "release_date"} - set(train.columns)
    if missing:
        raise ValueError(f"Faltan columnas de entrenamiento: {sorted(missing)}")
    if "id" in train and (train["id"].isna().any() or train["id"].duplicated().any()):
        raise ValueError("El entrenamiento debe tener identificadores únicos no nulos")
    ratings = pd.to_numeric(train["vote_average"], errors="raise").to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(ratings).all() or ((ratings < 0) | (ratings > 10)).any():
        raise ValueError("Las notas de entrenamiento deben ser conocidas, finitas y estar entre 0 y 10")
    target = (ratings >= threshold).astype(int)
    if "is_high_rating" in train:
        supplied = pd.to_numeric(train["is_high_rating"], errors="raise").to_numpy(dtype=float, na_value=np.nan)
        if not np.array_equal(supplied, target):
            raise ValueError("is_high_rating no coincide con vote_average y threshold")
    genres = [_genres(value) for value in train["genres"]]
    conditional, genre_tests = conditional_genre_analysis(target, genres)
    descriptives = {field: _describe(train[field]) for field in ["vote_average", "runtime", "popularity", "budget", "revenue", "release_year"] if field in train}
    result = {
        "sample": {"scope": "training_only", "movies": len(train), "high_rating_threshold": float(threshold),
                   "high_rating": int(target.sum()), "other_rating": int(len(target) - target.sum()),
                   "high_rating_frequency": float(target.mean()), "movies_without_genres": sum(not g for g in genres),
                   "distinct_genres": len(conditional)},
        "descriptives": descriptives, "normal": fit_normal(ratings, seed=seed), "binomial": fit_binomial(target),
        "poisson": fit_poisson(train["release_date"], seed=seed + 1),
        "welch_test": welch_action_drama(ratings, genres), "genre_tests": genre_tests,
        "conditional_probabilities": conditional,
        "methodology": {
            "alpha": ALPHA, "seed": seed, "bootstrap_resamples": MONTE_CARLO_SAMPLES,
            "multiple_testing": "Holm sobre todos los contrastes por género estimables; admite dependencia entre pruebas",
            "genre_overlap": "Cada película cuenta una vez por género; los grupos de géneros se solapan y sus probabilidades no se suman",
            "conditional_probability": "P(nota alta | pertenece al género), frecuencia empírica y posterior Beta(1+altas,1+otras)",
            "credible_interval": "Intervalo creíble marginal del 95% bajo prior Beta(1,1), no intervalo simultáneo ni garantía de calibración individual",
            "population": "Cohorte seleccionada del snapshot histórico y solo entrenamiento, no población aleatoria de películas futuras",
            "test_meaning": "Los valores p no son la probabilidad de que la hipótesis nula sea cierta ni la probabilidad de éxito de una película",
            "references": [
                "https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.goodness_of_fit.html",
                "https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.ttest_ind.html",
                "https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.chi2_contingency.html",
                "https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.fisher_exact.html",
                "https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.binom.html",
                "https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.poisson.html",
                "https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.beta.html",
                "https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html",
                "https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html"
            ],
        },
    }
    result = _json_native(result)
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result
