#!/usr/bin/env python3
"""Modelo de alta calificación TMDB: entrenamiento, evaluación e inferencia JSON.

Desde cualquier directorio:
  python /ruta/proyecto/backend/probabilistic_model.py --root /ruta/proyecto --train
  python /ruta/proyecto/backend/probabilistic_model.py --root /ruta/proyecto --verify
  python /ruta/proyecto/backend/probabilistic_model.py --root /ruta/proyecto --predict-file /ruta/entrada.json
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
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

if __package__:
    from .etl_eda import load_clean_movies
else:
    from etl_eda import load_clean_movies

ROOT = Path(__file__).resolve().parents[1]
MODEL_SCHEMA_VERSION = 1
NUMERIC_FEATURES = ("runtime", "popularity", "budget")
FEATURE_COLUMNS = ("genres", *NUMERIC_FEATURES)
CONFIG_PATH = "config/probabilistic_model.json"
MODEL_PATH = "models/probabilistic/model.json"
MANIFEST_PATH = "models/probabilistic/manifest.json"
REPORT_PATH = "reports/probabilistic"
ALIASES = {"sci-fi": "Science Fiction", "sci fi": "Science Fiction", "scifi": "Science Fiction",
           "accion": "Action", "acción": "Action", "comedia": "Comedy", "ciencia ficcion": "Science Fiction",
           "ciencia ficción": "Science Fiction", "animacion": "Animation", "animación": "Animation"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def strict_native(value):
    if isinstance(value, dict):
        return {str(k): strict_native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [strict_native(x) for x in value]
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(strict_native(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def read_json(path: Path):
    def reject_nonfinite(text):
        raise ValueError(f"Constante no finita en JSON: {text}")
    return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=reject_nonfinite)


def load_config(root: Path = ROOT) -> dict:
    config = read_json(Path(root) / CONFIG_PATH)
    if config.get("model_version") != "1.0.0" or config.get("calibration_method") != "sigmoid":
        raise ValueError("Versión de configuración o calibración no compatible")
    numeric = ["high_rating_threshold", "minimum_votes", "training_fraction", "calibration_fraction", "test_fraction",
               "random_seed", "numeric_bins", "laplace_alpha", "decision_threshold", "bootstrap_repetitions"]
    for name in numeric:
        x = config.get(name)
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError(f"Valor numérico inválido en configuración: {name}")
    if not 0 < config["high_rating_threshold"] <= 10 or config["minimum_votes"] < 1:
        raise ValueError("Umbral de calificación o votos fuera de rango")
    for name in ["minimum_votes", "random_seed", "numeric_bins", "bootstrap_repetitions"]:
        if not isinstance(config[name], int) or config[name] < 0:
            raise ValueError(f"Se requiere entero no negativo: {name}")
    if not 2 <= config["numeric_bins"] <= 20 or config["laplace_alpha"] <= 0:
        raise ValueError("Número de intervalos o suavizado inválido")
    fractions = [config[x] for x in ["training_fraction", "calibration_fraction", "test_fraction"]]
    if any(x <= 0 or x >= 1 for x in fractions) or not math.isclose(sum(fractions), 1.0):
        raise ValueError("Las tres fracciones deben estar entre cero y uno y sumar uno")
    if not 0 < config["decision_threshold"] < 1 or config["bootstrap_repetitions"] < 99:
        raise ValueError("Umbral de decisión o réplicas bootstrap inválidos")
    date.fromisoformat(config["snapshot_date"])
    return config


def input_fingerprints(root: Path) -> dict:
    manifest = read_json(root / "reports/etl/etl_manifest.json")
    if manifest.get("contract_version") != "2.0.0":
        raise ValueError("Se requiere el contrato de datos 2.0.0")
    result = {}
    for rel in ["data/processed/movies_clean.csv", "data/processed/schema.json"]:
        path = root / rel
        actual = {"sha256": digest(path), "bytes": path.stat().st_size}
        expected = manifest.get("outputs", {}).get(rel, {})
        if any(actual[k] != expected.get(k) for k in actual):
            raise ValueError(f"La entrada no coincide con el manifiesto ETL: {rel}")
        result[rel] = actual
    schema = read_json(root / "data/processed/schema.json")
    if schema.get("source") != {"dataset": "rounakbanik/the-movies-dataset", "version": 7}:
        raise ValueError("Edición de los datos distinta de la esperada")
    return result


def select_cohort(movies: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict]:
    if movies["id"].isna().any() or not movies["id"].is_unique:
        raise ValueError("El catálogo debe contener IDs TMDB únicos")
    # Reglas ordenadas para que los motivos de exclusión sean mutuamente excluyentes.
    reasons = pd.Series("included", index=movies.index, dtype="string")
    for reason, mask in [
        ("insufficient_votes", ~movies["vote_count"].ge(config["minimum_votes"]).fillna(False)),
        ("missing_rating", movies["vote_average"].isna()),
        ("missing_release_date", movies["release_date"].isna()),
        ("release_after_snapshot", movies["release_date"].gt(config["snapshot_date"]).fillna(False))]:
        reasons.loc[reasons.eq("included") & mask] = reason
    cohort = movies.loc[reasons.eq("included")].copy().sort_values("id", kind="mergesort").reset_index(drop=True)
    cohort["is_high_rating"] = cohort["vote_average"].ge(config["high_rating_threshold"]).astype("int64")
    counts = cohort["is_high_rating"].value_counts()
    if set(counts.index) != {0, 1} or counts.min() < 20:
        raise ValueError("La cohorte necesita al menos 20 películas en cada clase para separar los conjuntos")
    audit = {"catalogue_rows": len(movies), "eligible_rows": len(cohort),
             "eligible_catalogue_fraction": len(cohort) / len(movies),
             "excluded_by_first_reason": {k: int((reasons == k).sum()) for k in ["insufficient_votes", "missing_rating", "missing_release_date", "release_after_snapshot"]},
             "positive_rows": int(cohort["is_high_rating"].sum()),
             "target_definition": f"vote_average >= {config['high_rating_threshold']:g}",
             "cohort_definition": f"vote_count >= {config['minimum_votes']}; release_date presente y <= {config['snapshot_date']}",
             "zero_rating_with_positive_votes": int(cohort["vote_average"].eq(0).sum())}
    return cohort, audit


def split_cohort(cohort: pd.DataFrame, config: dict) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    from sklearn.model_selection import train_test_split
    cohort = cohort.sort_values("id", kind="mergesort").reset_index(drop=True)
    held_fraction = config["calibration_fraction"] + config["test_fraction"]
    train, remaining = train_test_split(cohort, test_size=held_fraction,
                                        random_state=config["random_seed"], stratify=cohort["is_high_rating"])
    calibration, test = train_test_split(remaining,
        test_size=config["test_fraction"] / (config["calibration_fraction"] + config["test_fraction"]),
        random_state=config["random_seed"], stratify=remaining["is_high_rating"])
    splits = {k: v.sort_values("id").reset_index(drop=True) for k, v in [("train", train), ("calibration", calibration), ("test", test)]}
    assignment = pd.concat([frame[["id", "is_high_rating"]].assign(split=name) for name, frame in splits.items()])
    if not assignment["id"].is_unique or set(assignment["id"]) != set(cohort["id"]):
        raise AssertionError("Particiones superpuestas o incompletas")
    return splits, assignment.rename(columns={"id": "tmdb_id"}).sort_values("tmdb_id").reset_index(drop=True)


def genre_list(value) -> list[str]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list) or any(not isinstance(x, str) or not x.strip() for x in value):
        raise ValueError("genres debe ser un array de nombres de género")
    return sorted(set(value))


class FeatureEncoder:
    """Categorías de género y cuantiles numéricos aprendidos solo de entrenamiento."""
    def __init__(self, specification: dict):
        self.specification = specification
        self.genres = specification["genres"]
        self.features = specification["feature_names"]
        self.category_counts = specification["category_counts"]

    @classmethod
    def fit(cls, frame: pd.DataFrame, n_bins: int = 5):
        genres = sorted({g for value in frame["genres"] for g in genre_list(value)})
        numeric = {}
        for name in NUMERIC_FEATURES:
            values = frame[name].dropna().to_numpy(dtype=float)
            if len(values) and not np.isfinite(values).all():
                raise ValueError(f"Valor numérico no finito: {name}")
            edges = np.unique(np.quantile(values, np.arange(1, n_bins) / n_bins)).tolist() if len(values) else []
            numeric[name] = {"edges": edges, "minimum": float(values.min()) if len(values) else None,
                             "maximum": float(values.max()) if len(values) else None,
                             "missing_training_rows": int(frame[name].isna().sum())}
        return cls({"genres": genres, "numeric": numeric,
                    "feature_names": [f"genre:{g}" for g in genres] + list(NUMERIC_FEATURES),
                    "category_counts": [2] * len(genres) + [len(numeric[x]["edges"]) + 2 for x in NUMERIC_FEATURES],
                    "numeric_missing_category": 0, "numeric_bin_rule": "searchsorted(edges, value, side='right') + 1"})

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        encoded = np.zeros((len(frame), len(self.features)), dtype=np.int64)
        lookup = {name: index for index, name in enumerate(self.genres)}
        for row, value in enumerate(frame["genres"]):
            for genre in genre_list(value):
                if genre not in lookup:
                    raise ValueError(f"Género no conocido por el modelo: {genre}")
                encoded[row, lookup[genre]] = 1
        for index, name in enumerate(NUMERIC_FEATURES, start=len(self.genres)):
            values = pd.to_numeric(frame[name], errors="raise").to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(values).any():
                raise ValueError(f"Valor no finito: {name}")
            present = ~np.isnan(values)
            encoded[present, index] = np.searchsorted(self.specification["numeric"][name]["edges"], values[present], side="right") + 1
        return encoded


def raw_probabilities(encoded: np.ndarray, artifact: dict) -> np.ndarray:
    if encoded.ndim != 2 or encoded.shape[1] != len(artifact["encoder"]["feature_names"]):
        raise ValueError("Dimensión de características incompatible")
    joint = np.tile(np.array(artifact["naive_bayes"]["class_log_prior"], dtype=float), (len(encoded), 1))
    for index, values in enumerate(artifact["naive_bayes"]["feature_log_probability"]):
        table = np.array(values, dtype=float)
        category = encoded[:, index]
        if (category < 0).any() or (category >= table.shape[1]).any():
            raise ValueError("Categoría fuera de rango")
        joint += table[:, category].T
    return np.exp(joint[:, 1] - logsumexp(joint, axis=1))


def calibrated_probabilities(encoded: np.ndarray, artifact: dict) -> np.ndarray:
    raw = raw_probabilities(encoded, artifact)
    cal = artifact["calibration"]
    return expit(-(cal["a"] * raw + cal["b"]))


def validate_artifact(artifact: dict) -> None:
    if artifact.get("schema_version") != MODEL_SCHEMA_VERSION or artifact.get("algorithm") != "CategoricalNB":
        raise ValueError("Artefacto probabilístico incompatible")
    nb, enc, cal = artifact["naive_bayes"], artifact["encoder"], artifact["calibration"]
    if nb.get("classes") != [0, 1] or cal.get("input") != "raw_positive_probability":
        raise ValueError("Orden de clases o calibración incompatible")
    if len(set(enc["genres"])) != len(enc["genres"]) or len(enc["genres"]) > 100:
        raise ValueError("Vocabulario de géneros inválido")
    names = [f"genre:{g}" for g in enc["genres"]] + list(NUMERIC_FEATURES)
    if enc["feature_names"] != names or len(nb["feature_log_probability"]) != len(names):
        raise ValueError("Características del artefacto desalineadas")
    expected_counts = [2] * len(enc["genres"])
    for name in NUMERIC_FEATURES:
        s = enc["numeric"][name]
        edges = np.asarray(s["edges"], dtype=float)
        if edges.ndim != 1 or not np.isfinite(edges).all() or not (np.diff(edges) > 0).all():
            raise ValueError("Bordes numéricos inválidos")
        endpoints = [s["minimum"], s["maximum"]]
        if any(v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)) for v in endpoints):
            raise ValueError("Intervalo de entrenamiento inválido")
        if (endpoints[0] is None) != (endpoints[1] is None) or (endpoints[0] is not None and endpoints[0] > endpoints[1]):
            raise ValueError("Extremos de entrenamiento incoherentes")
        expected_counts.append(len(edges) + 2)
    if enc["category_counts"] != expected_counts:
        raise ValueError("Número de categorías incoherente")
    prior = np.asarray(nb["class_log_prior"], dtype=float)
    if prior.shape != (2,) or not np.isfinite(prior).all() or not np.isclose(np.exp(prior).sum(), 1):
        raise ValueError("Prior inválido")
    for table, count in zip(nb["feature_log_probability"], expected_counts):
        table = np.asarray(table, dtype=float)
        if table.shape != (2, count) or not np.isfinite(table).all() or not np.allclose(np.exp(table).sum(axis=1), 1):
            raise ValueError("Probabilidades categóricas inválidas")
    if not all(not isinstance(cal[k], bool) and isinstance(cal[k], (int, float)) and math.isfinite(cal[k]) for k in ["a", "b"]):
        raise ValueError("Parámetros de calibración inválidos")


def fit_model(train: pd.DataFrame, calibration: pd.DataFrame, config: dict) -> tuple[dict, dict]:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator
    from sklearn.naive_bayes import CategoricalNB
    if set(train["id"]) & set(calibration["id"]):
        raise ValueError("Entrenamiento y calibración deben ser disjuntos")
    encoder = FeatureEncoder.fit(train[list(FEATURE_COLUMNS)], n_bins=config["numeric_bins"])
    x_train, x_cal = encoder.transform(train), encoder.transform(calibration)
    y_train, y_cal = train["is_high_rating"].to_numpy(), calibration["is_high_rating"].to_numpy()
    estimator = CategoricalNB(alpha=config["laplace_alpha"], min_categories=encoder.category_counts)
    estimator.fit(x_train, y_train)
    calibrated = CalibratedClassifierCV(FrozenEstimator(estimator), method="sigmoid", n_jobs=1)
    calibrated.fit(x_cal, y_cal)
    fitted_sigmoid = calibrated.calibrated_classifiers_[0].calibrators[0]
    artifact = strict_native({"schema_version": MODEL_SCHEMA_VERSION, "algorithm": "CategoricalNB", "model_version": config["model_version"],
        "config": config, "encoder": encoder.specification,
        "naive_bayes": {"classes": estimator.classes_, "class_log_prior": estimator.class_log_prior_,
                        "feature_log_probability": estimator.feature_log_prob_, "class_count": estimator.class_count_},
        "calibration": {"method": "sigmoid", "input": "raw_positive_probability",
                        "a": float(fitted_sigmoid.a_), "b": float(fitted_sigmoid.b_)},
        "training_prevalence": float(y_train.mean()), "training_rows": len(train), "calibration_rows": len(calibration),
        "interpretation": "Probabilidad de nota TMDB >= umbral en la cohorte histórica; asociación contemporánea, no pronóstico previo al estreno ni recomendación personal."})
    validate_artifact(artifact)
    # Los atributos del exportador dependen de sklearn 1.8; exigir paridad antes de publicar el JSON.
    parity = {}
    for name, x in [("train", x_train), ("calibration", x_cal)]:
        error_raw = float(np.max(np.abs(raw_probabilities(x, artifact) - estimator.predict_proba(x)[:, 1])))
        error_cal = float(np.max(np.abs(calibrated_probabilities(x, artifact) - calibrated.predict_proba(x)[:, 1])))
        if max(error_raw, error_cal) > 1e-12:
            raise AssertionError("La exportación JSON no reproduce al estimador de sklearn")
        parity[name] = {"max_abs_error_raw": error_raw, "max_abs_error_calibrated": error_cal}
    return artifact, {"estimator": estimator, "calibrated": calibrated, "encoder": encoder, "parity": parity}


def classification_metrics(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss
    from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score
    predicted = (probability >= threshold).astype(int)
    return strict_native({"rows": len(y), "positive_rows": int(y.sum()), "decision_threshold": threshold,
        "accuracy": accuracy_score(y, predicted), "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0), "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0), "roc_auc": roc_auc_score(y, probability),
        "average_precision": average_precision_score(y, probability), "brier": brier_score_loss(y, probability),
        "log_loss": log_loss(y, probability, labels=[0, 1]), "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]),
        "confusion_labels": [0, 1], "zero_division_precision_policy": 0})


def reliability_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    rows = []
    index = np.minimum((p * bins).astype(int), bins - 1)
    for b in range(bins):
        selected = index == b
        n = int(selected.sum())
        positives = int(y[selected].sum())
        frequency = positives / n if n else None
        lo = hi = None
        if n:
            z = 1.959963984540054
            center = (frequency + z * z / (2 * n)) / (1 + z * z / n)
            half = z * math.sqrt(frequency * (1 - frequency) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            lo, hi = center - half, center + half
        rows.append({"bin": b, "lower": b / bins, "upper": (b + 1) / bins, "n": n,
                     "mean_probability": float(p[selected].mean()) if n else None,
                     "observed_fraction": frequency, "observed_wilson95": [lo, hi]})
    return rows


def evaluate_test(test: pd.DataFrame, artifact: dict, fitted: dict) -> tuple[dict, pd.DataFrame]:
    from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
    config = artifact["config"]
    x = fitted["encoder"].transform(test)
    y = test["is_high_rating"].to_numpy(dtype=int)
    raw = raw_probabilities(x, artifact)
    calibrated = calibrated_probabilities(x, artifact)
    error = float(np.max(np.abs(calibrated - fitted["calibrated"].predict_proba(x)[:, 1])))
    if error > 1e-12:
        raise AssertionError("Inferencia JSON diferente de sklearn sobre los datos de prueba")
    scores = {"baseline_prior": np.full(len(test), artifact["training_prevalence"]),
              "naive_bayes_raw": raw, "naive_bayes_calibrated": calibrated}
    evaluations = {name: classification_metrics(y, p, config["decision_threshold"]) for name, p in scores.items()}
    reliability = {name: reliability_table(y, p) for name, p in scores.items()}
    curves = {}
    for name, p in scores.items():
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        curves[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "precision": precision.tolist(), "recall": recall.tolist()}
    # Bootstrap estratificado de las filas de prueba: comparación pareada, sin reajustar modelos.
    rng = np.random.default_rng(config["random_seed"] + 17)
    negative, positive = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    auc, brier_gain = [], []
    row_gain = (scores["baseline_prior"] - y) ** 2 - (calibrated - y) ** 2
    for _ in range(config["bootstrap_repetitions"]):
        sample = np.r_[rng.choice(negative, len(negative), replace=True), rng.choice(positive, len(positive), replace=True)]
        auc.append(roc_auc_score(y[sample], calibrated[sample]))
        brier_gain.append(row_gain[sample].mean())
    uncertainty = {"method": "bootstrap percentil estratificado por clase; condicionado a las cantidades de clases observadas",
        "repetitions": config["bootstrap_repetitions"], "roc_auc_ci95": np.quantile(auc, [.025, .975]).tolist(),
        "brier_gain_vs_prior": float(row_gain.mean()), "brier_gain_vs_prior_ci95": np.quantile(brier_gain, [.025, .975]).tolist()}
    predictions = test[["id", "is_high_rating"]].rename(columns={"id": "tmdb_id"}).copy()
    for name, p in scores.items():
        predictions[name] = p
    predictions["predicted_high_rating"] = (calibrated >= config["decision_threshold"]).astype(int)
    return {"models": evaluations, "reliability": reliability, "curves": curves,
            "uncertainty": uncertainty, "export_parity_test_max_abs_error": error}, predictions


def _publish(root: Path, stage: Path, names: list[str]) -> None:
    old, changed = {}, []
    for rel in names:
        target = root / rel
        if any(p.is_symlink() for p in [target, *target.parents] if p.is_relative_to(root)):
            raise ValueError(f"La salida no puede atravesar enlaces: {rel}")
        if target.exists() and not target.is_file():
            raise ValueError(f"Se esperaba un archivo de salida: {rel}")
    try:
        for rel in names:
            target = root / rel
            old[rel] = target.read_bytes() if target.is_file() else None
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage / rel, target)
            changed.append(rel)
    except BaseException:
        for rel in reversed(changed):
            target = root / rel
            if old[rel] is None:
                target.unlink(missing_ok=True)
            else:
                target.write_bytes(old[rel])
        raise


def train_model(root: Path = ROOT) -> dict:
    """Entrena una configuración fijada y publica un artefacto con evaluación reservada."""
    if __package__:
        from .probabilistic_statistics import analyze_statistics
        from .probabilistic_reporting import write_reports
    else:
        from probabilistic_statistics import analyze_statistics
        from probabilistic_reporting import write_reports
    import scipy
    import sklearn
    root = Path(root).expanduser().resolve()
    config = load_config(root)
    inputs = input_fingerprints(root)
    movies = load_clean_movies(root)
    cohort, audit = select_cohort(movies, config)
    splits, assignments = split_cohort(cohort, config)
    artifact, fitted = fit_model(splits["train"], splits["calibration"], config)
    # Los contrastes exploratorios no acceden al conjunto de prueba ni al de calibración.
    statistics = analyze_statistics(splits["train"], threshold=config["high_rating_threshold"], seed=config["random_seed"])
    evaluation, predictions = evaluate_test(splits["test"], artifact, fitted)
    partitions = {name: {"rows": len(frame), "positive_rows": int(frame["is_high_rating"].sum()),
                         "positive_fraction": float(frame["is_high_rating"].mean())} for name, frame in splits.items()}
    evaluation.update({"cohort": audit, "partitions": partitions, "config": config, "export_parity": fitted["parity"],
                       "features": list(FEATURE_COLUMNS), "preprocessing_fit_on": "train", "calibration_fit_on": "calibration",
                       "evaluation_on": "test", "test_used_for_parameter_selection": False,
                       "excluded_predictors": ["vote_average", "vote_count", "revenue", "id", "source_records", "quality_flags", "has_votes"],
                       "limitations": ["Muestra histórica y seleccionada por número de votos; no se generaliza automáticamente al catálogo completo.",
                           "Popularidad es contemporánea al snapshot; el modelo no estima éxito antes del estreno.",
                           "Naive Bayes supone independencia condicional aproximada; los géneros pueden solaparse.",
                           "Una partición aleatoria de películas no prueba desempeño en años futuros ni separa franquicias.",
                           "El conjunto completo se exploró durante el EDA; la evaluación reservada aquí es interna, no una validación externa.",
                           "La calibración describe frecuencias agregadas; no garantiza la probabilidad de cada película individual."]})
    artifact["model_id"] = "tmdb-rating-" + hashlib.sha256(json.dumps(artifact, sort_keys=True, allow_nan=False).encode()).hexdigest()[:12]
    artifact["input_sha256"] = {k: v["sha256"] for k, v in inputs.items()}
    evaluation["model_id"] = artifact["model_id"]
    with tempfile.TemporaryDirectory(prefix=".probabilistic_tmp_", dir=root) as temporary:
        stage = Path(temporary)
        write_json(stage / MODEL_PATH, artifact)
        assignments.to_csv(stage / "models/probabilistic/split_assignments.csv", index=False, lineterminator="\n")
        write_json(stage / REPORT_PATH / "metrics.json", evaluation)
        write_json(stage / REPORT_PATH / "statistics.json", statistics)
        predictions.to_csv(stage / REPORT_PATH / "test_predictions.csv", index=False, lineterminator="\n", float_format="%.15g")
        write_reports(stage, artifact, evaluation, statistics)
        outputs = {p.relative_to(stage).as_posix(): {"sha256": digest(p), "bytes": p.stat().st_size}
                   for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest = {"model_version": config["model_version"], "model_id": artifact["model_id"],
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(), "inputs": inputs,
                    "configuration": {CONFIG_PATH: digest(root / CONFIG_PATH)},
                    "implementation": {f"backend/{name}.py": digest(root / f"backend/{name}.py")
                        for name in ["probabilistic_model", "probabilistic_statistics", "probabilistic_reporting"]},
                    "runtime": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                                "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}, "outputs": outputs}
        write_json(stage / MANIFEST_PATH, manifest)
        if input_fingerprints(root) != inputs:
            raise ValueError("Los datos cambiaron durante el entrenamiento; no se publican resultados")
        _publish(root, stage, list(outputs) + [MANIFEST_PATH])
    verify_model(root)
    return strict_native(evaluation)


def verify_model(root: Path = ROOT) -> dict:
    root = Path(root).expanduser().resolve()
    manifest = read_json(root / MANIFEST_PATH)
    if manifest["inputs"] != input_fingerprints(root):
        raise ValueError("Las entradas cambiaron; revisa el ETL y vuelve a entrenar")
    for rel, expected in manifest["configuration"].items():
        if digest(root / rel) != expected:
            raise ValueError(f"La configuración cambió: {rel}; vuelve a entrenar")
    for rel, expected in manifest["implementation"].items():
        if digest(root / rel) != expected:
            raise ValueError(f"La implementación cambió: {rel}; vuelve a entrenar para actualizar la evidencia")
    for rel, spec in manifest["outputs"].items():
        relative = Path(rel)
        if relative.is_absolute() or ".." in relative.parts or "\\" in rel or not rel.startswith(("models/probabilistic/", "reports/probabilistic/")):
            raise ValueError("Ruta inválida en el manifiesto del modelo")
        path = root / relative
        if digest(path) != spec["sha256"] or path.stat().st_size != spec["bytes"]:
            raise ValueError(f"Salida del modelo modificada: {rel}")
    artifact = read_json(root / MODEL_PATH)
    validate_artifact(artifact)
    if artifact["model_id"] != manifest["model_id"]:
        raise ValueError("Identificador del modelo distinto del manifiesto")
    return manifest


class ProbabilisticPredictor:
    """Carga una vez para reutilizar en el backend web. No carga objetos pickle."""
    def __init__(self, artifact: dict, statistics: dict | None = None):
        validate_artifact(artifact)
        self.artifact = artifact
        self.encoder = FeatureEncoder(artifact["encoder"])
        self.statistics = statistics

    @classmethod
    def load(cls, root: Path = ROOT):
        root = Path(root).expanduser().resolve()
        verify_model(root)
        return cls(read_json(root / MODEL_PATH), read_json(root / REPORT_PATH / "statistics.json"))

    def predict(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("La entrada debe ser un objeto JSON")
        unexpected = set(payload) - {"genre", "genres", "runtime", "popularity", "budget"}
        if unexpected:
            raise ValueError(f"Campos no admitidos: {', '.join(sorted(unexpected))}")
        if "genre" in payload and "genres" in payload:
            raise ValueError("Usa genre o genres, no ambos")
        names = payload.get("genres", [payload.get("genre")])
        if not isinstance(names, list) or not names or any(not isinstance(x, str) or not x.strip() for x in names):
            raise ValueError("Indica un genre o una lista genres no vacía")
        known = {x.casefold(): x for x in self.encoder.genres}
        normalized = []
        for name in names:
            candidate = ALIASES.get(name.strip().casefold(), name.strip())
            if candidate.casefold() not in known:
                raise ValueError(f"Género desconocido: {name}. Opciones: {', '.join(self.encoder.genres)}")
            normalized.append(known[candidate.casefold()])
        row = {"genres": sorted(set(normalized))}
        warnings = []
        for field in NUMERIC_FEATURES:
            if field in {"runtime", "popularity"} and field not in payload:
                raise ValueError(f"Falta {field}; usa null si el dato se desconoce")
            value = payload.get(field)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"{field} debe ser un número finito o null")
                if value < 0:
                    raise ValueError(f"{field} no puede ser negativo")
                if field in {"runtime", "budget"} and value == 0:
                    value = None
                    warnings.append(f"{field}: cero se trata como dato desconocido, igual que en el ETL")
            if value is None:
                warnings.append(f"{field}: se utiliza la categoría de dato desconocido")
                if self.encoder.specification["numeric"][field]["missing_training_rows"] == 0:
                    warnings.append(f"{field}: no hubo ausencias de este campo en entrenamiento; el caso carece de soporte observado")
            else:
                support = self.encoder.specification["numeric"][field]
                if support["minimum"] is not None and not support["minimum"] <= value <= support["maximum"]:
                    warnings.append(f"{field}: fuera del intervalo observado en entrenamiento; estimación fuera de soporte")
            row[field] = value
        encoded = self.encoder.transform(pd.DataFrame([row]))
        p = float(calibrated_probabilities(encoded, self.artifact)[0])
        config = self.artifact["config"]
        selected_conditions = []
        selected_tests = []
        if self.statistics:
            selected_conditions = [x for x in self.statistics["conditional_probabilities"] if x["genre"] in row["genres"]]
            selected_tests = [x for x in self.statistics["genre_tests"] if x["genre"] in row["genres"]]
        return strict_native({"model_id": self.artifact.get("model_id"), "probability_high_rating": p,
            "probability_percent": round(100 * p, 2), "predicted_high_rating": p >= config["decision_threshold"],
            "target_rating_threshold": config["high_rating_threshold"], "decision_probability_threshold": config["decision_threshold"],
            "training_prevalence": self.artifact["training_prevalence"], "normalized_input": row,
            "cohort": {"minimum_votes": config["minimum_votes"], "snapshot_date": config["snapshot_date"]},
            "conditional_estimates_by_genre": selected_conditions, "exploratory_tests_by_genre": selected_tests,
            "warnings": warnings, "interpretation": self.artifact["interpretation"],
            "conditional_estimates_note": "Cada estimación de género usa una población solapada; no se suman ni promedian para obtener la predicción multivariable."})


def predict_probability(payload: dict, root: Path = ROOT) -> dict:
    return ProbabilisticPredictor.load(root).predict(payload)


def get_model_summary(root: Path = ROOT) -> dict:
    root = Path(root).expanduser().resolve()
    verify_model(root)
    return {"metrics": read_json(root / REPORT_PATH / "metrics.json"),
            "statistics": read_json(root / REPORT_PATH / "statistics.json")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT, help="Raíz del proyecto; por defecto se deduce desde este archivo")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true", help="Entrenar y regenerar artefacto e informes")
    mode.add_argument("--verify", action="store_true", help="Verificar el modelo y los resultados guardados")
    mode.add_argument("--predict-file", type=Path, metavar="JSON", help="Consultar con un objeto JSON guardado en archivo")
    args = parser.parse_args()
    try:
        if args.train:
            result = train_model(args.root)
            metric = result["models"]["naive_bayes_calibrated"]
            print(f"Modelo entrenado: {result['cohort']['eligible_rows']:,} películas elegibles.")
            print(f"Prueba reservada: n={metric['rows']:,}, ROC-AUC={metric['roc_auc']:.4f}, Brier={metric['brier']:.4f}.")
            print(f"Informe: {args.root.resolve() / REPORT_PATH / 'model_report.md'}")
        elif args.verify:
            manifest = verify_model(args.root)
            print(f"Modelo verificado: {manifest['model_id']}; {len(manifest['outputs'])} salidas íntegras.")
        else:
            result = predict_probability(read_json(args.predict_file), args.root)
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as exc:
        print(f"ERROR MODELO: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
