"""Pruebas del contrato y de la separación estadística del modelo probabilístico.

El catálogo se carga una vez y el modelo se ajusta una vez con entrenamiento y
calibración. Estas pruebas no calculan predicciones ni métricas sobre la prueba
reservada: solo revisan su asignación de IDs. Los casos de métricas son sintéticos.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.etl_eda import load_clean_movies
from backend.probabilistic_model import (
    CONFIG_PATH, FEATURE_COLUMNS, MANIFEST_PATH, MODEL_PATH, NUMERIC_FEATURES,
    FeatureEncoder, ProbabilisticPredictor, calibrated_probabilities,
    classification_metrics, digest, fit_model, load_config, raw_probabilities,
    read_json, reliability_table, select_cohort, split_cohort, validate_artifact,
    verify_model, write_json,
)


class ProbabilisticModelContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(ROOT)
        cls.movies = load_clean_movies(ROOT)
        cls.movies_original = cls.movies.copy(deep=True)
        cls.cohort, cls.audit = select_cohort(cls.movies, cls.config)
        cls.splits, cls.assignments = split_cohort(cls.cohort, cls.config)
        cls.artifact, cls.fitted = fit_model(
            cls.splits["train"], cls.splits["calibration"], cls.config)
        cls.predictor = ProbabilisticPredictor(cls.artifact)

    def test_cohort_has_declared_target_exclusions_and_preserves_catalogue(self):
        self.assertEqual((len(self.movies), len(self.cohort)), (45433, 9140))
        self.assertEqual(self.audit["positive_rows"], 2501)
        self.assertEqual(self.audit["excluded_by_first_reason"], {
            "insufficient_votes": 36291, "missing_rating": 0,
            "missing_release_date": 1, "release_after_snapshot": 1})
        self.assertTrue(self.cohort["id"].is_unique)
        self.assertTrue(self.cohort["vote_count"].ge(50).all())
        self.assertTrue(self.cohort["release_date"].le("2017-11-10").all())
        np.testing.assert_array_equal(self.cohort["is_high_rating"],
                                      self.cohort["vote_average"].ge(7).astype(int))
        pd.testing.assert_frame_equal(self.movies, self.movies_original)

    def test_stratified_splits_cover_unique_ids_and_ignore_input_order(self):
        expected = {"train": (6398, 1751), "calibration": (1371, 375),
                    "test": (1371, 375)}
        id_sets = {}
        for name, (n, positives) in expected.items():
            frame = self.splits[name]
            self.assertEqual((len(frame), int(frame["is_high_rating"].sum())),
                             (n, positives))
            id_sets[name] = set(frame["id"])
        for first, second in [("train", "calibration"), ("train", "test"),
                              ("calibration", "test")]:
            self.assertFalse(id_sets[first] & id_sets[second])
        self.assertEqual(set.union(*id_sets.values()), set(self.cohort["id"]))
        self.assertTrue(self.assignments["tmdb_id"].is_unique)
        _, shuffled_assignment = split_cohort(
            self.cohort.sample(frac=1, random_state=137), self.config)
        pd.testing.assert_frame_equal(shuffled_assignment, self.assignments)

    def test_fitting_refuses_reusing_training_movies_for_calibration(self):
        with self.assertRaisesRegex(ValueError, "disjuntos"):
            fit_model(self.splits["train"], self.splits["train"].head(30),
                      self.config)

    def test_features_do_not_depend_on_labels_vote_counts_or_metadata(self):
        frame = self.splits["train"].head(40).copy(deep=True)
        before = self.fitted["encoder"].transform(frame)
        frame["vote_average"] = 10.0
        frame["vote_count"] = 999999
        frame["is_high_rating"] = 1 - frame["is_high_rating"]
        frame["revenue"] = 123456789
        frame["quality_flags"] = "testing-only"
        frame["release_date"] = "2099-01-01"
        np.testing.assert_array_equal(before, self.fitted["encoder"].transform(frame))
        self.assertEqual(FEATURE_COLUMNS, ("genres", "runtime", "popularity", "budget"))
        self.assertEqual(len(self.artifact["encoder"]["feature_names"]), 23)

    def test_numeric_borders_and_prior_use_training_only(self):
        train = self.splits["train"]
        for name in NUMERIC_FEATURES:
            spec = self.artifact["encoder"]["numeric"][name]
            expected = np.unique(np.quantile(train[name].dropna().to_numpy(float),
                                             [.2, .4, .6, .8]))
            np.testing.assert_array_equal(spec["edges"], expected)
            self.assertEqual(spec["missing_training_rows"], int(train[name].isna().sum()))
        np.testing.assert_array_equal(self.artifact["naive_bayes"]["class_count"],
                                      [4647, 1751])
        self.assertAlmostEqual(self.artifact["training_prevalence"], 1751 / 6398)
        self.assertEqual(self.artifact["training_rows"], 6398)
        self.assertEqual(self.artifact["calibration_rows"], 1371)

    def test_encoder_handles_missing_values_boundaries_and_unseen_extremes(self):
        # Caso sintético: cuantiles conocidos, sin valores faltantes de entrenamiento.
        numeric = [0., 10., 20., 30., 40., 50.]
        fixture = pd.DataFrame({"genres": [["Drama"]] * 6,
                                **{name: numeric for name in NUMERIC_FEATURES}})
        encoder = FeatureEncoder.fit(fixture)
        inputs = pd.DataFrame({"genres": [["Drama"], [], ["Drama"], ["Drama"]],
                               **{name: [None, -1., 10., 1000.] for name in NUMERIC_FEATURES}})
        encoded = encoder.transform(inputs)
        np.testing.assert_array_equal(encoded[:, 0], [1, 0, 1, 1])
        for index in range(1, 4):
            np.testing.assert_array_equal(encoded[:, index], [0, 1, 2, 5])
        with self.assertRaisesRegex(ValueError, "Género no conocido"):
            encoder.transform(inputs.assign(genres=[["Mystery"]] * len(inputs)))
        # Los bordes repetidos se consolidan y una variable ausente sigue codificándose.
        constant = fixture.copy(deep=True)
        constant["budget"] = np.nan
        constant["runtime"] = 90.
        reduced = FeatureEncoder.fit(constant)
        self.assertEqual(reduced.specification["numeric"]["runtime"]["edges"], [90.])
        self.assertEqual(reduced.specification["numeric"]["budget"]["edges"], [])
        self.assertTrue((reduced.transform(constant)[:, -1] == 0).all())

    def test_numeric_json_roundtrip_matches_sklearn_on_training_and_calibration(self):
        exported = json.loads(json.dumps(self.artifact, allow_nan=False))
        validate_artifact(exported)
        for name in ["train", "calibration"]:
            encoded = self.fitted["encoder"].transform(self.splits[name])
            np.testing.assert_allclose(
                raw_probabilities(encoded, exported),
                self.fitted["estimator"].predict_proba(encoded)[:, 1], rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                calibrated_probabilities(encoded, exported),
                self.fitted["calibrated"].predict_proba(encoded)[:, 1], rtol=0, atol=1e-12)

    def test_aliases_case_and_duplicate_genres_preserve_prediction_and_input(self):
        payload = {"genres": [" sci-fi ", "SCIENCE FICTION", "acción"],
                   "runtime": 120, "popularity": 45, "budget": 5000000}
        original = copy.deepcopy(payload)
        answer = self.predictor.predict(payload)
        canonical = self.predictor.predict({"genres": ["Action", "Science Fiction"],
                                            "runtime": 120, "popularity": 45,
                                            "budget": 5000000})
        self.assertEqual(answer["probability_high_rating"], canonical["probability_high_rating"])
        self.assertEqual(answer["normalized_input"]["genres"], ["Action", "Science Fiction"])
        self.assertEqual(payload, original)
        self.assertGreaterEqual(answer["probability_high_rating"], 0)
        self.assertLessEqual(answer["probability_high_rating"], 1)
        self.assertEqual(answer["cohort"], {"minimum_votes": 50, "snapshot_date": "2017-11-10"})
        self.assertEqual(answer["target_rating_threshold"], 7)
        json.dumps(answer, allow_nan=False)

    def test_predict_rejects_ambiguous_or_unrecognized_genre_contracts(self):
        base = {"genre": "Drama", "runtime": 120, "popularity": 45}
        invalid = [[], {}, {**base, "genre": "Not A Genre"},
                   {**base, "genres": ["Drama"]}, {**base, "genre": " "},
                   {"genres": [], "runtime": 120, "popularity": 45},
                   {"genres": "Drama", "runtime": 120, "popularity": 45},
                   {**base, "vote_average": 8}, {**base, "vote_count": 50},
                   {"genre": "Drama", "runtime": 120},
                   {"genre": "Drama", "popularity": 45}]
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                self.predictor.predict(payload)

    def test_predict_rejects_boolean_nonfinite_negative_and_string_numerics(self):
        for field in NUMERIC_FEATURES:
            for value in [True, False, -1, float("nan"), float("inf"), -float("inf"), "120"]:
                payload = {"genre": "Drama", "runtime": 120, "popularity": 45,
                           "budget": 1000000, field: value}
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    self.predictor.predict(payload)

    def test_missing_zero_and_out_of_support_inputs_have_explicit_warnings(self):
        base = {"genre": "Drama", "runtime": 120, "popularity": 45}
        absent = self.predictor.predict(base)
        zeros = self.predictor.predict({**base, "runtime": 0, "budget": 0})
        missing = self.predictor.predict({**base, "runtime": None, "budget": None})
        self.assertIsNone(absent["normalized_input"]["budget"])
        self.assertEqual(zeros["probability_high_rating"], missing["probability_high_rating"])
        self.assertTrue(any("cero" in text for text in zeros["warnings"]))
        absent_popularity = self.predictor.predict({**base, "popularity": None})
        self.assertTrue(any("no hubo ausencias" in text for text in absent_popularity["warnings"]))
        extreme = self.predictor.predict({**base, "runtime": 100000})
        self.assertTrue(any("fuera del intervalo" in text for text in extreme["warnings"]))

    def test_invalid_artifact_shapes_classes_borders_and_calibration_are_rejected(self):
        invalid = []
        item = copy.deepcopy(self.artifact)
        item["naive_bayes"]["classes"] = [1, 0]
        invalid.append(item)
        item = copy.deepcopy(self.artifact)
        item["naive_bayes"]["feature_log_probability"][0][0].pop()
        invalid.append(item)
        item = copy.deepcopy(self.artifact)
        item["naive_bayes"]["class_log_prior"][0] = float("nan")
        invalid.append(item)
        item = copy.deepcopy(self.artifact)
        item["encoder"]["numeric"]["runtime"]["edges"] = [10, 10]
        invalid.append(item)
        item = copy.deepcopy(self.artifact)
        item["encoder"]["category_counts"][0] = 3
        invalid.append(item)
        item = copy.deepcopy(self.artifact)
        item["calibration"]["a"] = True
        invalid.append(item)
        item = copy.deepcopy(self.artifact)
        item["encoder"]["numeric"]["runtime"]["minimum"] = float("inf")
        invalid.append(item)
        for number, item in enumerate(invalid):
            with self.subTest(case=number), self.assertRaises((ValueError, TypeError)):
                ProbabilisticPredictor(item)

    def test_config_validation_and_json_reader_reject_invalid_values(self):
        invalid_changes = [{"minimum_votes": True}, {"numeric_bins": 1},
                           {"training_fraction": .8}, {"decision_threshold": 1},
                           {"random_seed": -1}, {"laplace_alpha": 0}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for changes in invalid_changes:
                write_json(root / CONFIG_PATH, {**self.config, **changes})
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    load_config(root)
            path = root / "not_strict_json.json"
            path.write_text('{"value": NaN}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no finita"):
                read_json(path)

    def test_manifest_blocks_prediction_after_config_code_or_model_tampering(self):
        # Artefacto ajustado con train/cal; la huella de datos se sustituye solo
        # para crear un proyecto mínimo temporal sin copiar el catálogo real.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = {**copy.deepcopy(self.artifact), "model_id": "test-only-model"}
            write_json(root / MODEL_PATH, artifact)
            write_json(root / CONFIG_PATH, self.config)
            implementation = root / "backend/probabilistic_model.py"
            implementation.parent.mkdir(parents=True)
            implementation.write_text("# synthetic integrity fixture\n", encoding="utf-8")
            manifest = {
                "model_id": artifact["model_id"], "inputs": {},
                "configuration": {CONFIG_PATH: digest(root / CONFIG_PATH)},
                "implementation": {"backend/probabilistic_model.py": digest(implementation)},
                "outputs": {MODEL_PATH: {"sha256": digest(root / MODEL_PATH),
                                         "bytes": (root / MODEL_PATH).stat().st_size}},
            }
            write_json(root / MANIFEST_PATH, manifest)
            with patch("backend.probabilistic_model.input_fingerprints", return_value={}):
                self.assertEqual(verify_model(root)["model_id"], "test-only-model")
                for rel, expected_error in [(CONFIG_PATH, "configuración cambió"),
                                            ("backend/probabilistic_model.py", "implementación cambió"),
                                            (MODEL_PATH, "Salida del modelo modificada")]:
                    path = root / rel
                    original = path.read_bytes()
                    try:
                        path.write_bytes(original + b"\n")
                        with self.subTest(path=rel), self.assertRaisesRegex(ValueError, expected_error):
                            ProbabilisticPredictor.load(root)
                    finally:
                        path.write_bytes(original)

    def test_reliability_edges_and_baseline_metrics_on_a_synthetic_sample(self):
        # No se usa la prueba real para comprobar fórmulas o límites de histogramas.
        y = np.array([0, 0, 0, 1])
        probability = np.array([0., .1, .5, 1.])
        rows = reliability_table(y, probability)
        self.assertEqual(sum(row["n"] for row in rows), 4)
        self.assertEqual(rows[0]["n"], 1)
        self.assertEqual(rows[-1]["n"], 1)
        self.assertEqual(rows[-1]["mean_probability"], 1)
        self.assertEqual(rows[2]["observed_wilson95"], [None, None])
        metrics = classification_metrics(y, np.full(4, .25), .5)
        self.assertEqual(metrics["confusion_matrix"], [[3, 0], [1, 0]])
        self.assertEqual(metrics["confusion_labels"], [0, 1])
        self.assertEqual(metrics["accuracy"], .75)
        self.assertEqual(metrics["f1"], 0)
        self.assertEqual(metrics["precision"], 0)
        self.assertEqual(metrics["roc_auc"], .5)
        self.assertAlmostEqual(metrics["brier"], .1875)


if __name__ == "__main__":
    unittest.main()
