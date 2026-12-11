"""Pruebas de denominadores, supuestos y casos límite del análisis probabilístico."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.probabilistic_statistics import (analyze_statistics, conditional_genre_analysis,
                                              fit_binomial, fit_normal, fit_poisson,
                                              holm_adjust, welch_action_drama)


def fixture() -> pd.DataFrame:
    """Datos sintéticos de prueba; nunca forman parte del catálogo publicado."""
    ratings = [5., 6., 7., 5.5, 7., 8., 9., 7.5, 10., 0., 6., 8.]
    genres = [["Action"], ["Action"], ["Action", "Comedy"], ["Action"],
              ["Drama"], ["Drama"], ["Drama", "Comedy"], ["Drama"],
              ["Action", "Drama"], ["Action", "Drama"], [], ["Rare"]]
    dates = ["2000-01-01"] * 3 + ["2000-02-01"] * 4 + ["2001-01-01"] * 3 + ["1999-12-01", "2017-01-01"]
    return pd.DataFrame({"id": np.arange(1, len(ratings) + 1), "vote_average": ratings,
                         "is_high_rating": [int(x >= 7) for x in ratings],
                         "genres": [json.dumps(x) for x in genres], "release_date": dates,
                         "runtime": pd.Series([90, 100, 110, 80, 140, 120, 150, 130, 95, 96, 94, None], dtype="Float64")})


class ProbabilityStatisticsContracts(unittest.TestCase):
    def test_conditional_beta_counts_and_overlap(self):
        genres = [("Drama", "Comedy"), ("Drama",), ("Drama",), (), ("Comedy",)]
        conditional, _ = conditional_genre_analysis(np.array([1, 1, 0, 0, 0]), genres)
        rows = {x["genre"]: x for x in conditional}
        self.assertEqual(rows["Drama"]["n"], 3)
        self.assertEqual(rows["Drama"]["high_rating"], 2)
        self.assertAlmostEqual(rows["Drama"]["frequency"], 2 / 3)
        self.assertEqual(rows["Drama"]["beta_posterior"], [3, 2])
        self.assertAlmostEqual(rows["Drama"]["posterior_mean"], 3 / 5)
        np.testing.assert_allclose(rows["Drama"]["credible_interval_95"], stats.beta.ppf([.025, .975], 3, 2))
        self.assertEqual(rows["Comedy"]["n"], 2)
        self.assertAlmostEqual(rows["Comedy"]["sample_share"], 2 / 5)

    def test_small_cells_use_fisher_and_large_cells_chi_square(self):
        genres = [("A",)] * 50 + [()] * 50
        target = np.array([1] * 30 + [0] * 20 + [1] * 10 + [0] * 40)
        _, tests = conditional_genre_analysis(target, genres)
        self.assertEqual(tests[0]["method"], "pearson_chi_square")
        self.assertEqual(tests[0]["table"], [[30, 20], [10, 40]])
        expected = stats.chi2_contingency([[30, 20], [10, 40]], correction=False)
        self.assertAlmostEqual(tests[0]["p_value"], expected.pvalue)
        _, small = conditional_genre_analysis(np.array([1, 0, 0, 0]), [("A",), (), (), ()])
        self.assertEqual(small[0]["method"], "fisher_exact")
        self.assertIsNone(small[0]["statistic"])
        self.assertTrue(small[0]["odds_ratio_infinite"])
        self.assertAlmostEqual(small[0]["p_value"], stats.fisher_exact([[1, 0], [0, 3]]).pvalue)

    def test_holm_accounts_for_whole_family_and_preserves_order(self):
        np.testing.assert_allclose(holm_adjust([.04, .01, .03]), [.06, .03, .06])
        np.testing.assert_allclose(holm_adjust([.005, .005, .9]), [.015, .015, .9])
        self.assertEqual(holm_adjust([]), [])
        with self.assertRaises(ValueError):
            holm_adjust([np.nan])

    def test_welch_uses_disjoint_groups_and_excludes_overlap(self):
        x = np.array([4., 5., 7., 8., 10., 0.])
        genres = [("Action",), ("Action", "Comedy"), ("Drama",), ("Drama",), ("Action", "Drama"), ()]
        result = welch_action_drama(x, genres)
        reference = stats.ttest_ind([4., 5.], [7., 8.], equal_var=False)
        self.assertEqual(result["group_a_summary"]["n"], 2)
        self.assertEqual(result["group_b_summary"]["n"], 2)
        self.assertEqual(result["overlapping_movies_excluded"], 1)
        self.assertEqual(result["other_movies_excluded"], 1)
        self.assertAlmostEqual(result["mean_difference_a_minus_b"], -3.)
        self.assertAlmostEqual(result["p_value"], reference.pvalue)
        ci = reference.confidence_interval()
        np.testing.assert_allclose(result["mean_difference_ci95"], [ci.low, ci.high])

    def test_degenerate_welch_and_genre_margin_return_no_claim(self):
        result = welch_action_drama(np.array([7., 7., 8., 8.]), [("Action",)] * 2 + [("Drama",)] * 2)
        self.assertEqual(result["status"], "not_estimable")
        self.assertIsNone(result["p_value"])
        _, tests = conditional_genre_analysis(np.array([1, 1, 1]), [("Drama",), (), ("Drama",)])
        self.assertIsNone(tests[0]["p_value"])
        self.assertEqual(tests[0]["method"], "not_estimable")

    def test_binomial_is_complete_hypothetical_distribution(self):
        result = fit_binomial(np.array([1, 1, 1, 0]))
        self.assertEqual(result["trials"], 10)
        self.assertEqual(result["p"], .75)
        self.assertEqual(result["expected_successes"], 7.5)
        self.assertAlmostEqual(sum(result["pmf"]["probability"]), 1.)
        self.assertAlmostEqual(result["probability_at_least_five"], stats.binom.sf(4, 10, .75))
        low, high = result["p_wilson_95"]
        self.assertLess(low, .75)
        self.assertGreater(high, .75)
        for values, k in [(np.zeros(3, dtype=int), 0), (np.ones(3, dtype=int), 10)]:
            edge = fit_binomial(values)
            self.assertEqual(edge["pmf"]["probability"][k], 1.)

    def test_poisson_reindexes_zero_months_and_adjusts_calendar_exposure(self):
        result = fit_poisson(pd.Series(["2000-01-02", "2000-01-03", "2000-02-04", "1999-12-01", "2017-02-01"]), seed=42)
        self.assertEqual(result["months"], 204)
        self.assertEqual(result["observed_movies_in_window"], 3)
        self.assertEqual(result["training_movies_outside_window_or_missing_date"], 2)
        self.assertEqual(result["zero_months"], 202)
        months = {r["month"]: r for r in result["month_series"]}
        self.assertEqual(months["2000-01"]["observed"], 2)
        self.assertEqual(months["2000-02"]["days"], 29)
        self.assertAlmostEqual(months["2000-01"]["expected"] / months["2000-02"]["expected"], 31 / 29)
        self.assertAlmostEqual(sum(r["expected"] for r in result["month_series"]), 3.)
        pmf = result["reference_pmf"]
        self.assertAlmostEqual(sum(pmf["probability"]) + pmf["tail_probability_above_max_k"], 1.)
        self.assertGreaterEqual(result["goodness_of_fit"]["p_value"], 1 / 500)

    def test_zero_poisson_and_constant_normal_are_explicit(self):
        empty = fit_poisson(pd.Series(["1990-01-01", "2017-12-01"]), seed=42)
        self.assertEqual(empty["status"], "zero_counts")
        self.assertIsNone(empty["goodness_of_fit"])
        self.assertEqual(empty["reference_pmf"]["probability"], [1.])
        normal = fit_normal(np.array([7., 7., 7.]), seed=42)
        self.assertEqual(normal["status"], "not_estimable")
        self.assertIsNone(normal["goodness_of_fit"])

    def test_normal_bootstrap_refits_and_is_reproducible(self):
        x = np.array([0., 1., 3., 4., 5., 6., 6.5, 7., 7.5, 9., 10.])
        first = fit_normal(x, seed=42)
        second = fit_normal(x, seed=42)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first["sigma"], x.std(ddof=1))
        self.assertEqual(first["histogram"]["counts"][0], 1)
        self.assertEqual(first["histogram"]["counts"][-1], 1)
        self.assertEqual(sum(first["histogram"]["counts"]), len(x))
        self.assertEqual(first["goodness_of_fit"]["resamples"], 499)
        self.assertGreaterEqual(first["goodness_of_fit"]["p_value"], 1 / 500)
        self.assertEqual(len(first["grid"]["x"]), len(first["grid"]["pdf"]))

    def test_analysis_has_no_input_mutation_and_uses_strict_json(self):
        frame = fixture()
        before = frame.copy(deep=True)
        first = analyze_statistics(frame)
        pd.testing.assert_frame_equal(frame, before)
        json.dumps(first, allow_nan=False)
        self.assertEqual(first["sample"]["scope"], "training_only")
        self.assertEqual(first["sample"]["movies"], len(frame))
        self.assertEqual(first["sample"]["high_rating"], int(frame["is_high_rating"].sum()))
        self.assertEqual(first["sample"]["movies_without_genres"], 1)
        self.assertEqual(first["descriptives"]["runtime"]["n"], 11)

    def test_target_and_invalid_ratings_are_rejected(self):
        invalid = fixture()
        invalid.loc[0, "is_high_rating"] = 1
        with self.assertRaisesRegex(ValueError, "no coincide"):
            analyze_statistics(invalid)
        for value in [np.nan, np.inf, -1, 11]:
            bad = fixture()
            bad.loc[0, "vote_average"] = value
            with self.assertRaises(ValueError):
                analyze_statistics(bad)
        bad = fixture()
        bad.loc[1, "id"] = bad.loc[0, "id"]
        with self.assertRaisesRegex(ValueError, "únicos"):
            analyze_statistics(bad)

    def test_genre_validation_threshold_and_empty_input(self):
        for value in ['{"name":"Drama"}', '["Drama","Drama"]', '[""]', 'invalid']:
            bad = fixture()
            bad.loc[0, "genres"] = value
            with self.assertRaises(ValueError):
                analyze_statistics(bad)
        for value in [True, -1, 11, float("inf")]:
            with self.assertRaises(ValueError):
                analyze_statistics(fixture(), threshold=value)
        with self.assertRaises(ValueError):
            analyze_statistics(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
