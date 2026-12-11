"""Pruebas de contratos y riesgos del ETL, ejecutables con unittest.

Se usa un registro auténtico como base para casos pequeños. Los escenarios
sintéticos se identifican como tales; no se incorporan a los datos entregados.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.data_contract import MOVIE_COLUMNS, JSON_COLUMNS
from backend.etl_eda import clean_movies, load_clean_movies, to_api_records
from backend.raw_movies import MOVIE_COLUMNS as RAW_COLUMNS, parse_movies_source
from backend.ratings_etl import clean_interactions


def raw_fixture() -> dict:
    """Registro real versionado; las pruebas modifican copias independientes."""
    result = json.loads((ROOT / "tests/fixtures/movie_record.json").read_text(encoding="utf-8"))
    if list(result) != RAW_COLUMNS:
        raise ValueError("La fixture debe conservar las 24 columnas originales en su orden")
    result.update({"_source_records": [2], "_repair": None})
    return result


def rating_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp", "_source_record"])


def links_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["movieId", "imdbId", "tmdbId", "_source_record"])


class MovieCleaningContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = raw_fixture()

    def movie(self, **updates) -> dict:
        result = copy.deepcopy(self.base)
        result.update(updates)
        return result

    def test_duplicate_tie_preserves_whole_earliest_row_not_maximum_votes(self):
        first = self.movie(vote_count="1", vote_average="6.0", popularity="0", _source_records=[2])
        later = self.movie(vote_count="100000", vote_average="9.7", popularity="999", _source_records=[90])
        result = clean_movies([later, first])
        frame = result["movies_clean"]
        self.assertEqual(len(frame), 1)
        row = frame.iloc[0]
        self.assertEqual(int(row["vote_count"]), 1)
        self.assertEqual(float(row["vote_average"]), 6.0)
        self.assertEqual(float(row["popularity"]), 0.0)
        self.assertEqual(json.loads(row["source_records"]), [2])
        self.assertEqual(len(result["duplicates"]), 1)

    def test_duplicate_prefers_complete_descriptors_without_mixing_rows(self):
        incomplete = self.movie(title="Primera fila", overview="", vote_count="9999",
                                vote_average="9.9", _source_records=[2])
        complete = self.movie(title="Fila descriptiva completa", overview="Sinopsis conservada.",
                             vote_count="2", vote_average="4.0", _source_records=[10])
        result = clean_movies([incomplete, complete])
        row = result["movies_clean"].iloc[0]
        self.assertEqual(row["title"], "Fila descriptiva completa")
        self.assertEqual(float(row["vote_average"]), 4.0)
        self.assertEqual(int(row["vote_count"]), 2)
        self.assertEqual(json.loads(row["source_records"]), [10])

    def test_zero_and_missing_values_follow_column_semantics(self):
        result = clean_movies([self.movie(budget="0", revenue="0", runtime="0",
                                         popularity="0", vote_count="0", vote_average="0")])
        row = result["movies_clean"].iloc[0]
        for name in ("budget", "revenue", "runtime", "vote_average"):
            self.assertTrue(pd.isna(row[name]), name)
        self.assertEqual(float(row["popularity"]), 0.0)
        self.assertEqual(int(row["vote_count"]), 0)
        self.assertFalse(bool(row["has_votes"]))

    def test_zero_average_with_observed_votes_is_preserved_and_flagged(self):
        result = clean_movies([self.movie(vote_count="3", vote_average="0")])
        row = result["movies_clean"].iloc[0]
        self.assertEqual(float(row["vote_average"]), 0.0)
        self.assertTrue(bool(row["has_votes"]))
        flags = set(json.loads(row["quality_flags"]))
        baseline = clean_movies([self.movie(vote_count="3", vote_average="6.0")])["movies_clean"].iloc[0]
        baseline_flags = set(json.loads(baseline["quality_flags"]))
        self.assertTrue(flags - baseline_flags, flags)

    def test_missing_nonfinite_and_invalid_numbers_do_not_become_invented_values(self):
        result = clean_movies([self.movie(budget="", revenue="NaN", runtime="-1",
                                         popularity="Infinity", vote_count="desconocido",
                                         vote_average="8.0")])
        row = result["movies_clean"].iloc[0]
        for name in ("budget", "revenue", "runtime", "popularity", "vote_count", "vote_average"):
            self.assertTrue(pd.isna(row[name]), name)
        self.assertEqual(len(result["movies_clean"]), 1)

    def test_historical_genre_language_and_adult_flag_are_preserved(self):
        result = clean_movies([self.movie(genres="[{'id': 10769, 'name': 'Foreign'}]",
                                         original_language="xx", adult="True")])
        row = result["movies_clean"].iloc[0]
        self.assertEqual(json.loads(row["genres"]), ["Foreign"])
        self.assertEqual(json.loads(row["genre_ids"]), [10769])
        self.assertEqual(int(row["genre_count"]), 1)
        self.assertEqual(row["original_language"], "xx")
        self.assertTrue(bool(row["adult"]))

    def test_invalid_date_is_null_but_early_valid_date_is_preserved(self):
        invalid = self.movie(release_date="2020-02-30", _source_records=[2])
        old = self.movie(id="900000001", release_date="1874-12-09", _source_records=[3])
        frame = clean_movies([invalid, old])["movies_clean"].set_index("id")
        self.assertTrue(pd.isna(frame.loc[int(invalid["id"]), "release_date"]))
        self.assertTrue(pd.isna(frame.loc[int(invalid["id"]), "release_year"]))
        self.assertEqual(frame.loc[900000001, "release_date"], "1874-12-09")
        self.assertEqual(int(frame.loc[900000001, "release_year"]), 1874)

    def test_malformed_genre_literal_is_not_executed(self):
        with tempfile.TemporaryDirectory(prefix="pelis-literal-test-") as temporary:
            marker = Path(temporary) / "must_not_exist.txt"
            expression = f"__import__('pathlib').Path({str(marker)!r}).write_text('executed')"
            result = clean_movies([self.movie(genres=expression)])
            self.assertFalse(marker.exists())
            self.assertEqual(len(result["movies_clean"]), 1)
            self.assertEqual(json.loads(result["movies_clean"].iloc[0]["genres"]), [])

    def test_invalid_identity_is_recorded_as_rejected(self):
        result = clean_movies([self.movie(id="not-an-id")])
        self.assertEqual(len(result["movies_clean"]), 0)
        self.assertEqual(list(result["movies_clean"].columns), MOVIE_COLUMNS)
        self.assertEqual(len(result["rejected"]), 1)

    def test_input_rows_are_not_mutated(self):
        rows = [self.movie(budget="0", genres="[]", title="  Título con espacios  ")]
        before = copy.deepcopy(rows)
        clean_movies(rows)
        self.assertEqual(rows, before)

    def test_api_conversion_is_strict_json_with_native_arrays_and_nulls(self):
        cleaned = clean_movies([self.movie(budget="0", revenue="0", runtime="",
                                           poster_path="", overview="")])["movies_clean"]
        records = to_api_records(cleaned)
        self.assertEqual(len(records), 1)
        for name in JSON_COLUMNS:
            self.assertIsInstance(records[0][name], list)
        for name in ("budget", "revenue", "runtime", "poster_path", "poster_url", "overview"):
            self.assertIsNone(records[0][name], name)
        self.assertIsInstance(records[0]["id"], int)
        self.assertIsInstance(records[0]["has_poster"], bool)
        encoded = json.dumps(records, ensure_ascii=False, allow_nan=False)
        self.assertEqual(json.loads(encoded)[0]["id"], int(self.base["id"]))
        self.assertEqual(to_api_records(cleaned, limit=0), [])

    def test_clean_csv_roundtrip_preserves_nullable_types_and_json(self):
        frame = clean_movies([self.movie(budget="0", overview="", poster_path="")])["movies_clean"]
        with tempfile.TemporaryDirectory(prefix="pelis-roundtrip-test-") as temporary:
            root = Path(temporary)
            target = root / "data/processed/movies_clean.csv"
            target.parent.mkdir(parents=True)
            frame.to_csv(target, index=False, lineterminator="\n")
            loaded = load_clean_movies(root)
            self.assertEqual(list(loaded.columns), MOVIE_COLUMNS)
            self.assertEqual(to_api_records(loaded), to_api_records(frame))


class StructuralRepairContracts(unittest.TestCase):
    @unittest.skipUnless(
        (ROOT / "data/raw/movies_metadata.csv").is_file(),
        "Requiere el CSV original; recuperar con scripts/adquirir_datos.py y ejecutar pruebas completas.",
    )
    def test_exact_source_repairs_three_movies_and_preserves_raw_bytes(self):
        path = ROOT / "data/raw/movies_metadata.csv"
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8", newline="") as stream:
            first_record = next(csv.DictReader(stream))
        fixture = raw_fixture()
        self.assertEqual(first_record, {key: fixture[key] for key in RAW_COLUMNS})
        parsed = parse_movies_source(path)
        self.assertEqual(parsed.counts["csv_records"], 45466)
        self.assertEqual(parsed.counts["logical_rows_after_repair"], 45463)
        self.assertEqual(parsed.counts["repaired_movies"], 3)
        self.assertEqual(parsed.counts["repaired_csv_records"], 6)
        self.assertEqual(parsed.counts["rejected_csv_records"], 0)
        self.assertEqual({receipt["id"] for receipt in parsed.repairs}, {82663, 122662, 249260})
        self.assertTrue(all(receipt["after_field_count"] == 24 for receipt in parsed.repairs))
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)
        covered = [record for row in parsed.rows for record in row["_source_records"]]
        self.assertEqual(sorted(covered), list(range(2, 45468)))

    def test_unknown_irregular_record_is_quarantined_without_guessing(self):
        fixture = raw_fixture()
        with tempfile.TemporaryDirectory(prefix="pelis-width-test-") as temporary:
            path = Path(temporary) / "movies.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(RAW_COLUMNS)
                writer.writerow(["registro", "incompleto"])
                writer.writerow([fixture[column] for column in RAW_COLUMNS])
            parsed = parse_movies_source(path)
            self.assertEqual(len(parsed.rows), 1)
            self.assertEqual(len(parsed.repairs), 0)
            self.assertEqual(parsed.counts["rejected_csv_records"], 1)
            self.assertEqual(parsed.rejected[0]["source_records"], [2])
            self.assertEqual(parsed.rejected[0]["raw_fields"], ["registro", "incompleto"])
            self.assertEqual(parsed.rows[0]["_source_records"], [3])


class RatingIntegrationContracts(unittest.TestCase):
    def test_conflicting_mapping_is_quarantined_and_cannot_multiply_ratings(self):
        ratings = rating_frame([{"userId": "1", "movieId": "1", "rating": "4.5", "timestamp": "100", "_source_record": 2}])
        links = links_frame([
            {"movieId": "1", "imdbId": "0114709", "tmdbId": "862", "_source_record": 2},
            {"movieId": "1", "imdbId": "0113497", "tmdbId": "8844", "_source_record": 3},
        ])
        result = clean_interactions(ratings, links, {862, 8844})
        self.assertEqual(len(result["ratings_clean"]), 0)
        self.assertEqual(len(result["links_clean"]), 0)
        self.assertEqual(len(result["rejected_links"]), 2)
        self.assertEqual(len(result["rejected_ratings"]), 1)
        self.assertEqual(result["rejected_ratings"].iloc[0]["reason"], "conflicting_movieId_mapping")

    def test_duplicate_rating_retains_latest_valid_observation_and_imdb_zeros(self):
        ratings = rating_frame([
            {"userId": "1", "movieId": "1", "rating": "5.0", "timestamp": "100", "_source_record": 2},
            {"userId": "1", "movieId": "1", "rating": "2.5", "timestamp": "200", "_source_record": 3},
            {"userId": "1", "movieId": "1", "rating": "99", "timestamp": "300", "_source_record": 4},
        ])
        links = links_frame([{"movieId": "1", "imdbId": "0114709", "tmdbId": "862", "_source_record": 2}])
        result = clean_interactions(ratings, links, {862})
        self.assertEqual(len(result["ratings_clean"]), 1)
        row = result["ratings_clean"].iloc[0]
        self.assertEqual(float(row["rating"]), 2.5)
        self.assertEqual(int(row["timestamp"]), 200)
        self.assertEqual(int(row["source_record"]), 3)
        self.assertEqual(result["links_clean"].iloc[0]["imdb_id"], "0114709")
        self.assertEqual(len(result["rejected_ratings"]), 2)
        self.assertEqual(set(result["rejected_ratings"]["reason"]),
                         {"invalid_rating", "duplicate_user_movie_superseded"})

    def test_empty_inputs_return_typed_empty_outputs_and_json_safe_summary(self):
        result = clean_interactions(rating_frame([]), links_frame([]), set())
        for name in ("ratings_clean", "links_clean", "rejected_ratings", "rejected_links"):
            self.assertTrue(result[name].empty)
        self.assertEqual(result["summary"]["ratings_input_rows"], 0)
        json.dumps(result["summary"], allow_nan=False)

    def test_missing_catalog_mapping_remains_an_explicit_loss(self):
        ratings = rating_frame([{"userId": "1", "movieId": "1", "rating": "4", "timestamp": "0", "_source_record": 2}])
        links = links_frame([{"movieId": "1", "imdbId": "0114709", "tmdbId": "862", "_source_record": 2}])
        result = clean_interactions(ratings, links, set())
        self.assertEqual(len(result["ratings_clean"]), 0)
        self.assertEqual(result["rejected_ratings"].iloc[0]["reason"], "tmdbId_not_in_catalog")
        self.assertEqual(result["summary"]["ratings_input_rows"],
                         result["summary"]["ratings_clean_rows"] + result["summary"]["ratings_rejected_rows"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
