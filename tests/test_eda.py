"""Pruebas del EDA: denominadores, trazabilidad y casos estadísticos límite.

Los CSV reales se cargan una sola vez. Las mutaciones de prueba se hacen en
copias; los casos sintéticos se identifican y no pasan a los datos del proyecto.
Puede ejecutarse desde cualquier carpeta con unittest discover -s /ruta/tests.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.eda import (CONTRACT_VERSION, INPUTS, NUMERIC, analyze,
                         correlation_tables, load_inputs, native, report_text,
                         run_eda, validate_interactions, verify_inputs)


class HistoricalCohortEDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.movies, cls.ratings, cls.links, cls.fingerprints = load_inputs(ROOT)
        cls.originals = tuple(frame.copy(deep=True) for frame in
                              (cls.movies, cls.ratings, cls.links))
        cls.metrics, cls.tables = analyze(cls.movies, cls.ratings, cls.links)

    def test_locked_cohort_and_rating_units(self):
        """Regresión de la edición histórica; TMDB y MovieLens no se mezclan."""
        m, ml = self.metrics, self.metrics['movielens']
        self.assertEqual(m['catalogo']['peliculas'], 45433)
        self.assertEqual((ml['valoraciones'], ml['usuarios'], ml['peliculas_valoradas']),
                         (99810, 671, 9025))
        self.assertEqual(ml['actividad_usuario']['minimo'], 19)
        self.assertEqual(ml['usuarios_menos_20_ratings'], 1)
        self.assertEqual(m['tmdb']['descriptivos']['vote_average']['n_validos'], 42537)
        self.assertAlmostEqual(m['tmdb']['descriptivos']['vote_average']['media'],
                               6.000846322025531, places=10)
        self.assertAlmostEqual(ml['rating']['media'], 3.5429716461276426, places=10)
        self.assertEqual(ml['rating']['n_validos'], 99810)

    def test_density_declares_two_different_item_universes(self):
        ml = self.metrics['movielens']
        self.assertEqual(ml['peliculas_sin_valoracion'], 36408)
        self.assertAlmostEqual(ml['densidad_matriz_observada_pct'],
                               100 * 99810 / 6055775, places=12)
        self.assertAlmostEqual(ml['densidad_catalogo_completo_pct'],
                               100 * 99810 / 30485543, places=12)
        self.assertAlmostEqual(ml['densidad_matriz_observada_pct'] +
                               ml['esparsidad_matriz_observada_pct'], 100, places=12)
        activity = self.tables['actividad_peliculas']
        self.assertEqual(len(activity), 45433)
        self.assertEqual(int(activity['n_valoraciones'].eq(0).sum()), 36408)
        self.assertEqual(int(activity['n_valoraciones'].sum()), 99810)

    def test_genres_use_catalogue_denominator_and_preserve_empty_lists(self):
        genres = self.tables['generos'].set_index('genero')
        self.assertEqual(len(genres), 20)
        self.assertEqual(int(genres['peliculas'].sum()), 91015)
        self.assertEqual(int(genres.loc['Drama', 'peliculas']), 20244)
        self.assertAlmostEqual(genres.loc['Drama', 'porcentaje_catalogo'],
                               100 * 20244 / 45433, places=12)
        self.assertGreater(genres['porcentaje_catalogo'].sum(), 100)
        self.assertEqual(self.metrics['catalogo']['sin_generos'], 2442)
        missing = self.tables['faltantes_catalogo'].set_index('campo')
        coverage = self.tables['cobertura_contenido'].set_index('recurso')
        self.assertEqual(int(missing.loc['genres', 'n_faltantes']), 0)
        self.assertEqual(int(coverage.loc['generos', 'peliculas']), 42991)

    def test_concentration_rounds_item_count_up_without_losing_ratings(self):
        ml = self.metrics['movielens']
        self.assertEqual(ml['top10_pct_peliculas_n'], 903)  # 10% de 9025 = 902.5.
        self.assertAlmostEqual(ml['top10_pct_peliculas_cuota_ratings_pct'],
                               59.91684199979962, places=10)
        concentration = self.tables['concentracion_valoraciones']
        self.assertEqual(int(concentration.iloc[-1]['rango']), 9025)
        self.assertAlmostEqual(concentration.iloc[-1]['porcentaje_acumulado_valoraciones'],
                               100, places=12)
        self.assertTrue(concentration['porcentaje_acumulado_valoraciones'].is_monotonic_increasing)
        self.assertEqual(ml['peliculas_con_un_solo_rating'], 3042)

    def test_histograms_include_zero_ten_and_all_individual_ratings(self):
        notes = self.movies['vote_average'].dropna()
        tmdb = self.tables['calificaciones_tmdb']
        self.assertTrue(notes.eq(0).any())
        self.assertTrue(notes.eq(10).any())
        self.assertEqual(int(tmdb.iloc[0]['peliculas']), int((notes.ge(0) & notes.lt(.5)).sum()))
        self.assertEqual(int(tmdb.iloc[-1]['peliculas']), int((notes.ge(9.5) & notes.le(10)).sum()))
        self.assertTrue(bool(tmdb.iloc[-1]['superior_inclusivo']))
        self.assertFalse(bool(tmdb.iloc[0]['superior_inclusivo']))
        self.assertEqual(int(tmdb['peliculas'].sum()), 42537)
        self.assertAlmostEqual(tmdb['porcentaje_notas_validas'].sum(), 100, places=10)
        ml = self.tables['calificaciones_movielens']
        self.assertEqual(ml['rating'].tolist(), [.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5])
        self.assertEqual(int(ml['valoraciones'].sum()), 99810)
        self.assertAlmostEqual(ml['porcentaje_valoraciones'].sum(), 100, places=10)

    def test_financial_correlations_use_pairwise_available_sample(self):
        missing = self.tables['faltantes_catalogo'].set_index('campo')
        self.assertEqual(int(missing.loc['budget', 'n_faltantes']), 36553)
        self.assertEqual(int(missing.loc['revenue', 'n_faltantes']), 38035)
        pair = next(p for p in self.metrics['correlaciones']
                    if {p['campo_a'], p['campo_b']} == {'budget', 'revenue'})
        self.assertEqual(pair['n_pares'], 5375)
        self.assertAlmostEqual(pair['rho_spearman'], .7104717258326599, places=12)
        self.assertEqual(self.metrics['alertas']['finanzas_ambas_disponibles'], 5375)

    def test_vote_sensitivity_describes_without_filtering_catalogue(self):
        expected = {1: 42537, 5: 30881, 10: 22917, 20: 15746,
                    50: 9142, 100: 6050, 500: 2056}
        observed = {row['minimo_votos_tmdb']: row['peliculas']
                    for row in self.metrics['sensibilidad_votos']}
        self.assertEqual(observed, expected)
        at_fifty = next(row for row in self.metrics['sensibilidad_votos']
                        if row['minimo_votos_tmdb'] == 50)
        self.assertAlmostEqual(at_fifty['porcentaje_catalogo'], 20.121937798516495, places=10)
        self.assertEqual(len(self.movies), 45433)
        self.assertEqual(len(self.tables['actividad_peliculas']), 45433)

    def test_analysis_keeps_all_input_frames_unchanged(self):
        for original, current in zip(self.originals, (self.movies, self.ratings, self.links)):
            pd.testing.assert_frame_equal(original, current)

    def test_invalid_interactions_are_rejected_before_density_estimation(self):
        invalid_fk = self.ratings.head(1).copy()
        invalid_fk.loc[invalid_fk.index[0], 'tmdb_id'] = 999999999999
        with self.assertRaisesRegex(ValueError, 'fuera del catálogo'):
            validate_interactions(self.movies, invalid_fk, self.links)

        duplicated = pd.concat([self.ratings.head(1), self.ratings.head(1)], ignore_index=True)
        with self.assertRaisesRegex(ValueError, 'Parejas usuario-película repetidas'):
            validate_interactions(self.movies, duplicated, self.links)

        for value in [0, 2.25, 5.5]:
            with self.subTest(invalid_rating=value):
                invalid_scale = self.ratings.head(1).copy()
                invalid_scale.loc[invalid_scale.index[0], 'rating'] = value
                with self.assertRaisesRegex(ValueError, 'fuera de la escala'):
                    validate_interactions(self.movies, invalid_scale, self.links)

        inconsistent_link = self.ratings.head(1).copy()
        current = int(inconsistent_link.iloc[0]['tmdb_id'])
        another = int(self.movies.loc[self.movies['id'].ne(current), 'id'].iloc[0])
        inconsistent_link.loc[inconsistent_link.index[0], 'tmdb_id'] = another
        with self.assertRaisesRegex(ValueError, 'no coinciden con links_clean'):
            validate_interactions(self.movies, inconsistent_link, self.links)

    def test_report_explains_an_unestimable_correlation(self):
        metrics = copy.deepcopy(self.metrics)
        for pair in metrics['correlaciones']:
            if {pair['campo_a'], pair['campo_b']} == {'budget', 'revenue'}:
                pair['n_pares'] = 2
                pair['rho_spearman'] = None
        report = report_text(metrics, self.tables)
        self.assertIn('no estimable', report)
        self.assertNotIn('**None**', report)


class StatisticalBoundaryCases(unittest.TestCase):
    @staticmethod
    def numeric_fixture(n):
        """Caso sintético de variables numéricas; no es un catálogo entregable."""
        return pd.DataFrame({name: np.arange(1, n + 1, dtype=float) for name in NUMERIC})

    def test_spearman_ranks_each_complete_pair_not_global_columns(self):
        frame = self.numeric_fixture(6)
        frame['budget'] = [1, 2, None, 100, 90, 95]
        frame['revenue'] = [5, None, 4, 2, 1, 6]
        rho, counts, _ = correlation_tables(frame)
        # Pares completos: rangos x=(1,4,2,3), y=(3,2,1,4); correlación = 0.
        # Rankear antes de retirar las filas incompletas daría otro resultado.
        self.assertEqual(int(counts.loc['budget', 'revenue']), 4)
        self.assertAlmostEqual(rho.loc['budget', 'revenue'], 0, places=12)

    def test_ties_constants_and_insufficient_pairs_are_explicit(self):
        frame = self.numeric_fixture(4)
        frame['vote_average'] = [1, 1, 2, 3]
        frame['vote_count'] = [1, 2, 2, 3]
        frame['runtime'] = 7.0
        frame['budget'] = np.nan
        frame['popularity'] = [1, 2, np.nan, np.nan]
        rho, counts, _ = correlation_tables(frame)
        # Rangos promedio para empates: (1.5,1.5,3,4), (1,2.5,2.5,4).
        self.assertAlmostEqual(rho.loc['vote_average', 'vote_count'], 5 / 6, places=12)
        self.assertEqual(int(counts.loc['runtime', 'vote_count']), 4)
        self.assertTrue(pd.isna(rho.loc['runtime', 'vote_count']))
        self.assertEqual(int(counts.loc['budget', 'revenue']), 0)
        self.assertTrue(pd.isna(rho.loc['budget', 'revenue']))
        self.assertEqual(int(counts.loc['popularity', 'revenue']), 2)
        self.assertTrue(pd.isna(rho.loc['popularity', 'revenue']))

    def test_strict_json_preserves_zero_false_and_uses_null_for_nonfinite(self):
        value = {'ausentes': [pd.NA, pd.NaT, np.nan, np.inf, -np.inf],
                 'cero': np.float64(0), 'falso': np.bool_(False),
                 'entero': np.int64(3), 'anidado': {'decimal': np.float64(2.5)}}
        result = native(value)
        serialized = json.dumps(result, allow_nan=False)
        recovered = json.loads(serialized)
        self.assertEqual(recovered['ausentes'], [None] * 5)
        self.assertEqual(recovered['cero'], 0)
        self.assertIs(recovered['falso'], False)
        self.assertEqual(recovered['entero'], 3)
        self.assertEqual(recovered['anidado']['decimal'], 2.5)


class InputIntegrityBoundary(unittest.TestCase):
    def test_changed_input_fails_before_replacing_any_output(self):
        """Misma longitud, distinto hash: debe detenerse incluso antes de leer CSV."""
        with tempfile.TemporaryDirectory(prefix='pelis_eda_integrity_') as temporary:
            root = Path(temporary)
            outputs = {}
            for relative in INPUTS:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                if relative.endswith('schema.json'):
                    data = json.dumps({'contract_version': CONTRACT_VERSION,
                                       'source': {'dataset': 'rounakbanik/the-movies-dataset',
                                                  'version': 7}}).encode('utf-8')
                else:
                    data = b'columna\n1\n'  # Fixture de integridad, no datos del análisis.
                path.write_bytes(data)
                outputs[relative] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
            etl_manifest = root / 'reports/etl/etl_manifest.json'
            etl_manifest.parent.mkdir(parents=True)
            etl_manifest.write_text(json.dumps({'contract_version': CONTRACT_VERSION,
                                               'outputs': outputs}), encoding='utf-8')
            self.assertEqual(len(verify_inputs(root)), 4)
            tampered = root / 'data/processed/movies_clean.csv'
            tampered.write_bytes(b'columna\n2\n')
            self.assertEqual(tampered.stat().st_size, outputs['data/processed/movies_clean.csv']['bytes'])
            previous = root / 'reports/eda/eda_report.md'
            previous.parent.mkdir(parents=True)
            previous.write_text('Informe anterior que debe conservarse.\n', encoding='utf-8')
            before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            with self.assertRaisesRegex(ValueError, 'Integridad distinta del ETL'):
                run_eda(root)
            after = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
