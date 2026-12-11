"""Contratos del punto de entrada: clon sin originales, lectura y fallos visibles."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("project_cli_under_test", ROOT / "scripts/proyecto.py")
CLI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLI)


def snapshot(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): CLI.digest(p) for p in root.rglob("*") if p.is_file()}


class ProjectCliContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="pelis-cli-test-")
        cls.container = Path(cls.temporary.name)
        cls.clone = cls.container / "proyecto con espacios"
        shutil.copytree(ROOT, cls.clone, ignore=shutil.ignore_patterns(
            "raw", ".git", ".venv", "venv", "__pycache__", "*.pyc", ".ipynb_checkpoints"))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def invoke(self, *arguments):
        return subprocess.run([sys.executable, "-B", self.clone / "scripts/proyecto.py", *map(str, arguments)],
                              cwd=self.container, capture_output=True, text=True, encoding="utf-8", check=False)

    def test_root_is_accepted_before_and_after_subcommand(self):
        parser = CLI.build_parser()
        first = parser.parse_args(["--root", str(self.clone), "demo", "--json"])
        second = parser.parse_args(["demo", "--root", str(self.clone), "--json"])
        self.assertEqual(first.root, self.clone)
        self.assertEqual(first.root, second.root)
        self.assertTrue(first.json and second.json)

    def test_check_from_other_directory_needs_no_raw_and_writes_no_file(self):
        self.assertFalse((self.clone / "data/raw").exists())
        before = snapshot(self.clone)
        result = self.invoke("comprobar", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(value["status"], "ok")
        self.assertEqual(value["data"], {"movies": 45433, "ratings": 99810, "users": 671, "links": 9082})
        self.assertEqual(value["verified_outputs"], {"etl": 13, "eda": 30, "probabilistic": 19})
        self.assertFalse(value["network_required"] or value["raw_data_required"] or value["outputs_regenerated"])
        self.assertEqual(snapshot(self.clone), before)

    def test_demo_accepts_input_outside_project_and_keeps_artifacts_unchanged(self):
        source = self.container / "consulta externa.json"
        payload = {"genre": "Sci-Fi", "runtime": 120, "popularity": 10, "budget": None}
        source.write_text(json.dumps(payload), encoding="utf-8")
        before = snapshot(self.clone)
        result = self.invoke("demo", "--entrada", source.name, "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertAlmostEqual(value["probability_high_rating"], 0.3030140842476823, places=12)
        self.assertEqual(value["normalized_input"]["genres"], ["Science Fiction"])
        self.assertEqual(json.loads(source.read_text()), payload)
        self.assertEqual(snapshot(self.clone), before)

    def test_bad_demo_input_returns_error_instead_of_probability(self):
        source = self.container / "consulta invalida.json"
        source.write_text('{"genre":"Science Fiction","runtime":true,"popularity":10}', encoding="utf-8")
        result = self.invoke("demo", "--entrada", source, "--json")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("runtime", result.stderr)

    def test_etl_hash_mismatch_is_detected_before_downstream_commands(self):
        target = self.clone / "reports/etl/rejected_movies.csv"
        original = target.read_bytes()
        try:
            target.write_bytes(original + b"\n")
            with patch.object(CLI, "run_child") as child:
                with self.assertRaisesRegex(CLI.ProjectError, "distinto del manifiesto ETL"):
                    CLI.check_project(self.clone, {})
                child.assert_not_called()
        finally:
            target.write_bytes(original)

    def test_manifest_paths_cannot_leave_project(self):
        for path in ["reports/etl/../../outside.csv", "/tmp/outside.csv", "reports\\etl\\x.csv"]:
            with self.subTest(path=path), self.assertRaises(CLI.ProjectError):
                CLI.checked_file(self.clone, path, ("reports/etl/",))

    def test_complete_tests_require_raw_and_do_not_start_a_partial_suite(self):
        with patch.object(CLI, "run_child") as child:
            with self.assertRaisesRegex(CLI.ProjectError, "adquirir_datos.py"):
                CLI.run_tests(self.clone, complete=True)
            child.assert_not_called()

    def test_offline_reproduction_requires_raw_before_any_write(self):
        before = snapshot(self.clone)
        with patch.object(CLI, "run_child") as child:
            with self.assertRaisesRegex(CLI.ProjectError, "originales verificados"):
                CLI.reproduce(self.clone, offline=True)
            child.assert_not_called()
        self.assertEqual(snapshot(self.clone), before)

    def test_reproduction_stops_at_first_failed_step_and_never_forces_sources(self):
        calls = []
        def child(root, arguments, label, *, capture):
            calls.append((arguments, label))
            if len(calls) == 2:
                raise CLI.ProjectError("fallo de auditoría", exit_code=17)
            return ""
        with patch.object(CLI, "run_child", side_effect=child), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CLI.ProjectError) as caught:
                CLI.reproduce(self.clone, offline=False)
        self.assertEqual(caught.exception.exit_code, 17)
        self.assertEqual(len(calls), 2)
        self.assertTrue(str(calls[0][0][0]).endswith("scripts/adquirir_datos.py"))
        self.assertNotIn("--force", calls[0][0])

    def test_child_exit_code_and_diagnostic_are_preserved(self):
        result = subprocess.CompletedProcess(["python"], 17, stdout="salida parcial", stderr="causa concreta")
        with patch.object(CLI.subprocess, "run", return_value=result) as execute:
            with self.assertRaisesRegex(CLI.ProjectError, "causa concreta") as caught:
                CLI.run_child(self.clone, ["script.py"], "operación de prueba")
        self.assertEqual(caught.exception.exit_code, 17)
        self.assertEqual(execute.call_args.kwargs["cwd"], self.clone)
        self.assertEqual(execute.call_args.kwargs["env"]["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertIn("-B", execute.call_args.args[0])

    def test_unittest_driver_reports_skips_and_complete_mode_rejects_them(self):
        # Suite sintética: comprueba el contrato del ejecutor, no resultados del modelo.
        with tempfile.TemporaryDirectory(prefix="pelis-driver-test-") as temporary:
            root = Path(temporary)
            (root / "tests").mkdir()
            (root / "tests/test_sample.py").write_text(
                "import unittest\nclass Example(unittest.TestCase):\n"
                "    @unittest.skip('fixture sintética')\n    def test_skipped(self): pass\n", encoding="utf-8")
            standard = CLI.run_child(root, ["-c", CLI.TEST_DRIVER, root, "0"], "suite sintética")
            self.assertIn("0 aprobadas", standard)
            self.assertIn("1 omitidas", standard)
            with self.assertRaisesRegex(CLI.ProjectError, "no haya pruebas omitidas"):
                CLI.run_child(root, ["-c", CLI.TEST_DRIVER, root, "1"], "suite sintética completa")

    def test_environment_reports_missing_or_different_core_dependencies(self):
        actual_version = CLI.importlib.metadata.version
        def wrong_scipy(name):
            return "0.0" if name == "scipy" else actual_version(name)
        with patch.object(CLI.importlib.metadata, "version", side_effect=wrong_scipy):
            with self.assertRaisesRegex(CLI.ProjectError, "scipy: instalado 0.0") as caught:
                CLI.check_environment(self.clone)
        self.assertIn("requirements.txt", str(caught.exception))
        with patch.object(CLI.sys, "version_info", (3, 14, 0)):
            with self.assertRaisesRegex(CLI.ProjectError, "Python 3.12 de 64 bits"):
                CLI.check_environment(self.clone)


if __name__ == "__main__":
    unittest.main()
