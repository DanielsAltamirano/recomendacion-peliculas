"""Contratos del inventario y de las vistas Git, con repositorios temporales."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
MODULE_PATH = PROJECT / "scripts/verificar_entrega.py"
spec = importlib.util.spec_from_file_location("delivery_under_test", MODULE_PATH)
delivery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(delivery)


@unittest.skipUnless(shutil.which("git"), "La comprobación de entrega requiere Git instalado")
class DeliverySnapshotContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="pelis-delivery-")
        self.addCleanup(self.temporary.cleanup)
        self.parent = Path(self.temporary.name)
        self.root = self.parent / "repo con espacios"
        self.root.mkdir()
        self.git("init", "-q", "-b", "cris")
        self.git("config", "user.name", "Fixture de pruebas")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "core.autocrlf", "false")
        self.put("README.md", "Proyecto de prueba\n")
        self.put(".gitignore", ".env\n.venv/\n__pycache__/\ndata/raw/*.csv\n")
        self.put(".gitattributes", "* text eol=lf\n")
        self.put("backend/model.py", "VALUE = 1\n")
        self.put("data/processed/data.csv", "id,value\n1,2\n")
        self.document("config/model.json", {"threshold": 7})
        self.document("models/probabilistic/model.json", {"p": 0.3})
        self.document("reports/eda/metrics.json", {"rows": 1})
        self.document("reports/etl/etl_manifest.json", {
            "outputs": {"data/processed/data.csv": self.fingerprint("data/processed/data.csv")}})
        self.document("reports/eda/eda_manifest.json", {
            "inputs": {"data/processed/data.csv": self.fingerprint("data/processed/data.csv")},
            "implementation": {"backend/model.py": self.fingerprint("backend/model.py")["sha256"]},
            "outputs": {"metrics.json": self.fingerprint("reports/eda/metrics.json")}})
        self.document("models/probabilistic/manifest.json", {
            "inputs": {"data/processed/data.csv": self.fingerprint("data/processed/data.csv")},
            "configuration": {"config/model.json": self.fingerprint("config/model.json")["sha256"]},
            "implementation": {"backend/model.py": self.fingerprint("backend/model.py")["sha256"]},
            "outputs": {"models/probabilistic/model.json": self.fingerprint("models/probabilistic/model.json")}})
        self.document("config/team_delivery.json", {
            "schema_version": 1,
            "required_paths": ["README.md", ".gitignore", ".gitattributes", "config/team_delivery.json"],
            "manifests": [
                {"path": "reports/etl/etl_manifest.json", "kind": "etl"},
                {"path": "reports/eda/eda_manifest.json", "kind": "eda"},
                {"path": "models/probabilistic/manifest.json", "kind": "probabilistic"}]})
        self.git("add", "-A")
        self.git("commit", "-qm", "Fixture")

    def git(self, *args, root=None):
        result = subprocess.run(["git", "-C", str(root or self.root), *args], capture_output=True, text=True)
        if result.returncode:
            raise AssertionError(result.stderr)
        return result.stdout.strip()

    def put(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value.encode("utf-8") if isinstance(value, str) else value)

    def document(self, relative, value):
        self.put(relative, json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    def fingerprint(self, relative):
        value = (self.root / relative).read_bytes()
        return {"sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value)}

    def tree_hashes(self):
        return {p.relative_to(self.root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.root.rglob("*") if p.is_file()}

    def test_complete_local_index_and_commit_have_matching_scope(self):
        counts = []
        for mode in ("working", "staged", "committed"):
            result = delivery.check_delivery(self.root, mode=mode)
            self.assertTrue(result["ready"], result)
            self.assertTrue(any("origin" in warning for warning in result["warnings"]))
            counts.append(result["required_files"])
            self.assertEqual(result["fingerprinted_files"], 5)
        self.assertEqual(len(set(counts)), 1)

    def test_cli_is_read_only_from_an_unrelated_directory_and_hides_remote_url(self):
        self.git("remote", "add", "origin", "https://example.invalid/do-not-print-this-url.git")
        before = self.tree_hashes()
        result = subprocess.run([sys.executable, str(MODULE_PATH), "--root", str(self.root), "--staged", "--json"],
                                cwd=self.parent, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(json.loads(result.stdout)["ready"])
        self.assertNotIn("do-not-print-this-url", result.stdout + result.stderr)
        self.assertEqual(before, self.tree_hashes())

    def test_file_present_locally_but_absent_from_index_is_not_shareable(self):
        self.git("rm", "--cached", "README.md")
        self.assertTrue((self.root / "README.md").is_file())
        local = delivery.check_delivery(self.root)
        staged = delivery.check_delivery(self.root, mode="staged")
        self.assertFalse(local["ready"])
        self.assertIn("README.md", local["not_versioned_paths"])
        self.assertIn("README.md", staged["missing_paths"])
        self.assertTrue(delivery.check_delivery(self.root, mode="committed")["ready"])

    def test_staged_bytes_are_validated_instead_of_only_working_tree(self):
        self.put("backend/model.py", "VALUE = 2\n")
        self.git("add", "--", "backend/model.py")
        result = delivery.check_delivery(self.root, mode="staged")
        self.assertFalse(result["ready"])
        self.assertIn("backend/model.py", result["hash_mismatch_paths"])
        self.assertTrue(delivery.check_delivery(self.root, mode="committed")["ready"])

    def test_local_changes_after_staging_are_explicit(self):
        self.put("README.md", "Edición pendiente\n")
        result = delivery.check_delivery(self.root, mode="staged")
        self.assertFalse(result["ready"])
        self.assertIn("README.md", result["unstaged_paths"])
        self.assertTrue(delivery.check_delivery(self.root, mode="committed")["ready"])

    def test_snapshot_uses_its_own_inventory(self):
        config = self.root / "config/team_delivery.json"
        old = json.loads(config.read_text(encoding="utf-8"))
        original_paths, _ = delivery.inventory(delivery.Snapshot(self.root, "staged"))
        old["required_paths"].remove("README.md")
        self.document("config/team_delivery.json", old)
        staged_paths, _ = delivery.inventory(delivery.Snapshot(self.root, "staged"))
        working_paths, _ = delivery.inventory(delivery.Snapshot(self.root, "working"))
        self.assertEqual(original_paths, staged_paths)
        self.assertNotIn("README.md", working_paths)
        self.assertIn("README.md", staged_paths)

    def test_ignored_files_already_in_git_are_detected(self):
        local_paths = [".env", ".venv/pyvenv.cfg", "data/raw/movies_metadata.csv",
                       "__pycache__/module.pyc", "Respaldos/transaction.json"]
        for rel in local_paths:
            self.put(rel, "fixture\n")
            self.git("add", "-f", "--", rel)
        result = delivery.check_delivery(self.root, mode="staged")
        found = {item["path"] for item in result["forbidden_versioned_paths"]}
        self.assertFalse(result["ready"])
        self.assertEqual(found, set(local_paths))
        self.assertTrue(delivery.check_delivery(self.root, mode="committed")["ready"])

    def test_work_on_unrelated_team_files_is_preserved_and_out_of_scope(self):
        self.put("frontend/ui.txt", "Trabajo del equipo\n")
        self.git("add", "frontend/ui.txt")
        self.git("commit", "-qm", "Fixture adicional")
        self.put("frontend/ui.txt", "Cambio sin preparar\n")
        self.put("frontend/nuevo.txt", "Otro cambio\n")
        self.put(".env.example", "PUBLIC_OPTION=example\n")
        self.git("add", ".env.example")
        before = self.tree_hashes()
        self.assertTrue(delivery.check_delivery(self.root, mode="staged")["ready"])
        self.assertEqual(before, self.tree_hashes())

    def test_branch_policy_is_explicit_and_ci_can_allow_other_branches(self):
        self.git("checkout", "-qb", "feature/interface")
        self.assertFalse(delivery.check_delivery(self.root)["ready"])
        self.assertTrue(delivery.check_delivery(self.root, branch=None)["ready"])
        self.assertTrue(delivery.check_delivery(self.root, branch="feature/interface")["ready"])

    def test_git_nonregular_entries_are_rejected_without_following_links(self):
        oid = self.git("rev-parse", "HEAD:README.md")
        self.git("update-index", "--cacheinfo", f"120000,{oid},README.md")
        result = delivery.check_delivery(self.root, mode="staged")
        self.assertFalse(result["ready"])
        self.assertIn("README.md", result["nonregular_paths"])

    def test_unsafe_paths_and_conflicting_manifests_are_rejected(self):
        for name in ("../outside", "/absolute", "C:/secret", ".git/config", "a\\b", "line\nbreak", "."):
            with self.subTest(path=name), self.assertRaises(delivery.DeliveryError):
                delivery.safe_path(name)
        manifest = self.root / "reports/eda/eda_manifest.json"
        value = json.loads(manifest.read_text(encoding="utf-8"))
        value["inputs"]["data/processed/data.csv"]["sha256"] = "0" * 64
        self.document("reports/eda/eda_manifest.json", value)
        with self.assertRaisesRegex(delivery.DeliveryError, "no coinciden"):
            delivery.check_delivery(self.root)

    def test_checkout_with_autocrlf_keeps_artifact_hashes(self):
        clone = self.parent / "clone autocrlf"
        result = subprocess.run(["git", "clone", "-q", "--no-checkout", "--config", "core.autocrlf=true",
                                 str(self.root), str(clone)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.git("checkout", "-q", "cris", root=clone)
        result = delivery.check_delivery(clone)
        self.assertTrue(result["ready"], result)

    def test_path_listing_has_no_status_noise_and_nested_roots_are_rejected(self):
        result = subprocess.run([sys.executable, str(MODULE_PATH), "--root", str(self.root), "--paths"],
                                cwd=self.parent, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        paths = result.stdout.splitlines()
        self.assertEqual(paths, sorted(set(paths)))
        self.assertIn("data/processed/data.csv", paths)
        self.assertNotIn("data/raw/movies_metadata.csv", paths)
        self.assertTrue(all((self.root / path).is_file() for path in paths))
        with self.assertRaisesRegex(delivery.DeliveryError, "raíz exacta"):
            delivery.Snapshot(self.root / "backend", "working")


if __name__ == "__main__":
    unittest.main()
