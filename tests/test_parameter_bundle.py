# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Integration gates for the complete offline parameter bundle.

Run with Python 3.10+ (standard library only):
    python3 -B -m unittest discover -s tests -p test_parameter_bundle.py -v

The real command runs in disposable source-only projects with Python network
operations and external commands blocked. These tests check reconstruction,
installation and provenance; they do not run Rust calculations.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
COMMAND = Path("tools/scripts/parameters.py")
CANONICAL = Path("data/parameters")
EMBEDDED_FILES = (
    "src/formula/eeqbc_data.rs",
    "src/formula/d4srev/model.rs",
    "src/formula/charge.rs",
    "src/solvation/cosmors.rs",
)
TAMPER_TARGETS = (
    "third_party/vendor/axtb-0.2.0/crates/gxtb/tests/reference_v2/params/hamiltonian.json",
    "third_party/vendor/xtb-6.8.0/include/param_alpb_water.fh",
    "third_party/vendor/dftd4-4.3.1/src/dftd4/reference.inc",
    "third_party/vendor/cpcmx-1.1.0/DB/gtb/crs.param_ot",
    "third_party/vendor/numsa-0.2.0/src/smd/init.f90",
)
INJECTED_FAILURE = "INJECTED_PARAMETER_INSTALL"

# Exercise the command, including argument parsing and its error status, in a
# fresh interpreter. No converter helper is used to calculate expected results.
OFFLINE_RUNNER = r"""
import errno, os, runpy, sys
from pathlib import Path

def offline_only(event, args):
    if event.startswith("socket.") or event in (
        "subprocess.Popen", "os.system", "os.posix_spawn", "os.exec", "os.fork"
    ):
        raise RuntimeError("parameter bundle test forbids network and external commands")

sys.addaudithook(offline_only)
inject_failure = sys.argv[1] == "fail-install"
script = Path(sys.argv[2]).resolve()
sys.argv = sys.argv[2:]
sys.path.insert(0, str(script.parent))
root = script.parents[2]
canonical = root / "data/parameters"
original_replace = os.replace
failure_reached = False

def replace_with_one_failure(source, destination, *args, **kwargs):
    global failure_reached
    source, destination = Path(source), Path(destination)
    if (not failure_reached and destination == canonical
            and source.name.startswith(".parameters-stage-")):
        # The backup must already exist when publication fails.
        assert (source / "acp.tsv").is_file()
        assert not canonical.exists()
        assert any(canonical.parent.glob(".parameters-backup-*"))
        failure_reached = True
        raise OSError(errno.EIO, "INJECTED_PARAMETER_INSTALL")
    return original_replace(source, destination, *args, **kwargs)

if inject_failure:
    os.replace = replace_with_one_failure
try:
    runpy.run_path(str(script), run_name="__main__")
finally:
    if inject_failure and not failure_reached:
        raise AssertionError("the intended installation failure was not reached")
"""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_hashes(directory: Path) -> dict[str, str]:
    return {path.relative_to(directory).as_posix(): digest(path.read_bytes())
            for path in sorted(directory.rglob("*")) if path.is_file()}


def snapshot(directory: Path) -> dict[str, tuple]:
    """Record all entries without following links or opening special files."""
    result = {}
    for path in sorted(directory.rglob("*")):
        info = path.lstat()
        relative = path.relative_to(directory).as_posix()
        if stat.S_ISLNK(info.st_mode):
            result[relative] = ("symlink", os.readlink(path), info.st_mtime_ns,
                                stat.S_IMODE(info.st_mode))
        elif stat.S_ISREG(info.st_mode):
            result[relative] = ("file", digest(path.read_bytes()), info.st_mtime_ns,
                                stat.S_IMODE(info.st_mode))
        elif stat.S_ISDIR(info.st_mode):
            result[relative] = ("directory", stat.S_IMODE(info.st_mode))
        else:
            result[relative] = ("special", stat.S_IFMT(info.st_mode), info.st_mtime_ns,
                                stat.S_IMODE(info.st_mode), info.st_rdev)
    return result


def add_protected_entry(directory: Path, held: Path, kind: str) -> Path:
    """Add one unrelated entry or replace an expected entry, retaining its data."""
    held.mkdir(parents=True)
    names = {
        "extra_file": "custom.tsv", "hidden_file": ".keep",
        "empty_directory": "custom-empty", "hidden_empty_directory": ".keep-empty",
        "expected_file_symlink": "acp.tsv",
        "expected_directory_symlink": "solvation/cosmors",
        "unexpected_symlink": ".external-link", "dangling_symlink": ".dangling-link",
        "expected_file_fifo": "acp.tsv",
    }
    target = directory / names[kind]
    if kind in ("extra_file", "hidden_file"):
        target.write_bytes(b"user-owned content that must survive refusal\n")
    elif kind in ("empty_directory", "hidden_empty_directory"):
        target.mkdir()
    elif kind in ("expected_file_symlink", "expected_directory_symlink", "expected_file_fifo"):
        saved = held / "original"
        target.rename(saved)
        if kind == "expected_file_fifo":
            os.mkfifo(target)
        else:
            target.symlink_to(saved, target_is_directory=kind == "expected_directory_symlink")
    elif kind == "unexpected_symlink":
        saved = held / "external.txt"
        saved.write_bytes(b"external symlink target must remain unchanged\n")
        target.symlink_to(saved)
    elif kind == "dangling_symlink":
        target.symlink_to(held / "absent")
    return target


def copy_source_only(destination: Path, source: Path = ROOT) -> Path:
    """Copy pinned inputs and four consumers, without installed data."""
    destination.mkdir(parents=True)
    for relative in ("tools/scripts", "third_party/vendor"):
        shutil.copytree(source / relative, destination / relative,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for relative in EMBEDDED_FILES:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
    return destination


def invoke(root: Path, *arguments: object, fail_install=False):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-B", "-c", OFFLINE_RUNNER,
         "fail-install" if fail_install else "normal",
         str(root / COMMAND), *(str(argument) for argument in arguments)],
        cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=90,
    )


class ParameterBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="gxtb-parameter-bundle-test-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.workspace = Path(cls.temporary.name)
        cls.isolated = copy_source_only(cls.workspace / "source-only")
        cls.first, cls.second = cls.workspace / "first", cls.workspace / "second"
        for output in (cls.first, cls.second):
            result = invoke(cls.isolated, "--output", output)
            if result.returncode:
                raise AssertionError(result.stdout + result.stderr)
        cls.expected = file_hashes(cls.first)
        cls.manifest = json.loads((cls.first / "manifest.json").read_text(encoding="utf-8"))

    def make_root(self, *, install=True):
        root = copy_source_only(self.workspace / self._testMethodName, self.isolated)
        if install:
            shutil.copytree(self.first, root / CANONICAL)
        return root

    def assert_success(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_offline_reconstruction_without_installed_data_is_deterministic(self):
        self.assertFalse((self.isolated / "data").exists())
        self.assertFalse((self.isolated / "python").exists())
        self.assertEqual(self.expected, file_hashes(self.second))
        self.assertEqual(len(self.expected), 148)
        table_hashes = {name: value for name, value in self.expected.items()
                        if name.endswith((".tsv", ".dat"))}
        current_tables = {name: value for name, value in file_hashes(ROOT / CANONICAL).items()
                          if name.endswith((".tsv", ".dat"))}
        self.assertEqual(len(table_hashes), 146)
        self.assertEqual(table_hashes, current_tables)
        self.assertEqual(set(self.expected) - set(table_hashes),
                         {"manifest.json", "provenance.json"})

    def test_write_creates_only_the_canonical_installation(self):
        root = self.make_root(install=False)
        self.assertFalse((root / CANONICAL).exists())
        result = invoke(root, "--write")
        self.assert_success(result)
        self.assertFalse((root / "python/gxtb_rs/data/parameters").exists())
        self.assertEqual(json.loads(result.stdout)["mode"], "write")
        self.assertEqual(file_hashes(root / CANONICAL), self.expected)
        before = snapshot(root)
        result = invoke(root)  # The default operation must be read-only checking.
        self.assert_success(result)
        self.assertEqual(json.loads(result.stdout)["mode"], "check")
        self.assertEqual(snapshot(root), before)

    def test_default_check_detects_baseline_and_solvation_drift_without_writing(self):
        root = self.make_root()
        for name in ("acp.tsv", "solvation/cosmors/smd_xtb_other.dat"):
            with self.subTest(file=name):
                target = root / CANONICAL / name
                original = target.read_bytes()
                target.write_bytes(original + b"\n# deliberate installed-data drift\n")
                before = snapshot(root)
                result = invoke(root)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(str(target), result.stderr)
                self.assertEqual(snapshot(root), before)
                target.write_bytes(original)

    def test_default_check_rejects_missing_and_unexpected_files(self):
        root = self.make_root()
        for problem in ("missing", "unexpected"):
            with self.subTest(problem=problem):
                target = root / CANONICAL / ("solvation/cosmors/smd_radii.tsv"
                                            if problem == "missing" else "extra.tsv")
                original = target.read_bytes() if problem == "missing" else None
                if original is None:
                    target.write_bytes(b"unexpected local parameter file\n")
                else:
                    target.unlink()
                before = snapshot(root)
                result = invoke(root)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(target.name, result.stderr)
                self.assertEqual(snapshot(root), before)
                if original is None:
                    target.unlink()
                else:
                    target.write_bytes(original)

    def test_tampered_sources_stop_write_before_installation_changes(self):
        root = self.make_root()
        # Preserve distinguishable old bytes if verification or publication fails.
        (root / CANONICAL / "acp.tsv").write_bytes(b"old parameter data\n")
        for relative in TAMPER_TARGETS:
            with self.subTest(source=relative):
                target = root / relative
                original = target.read_bytes()
                target.write_bytes(original + b"\n")  # Valid text, invalid pinned hash.
                before = snapshot(root)
                result = invoke(root, "--write")
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn(target.name, result.stderr)
                self.assertEqual(snapshot(root), before)
                target.write_bytes(original)

    def test_install_failure_restores_the_previous_tree(self):
        root = self.make_root()
        (root / CANONICAL / "acp.tsv").write_bytes(b"old parameter data\n")
        before = snapshot(root)
        result = invoke(root, "--write", fail_install=True)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn(INJECTED_FAILURE, result.stderr)
        # The snapshot includes hidden paths, so successful rollback must also
        # clean up its staging and backup directories after restoring old bytes.
        self.assertEqual(snapshot(root), before)

    def test_unrelated_and_nonregular_entries_are_refused_and_preserved(self):
        root = self.make_root(install=False)
        output = self.workspace / (self._testMethodName + "-output")
        kinds = ["extra_file", "hidden_file", "empty_directory", "hidden_empty_directory"]
        if hasattr(os, "symlink"):
            kinds += ["expected_file_symlink", "expected_directory_symlink",
                      "unexpected_symlink", "dangling_symlink"]
        if hasattr(os, "mkfifo"):
            kinds.append("expected_file_fifo")
        for kind in kinds:
            with self.subTest(entry=kind):
                shutil.copytree(self.first, root / CANONICAL)
                shutil.copytree(self.first, output)
                held = root / "held-entries"
                try:
                    blocked = add_protected_entry(root / CANONICAL, held / "canonical", kind)
                    output_blocked = add_protected_entry(output, held / "output", kind)
                    for mode, arguments, status, entry in (
                        ("check", ("--check",), 1, blocked),
                        ("write", ("--write",), 2, blocked),
                        ("output", ("--output", output), 2, output_blocked),
                    ):
                        with self.subTest(operation=mode):
                            before = snapshot(root), snapshot(output)
                            result = invoke(root, *arguments)
                            self.assertEqual(result.returncode, status, result.stdout + result.stderr)
                            self.assertIn(entry.name, result.stderr)
                            if mode != "check":
                                self.assertIn("refusing to replace unrelated or non-regular", result.stderr)
                            self.assertEqual((snapshot(root), snapshot(output)), before)
                finally:
                    for path in (root / CANONICAL, output, held):
                        if path.exists():
                            shutil.rmtree(path)

    def test_identical_code_in_an_explicit_source_only_root_is_accepted(self):
        root = self.make_root(install=False)
        executing_before = snapshot(self.isolated)
        result = invoke(self.isolated, "--root", root, "--write")
        self.assert_success(result)
        self.assertEqual(file_hashes(root / CANONICAL), self.expected)
        self.assertFalse((self.isolated / CANONICAL).exists())
        self.assertEqual(snapshot(self.isolated), executing_before)

    def test_different_generator_code_in_explicit_root_prevents_publication(self):
        root = self.make_root()
        output = self.workspace / (self._testMethodName + "-output")
        changes = (
            ("modify", "tools/scripts/parameters.py"),
            ("modify", "tools/scripts/import_axtb_parameters.py"),
            ("modify", "tools/scripts/axtb_import/core.py"),
            ("modify", "tools/scripts/solvation_source_checks/render.py"),
            ("add", "tools/scripts/axtb_import/unexecuted_generator.py"),
            ("remove", "tools/scripts/solvation_source_checks/render.py"),
        )
        for operation, relative in changes:
            with self.subTest(change=operation, generator=relative):
                target = root / relative
                original = target.read_bytes() if target.exists() else None
                try:
                    if operation == "remove":
                        target.unlink()
                    else:
                        target.write_bytes((original or b"") + b"\n# Different generator checkout.\n")
                    for mode, arguments in (("write", ("--write",)),
                                            ("output", ("--output", output))):
                        with self.subTest(operation=mode):
                            before = snapshot(root), snapshot(self.isolated)
                            self.assertFalse(output.exists())
                            result = invoke(self.isolated, "--root", root, *arguments)
                            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                            self.assertIn("generator code differs", result.stderr)
                            self.assertIn(relative, result.stderr)
                            self.assertEqual((snapshot(root), snapshot(self.isolated)), before)
                            self.assertFalse(output.exists())
                finally:
                    if original is None:
                        target.unlink(missing_ok=True)
                    else:
                        target.write_bytes(original)

    def test_manifest_covers_tables_arrays_and_distinct_model_sources(self):
        manifest = self.manifest
        data_names = {name for name in self.expected if name.endswith((".tsv", ".dat"))}
        self.assertEqual(set(manifest["files"]), data_names)
        self.assertEqual(manifest["summary"]["installed_files_per_tree"], 148)
        self.assertEqual(manifest["summary"]["data_files"], 146)
        self.assertEqual(set(manifest["sources"]), {"axtb", "xtb", "dftd4", "cpcmx", "numsa"})
        for name, entry in manifest["files"].items():
            with self.subTest(file=name):
                content = (self.first / name).read_bytes()
                self.assertEqual(entry["sha256"], digest(content))
                self.assertEqual(entry["bytes"], len(content))
                for field in ("family", "model", "format", "storage_convention"):
                    self.assertTrue(entry[field].strip(), field)
                self.assertTrue(entry["sources"])
                for source in entry["sources"]:
                    origin = source["origin"]
                    if origin == "local":
                        expected_hash = digest((self.isolated / source["path"]).read_bytes())
                    else:
                        self.assertIn(origin, manifest["sources"])
                        lock_path = manifest["sources"][origin]["source_lock"]
                        lock = json.loads((self.isolated / lock_path).read_text(encoding="utf-8"))
                        if "sources" in lock:
                            lock = lock["sources"][origin]
                        expected_hash = lock["files"][source["path"]]
                    self.assertEqual(source["sha256"], expected_hash)

        # Read array identities from the generated TSV interface independently.
        arrays = {}
        for path in sorted(self.first.glob("*.tsv")):
            with path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    name = row["name"]
                    entry = arrays.setdefault(name, {"file": path.name, "count": 0})
                    self.assertEqual(entry["file"], path.name)
                    entry["count"] += 1
        self.assertEqual(len(arrays), 151)
        self.assertEqual(sum(entry["count"] for entry in arrays.values()), 83415)
        indexed_arrays = [name for entry in manifest["files"].values()
                          for name in entry.get("array_names", [])]
        self.assertEqual(len(indexed_arrays), 151)
        self.assertEqual(set(indexed_arrays), set(arrays))
        self.assertEqual(manifest["baseline"]["arrays"], 151)
        for name, entry in arrays.items():
            self.assertIn(name, manifest["files"][entry["file"]]["array_names"])

        for family, suffix in (("crs", "tsv"), ("smd", "dat")):
            gtb = manifest["files"][f"solvation/cosmors/{family}_gtb_other.{suffix}"]
            xtb = manifest["files"][f"solvation/cosmors/{family}_xtb_other.{suffix}"]
            self.assertNotEqual(gtb["model"], xtb["model"])
            self.assertTrue(any(s["path"].startswith("DB/gtb/") for s in gtb["sources"]))
            self.assertTrue(any(s["path"].startswith("DB/xtb/") for s in xtb["sources"]))
        self.assertEqual({s["origin"] for s in manifest["files"][
            "solvation/cosmors/smd_radii.tsv"]["sources"]}, {"numsa"})

        embedded = manifest["embedded_checks"]
        axtb, covalent = embedded["axtb"], embedded["cpcmx"]
        self.assertEqual(len(axtb) + 1, 8)
        self.assertEqual(embedded["array_count"], 8)
        self.assertEqual(sum(entry["compared_count"] for entry in axtb) + covalent["count"], 5958)
        self.assertEqual(embedded["compared_values"], 5958)
        for entry in [*axtb, covalent]:
            self.assertEqual(entry["bit_differences"], 0)
            self.assertIn(entry["source_id"], manifest["sources"])
            self.assertTrue(entry["model"])
        raw_radii = next(entry for entry in axtb if entry["local_symbol"] == "VDWRAD_PACKED")
        self.assertIn("Angstrom", raw_radii["storage_convention"])
        self.assertTrue(any("bohr" in text for text in
                            manifest["files"]["aes_mrad.tsv"]["transformations"]))


if __name__ == "__main__":
    unittest.main()
