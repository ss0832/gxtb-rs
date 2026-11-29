# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Migration integrity gates, independent of the converter's Python modules.

Run with Python 3.11+ (stdlib only):
    python3 -m unittest discover -s tests -p test_axtb_parameter_import.py -v

These checks verify the data interface, axtb/DFT-D4 provenance and xtb
cross-checks, rejection of stale inputs, and offline reconstruction without
any legacy parameter tree. They distinguish empty reference storage from
fitted zero values. They do not replace numerical Rust energy/gradient tests.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[1]
IMPORTER = Path("tools/scripts/import_axtb_parameters.py")
VENDOR = Path("third_party/vendor/axtb-0.2.0")
XTB_VENDOR = Path("third_party/vendor/xtb-6.8.0")
DFTD4_VENDOR = Path("third_party/vendor/dftd4-4.3.1")
SCHEMA = Path("tools/scripts/axtb_import/schema.json")
LOCK = Path("tools/scripts/axtb_import/upstream.lock.json")
XTB_LOCK = Path("tools/scripts/axtb_import/xtb.lock.json")
DFTD4_LOCK = Path("tools/scripts/axtb_import/dftd4.lock.json")
XTB_CHARGE_ARRAYS = {"dftq", "dfth", "gffq", "gffh", "pbcq", "pbch"}
XTB_ARRAYS = XTB_CHARGE_ARRAYS | {"seccnd3"}
DFTD4_CHARGE_ARRAYS = XTB_CHARGE_ARRAYS | {"eeqbcq", "eeqbch"}
DFTD4_ARRAYS = DFTD4_CHARGE_ARRAYS | {"seccnd3"}
REMOVED_COVERAGE_ARRAY = "xtb680_diagnostic_refn"
SOURCE_TO_DAMAGE = Path("crates/gxtb/tests/reference_v2/params/hamiltonian.json")
XTB_SOURCE_TO_DAMAGE = Path("include/param_ref.fh")
DFTD4_SOURCE_TO_DAMAGE = Path("src/dftd4/reference.inc")

# Exercise the real CLI with Python networking disabled. No importer helper is
# imported by the test: numeric hashes below are computed from the written TSVs.
OFFLINE_RUNNER = """
import runpy, socket, sys
from pathlib import Path
def no_network(*args, **kwargs):
    raise RuntimeError("migration test forbids network access")
socket.socket = no_network
socket.create_connection = no_network
socket.getaddrinfo = no_network
script = Path(sys.argv[1]).resolve()
sys.argv = sys.argv[1:]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name="__main__")
"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_tree(directory: Path) -> dict[str, str]:
    """Include all files, even hidden/temporary ones, when checking mutations."""
    return {
        path.relative_to(directory).as_posix(): sha256(path.read_bytes())
        for path in sorted(directory.rglob("*")) if path.is_file()
    }


def read_arrays(directory: Path) -> dict[str, dict]:
    """Independently read the public TSV interface and pack its numeric bits."""
    arrays = {}
    for path in sorted(directory.glob("*.tsv")):
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle, delimiter="\t")
            if next(reader, None) != ["name", "kind", "index0", "value"]:
                raise AssertionError(f"invalid header: {path.name}")
            for line_number, row in enumerate(reader, start=2):
                if len(row) != 4:
                    raise AssertionError(f"invalid row: {path.name}:{line_number}")
                name, kind, index, text = row
                if kind not in ("float64", "int32"):
                    raise AssertionError(f"unknown kind: {name}: {kind}")
                entry = arrays.setdefault(name, {
                    "file": path.name, "kind": kind, "values": [], "bytes": bytearray(),
                })
                if (entry["file"] != path.name or entry["kind"] != kind
                        or int(index) != len(entry["values"])):
                    raise AssertionError(f"duplicate, reordered or mixed array: {name}[{index}]")
                if kind == "float64":
                    value = float(text)
                    if not math.isfinite(value):
                        raise AssertionError(f"nonfinite parameter: {name}[{index}]")
                    encoded = struct.pack("<d", value)
                else:
                    value = int(text)
                    encoded = struct.pack("<i", value)  # also rejects out-of-range integers
                entry["values"].append(value)
                entry["bytes"].extend(encoded)
    for entry in arrays.values():
        entry["count"] = len(entry["values"])
        entry["values_sha256"] = sha256(entry.pop("bytes"))
    return arrays


def copy_pipeline(destination: Path) -> Path:
    """Copy conversion inputs only: no old TSVs, Python package, or oracle data."""
    destination.mkdir(parents=True)
    (destination / "tools/scripts").mkdir(parents=True)
    shutil.copy2(ROOT / IMPORTER, destination / IMPORTER)
    shutil.copytree(ROOT / "tools/scripts/axtb_import", destination / "tools/scripts/axtb_import",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / VENDOR, destination / VENDOR)
    shutil.copytree(ROOT / XTB_VENDOR, destination / XTB_VENDOR)
    shutil.copytree(ROOT / DFTD4_VENDOR, destination / DFTD4_VENDOR)
    return destination


def invoke(root: Path, *args: object) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-c", OFFLINE_RUNNER, str(root / IMPORTER),
         *(str(arg) for arg in args)],
        cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=90,
    )


class AxtbParameterImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads((ROOT / SCHEMA).read_text(encoding="utf-8"))
        cls.lock = json.loads((ROOT / LOCK).read_text(encoding="utf-8"))
        cls.xtb_lock = json.loads((ROOT / XTB_LOCK).read_text(encoding="utf-8"))
        cls.dftd4_lock = json.loads((ROOT / DFTD4_LOCK).read_text(encoding="utf-8"))
        cls.temp = tempfile.TemporaryDirectory(prefix="gxtb-axtb-import-test-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.workspace = Path(cls.temp.name)
        cls.isolated = copy_pipeline(cls.workspace / "isolated")
        cls.first = cls.workspace / "first"
        cls.second = cls.workspace / "second"
        for output in (cls.first, cls.second):
            result = invoke(cls.isolated, "--output", output)
            if result.returncode:
                raise AssertionError(result.stdout + result.stderr)
        cls.arrays = read_arrays(cls.first)
        cls.provenance = json.loads((cls.first / "provenance.json").read_text(encoding="utf-8"))

    def assert_success(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_offline_reconstruction_needs_no_legacy_tree_and_is_deterministic(self):
        self.assertFalse((self.isolated / "data").exists())
        self.assertFalse((self.isolated / "python").exists())
        first, second = file_tree(self.first), file_tree(self.second)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 22)
        self.assertEqual(sum(name.endswith(".tsv") for name in first), 21)
        self.assertIn("provenance.json", first)

    def test_typed_array_interface_and_reviewed_numeric_hashes(self):
        expected = self.schema["arrays"]
        self.assertEqual(set(self.arrays), set(expected))
        self.assertEqual(len(expected), 151)
        self.assertEqual(sum(a["count"] for a in self.arrays.values()), 83415)
        for name, spec in expected.items():
            with self.subTest(array=name):
                actual = self.arrays[name]
                for field in ("file", "kind", "count", "values_sha256"):
                    self.assertEqual(actual[field], spec[field], f"{name}: {field}")
        changed = {
            name for name, spec in expected.items()
            if spec["baseline_values_sha256"] is not None
            and spec["values_sha256"] != spec["baseline_values_sha256"]
        }
        self.assertEqual(changed, {"pa_h0_anisotropy_radius", "eeqbcq", "eeqbch"})
        introduced = {
            name for name, spec in expected.items()
            if spec["baseline_values_sha256"] is None
        }
        self.assertEqual(introduced, set())

    def test_all_legacy_diagnostic_arrays_are_bundled_without_extra_coverage_mask(self):
        self.assertEqual(self.schema["omitted_legacy_arrays"], {})
        self.assertEqual(self.provenance["omitted_legacy_arrays"], {})
        self.assertTrue(DFTD4_ARRAYS <= set(self.arrays))
        self.assertNotIn(REMOVED_COVERAGE_ARRAY, self.arrays)
        arrays = read_arrays(ROOT / "data/parameters")
        self.assertTrue(DFTD4_ARRAYS <= set(arrays))
        self.assertNotIn(REMOVED_COVERAGE_ARRAY, arrays)

    def test_provenance_links_written_values_to_locked_inputs(self):
        self.assertEqual(set(self.provenance["arrays"]), set(self.arrays))
        self.assertEqual(self.provenance["upstream"]["archive_sha256"], self.lock["archive_sha256"])
        self.assertEqual(self.provenance["xtb_upstream"]["archive_sha256"], self.xtb_lock["archive_sha256"])
        self.assertEqual(self.provenance["dftd4_upstream"]["archive_sha256"], self.dftd4_lock["archive_sha256"])
        self.assertEqual(self.provenance["summary"]["bit_identical_arrays_to_baseline"], 148)
        self.assertEqual(self.provenance["summary"]["introduced_arrays"], 0)
        self.assertEqual(self.provenance["summary"]["local_mathematical_arrays"], 6)
        arrays_by_origin = {"upstream": set(), "dftd4": set(), "xtb": set(), "local": set()}
        for filename, expected_hash in self.provenance["files"].items():
            self.assertEqual(sha256((self.first / filename).read_bytes()), expected_hash, filename)
        for name, entry in self.provenance["arrays"].items():
            with self.subTest(array=name):
                self.assertEqual(entry["values_sha256"], self.arrays[name]["values_sha256"])
                self.assertTrue(entry["sources"])
                self.assertTrue(entry["transform"])
                self.assertIsNotNone(entry["baseline_values_sha256"])
                self.assertIsInstance(entry["baseline_bit_identical"], bool)
                for source in entry["sources"]:
                    arrays_by_origin[source["origin"]].add(name)
                    if source["origin"] == "upstream":
                        self.assertEqual(source["sha256"], self.lock["files"][source["path"]])
                    elif source["origin"] == "xtb":
                        self.assertEqual(source["sha256"], self.xtb_lock["files"][source["path"]])
                        self.assertEqual(source["role"], "cross_check")
                    elif source["origin"] == "dftd4":
                        self.assertEqual(source["sha256"], self.dftd4_lock["files"][source["path"]])
                    else:
                        self.assertEqual(source["origin"], "local")
                        self.assertEqual(source["sha256"], sha256((ROOT / source["path"]).read_bytes()))
        for relative, expected_hash in self.lock["files"].items():
            self.assertEqual(sha256((ROOT / VENDOR / relative).read_bytes()), expected_hash, relative)
        for relative, expected_hash in self.xtb_lock["files"].items():
            self.assertEqual(sha256((ROOT / XTB_VENDOR / relative).read_bytes()), expected_hash, relative)
        for relative, expected_hash in self.dftd4_lock["files"].items():
            self.assertEqual(sha256((ROOT / DFTD4_VENDOR / relative).read_bytes()), expected_hash, relative)
        self.assertEqual(arrays_by_origin["dftd4"], DFTD4_ARRAYS)
        self.assertEqual(arrays_by_origin["xtb"], XTB_ARRAYS)
        self.assertEqual(len(arrays_by_origin["upstream"]), 136)
        self.assertEqual(len(arrays_by_origin["local"]), 6)

    def test_dftd4_coverage_and_empty_reference_slots_match_baseline_layout(self):
        baseline_counts = self.arrays["refn"]["values"]
        empty_slots = [(3, 92), (5, 95), (6, 98)]  # (reference, atomic number), one-based
        missing_elements = list(range(104, 112))
        self.assertEqual(sum(baseline_counts), 372)
        self.assertEqual([z for z, count in enumerate(baseline_counts, start=1) if count == 0],
                         missing_elements)
        for name in DFTD4_CHARGE_ARRAYS:
            with self.subTest(array=name):
                values = self.arrays[name]["values"]
                coverage = self.provenance["arrays"][name]["coverage"]
                self.assertEqual(len(values), 7 * 118)
                self.assertEqual(coverage["explicit_parameter_values"], 369)
                self.assertEqual(coverage["storage_padding_values"], 457)
                self.assertEqual(coverage["refn_span_values"], 372)
                self.assertEqual(len(coverage["source_elements"]), 110)
                self.assertEqual(coverage["elements_without_explicit_refn"], missing_elements)
                self.assertEqual(coverage["uninitialized_active_indices_1based"],
                                 [list(slot) for slot in empty_slots])
                self.assertEqual(coverage["uninitialized_active_indices_order"],
                                 ["reference", "atomic_number"])
                for z, count in enumerate(baseline_counts, start=1):
                    self.assertEqual(coverage["reference_counts"].get(str(z), 0), count)
                    for reference in range(1, 8):
                        if reference > count or (reference, z) in empty_slots:
                            self.assertEqual(struct.pack("<d", values[7 * (z - 1) + reference - 1]),
                                             struct.pack("<d", 0.0),
                                             f"{name}: nonzero padding for Z={z}, reference={reference}")
        # Empty slots inside refn spans have neither a reference-system
        # selector nor polarizability/weight data. Padding cannot supply a
        # new physical reference state at these positions.
        for reference, z in empty_slots:
            index = 7 * (z - 1) + reference - 1
            self.assertLessEqual(reference, baseline_counts[z - 1])
            for name in ("refsys", "ascale", "hcount", "refcn", "refcovcn"):
                self.assertEqual(self.arrays[name]["values"][index], 0, name)
            self.assertEqual(self.arrays["alphaiw"]["values"][23 * index:23 * (index + 1)],
                             [0.0] * 23)

    def test_xtb_explicit_shared_values_cross_check_dftd4_outputs(self):
        # Independently read the simple scalar DATA lines of the retained
        # xtb source. No converter parser or generated old TSV is imported.
        text = (ROOT / XTB_VENDOR / XTB_SOURCE_TO_DAMAGE).read_text(encoding="utf-8")
        pattern = re.compile(
            r"\bdata\s+(dftq|dfth|gffq|gffh|pbcq|pbch|seccnd3)\s*"
            r"\(\s*(\d+)(?:\s*,\s*(\d+))?\s*\)\s*/\s*([+\-\d.eEdD]+)(?:_wp)?\s*/",
            re.IGNORECASE,
        )
        seen = {name: set() for name in XTB_ARRAYS}
        for match in pattern.finditer(text):
            name = match[1].lower()
            index = int(match[2]) - 1
            if match[3] is not None:
                index += 7 * (int(match[3]) - 1)
            expected = float(match[4].replace("D", "e").replace("d", "e"))
            self.assertNotIn(index, seen[name], f"duplicate DATA entry for {name}[{index}]")
            seen[name].add(index)
            self.assertEqual(struct.pack("<d", self.arrays[name]["values"][index]),
                             struct.pack("<d", expected), f"xtb cross-check: {name}[{index}]")
        self.assertEqual({name: len(indices) for name, indices in seen.items()},
                         {**{name: 269 for name in XTB_CHARGE_ARRAYS}, "seccnd3": 9})

    def test_dftd4_light_element_samples_preserve_source_values_and_signed_zero(self):
        # Explicit DATA literals from DFT-D4 4.3.1 src/dftd4/reference.inc.
        # EEQ-BC values retain the published binary64 literals (not legacy
        # rounding), and its H table includes intentional negative zero.
        samples = {
            (6, 1): {"eeqbcq": 0.00000000000000, "eeqbch": -0.00000000000000},
            (6, 2): {"dftq": -0.01475500000000, "dfth": 0.01475400000000,
                     "gffq": -0.17123705791311, "gffh": 0.17123705791311,
                     "pbcq": -0.12994792301999, "pbch": 0.12994792301999,
                     "eeqbcq": -0.17010000000000, "eeqbch": 0.17010000000000},
            (8, 3): {"dftq": -0.31412100000000, "dfth": 0.15706300000000,
                     "gffq": -0.59881526060460, "gffh": 0.29940763030230,
                     "pbcq": -0.56376716743110, "pbch": 0.28188358371555,
                     "eeqbcq": -0.28060000000000, "eeqbch": 0.14030000000000},
        }
        for (z, reference), expected in samples.items():
            for name, value in expected.items():
                with self.subTest(array=name, element=z, reference=reference):
                    actual = self.arrays[name]["values"][7 * (z - 1) + reference - 1]
                    self.assertEqual(struct.pack("<d", actual), struct.pack("<d", value))

    def test_checked_in_outputs_match_standalone_generation(self):
        self.assert_success(invoke(ROOT, "--check"))
        primary = ROOT / "data/parameters"
        for relative, digest in file_tree(self.first).items():
            self.assertEqual(sha256((primary / relative).read_bytes()), digest, relative)

    def test_missing_or_modified_source_cannot_change_output_or_report(self):
        for vendor, relative, option, label in (
            (VENDOR, SOURCE_TO_DAMAGE, "--upstream", "axtb"),
            (XTB_VENDOR, XTB_SOURCE_TO_DAMAGE, "--xtb-upstream", "xtb"),
            (DFTD4_VENDOR, DFTD4_SOURCE_TO_DAMAGE, "--dftd4-upstream", "dftd4"),
        ):
            for mutation in ("missing", "modified"):
                with self.subTest(source=label, mutation=mutation):
                    self._assert_source_failure_preserves_outputs(vendor, relative, option, label, mutation)

    def _assert_source_failure_preserves_outputs(self, vendor, relative, option, label, mutation):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            upstream = base / "upstream"
            shutil.copytree(ROOT / vendor, upstream)
            damaged = upstream / relative
            if mutation == "missing":
                damaged.unlink()
            else:
                damaged.write_bytes(damaged.read_bytes() + b"\n")
            output = base / "output"
            output.mkdir()
            (output / "h0.tsv").write_bytes(b"previous output must survive\n")
            (output / "provenance.json").write_bytes(b"previous provenance must survive\n")
            report = base / "report.json"
            report.write_bytes(b"previous report must survive\n")
            before, before_report = file_tree(output), report.read_bytes()
            result = invoke(ROOT, option, upstream, "--output", output, "--report", report)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(relative.as_posix(), result.stdout + result.stderr)
            expected_error = (f"missing pinned {label} source" if mutation == "missing"
                              else f"pinned {label} source hash mismatch")
            self.assertIn(expected_error, result.stdout + result.stderr)
            self.assertEqual(file_tree(output), before)
            self.assertEqual(report.read_bytes(), before_report)

    def test_comparison_requires_every_existing_parameter(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            previous = base / "previous"
            shutil.copytree(self.first, previous)
            report = base / "comparison.json"
            self.assert_success(invoke(self.isolated, "--output", base / "output",
                                       "--compare", previous, "--report", report))
            comparison = json.loads(report.read_text(encoding="utf-8"))["comparison"]
            self.assertEqual(comparison["summary"]["compared_arrays"], 151)
            self.assertEqual(comparison["summary"]["compared_values"], 83415)
            self.assertEqual(comparison["summary"]["bit_identical_arrays"], 151)
            self.assertEqual(comparison["summary"]["added_arrays"], 0)
            self.assertEqual(comparison["summary"]["added_values"], 0)
            self.assertEqual(comparison["summary"]["removed_arrays"], 0)
            self.assertEqual(comparison["added_arrays"], {})
            # An established parameter cannot silently be classified as new.
            required = "eeqbcq"
            table = previous / self.arrays[required]["file"]
            lines = table.read_text(encoding="utf-8").splitlines(keepends=True)
            table.write_text("".join(line for line in lines if not line.startswith(required + "\t")),
                             encoding="utf-8")
            failed_output = base / "must-not-exist"
            before_report = report.read_bytes()
            result = invoke(self.isolated, "--output", failed_output,
                            "--compare", previous, "--report", report)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(required, result.stdout + result.stderr)
            self.assertFalse(failed_output.exists())
            self.assertEqual(report.read_bytes(), before_report)

    def test_changed_reviewed_numeric_digest_is_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            isolated = copy_pipeline(base / "isolated")
            schema = json.loads((isolated / SCHEMA).read_text(encoding="utf-8"))
            schema["arrays"]["pa_cn_average"]["values_sha256"] = "0" * 64
            (isolated / SCHEMA).write_text(json.dumps(schema), encoding="utf-8")
            output = base / "output"
            result = invoke(isolated, "--output", output)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("pa_cn_average", result.stdout + result.stderr)
            self.assertFalse(output.exists())

    def _checked_fixture(self, base):
        isolated = copy_pipeline(base / "isolated")
        shutil.copytree(self.first, isolated / "data/parameters")
        return isolated

    @staticmethod
    def _change_valid_parameter(path):
        rows = path.read_text(encoding="utf-8").splitlines()
        fields = rows[1].split("\t")
        fields[3] = repr(float(fields[3]) + 1.0)
        rows[1] = "\t".join(fields)
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    def test_check_rejects_stale_primary_without_repairing_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            isolated = self._checked_fixture(Path(temporary))
            self._change_valid_parameter(isolated / "data/parameters/element.tsv")
            before = file_tree(isolated)
            result = invoke(isolated, "--check")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("element.tsv", result.stdout + result.stderr)
            self.assertEqual(file_tree(isolated), before)

    def test_write_uses_one_source_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            isolated = self._checked_fixture(Path(temporary))
            self.assert_success(invoke(isolated, "--write"))
            self.assertFalse((isolated / "python/gxtb_rs/data/parameters").exists())
            self.assertEqual(file_tree(isolated / "data/parameters"), file_tree(self.first))

    def test_source_licenses_and_python_packaging_notices(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(project["project"]["license"], "GPL-3.0-or-later")
        required = {"LICENSE", "THIRD_PARTY_NOTICES.md", "PARAMETER_NOTICES.md"}
        required.update(f"third_party/licenses/axtb-0.2.0/{name}" for name in (
            "LICENSE", "NOTICE", "COPYING", "COPYING.LESSER", "APACHE-2.0.txt", "SOURCE.json",
        ))
        required.update(f"third_party/licenses/xtb-6.8.0/{name}" for name in (
            "COPYING", "COPYING.LESSER", "PARAMETER_SOURCE_HEADER.txt", "SOURCE.json",
        ))
        required.update(f"third_party/licenses/dftd4-4.3.1/{name}" for name in (
            "COPYING", "COPYING.LESSER", "PARAMETER_SOURCE_HEADER.txt", "SOURCE.json",
        ))
        license_files = {
            path.relative_to(ROOT).as_posix()
            for pattern in project["project"]["license-files"]
            for path in ROOT.glob(pattern) if path.is_file()
        }
        self.assertTrue(required <= license_files, required - license_files)
        sdist = {
            path.relative_to(ROOT).as_posix()
            for item in project["tool"]["maturin"]["include"] if item.get("format") == "sdist"
            for path in ROOT.glob(item["path"]) if path.is_file()
        }
        self.assertTrue(required <= sdist, required - sdist)
        self.assertTrue({(XTB_VENDOR / path).as_posix() for path in self.xtb_lock["files"]} <= sdist)
        self.assertIn(XTB_LOCK.as_posix(), sdist)
        self.assertTrue({(DFTD4_VENDOR / path).as_posix() for path in self.dftd4_lock["files"]} <= sdist)
        self.assertIn(DFTD4_LOCK.as_posix(), sdist)
        for name in ("LICENSE", "NOTICE", "COPYING", "COPYING.LESSER"):
            self.assertEqual((ROOT / "third_party/licenses/axtb-0.2.0" / name).read_bytes(),
                             (ROOT / VENDOR / name).read_bytes(), name)
        for name in ("COPYING", "COPYING.LESSER"):
            self.assertEqual((ROOT / "third_party/licenses/xtb-6.8.0" / name).read_bytes(),
                             (ROOT / XTB_VENDOR / name).read_bytes(), name)
            self.assertEqual((ROOT / "third_party/licenses/dftd4-4.3.1" / name).read_bytes(),
                             (ROOT / DFTD4_VENDOR / name).read_bytes(), name)


if __name__ == "__main__":
    unittest.main()
