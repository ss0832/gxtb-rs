# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Packaging and optional-dependency behaviour.

These tests deliberately need NEITHER the compiled extension nor ASE, because
what they check is precisely what must work without them:

- the parameter directory resolves without a build-time absolute path, so an
  installed wheel is usable on a machine that is not the build machine;
- ``import gxtb_rs.gxtb_ase`` does not explode when ASE is absent, and the
  calculator says how to install it instead.

Run with ``python -m pytest python/test_packaging.py`` or directly.
"""

from __future__ import annotations

import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _load_module(name, path):
    """Import one file as a standalone module, without importing the package.

    Importing ``gxtb_rs`` itself would pull in the compiled extension, which is
    exactly the dependency these tests must not have.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_parameter_directory_resolves_in_a_source_checkout():
    paramdir = _load_module(
        "_gxtb_paramdir", os.path.join(_HERE, "gxtb_rs", "_paramdir.py")
    )
    resolved = paramdir.parameter_directory()
    assert os.path.isdir(resolved), resolved
    # A directory that exists but holds no parameters must NOT be accepted:
    # that is the shape a partial build or a stale GXTB_PARAMS takes, and it
    # otherwise surfaces as a confusing error deep inside the SCF.
    entries = [name for name in os.listdir(resolved) if name.endswith(".tsv")]
    assert entries, f"{resolved} contains no parameter TSVs"


def test_an_explicit_directory_wins_and_a_bad_one_is_reported(tmp_path=None):
    paramdir = _load_module(
        "_gxtb_paramdir", os.path.join(_HERE, "gxtb_rs", "_paramdir.py")
    )
    real = paramdir.parameter_directory()
    assert paramdir.parameter_directory(real) == real

    import tempfile

    with tempfile.TemporaryDirectory() as empty:
        try:
            paramdir.parameter_directory(empty)
        except FileNotFoundError as error:
            assert empty in str(error)
        else:
            raise AssertionError("an invalid explicit override must raise")



def test_a_missing_parameter_set_names_every_location_tried(monkeypatch=None):
    paramdir = _load_module(
        "_gxtb_paramdir", os.path.join(_HERE, "gxtb_rs", "_paramdir.py")
    )
    saved_packaged = paramdir._packaged
    saved_walk = paramdir._walk_up
    saved_env = os.environ.get("GXTB_PARAMS")
    try:
        paramdir._packaged = lambda: None
        paramdir._walk_up = lambda: None
        os.environ["GXTB_PARAMS"] = "/definitely/not/a/parameter/directory"
        try:
            paramdir.parameter_directory()
        except FileNotFoundError as error:
            message = str(error)
            # The point of the message is that it is actionable.
            assert "GXTB_PARAMS" in message, message
            assert "/definitely/not/a/parameter/directory" in message, message
        else:
            raise AssertionError("a missing parameter set must raise")
    finally:
        paramdir._packaged = saved_packaged
        paramdir._walk_up = saved_walk
        if saved_env is None:
            os.environ.pop("GXTB_PARAMS", None)
        else:
            os.environ["GXTB_PARAMS"] = saved_env


def test_the_ase_module_imports_without_ase_installed():
    """The regression this pins: ``import gxtb_rs`` used to fail outright for
    anyone without ASE, because the package ``__init__`` star-imports the ASE
    module and that module imported ``ase`` at top level. A missing OPTIONAL
    extra took out the whole native API."""
    # Simulate "ASE is not installed" by blocking the import.
    class _Blocker:
        def find_module(self, name, path=None):
            return self if name == "ase" or name.startswith("ase.") else None

        def load_module(self, name):
            raise ImportError("ase is blocked for this test")

        # PEP 451 interface
        def find_spec(self, name, path=None, target=None):
            if name == "ase" or name.startswith("ase."):
                raise ImportError("ase is blocked for this test")

    try:
        import numpy  # noqa: F401 - gxtb_ase imports it at module level
    except ImportError:
        print("SKIP: numpy is not available")
        return

    blocker = _Blocker()
    saved_meta = list(sys.meta_path)
    saved_modules = {
        name: module for name, module in sys.modules.items() if name.startswith("ase")
    }
    for name in list(sys.modules):
        if name == "ase" or name.startswith("ase."):
            del sys.modules[name]
    sys.meta_path.insert(0, blocker)

    # `gxtb_ase` imports the native wrapper and the extension's unit constant.
    # Stand in for both so ASE availability can be tested without building
    # the extension. The sentinel is not a physical conversion factor.
    package = types.ModuleType("gxtb_rs_stub")
    package.__path__ = [os.path.join(_HERE, "gxtb_rs")]
    sys.modules["gxtb_rs_stub"] = package
    sys.modules["gxtb_rs_stub.gxtb_native"] = types.ModuleType("gxtb_rs_stub.gxtb_native")
    extension = types.ModuleType("gxtb_rs_stub.gxtb_rs")
    extension.BOHR_PER_ANGSTROM = 2.0
    sys.modules["gxtb_rs_stub.gxtb_rs"] = extension
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "gxtb_rs_stub.gxtb_ase", os.path.join(_HERE, "gxtb_rs", "gxtb_ase.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules["gxtb_rs_stub.gxtb_ase"] = module
        spec.loader.exec_module(module)  # must NOT raise

        assert module.ASE_AVAILABLE is False
        assert module.BOHR_PER_ANGSTROM == extension.BOHR_PER_ANGSTROM
        # Constructing the calculator must fail with an actionable message.
        try:
            module.GxTB()
        except ImportError as error:
            assert "pip install ase" in str(error), str(error)
        else:
            raise AssertionError("constructing GxTB without ASE must raise ImportError")
    finally:
        sys.meta_path.remove(blocker)
        for name in ("gxtb_rs_stub.gxtb_ase", "gxtb_rs_stub.gxtb_native", "gxtb_rs_stub.gxtb_rs", "gxtb_rs_stub"):
            sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        sys.meta_path[:] = saved_meta


# ---------------------------------------------------------------------------
# The three names, and the one that drifted
# ---------------------------------------------------------------------------

DISTRIBUTION = "gxtb-rs-python"
IMPORT_NAME = "gxtb_rs"
CONSOLE_SCRIPT = "gxtb-rs"


from pathlib import Path


def _repo_root():
    return Path(__file__).resolve().parent.parent


def test_the_three_names_are_what_the_documentation_promises():
    """distribution `gxtb-rs-python`, import `gxtb_rs`, script `gxtb-rs`.

    They are deliberately different, which is exactly why they drift: a hint
    that said `pip install 'gxtb-rs[ase]'` shipped in the ASE calculator's
    ImportError, naming a distribution that is not this one, so a user
    following the crate's own advice would not get this package.
    """
    import tomllib

    root = _repo_root()
    with open(root / "pyproject.toml", "rb") as handle:
        pyproject = tomllib.load(handle)

    assert pyproject["project"]["name"] == DISTRIBUTION
    scripts = pyproject["project"]["scripts"]
    assert CONSOLE_SCRIPT in scripts
    assert scripts[CONSOLE_SCRIPT].startswith(IMPORT_NAME + ".")
    assert (root / "python" / IMPORT_NAME / "__init__.py").is_file()


def test_no_source_advertises_a_different_distribution():
    """Any `pip install ...` hint that names THIS project must name it right.

    Scans the sources for `pip install '<something>[...]'` and for bare
    `pip install gxtb...` and requires the distribution to be
    `gxtb-rs-python`. `pip install ase` / `maturin` / `numpy` are other
    projects and are left alone.
    """
    import re

    root = _repo_root()
    pattern = re.compile(r"pip install\s+'?\"?(gxtb[\w.-]*)")
    offenders = []
    # This file quotes the WRONG name on purpose, as the example of the bug.
    myself = Path(__file__).resolve()
    for path in list(root.glob("*.md")) + list((root / "python").rglob("*.py")) + list(
        (root / "src").rglob("*.rs")
    ):
        if path.resolve() == myself:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for match in pattern.finditer(text):
            name = match.group(1).rstrip("[").rstrip("'\"")
            if name != DISTRIBUTION:
                offenders.append(f"{path.relative_to(root)}: {name}")
    assert not offenders, "pip-install hints naming the wrong distribution: " + "; ".join(
        offenders
    )


def test_standard_pip_build_includes_inference_and_training():
    """Both shipped console scripts must be supported by the default pip build."""
    import tomllib

    with (_repo_root() / "pyproject.toml").open("rb") as handle:
        config = tomllib.load(handle)
    assert config["tool"]["maturin"]["features"] == ["python"]
    assert "gxtb-rs-train" in config["project"]["scripts"]
    with (_repo_root() / "Cargo.toml").open("rb") as handle:
        cargo = tomllib.load(handle)
    for dependency in ("serde", "toml"):
        options = cargo["dependencies"][dependency]
        assert not (isinstance(options, dict) and options.get("optional", False))
    training_binary = next(binary for binary in cargo["bin"] if binary["name"] == "gxtb-rs-train")
    assert not training_binary.get("required-features")


def test_checkout_resolves_the_single_canonical_parameter_directory():
    """The native extension and wrappers resolve the same data from source."""
    from unittest.mock import patch

    root = _repo_root()
    locator = _load_module("_gxtb_source_parameters", root / "python/gxtb_rs/_paramdir.py")
    with patch.dict(os.environ, {"GXTB_PARAMS": ""}):
        assert Path(locator.parameter_directory()).samefile(root / "data/parameters")
    assert not (root / "python/gxtb_rs/data/parameters").exists()


def test_archive_audit_rejects_corrupt_or_duplicated_parameter_assets():
    import tempfile
    import zipfile

    checker = _load_module("_gxtb_parameter_artifacts", _repo_root() / "tools/scripts/check_parameter_artifacts.py")
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        source = base / "source"
        source.mkdir()
        (source / "manifest.json").write_bytes(b"manifest")
        (source / "table.tsv").write_bytes(b"table")
        for problem in ("good", "missing", "changed", "mirror"):
            wheel = base / f"{problem}.whl"
            with zipfile.ZipFile(wheel, "w") as artifact:
                artifact.writestr("gxtb_rs/data/parameters/manifest.json", b"manifest")
                if problem != "missing":
                    artifact.writestr("gxtb_rs/data/parameters/table.tsv",
                                      b"incorrect" if problem == "changed" else b"table")
                if problem == "mirror":
                    artifact.writestr("data/parameters/table.tsv", b"table")
            if problem == "good":
                assert checker.check(wheel, source) == 2
            else:
                try:
                    checker.check(wheel, source)
                except ValueError as error:
                    assert "table.tsv" in str(error)
                else:
                    raise AssertionError(f"archive audit accepted the {problem} fixture")


def test_archive_audit_checks_documentation_and_license_files():
    import tempfile
    import zipfile

    checker = _load_module(
        "_gxtb_distribution_audit",
        _repo_root() / "tools/scripts/check_parameter_artifacts.py",
    )
    docs = ("docs/index.rst", "docs/guide.md", "docs/reference.md")
    licenses = (
        "LICENSE", "THIRD_PARTY_NOTICES.md", "PARAMETER_NOTICES.md",
        "data/ionic_core/qvszp/LICENSE", "data/ionic_core/README.md",
        "third_party/licenses/upstream/COPYING",
    )
    metadata = "Metadata-Version: 2.4\nLicense-Expression: GPL-3.0-or-later\n"
    metadata += "".join(f"License-File: {name}\n" for name in licenses)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for name in (*docs, *licenses):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
        dist_info = "gxtb_rs_python-0.0.0.dist-info/"
        for problem in (None, "docs/guide.md", "LICENSE"):
            wheel = root / "package.whl"
            with zipfile.ZipFile(wheel, "w") as artifact:
                artifact.writestr(dist_info + "METADATA", metadata)
                for name in docs:
                    if name != problem:
                        artifact.writestr("gxtb_rs/" + name, (root / name).read_bytes())
                for name in licenses:
                    content = b"changed" if name == problem else (root / name).read_bytes()
                    artifact.writestr(dist_info + "licenses/" + name, content)
            if problem is None:
                assert checker.check_distribution(wheel, root) == (len(docs), len(licenses))
            else:
                try:
                    checker.check_distribution(wheel, root)
                except ValueError as error:
                    assert problem in str(error)
                else:
                    raise AssertionError(f"distribution audit accepted the {problem} fixture")


def test_packaged_parameters_follow_a_relocated_install_in_five_directories():
    """Package defaults must ignore unrelated CWD-local parameter trees."""
    import shutil
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        package = base / "installed" / "gxtb_rs"
        parameters = package / "data" / "parameters"
        parameters.mkdir(parents=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
        shutil.copyfile(_repo_root() / "python/gxtb_rs/_paramdir.py", package / "_paramdir.py")
        shutil.copyfile(_repo_root() / "data/parameters/element.tsv", parameters / "element.tsv")
        environment = os.environ.copy()
        environment.pop("GXTB_PARAMS", None)
        environment["PYTHONPATH"] = str(package.parent)
        for index in range(5):
            directory = base / f"working-{index}"
            decoy = directory / "data" / "parameters"
            decoy.mkdir(parents=True)
            (decoy / "gxtb_globals.tsv").write_text("invalid CWD-local parameters", encoding="utf-8")
            subprocess.run(
                [sys.executable, "-c",
                 ("from pathlib import Path; from gxtb_rs._paramdir import parameter_directory; "
                 "import sys; result=Path(parameter_directory()); "
                 "assert result.is_absolute(); assert result == Path(sys.argv[1])"),
                 str(parameters.resolve())],
                cwd=directory, env=environment, check=True, capture_output=True, text=True,
            )


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------
#
# MUST STAY LAST. It used to sit in the middle of the file, and because it
# raises `SystemExit` at MODULE level, `python python/test_packaging.py`
# exited before the two name-gate tests below it were even defined -- so the
# runner reported "all pass" over a file it had only half executed, and the
# gate that catches a wrong `pip install` hint never ran outside pytest
#. Anything appended after this block is invisible
# to the runner in exactly the same way.
if __name__ == "__main__":
    failures = 0
    ran = 0
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            ran += 1
            try:
                function()
                print(f"PASS {name}")
            except Exception as error:  # noqa: BLE001 - a tiny standalone runner
                failures += 1
                print(f"FAIL {name}: {error}")
    # Printed so a runner that silently collected nothing (or half the file,
    # which is what M14 was) is visible instead of reading as a clean pass.
    print(f"ran {ran} tests, {failures} failed")
    raise SystemExit(1 if failures else 0)
