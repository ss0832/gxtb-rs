# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""design §11c (the surface-wiring backlog): every implemented feature is reachable from Python.

Two kinds of assertion live here.

1. **Wiring** — the function exists, runs on a small system, and returns the
   documented keys with the documented shapes. A shape check is not a formality
   here: several of these tensors are rank 3 or 4 and come back as nested
   lists, so a transposed index would still "work" and return numbers.

2. **Surface parity** (design §11c (the surface-parity gate) (c)) — the raw extension function and
   the ``gxtb_native`` wrapper return the SAME numbers for the same input, to
   the bit. The wrapper's job is array normalisation and parameter-directory
   resolution, so any numerical difference between the two is a bug in the
   wrapper, not a tolerance question. The ASE surface is checked the same way
   in ``test_ase_wiring.py``.

Where a CLI cross-check is possible without guessing, it is done: set
``GXTB_RS_BIN`` to the ``gxtb-rs`` binary and the beta and elastic tests
additionally parse its printed values and compare.
"""

from __future__ import annotations

import os
import re
import subprocess
import warnings

import numpy as np
import pytest

import gxtb_rs
from gxtb_rs import gxtb_native

from conftest import assert_surface_parity, slow

CLI = os.environ.get("GXTB_RS_BIN")

#: The CLI resolves its parameter directory from `--params`, then `GXTB_PARAMS`,
#: then the relative `data/parameters`. Only the last of those depends on the
#: working directory, and relying on it made these two cross-checks pass from
#: the repository root and fail from anywhere else with a bare "No such file or
#: directory" — a test that is really asserting where pytest was started.
#: Pin the directory instead, so the comparison is about the NUMBERS.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLI_ENV = {
    **os.environ,
    "GXTB_PARAMS": os.environ.get(
        "GXTB_PARAMS", os.path.join(_REPO_ROOT, "data", "parameters")
    ),
}
needs_cli = pytest.mark.skipif(
    not CLI, reason="set GXTB_RS_BIN to the gxtb-rs binary for the CLI cross-check"
)


#: `crate::molecule::BOHR_PER_ANGSTROM` — the constant the CLI itself uses to
#: read an XYZ file.
#:
#: The Bohr -> Angstrom conversion below MUST be its exact inverse, or the CLI
#: runs a slightly different geometry than the native call it is compared
#: against. `conftest.BOHR` (0.52917721067) and ASE's `Bohr` differ from it in
#: the 10th digit, which is a 4e-10 relative shift in the coordinates — and a
#: finite-difference THIRD derivative amplifies that by ~5e3, which is how
#: `test_hyperpolarizability_matches_the_cli` came out 2.2e-6 apart the first
#: time it actually ran (it had been skipped for want of `GXTB_RS_BIN`; audit
#: 11 R9 turned it on). The printed precision is likewise raised from 1e-10 A
#: to 1e-14 A, so the round trip through the file is not the limit either.
CLI_BOHR_PER_ANGSTROM = 1.8897261246257702


def _write_xyz(path, numbers, positions_bohr, cell_bohr=None):
    """An extended-XYZ file in ANGSTROM, for the CLI cross-checks."""
    from ase.data import chemical_symbols

    def angstrom(bohr):
        return bohr / CLI_BOHR_PER_ANGSTROM

    lines = [str(len(numbers))]
    if cell_bohr is None:
        lines.append("gxtb-rs api wiring test")
    else:
        flat = " ".join(f"{angstrom(v):.14f}" for row in cell_bohr for v in row)
        lines.append(f'Lattice="{flat}" pbc="T T T"')
    for z, xyz in zip(numbers, positions_bohr):
        x, y, zc = (angstrom(c) for c in xyz)
        lines.append(f"{chemical_symbols[int(z)]} {x:.14f} {y:.14f} {zc:.14f}")
    path.write_text("\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------------
# The registry surface itself
# --------------------------------------------------------------------------


#: `python_name`s that are entry points of the extension but are deliberately
#: NOT re-exported by the `gxtb_native` wrapper, with the reason. The wrapper's
#: job is array normalisation and parameter-directory resolution; a function
#: that takes neither has nothing to wrap.
NOT_IN_GXTB_NATIVE = {
    "calculate": (
        "the wrapper exposes it as `single_point`, which additionally resolves "
        "the parameter directory and normalises the arrays"
    ),
    "periodic_calculate": "the wrapper exposes it as `periodic_single_point`",
    "cli_main": "takes an argv vector, not arrays; the console script calls it",
    "feature_registry": "takes no arguments and returns registry rows verbatim",
}


def test_every_feature_function_is_importable():
    """Every `python_name` in the RUST registry exists on the Python surface.

    The list used to be written out here by hand, which meant a feature added
    to `gxtb_rs::features` was covered only if someone remembered to edit this
    file too. Now the registry IS the list: it is read
    from the extension, so a new feature is checked the moment it is
    registered, and a feature removed from the registry stops being demanded.
    """
    rows = gxtb_rs.gxtb_rs.feature_registry()
    assert len(rows) > 30, f"the registry came back with only {len(rows)} rows"
    checked = 0
    for row in rows:
        name = row["python_name"]
        if name is None:
            assert row["status"] == "not-wired" or row["ase_name"] is None, (
                f"{row['id']} is wired with no python_name and no ASE keyword"
            )
            continue
        assert row["status"] == "wired", (
            f"{row['id']} declares python_name {name!r} but is not Wired"
        )
        assert callable(getattr(gxtb_rs.gxtb_rs, name, None)), (
            f"feature {row['id']}: gxtb_rs.{name} is missing from the compiled "
            "extension"
        )
        # It must also be reachable from the PACKAGE, which is what a user
        # imports (`from gxtb_rs import ...`).
        assert getattr(gxtb_rs, name, None) is not None, (
            f"feature {row['id']}: `gxtb_rs.{name}` is not on the package"
        )
        if name in NOT_IN_GXTB_NATIVE:
            assert name not in gxtb_native.__all__, (
                f"{name} is documented as absent from gxtb_native but is exported"
            )
        else:
            assert callable(getattr(gxtb_native, name, None)), (
                f"feature {row['id']}: gxtb_native.{name} is missing"
            )
            assert name in gxtb_native.__all__, (
                f"{name} is not exported by gxtb_native"
            )
        checked += 1
    assert checked >= 25, f"only {checked} python_names were checked"


def test_the_registry_is_self_consistent():
    """Every row is complete, and the NotWired ones say why."""
    for row in gxtb_rs.gxtb_rs.feature_registry():
        assert row["id"] and row["rust_entry"]
        assert row["status"] in ("wired", "not-wired")
        if row["status"] == "not-wired":
            assert row["python_name"] is None and row["ase_name"] is None
            assert row["reason"] and len(row["reason"]) > 40, row
        else:
            assert row["reason"] is None, row


def test_an_empty_response_space_is_the_trivial_converged_solve(helium_cell):
    """Closed-shell He in a minimal basis has NO occupied-virtual pair.

    The CPHF right-hand side is then a zero-dimensional vector, and the only
    correct answer is zero — reached in zero iterations, converged. This used
    to be REFUSED, and `conftest` used to record that refusal as correct; it is
    not, because a caller cannot tell "this system has no response" from "this
    calculator cannot do your system". Assert the zeros AND the flag, so a
    future regression to a refusal (or to a NaN) fails here.
    """
    numbers, positions, _cell = helium_cell
    result = gxtb_native.polarizability(numbers, positions)
    tensor = np.asarray(result["tensor"], dtype=float)
    assert tensor.shape == (3, 3)
    assert np.abs(tensor).max() == 0.0, f"expected exact zeros, got {tensor}"
    assert result["converged"] is True
    assert result["warnings"] == []


def test_the_typing_marker_and_stub_ship_with_the_package():
    """PEP 561: `py.typed` and the stub must reach the INSTALLED package.

    Both exist in the source tree, and nothing checked that they survive the
    build -- so a `[tool.maturin] exclude` typo (this delivery added one, for
    `python/tests/**`) could drop them and every downstream type checker would
    go silently untyped rather than fail. Checked through
    `importlib.resources`, i.e. where an installed wheel actually puts them,
    not by looking at the repo.
    """
    from importlib.resources import files

    package = files("gxtb_rs")
    marker = package / "py.typed"
    assert marker.is_file(), "gxtb_rs/py.typed is missing from the installed package"
    stub = package / "gxtb_rs.pyi"
    assert stub.is_file(), "gxtb_rs/gxtb_rs.pyi is missing from the installed package"
    # The stub has to cover the feature surface, or it is worse than absent:
    # a type checker would report every new entry point as unknown.
    text = stub.read_text(encoding="utf-8")
    for name in ("hyperpolarizability", "phonon_band", "divide_conquer",
                 "response_derivatives", "write_molden"):
        assert f"def {name}(" in text, f"gxtb_rs.pyi has no signature for {name}"


# --------------------------------------------------------------------------
# Molecular features
# --------------------------------------------------------------------------


def test_hyperpolarizability_shape_and_symmetry(water):
    numbers, positions = water
    result = gxtb_native.hyperpolarizability(numbers, positions)
    beta = result["tensor"]
    assert beta.shape == (3, 3, 3)
    assert np.isfinite(beta).all()
    # beta is exactly index-symmetric for an exact energy third derivative; the
    # reported asymmetry IS the finite-difference error bar, so a LARGE value
    # means the wiring fed the stencil the wrong tensor, not that the step is
    # coarse.
    assert result["permutation_asymmetry"] < 1.0e-2
    assert result["max_abs"] == pytest.approx(np.abs(beta).max(), rel=1e-12)
    # Surface parity: the raw extension and the `gxtb_native` wrapper are the
    # same numbers, so the wrapper's array normalisation and parameter-directory
    # resolution cannot be perturbing the input.
    raw = gxtb_rs.gxtb_rs.hyperpolarizability(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=float),
        params=gxtb_rs._paramdir.parameter_directory(None),
    )
    assert_surface_parity(np.asarray(raw["tensor"], dtype=float), beta)


@needs_cli
def test_hyperpolarizability_matches_the_cli(water, tmp_path):
    """beta from `--beta` and from `gxtb_rs.hyperpolarizability` are the same run."""
    numbers, positions = water
    path = _write_xyz(tmp_path / "water.xyz", numbers, positions)
    out = subprocess.run(
        [CLI, "--beta", str(path)],
        capture_output=True,
        text=True,
        check=True,
        env=CLI_ENV,
    ).stdout
    printed = re.search(r"max \|beta\| = ([0-9.eE+-]+)", out)
    assert printed, f"--beta printed no 'max |beta|' line:\n{out}"
    result = gxtb_native.hyperpolarizability(numbers, positions)
    # analytic production β gave beta TWO routes, and the CLI banner names the one it
    # took. The surfaces must be on the SAME route: a CLI still differencing
    # six displaced SCFs does not merely print a different banner, it prints a
    # different NUMBER — 2.2e-6 relative on this fixture, with a permutation
    # asymmetry of 3.2e-6 where the analytic assembly gives 5e-17. Assert the
    # route first, so a divergence says WHY rather than failing as an opaque
    # 6th-digit mismatch (which is exactly how it first showed up here, the
    # moment an audit made this CLI cross-check actually run).
    cli_analytic = "analytic 2n+1" in out
    native_analytic = result["route"] == "Analytic2np1"
    assert cli_analytic == native_analytic, (
        f"the CLI and the native entry point took DIFFERENT beta routes "
        f"(CLI analytic={cli_analytic}, native route={result['route']!r}); they "
        f"call the same library function, so this is a wiring divergence, not a "
        f"tolerance question"
    )
    assert float(printed.group(1)) == pytest.approx(result["max_abs"], rel=1e-6)


def test_anharmonic_vpt2(water):
    numbers, positions = water
    result = gxtb_native.anharmonic(numbers, positions)
    modes = result["modes"]
    assert modes >= 3
    assert result["cubic"].shape == (modes, modes, modes)
    assert result["harmonic_cm"].shape == (modes,)
    assert result["fundamental_cm"].shape == (modes,)
    assert np.isfinite(result["zero_point_cm"])
    assert isinstance(result["resonances"], list)
    # The resonance verdict must be visible as a warning, not only as data:
    # VPT2 is INVALID on resonance and a caller reading only the numbers would
    # not know.
    if result["resonances"]:
        assert any("VPT2 is not valid" in w for w in result["warnings"])


def test_cotton_mouton_and_mcd_compute_for_closed_shell_water(water):
    numbers, positions = water
    result = gxtb_native.cotton_mouton(numbers, positions)
    assert len(result["eta"]) == 3 and len(result["eta"][0][0][0]) == 3
    assert result["converged"] is True
    assert result["anisotropy"] != 0.0
    with pytest.warns(UserWarning, match=r"^MODEL \[mcd\]"):
        magnetic = gxtb_native.mcd(numbers, positions, n_states=3)
    assert magnetic["converged"] is True
    assert len(magnetic["states"]) == 3
    assert max(abs(band["faraday_b"]) for band in magnetic["states"]) > 1e-4


def test_td_ecd_giao_covers_tda_and_open_shell_references(water):
    numbers, positions = water
    tda = gxtb_native.td_ecd_giao(numbers, positions, n_states=3, method="tda")
    assert tda["converged"] is True
    assert len(tda["states"]) == 3
    open_shell = gxtb_native.td_ecd_giao(numbers, positions, n_states=3, charge=1, uhf=1)
    assert open_shell["converged"] is True
    assert open_shell["reference"] == "collinear spin-conserving"
    assert len(open_shell["states"]) == 3
    result = gxtb_native.td_ecd(numbers, positions, n_states=3)
    assert "rotatory_length_giao" not in result


def test_magnon_on_a_radical_and_on_a_closed_shell(methyl, water):
    # design §9.3 magnon DFPT: chi+-(0) on a doublet, deflated against
    # the Goldstone mode; every identity comes back MEASURED, and a cell is a
    # typed commensurate lab-frame spin spiral refusal before any SCF.
    numbers, positions = methyl
    result = gxtb_native.magnon(numbers, positions, uhf=1)
    assert result["converged"] is True
    chi = np.asarray(result["chi"], dtype=float)
    shells = len(result["shell_atoms"])
    assert chi.shape == (shells, shells)
    assert np.asarray(result["chi_atoms"], dtype=float).shape == (4, 4)
    assert result["max_abs"] > 1e-3
    assert result["goldstone_residual"] <= 1e-8
    assert result["hermiticity_residual"] <= 1e-8
    assert result["sum_rule_residual"] <= 1e-8 * result["max_abs"]
    assert "singular" in result["goldstone_note"]
    assert result["zeeman_gap"] == 0.0
    # Closed shell: the triplet spin-flip response, no Goldstone mode. (The
    # molecular entry point takes no cell, so the periodic the commensurate lab-frame spin spiral refusal lives
    # on the CLI and library surfaces and is gated there.)
    numbers_w, positions_w = water
    singlet = gxtb_native.magnon(numbers_w, positions_w)
    assert singlet["converged"] is True
    assert singlet["max_abs"] > 1e-3
    assert singlet["goldstone_residual"] <= 1e-8
    # In this doublet, the unprojected transverse response to a uniform
    # field is 2/h_z in the spin-density convention used by the report.
    for gap in (0.05, 0.1):
        gapped = gxtb_native.magnon(numbers, positions, uhf=1, zeeman_gap=gap)
        assert gapped["converged"] is True
        assert gapped["zeeman_gap"] == pytest.approx(gap)
        assert np.sum(gapped["chi"]) == pytest.approx(2.0 / gap, rel=1e-8)
        assert "all spin-flip amplitudes retained" in gapped["goldstone_note"]


def test_magnetizability_on_a_radical(methyl):
    # design §8.2: the open-shell chi is solved per spin and names its reference;
    # the closed-shell refusal it replaced must not come back under a new name.
    numbers, positions = methyl
    result = gxtb_native.magnetizability(numbers, positions, uhf=1)
    assert result["converged"] is True
    assert result["reference"].startswith("Unrestricted")
    # g-xTB is VALENCE-ONLY: CH3 carries 4 + 3 = 7 electrons in this basis,
    # not the all-electron 5 + 4 the first version of this test asserted.
    assert "alpha_electrons: 4" in result["reference"]
    assert "beta_electrons: 3" in result["reference"]
    chi = np.asarray(result["chi"], dtype=float)
    assert chi.shape == (3, 3)
    assert np.all(np.isfinite(chi))
    # Symmetry is MEASURED on the unsymmetrised assembly, never imposed.
    assert result["symmetry_residual"] <= 1e-8 * np.abs(chi).max()
    assert any("spin-Zeeman block is EXCLUDED" in w for w in result["warnings"])


def test_hyperfine_on_a_radical(methyl):
    numbers, positions = methyl
    result = gxtb_native.hyperfine(numbers, positions, uhf=1)
    assert result["two_s_z"] == pytest.approx(1.0, abs=1e-6)
    assert len(result["atoms"]) == 4
    carbon = result["atoms"][0]
    assert carbon["atomic_number"] == 6
    assert np.isfinite(carbon["spin_density"])
    # Legibility: every entry names the isotope and the nuclear g-factor its
    # A_iso refers to (13C, g_N = +1.404824; 1H, the CODATA proton g-factor).
    assert carbon["isotope"] == "13C"
    assert carbon["g_factor"] == pytest.approx(1.404824, abs=1e-6)
    for hydrogen in result["atoms"][1:]:
        assert hydrogen["isotope"] == "1H"
        assert hydrogen["g_factor"] == pytest.approx(5.5856946893, abs=1e-9)
        assert np.isfinite(hydrogen["a_iso_mhz"])
    # 13C and 1H both have tabulated magnetic isotopes, so every atom here has
    # an A_iso; an atom without one must report None rather than 0.0.
    for atom in result["atoms"]:
        assert atom["a_iso_mhz"] is not None
    # The dipolar part is COMPUTED for molecular input (NMR integral families): one
    # traceless spin-dipole tensor per atom, the deferral reason is None.
    assert result["dipolar_deferred_reason"] is None
    dipolar = result["dipolar"]
    assert len(dipolar) == len(result["atoms"])
    for entry in dipolar:
        tensor = np.asarray(entry["spin_dipole_tensor"])
        assert tensor.shape == (3, 3)
        scale = max(np.abs(tensor).max(), 1.0)
        assert abs(np.trace(tensor)) <= 1e-12 * scale
        assert entry["a_dip_mhz"] is not None  # 13C / 1H carry isotopes
    assert max(np.abs(np.asarray(e["spin_dipole_tensor"])).max() for e in dipolar) > 1e-4


def test_write_molden(water, tmp_path):
    numbers, positions = water
    target = tmp_path / "water.molden"
    written = gxtb_native.write_molden(numbers, positions, str(target))
    assert written == str(target)
    text = target.read_text()
    assert "[Molden Format]" in text
    assert "[MO]" in text


def test_response_derivatives(water):
    numbers, positions = water
    result = gxtb_native.response_derivatives(numbers, positions)
    nao = result["dp_dfield"].shape[-1]
    assert result["dp_dfield"].shape == (3, nao, nao)
    assert result["polarizability"].shape == (3, 3)
    assert result["u_restricted"] is not None
    assert result["u_restricted"].shape[0] == 3
    # Closed shell and no NN model: dP/dR is available, one matrix per Cartesian
    # degree of freedom.
    assert result["dp_dr"] is not None
    assert result["dp_dr"].shape == (3 * len(numbers), nao, nao)
    # The polarizability that falls out of the same solve must be the one the
    # dedicated entry point reports.
    alpha = gxtb_native.polarizability(numbers, positions)
    assert np.allclose(result["polarizability"], alpha["tensor"], atol=1e-10)


def test_response_derivatives_saves_files(water, tmp_path):
    numbers, positions = water
    prefix = tmp_path / "resp"
    result = gxtb_native.response_derivatives(
        numbers, positions, save_prefix=str(prefix)
    )
    assert result["written"], "save_prefix wrote nothing"
    for path in result["written"]:
        assert os.path.exists(path)
    assert any("response: written" in line for line in result["messages"])


def test_biased_radical_apt_has_the_same_public_cartesian_components(tmp_path):
    import os
    import subprocess

    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    numbers = [7, 1, 1]
    positions = np.array([[0.04, -0.04, 0.07], [1.51, 1.08, 0.15], [-1.49, 1.12, -0.12]])
    model = {
        "uhf": 1,
        "efield": [0.008, -0.002, 0.006],
        "scf_energy_tol": 1.0e-12,
        "scf_density_tol": 1.0e-10,
        "scf_residual_tol": 1.0e-10,
    }
    atoms = ase.Atoms(numbers=numbers, positions=positions * Bohr)
    with pytest.warns(UserWarning, match=r"ir: APT .*cache"):
        native = gxtb_native.vibrational_spectra(numbers, positions, ir=True, **model)
    with pytest.warns(UserWarning, match=r"ir: APT .*cache"):
        ase_result = GxTB(**model).get_vibrational_spectra(atoms, ir=True)
    for report in (native, ase_result):
        assert report["converged"], report["warnings"]
        assert all("via field differences" not in line for line in report["warnings"])
    native_apt = np.asarray(native["apt"]).reshape(9, 3)
    np.testing.assert_allclose(ase_result["apt"], native["apt"], rtol=0, atol=1.0e-10)
    assert np.max(np.abs(native_apt)) > 0.1
    if binary := os.getenv("GXTB_RS_BIN"):
        molecule = tmp_path / "biased-nh2.xyz"
        apt_path = tmp_path / "apt.tsv"
        lines = [
            symbol + " " + " ".join(str(value) for value in row)
            for symbol, row in zip(atoms.get_chemical_symbols(), positions, strict=True)
        ]
        molecule.write_text("3\nNH2\n" + "\n".join(lines) + "\n", encoding="utf-8")
        cli = subprocess.run(
            [
                binary, str(molecule), "--bohr", "--uhf", "1",
                "--efield", "0.008,-0.002,0.006", "--ir", "--apt-save", str(apt_path),
                "--scf-energy-tol", "1e-12", "--scf-density-tol", "1e-10",
                "--scf-residual-tol", "1e-10",
            ],
            check=True,
            text=True,
            capture_output=True,
        )
        assert "via field differences" not in cli.stdout + cli.stderr
        np.testing.assert_allclose(np.loadtxt(apt_path), native_apt, rtol=0, atol=5.0e-7)


def test_divide_conquer(water):
    numbers, positions = water
    result = gxtb_native.divide_conquer(numbers, positions)
    assert result["subsystems"] >= 1
    assert result["gradient"].shape == (len(numbers), 3)
    # A = E - T*S_el, and the entropy term is non-positive by construction.
    assert result["entropy_term"] <= 1.0e-12
    assert result["free_energy"] == pytest.approx(
        result["energy"] + result["entropy_term"], abs=1e-10
    )
    assert any("DC-g-xTB" in line for line in result["messages"])


def test_divide_conquer_smooth_partition_warns(water):
    """A smooth partition MUST carry its over-binding-bias warning."""
    numbers, positions = water
    with pytest.warns(UserWarning, match="over-binding bias"):
        result = gxtb_native.divide_conquer(numbers, positions, smooth="erf:0.5")
    assert any("over-binding bias" in w for w in result["warnings"])


# --------------------------------------------------------------------------
# Periodic features
# --------------------------------------------------------------------------


def test_elastic_constants(helium_cell):
    numbers, positions, cell = helium_cell
    result = gxtb_native.elastic_constants(numbers, positions, cell)
    assert result["voigt"].shape == (6, 6)
    assert np.isfinite(result["voigt"]).all()
    # GPa is a pure rescale of the Eh/bohr^3 matrix; a mismatch means the two
    # views were computed from different tensors. Multiplied rather than
    # divided: an exactly-zero Voigt component is legitimate here and a ratio
    # would turn it into a NaN.
    assert np.allclose(
        result["voigt_gpa"], result["voigt"] * 29421.026486, rtol=1e-9, atol=0.0
    )
    assert result["bulk_modulus_gpa"] == pytest.approx(
        result["bulk_modulus"] * 29421.026486, rel=1e-9
    )
    assert result["base_stress"].shape == (3, 3)


def test_elastic_constants_of_an_open_shell_cell_take_the_analytic_route():
    """v0.6.0: the clamped-ion and the relaxed-ion tensor of an unrestricted
    cell are analytic (values: test_open_shell_strain.py), and the one atom of
    this cell has no internal strain, so the two are the same tensor."""
    numbers = np.array([1], dtype=np.int64)
    positions = np.array([[0.10, 0.05, 0.00]]) * CLI_BOHR_PER_ANGSTROM
    cell = np.array([[3.4, 0.1, 0.0], [0.0, 3.5, 0.1], [0.1, 0.0, 3.6]]) * CLI_BOHR_PER_ANGSTROM
    clamped = gxtb_native.elastic_constants(numbers, positions, cell, uhf=1)
    assert clamped["route"] == "analytic-2n+1"
    assert clamped["route_reason"] is None
    assert np.isfinite(clamped["voigt"]).all()
    assert clamped["interchange_asymmetry"] <= 1e-10 * np.abs(clamped["voigt"]).max()
    relaxed = gxtb_native.elastic_constants(
        numbers, positions, cell, uhf=1, relax_ions=True
    )
    assert relaxed["route"] == "analytic-2n+1"
    assert relaxed["route_reason"] is None
    assert relaxed["modes_kept"] == 0
    assert np.abs(relaxed["voigt"] - clamped["voigt"]).max() <= 1e-12


@needs_cli
def test_elastic_c11_matches_the_cli(helium_cell, tmp_path):
    numbers, positions, cell = helium_cell
    path = _write_xyz(tmp_path / "he.xyz", numbers, positions, cell)
    out = subprocess.run(
        [CLI, "--elastic", str(path)],
        capture_output=True,
        text=True,
        check=True,
        env=CLI_ENV,
    ).stdout
    # splitlines()[0] is the tail of the banner line; [1] is the first Voigt
    # row, whose first column is the periodic electric-field response.
    block = out.split("elastic constants (clamped-ion) / Eh*bohr^-3")[1].splitlines()
    row = block[1].split()
    assert len(row) == 6, f"unexpected Voigt row {block[1]!r}"
    result = gxtb_native.elastic_constants(numbers, positions, cell)
    assert float(row[0]) == pytest.approx(result["voigt"][0][0], rel=1e-5)
    # The remaining columns are compared only where they are physically
    # non-zero: the ~1e-17 symmetry-zero entries are a parallel-reduction
    # cancellation, and a ratio on them amplifies noise into a 2x
    # "disagreement" that says nothing about the wiring. (The geometries
    # themselves now agree exactly -- `_write_xyz` converts with the CLI's own
    # `BOHR_PER_ANGSTROM`; what is left here is the CLI's PRINT precision,
    # which is 6 significant figures.)
    for column, printed in enumerate(row):
        if abs(result["voigt"][0][column]) < 1.0e-10:
            assert abs(float(printed)) < 1.0e-10
            continue
        assert float(printed) == pytest.approx(
            result["voigt"][0][column], rel=1e-5
        ), f"CLI and Python disagree on C1{column + 1}"


@slow
def test_third_order_elastic_constants(helium_cell):
    numbers, positions, cell = helium_cell
    result = gxtb_native.third_order_elastic_constants(numbers, positions, cell)
    assert result["voigt"].shape == (6, 6, 6)
    assert result["stress_evaluations"] == 73
    assert np.isfinite(result["voigt"]).all()
    assert "toec:" in result["messages"][1]
    # The route and its provenance travel with the numbers (design §11c).
    assert result["route"] == "stress-differences"
    assert "FiniteDifference" in result["provenance"]
    assert result["strain_step"] == pytest.approx(4.0e-3)


def test_third_order_elastic_analytic_route_refuses_a_step(helium_cell):
    """``strain_step`` configures the DIFFERENCE route only.

    The analytic route differentiates nothing, so a step it would silently
    ignore is a typed error on every surface -- the same rule ``--toec-step``
    follows at the CLI. This refusal costs no SCF, which is why it is not
    marked slow.
    """
    numbers, positions, cell = helium_cell
    with pytest.raises(Exception, match="stress-differences"):
        gxtb_native.third_order_elastic_constants(
            numbers, positions, cell, route="analytic", strain_step=4.0e-3
        )


def test_fourth_order_elastic_analytic_route_refuses_open_shell_strain(helium_cell):
    """The pure-strain analytic route requires the restricted strain response."""
    numbers, positions, cell = helium_cell
    with pytest.raises(NotImplementedError, match="open-shell strain response"):
        gxtb_native.fourth_order_elastic_constants(
            numbers, positions, cell, charge=1, uhf=1, route="analytic"
        )


@slow
def test_fourth_order_elastic_constants(helium_cell):
    numbers, positions, cell = helium_cell
    result = gxtb_native.fourth_order_elastic_constants(numbers, positions, cell)
    assert result["voigt"].shape == (6, 6, 6, 6)
    assert result["stress_evaluations"] == 244


def test_phonons_on_the_commensurate_grid(hydrogen_cell):
    numbers, positions, cell = hydrogen_cell
    result = gxtb_native.phonons(numbers, positions, cell, replication=[2, 1, 1])
    nat = len(numbers)
    assert result["q_points"].shape == (2, 3)
    assert result["frequencies_cm"].shape == (2, 3 * nat)
    assert result["asr_removed"] < 1.0e-3
    assert result["table"].startswith("# gxtb-rs phonons")
    # The three ACOUSTIC branches at Gamma are pure translations and must sit
    # at zero; the optical ones must not. The bound is loose on purpose: it is
    # here to catch a scrambled cell map (which puts hundreds of cm^-1 into the
    # acoustic branches), not to grade the ASR.
    gamma = np.sort(np.abs(result["frequencies_cm"][0]))
    assert gamma[:3].max() < 25.0, "acoustic branches are not at zero"
    assert gamma[-1] > 100.0, "expected an optical branch on this cell"
    # The polarization vectors, (nq, 3N modes, 3N components, [re, im]). Only
    # the normalization is a promise the header makes, so it is the only thing
    # asserted numerically here; the identity gates (orthogonality, and the
    # acoustic subspace spanning the rigid translations) live in the Rust
    # `tests/phonon.rs` gate, which this test only has to see through.
    vectors = result["eigenvectors"]
    assert vectors.shape == (2, 3 * nat, 3 * nat, 2)
    norms = (vectors**2).sum(axis=(2, 3))
    assert np.allclose(norms, 1.0, atol=1e-9), norms
    assert result["vectors_table"].startswith("# gxtb-rs phonons")
    # One row per (q, mode, atom), plus the header block.
    rows = [
        line
        for line in result["vectors_table"].splitlines()
        if line and not line.startswith("#")
    ]
    assert len(rows) == 2 * 3 * nat * nat


def test_phonon_band_reports_the_split_decision(hydrogen_cell):
    numbers, positions, cell = hydrogen_cell
    result = gxtb_native.phonon_band(
        numbers, positions, cell, "0,0,0:0.5,0,0", points_per_segment=2
    )
    nat = len(numbers)
    assert result["frequencies_cm"].shape == (3, 3 * nat)
    assert result["q_points"].shape == (3, 3)
    assert result["gamma_points"][0] is True
    assert result["born_charges"].shape == (nat, 3, 3)
    assert result["dielectric"].shape == (3, 3)
    # The `report` mode never adds D^NA at Gamma; that is the whole point of it
    # being the default, and a caller must be able to see it.
    assert result["nonanalytic_added"] is False
    assert np.isfinite(result["dipole_r_squared"])
    # The grid the interpolation was built on comes back with it, so the caller
    # can check the on-grid values the interpolation must reproduce exactly.
    assert result["grid"]["frequencies_cm"].shape[1] == 3 * nat
    # A missing epsilon must WARN, not be silently taken as 1.0.
    assert any("no --nac-epsilon given" in w for w in result["warnings"])


def test_phonon_band_accepts_a_vertex_sequence(hydrogen_cell):
    """The wrapper turns a list of triples into the spec the extension takes."""
    numbers, positions, cell = hydrogen_cell
    spec = gxtb_native.phonon_band(
        numbers, positions, cell, "0.0,0.0,0.0:0.5,0.0,0.0", points_per_segment=1
    )
    listed = gxtb_native.phonon_band(
        numbers, positions, cell, [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)],
        points_per_segment=1,
    )
    # Frequencies in cm^-1: the acoustic branches sit at ~1e-5 and are pure
    # cancellation, so the floor is 1 cm^-1 rather than a numerical epsilon.
    assert_surface_parity(
        spec["frequencies_cm"], listed["frequencies_cm"], floor=1.0
    )


def test_born_charges(hydrogen_cell):
    numbers, positions, cell = hydrogen_cell
    result = gxtb_native.born_charges(numbers, positions, cell)
    nat = len(numbers)
    assert result["born"].shape == (nat, 3, 3)
    assert result["raw_tensors"].shape == (nat, 3, 3)
    assert result["static_charges"].shape == (nat,)
    # The projected set obeys the acoustic sum rule exactly by construction.
    assert np.abs(result["born"].sum(axis=0)).max() < 1.0e-8
    assert result["charge_conservation_residual"] < 1.0e-6
    # The DEFAULT source is the model route, and it says so. This is the key
    # that keeps the two Z* distinguishable now that both are reachable.
    assert result["source"] == "model"


def test_born_charges_dfpt_is_a_different_object_under_the_same_name(hydrogen_cell):
    """`source='dfpt'` gives the FIRST-PRINCIPLES Z*, with its own keys.

    Deliberately NOT the same dict shape as the model route: they are different
    objects (a charge-partitioning estimate vs. a d/dk response), and giving
    them the same keys would invite exactly the confusion that kept this row
    unwired.
    """
    numbers, positions, cell = hydrogen_cell
    result = gxtb_native.born_charges(numbers, positions, cell, source="dfpt")
    nat = len(numbers)
    assert result["source"] == "dfpt"
    assert result["tensors"].shape == (nat, 3, 3)
    assert result["frozen"].shape == (nat, 3, 3)
    assert result["ionic"].shape == (nat,)
    assert "born" not in result and "raw_tensors" not in result
    assert result["sum_rule_residual"] < 1.0e-6
    assert np.isfinite(result["grid_residue"])
    assert result["converged"] is True
    # Homonuclear H2 has zero Born charge by symmetry. The production F_R
    # columns include the analytic periodic AES contribution.
    np.testing.assert_allclose(result["tensors"], 0.0, atol=1.0e-6)
    assert result["provenance"] == "Analytic"
    with pytest.raises(ValueError, match="unknown Born-charge source"):
        gxtb_native.born_charges(numbers, positions, cell, source="berry")


def test_dielectric_tensor(hydrogen_cell):
    numbers, positions, cell = hydrogen_cell
    result = gxtb_native.dielectric_tensor(numbers, positions, cell)
    assert result["epsilon_infinity"].shape == (3, 3)
    assert result["polarizability"].shape == (3, 3)
    assert result["volume"] > 0.0
    assert list(result["replication"]) == [1, 1, 1]
    # eps is a second energy derivative: symmetric and positive definite.
    epsilon = result["epsilon_infinity"]
    assert np.abs(epsilon - epsilon.T).max() < 1.0e-10
    assert np.linalg.eigvalsh(0.5 * (epsilon + epsilon.T)).min() > 0.0
    assert result["asymmetry"] < 1.0e-10
    assert result["minimum_eigenvalue"] > 0.0
    assert result["converged"] is True
    assert result["provenance"] == "Analytic"
    # The narration says what it is NOT, on every surface.
    assert any("NOT --nac-epsilon" in line for line in result["messages"])


def test_berry_polarization_never_returns_total_alone(hydrogen_cell):
    """P is multivalued; the branch bookkeeping is not optional.

    This is the assertion the registry row asked for: a caller must not be able
    to read `total` without the quantum it is defined modulo, which lattice
    directions carried a string, and which Cartesian components are complete.
    """
    numbers, positions, cell = hydrogen_cell
    incomplete_sampling = r"^WARNING \[berry\] (?:lattice direction [23]|the Cartesian component P_[yz])"
    with pytest.warns(UserWarning, match=incomplete_sampling):
        result = gxtb_native.berry_polarization(
            numbers, positions, cell, replication=[3, 1, 1]
        )
    assert result["total"].shape == (3,)
    for companion in ("quantum", "sampled", "determined"):
        assert companion in result, (
            f"berry_polarization returned `total` without {companion!r}; P is only "
            "defined modulo the polarization quantum, so one branch under a plain "
            "name is worse than no answer"
        )
    assert result["quantum"].shape == (3, 3)
    assert list(result["sampled"]) == [True, False, False]
    assert list(result["determined"]) == [True, False, False]
    assert list(result["string_length"]) == [3, 0, 0]
    # The quantum IS a_alpha / V.
    expected = np.asarray(cell, dtype=float) / result["volume"]
    np.testing.assert_allclose(result["quantum"], expected, rtol=1e-12, atol=0.0)
    # total = electronic + ionic + atomic_dipole, on the surface as in the
    # library -- so a caller can see where the number came from.
    np.testing.assert_allclose(
        result["total"],
        result["electronic"] + result["ionic"] + result["atomic_dipole"],
        rtol=1e-10,
        atol=1e-18,
    )
    assert any("MODULO" in line for line in result["messages"])
    assert result["worst_link_deficit"] < 0.9


def test_berry_polarization_refuses_a_torus_with_no_string(hydrogen_cell):
    """[1,1,1] cannot carry a Wilson loop, and is refused rather than zeroed."""
    numbers, positions, cell = hydrogen_cell
    with pytest.raises(ValueError, match="three divisions"):
        gxtb_native.berry_polarization(numbers, positions, cell)


@slow
def test_cubic_force_constants(hydrogen_cell):
    numbers, positions, cell = hydrogen_cell
    result = gxtb_native.cubic_force_constants(numbers, positions, cell)
    nat = len(numbers)
    assert result["primitive_atoms"] == nat
    assert result["constants"].shape == (3 * nat, 3 * nat, 3 * nat)
    assert result["table"].splitlines()[0].startswith("#")
    assert np.isfinite(result["permutation_residual"])
    assert np.isfinite(result["acoustic_residual"])
    # The analytic 2n+1 route is the default and has no displacement.
    assert result["route"] == "analytic"
    assert result["step"] is None
    assert isinstance(result["provenance"], str)


def test_cubic_force_constants_refuses_a_step_on_the_analytic_route(hydrogen_cell):
    """A displacement the analytic route would ignore is refused, not dropped."""
    numbers, positions, cell = hydrogen_cell
    with pytest.raises(ValueError, match="hessian-differences"):
        gxtb_native.cubic_force_constants(numbers, positions, cell, step=5.0e-3)
    with pytest.raises(ValueError, match="route must be"):
        gxtb_native.cubic_force_constants(numbers, positions, cell, route="finite")


@slow
def test_cubic_force_constants_can_omit_the_tensor(hydrogen_cell):
    numbers, positions, cell = hydrogen_cell
    result = gxtb_native.cubic_force_constants(
        numbers, positions, cell, return_tensor=False
    )
    assert result["constants"] is None
    assert result["table"]


def test_gruneisen(hydrogen_cell):
    numbers, positions, cell = hydrogen_cell
    result = gxtb_native.gruneisen(numbers, positions, cell, bulk_modulus_gpa=25.0)
    assert len(result["q_points"]) == 1
    modes = result["q_points"][0]["modes"]
    assert len(modes) == 3 * len(numbers)
    for mode in modes:
        # Either a parameter or a stated reason for not producing one; never a
        # made-up number and never a silent omission.
        assert (mode["gruneisen"] is None) != (mode["skip_reason"] is None)
    table = result["thermal_expansion"]
    assert table is not None
    assert table["bulk_modulus_gpa"] == 25.0
    assert len(table["temperatures"]) == len(table["alpha"]) == 5


def test_gruneisen_without_a_bulk_modulus_says_so(hydrogen_cell):
    numbers, positions, cell = hydrogen_cell
    result = gxtb_native.gruneisen(numbers, positions, cell)
    assert result["thermal_expansion"] is None
    assert any("bulk-modulus" in line for line in result["messages"])


def test_bands(hydrogen_cell):
    numbers, positions, cell = hydrogen_cell
    result = gxtb_native.bands(
        numbers, positions, cell, "G:0.5,0,0", kpoints=[2, 1, 1], points_per_segment=3
    )
    path = result["band_path"]
    assert path is not None
    # `sample_k_path` decides the sample count; what has to hold is that every
    # per-point array agrees on it, since they are read together.
    points = path["distances"].shape[0]
    assert points >= 2
    assert path["energies"].shape[0] == points
    assert path["kpoints_cartesian"].shape == (points, 3)
    assert path["kpoints_fractional"].shape == (points, 3)
    assert result["dos"] is None
    assert np.isfinite(result["fermi_level"])
    # The Gamma tick is resolved for us; every other conventional label is
    # refused because its coordinates depend on the cell setting.
    assert any(tick["label"] == "G" for tick in path["ticks"])


def test_bands_refuses_unresolvable_labels(hydrogen_cell):
    numbers, positions, cell = hydrogen_cell
    with pytest.raises(ValueError, match="REFUSED|three comma-separated"):
        gxtb_native.bands(numbers, positions, cell, "G:X", kpoints=[2, 1, 1])


def test_dos(hydrogen_cell, tmp_path):
    numbers, positions, cell = hydrogen_cell
    save = tmp_path / "dos.dat"
    result = gxtb_native.dos(
        numbers, positions, cell, kpoints=[2, 1, 1], points=101, save=str(save)
    )
    dos = result["dos"]
    assert dos is not None
    assert dos["energies"].shape == (101,)
    assert dos["values"].shape == (101,)
    assert (dos["values"] >= 0.0).all()
    assert save.exists()
    assert result["band_path"] is None


def test_periodic_features_refuse_a_degenerate_cell(water):
    """A zero-volume 'cell' must be refused, not integrated over."""
    numbers, positions = water
    with pytest.raises(ValueError):
        gxtb_native.phonons(numbers, positions, np.zeros((3, 3)))


# --------------------------------------------------------------------------
# design §18 periodic routes and §16 OBS routes
# --------------------------------------------------------------------------


def test_phonon_thermodynamics_obeys_the_harmonic_monotonicities(hydrogen_cell):
    """phonon thermodynamics through Python: the same identities the Rust gate asserts.

    `imaginary="exclude"` on purpose: H2 in a box at a non-equilibrium bond
    length has librational branches that need not be stationary, and the
    exclusion path is one of the two decisions the route is allowed to make.
    """
    numbers, positions, cell = hydrogen_cell
    result = gxtb_native.phonon_thermodynamics(
        numbers, positions, cell, replication=[2, 1, 1], imaginary="exclude",
        temperatures=[0.0, 100.0, 300.0, 600.0],
    )
    assert result["zero_point_energy"] > 0.0
    assert result["free_energy"][0] == result["zero_point_energy"]
    assert result["entropy"][0] == 0.0
    assert np.all(np.diff(result["free_energy"]) < 0.0), "F must decrease with T"
    assert np.all(np.diff(result["entropy"]) > 0.0), "S must increase with T"
    assert np.all(np.diff(result["heat_capacity"]) > 0.0), "C_v must increase with T"
    # The three Gamma acoustic branches are removed by PROJECTION and counted.
    assert result["acoustic_excluded"] >= 3
    assert any("by PROJECTION" in line for line in result["warnings"])
    dos = result["dos"]
    assert abs(dos["integral"] - dos["branches"]) < 1.0e-3 * dos["branches"]


def test_elastic_moduli_withhold_the_moduli_unless_born_stable(helium_cell):
    """derived elastic quantities: `stable` decides whether `moduli`/`acoustic` exist at all."""
    numbers, positions, cell = helium_cell
    result = gxtb_native.elastic_moduli(numbers, positions, cell)
    assert result["voigt"].shape == (6, 6)
    assert result["stability_eigenvalues"].shape == (6,)
    if result["stable"]:
        moduli = result["moduli"]
        assert moduli is not None and result["acoustic"] is not None
        # Voigt >= Hill >= Reuss is an identity.
        assert moduli["bulk_reuss"] <= moduli["bulk_hill"] <= moduli["bulk_voigt"]
        assert result["acoustic"]["debye_temperature"] > 0.0
    else:
        assert result["moduli"] is None and result["acoustic"] is None
        assert any("Born stability criteria FAIL" in line for line in result["warnings"])


def test_equation_of_state_reports_both_forms_and_the_spread(helium_cell):
    """Check the physical minimum on rocksalt and the refusal on the He scan."""
    numbers, positions, cell = helium_cell
    with pytest.raises(ValueError, match=r"E\(V\) fit has no (strict minimum|minimum at a positive volume)"):
        gxtb_native.equation_of_state(numbers, positions, cell)

    numbers = np.array([11, 17])
    half_lattice = 3.6 * CLI_BOHR_PER_ANGSTROM
    positions = np.array([[0.0, 0.0, 0.0], [half_lattice] * 3])
    cell = (np.ones((3, 3)) - np.eye(3)) * half_lattice
    result = gxtb_native.equation_of_state(numbers, positions, cell, etemp=0.0)
    assert result["volumes"].shape == (7,)
    assert result["energies"].shape == (7,)
    assert 0 < int(np.argmin(result["energies"])) < 6
    low, high = result["volumes"][[0, -1]]
    for form in ("birch_murnaghan", "vinet"):
        fit = result[form]
        assert fit["converged"] and low < fit["v0"] < high
        assert fit["b0"] > 0.0
        assert fit["residual_rms"] >= 0.0
    birch, vinet = result["birch_murnaghan"], result["vinet"]
    assert result["b0_spread"] == abs(birch["b0"] - vinet["b0"])
    assert result["b0_spread_gpa"] == pytest.approx(
        result["b0_spread"] * 29_421.026_486, rel=1.0e-12
    )

    def energy_at_volume(volume):
        scale = np.cbrt(volume / np.linalg.det(cell))
        return gxtb_native.periodic_single_point(
            numbers, scale * positions, scale * cell, etemp=0.0
        )["energy_per_cell"]

    # The three parameters of either form meet the curvature at the minimum only
    # in a scan close to it; over the default range they are 6 % off here.
    scales = np.linspace(0.9825, 0.9925, 7)
    close = gxtb_native.equation_of_state(numbers, positions, cell, scales=list(scales), etemp=0.0)
    birch, vinet = close["birch_murnaghan"], close["vinet"]
    volume = birch["v0"]
    center = energy_at_volume(volume)
    for step in (1.0, 0.5):
        above = energy_at_volume(volume + step) - center
        below = energy_at_volume(volume - step) - center
        curvature = (above + below) / step**2
        reference = volume * curvature
        assert birch["b0"] == pytest.approx(reference, rel=0.01)
        assert vinet["b0"] == pytest.approx(reference, rel=0.01)


def test_static_dielectric_reports_the_lst_ratio_or_refuses(hydrogen_cell):
    """static dielectric response and crystal IR: eps_0 from the Gamma spectrum, or a REFUSAL naming the soft mode.

    Either outcome is a correct behaviour on this fixture; what must not
    happen is a finite eps_0 alongside an imaginary optical mode.
    """
    numbers, positions, cell = hydrogen_cell
    try:
        result = gxtb_native.static_dielectric(
            numbers, positions, cell, 1.5, replication=[1, 1, 1]
        )
    except (ValueError, RuntimeError) as error:
        assert "soft-mode floor" in str(error)
        return
    assert result["epsilon_static"].shape == (3, 3)
    assert result["lst_ratio"].shape == (3,)
    assert np.all(np.diag(result["epsilon_static"]) >= np.diag(result["epsilon_infinity"]))
    assert result["born_source"] == "model"
    assert len(result["acoustic_modes"]) == 3


@slow
def test_quartic_force_constants_export_states_its_conventions(hydrogen_cell, tmp_path):
    """quasi-harmonic expansion and thermal transport: the four-phonon material, with both residuals in the header."""
    numbers, positions, cell = hydrogen_cell
    path = tmp_path / "phi4.txt"
    result = gxtb_native.quartic_force_constants(
        numbers,
        positions,
        cell,
        replication=[1, 1, 1],
        save=str(path),
        route="hessian-differences",
    )
    assert result["hessian_evaluations"] == 1 + 2 * 6 + 4 * 15
    assert result["route"] == "hessian-differences"
    assert result["step"] is not None
    assert result["provenance"].startswith("FiniteDifference")
    header = path.read_text().splitlines()
    assert header[0].startswith("# gxtb-rs periodic quartic force constants")
    assert any("integrability" in line for line in header[:12])
    assert result["export"].startswith(header[0])


def test_quartic_force_constants_refuses_a_step_on_the_analytic_route(hydrogen_cell):
    """the periodic frozen-kernel Jet made the analytic 2n+2 route the default: a displacement it would
    ignore is refused, not dropped, and an unknown route is named."""
    numbers, positions, cell = hydrogen_cell
    with pytest.raises(ValueError, match="hessian-differences"):
        gxtb_native.quartic_force_constants(numbers, positions, cell, step=1.5e-2)
    with pytest.raises(ValueError, match="route must be"):
        gxtb_native.quartic_force_constants(numbers, positions, cell, route="finite")


def test_electronic_structure_satisfies_its_identities(water):
    """exposing existing quantities: the matrices and the MEASURED identities through Python."""
    numbers, positions = water
    result = gxtb_native.electronic_structure(numbers, positions)
    nao = result["overlap"].shape[0]
    assert result["overlap"].shape == (nao, nao)
    assert result["core_hamiltonian"].shape == (nao, nao)
    assert result["density"].shape == (nao, nao)
    assert result["alpha_density"] is None and result["beta_density"] is None
    # Tr(PS) = N, recomputed from the returned arrays.
    n = float(np.trace(result["density"] @ result["overlap"]))
    assert abs(n - result["electron_count"]) < 1.0e-9
    assert set(result["orbital_energies"]) == {"restricted"}
    assert abs(result["occupations"]["restricted"].sum() - result["electron_count"]) < 1.0e-9
    mulliken = result["mulliken"]
    assert abs(mulliken["ao"].sum() - mulliken["shell"].sum()) < 1.0e-9
    assert result["identities"]["worst"] < 1.0e-9
    # Item 21: the model's reference count for neutral water is 8 to 5e-11 —
    # a property of the parameter tables, reported rather than rounded.
    assert abs(result["reference_valence_electrons"] - 8.0) < 1.0e-9
    assert result["converged"] is True


def test_molecular_multipole_rank_one_is_the_dipole_within_the_reported_leak(water):
    """molecular multipoles: rank 1 vs the production dipole, bounded by the measured leak."""
    numbers, positions = water
    point = gxtb_native.single_point(numbers, positions)
    multipole = gxtb_native.molecular_multipole(numbers, positions, 1, convention="cartesian")
    assert multipole["tensor"].shape == (3,)
    leak = abs(multipole["metric_regularizer_leak"])
    assert leak > 1.0e-10, "the regularizer leak is what separates the two routes"
    bound = leak * float(np.abs(positions).max())
    assert np.max(np.abs(multipole["tensor"] - point["dipole"])) <= bound
    quadrupole = gxtb_native.molecular_multipole(numbers, positions, 2)
    assert quadrupole["tensor"].shape == (3, 3)
    assert abs(np.trace(quadrupole["tensor"])) < 1.0e-12, "detraced means traceless"
    with pytest.raises((ValueError, RuntimeError)):
        gxtb_native.molecular_multipole(numbers, positions, 1, convention="spherical")


def test_multipole_gradient_rank_one_is_the_apt(water):
    """molecular multipoles item 49: the rank-1 gradient IS the analytic APT."""
    numbers, positions = water
    result = gxtb_native.multipole_gradient(numbers, positions, 1, convention="cartesian")
    assert result["derivatives"].shape == (3 * len(numbers), 3)
    assert result["converged"] is True
    assert result["provenance"].startswith("Analytic")


def test_orbital_energy_gradients_resolve_degeneracy_and_carry_convergence(water):
    """orbital-energy response: shapes, the degenerate-block contract, and the §2.2 flag."""
    numbers, positions = water
    result = gxtb_native.orbital_energy_gradients(numbers, positions)
    norb = result["orbital_energies"].shape[0]
    assert result["gradients"].shape == (norb, 3 * len(numbers))
    assert result["amplitudes"].shape == (3 * len(numbers), norb, norb)
    assert sorted(i for block in result["degenerate_blocks"] for i in block) == list(range(norb))
    assert result["converged"] is True
    gap = gxtb_native.frontier_gap_gradient(numbers, positions)
    assert gap["gradient"].shape == (3 * len(numbers),)
    expected = result["gradients"][gap["lumo"]] - result["gradients"][gap["homo"]]
    if not gap["frontier_degenerate"]:
        assert np.allclose(gap["gradient"], expected, atol=1.0e-12)
    # An artificial non-convergence reaches the top of the API (design §2.2).
    starved = gxtb_native.orbital_energy_gradients(
        numbers, positions, response_max_iterations=1
    )
    assert starved["converged"] is False
    assert any("WARNING [cpscf]" in line for line in starved["warnings"])


# --------------------------------------------------------------------------
# surface wiring: the REFUSALS of the five new routes.
#
# Every one of these is checked BEFORE any SCF runs, which is the point: a
# malformed request must cost nothing, and the message must name the stage so
# the caller knows which argument to fix.
# --------------------------------------------------------------------------


def test_periodic_dc_refuses_a_degenerate_cell(water):
    """A zero-volume 'cell' is not a periodic system."""
    numbers, positions = water
    with pytest.raises(ValueError):
        gxtb_native.periodic_dc(numbers, positions, np.zeros((3, 3)))
    with pytest.raises(ValueError):
        gxtb_native.dc_stress(numbers, positions, np.zeros((3, 3)))


def test_dc_stress_refuses_a_non_positive_strain_step(water_cell):
    """The step is validated before the DC run, not after it."""
    numbers, positions, cell = water_cell
    for step in (0.0, -1.0e-4, float("nan")):
        with pytest.raises(ValueError, match="strain step"):
            gxtb_native.dc_stress(numbers, positions, cell, strain_step=step)


def test_hyper_raman_refuses_an_empty_or_out_of_range_request(dihydrogen):
    """Both refusals are cheap: the coordinate list is checked first."""
    numbers, positions = dihydrogen
    with pytest.raises(ValueError, match="no coordinate requested"):
        gxtb_native.hyper_raman(numbers, positions, coordinates=[])
    with pytest.raises(ValueError, match="outside 0..6"):
        gxtb_native.hyper_raman(numbers, positions, coordinates=[99])


def test_analytic_quartic_force_constants_refuses_a_bad_request(dihydrogen):
    """An out-of-range coordinate, an out-of-range pattern index, and a pattern
    whose atom count does not match the molecule."""
    numbers, positions = dihydrogen
    with pytest.raises(ValueError, match="outside 0..6"):
        gxtb_native.analytic_quartic_force_constants(
            numbers, positions, [[0, 0, 0, 99]]
        )
    with pytest.raises(ValueError, match="pattern outside"):
        gxtb_native.analytic_quartic_force_constants(
            numbers,
            positions,
            [[0, 0, 0, 1]],
            patterns=[[[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]],
        )
    with pytest.raises(ValueError, match="atom rows"):
        gxtb_native.analytic_quartic_force_constants(
            numbers,
            positions,
            [[0, 0, 0, 0]],
            patterns=[[[0.0, 0.0, 1.0]]],
        )


def test_analytic_quartic_force_constants_block_refuses_a_bad_request(dihydrogen):
    """The block route's own input checks, before any SCF."""
    numbers, positions = dihydrogen
    with pytest.raises(ValueError, match="no block coordinate requested"):
        gxtb_native.analytic_quartic_force_constants_block(numbers, positions, [])
    with pytest.raises(ValueError, match="outside 0..6"):
        gxtb_native.analytic_quartic_force_constants_block(numbers, positions, [0, 99])


@slow
def test_analytic_quartic_force_constants_block_wiring(dihydrogen):
    """The quartic BLOCK route returns coordinates, not pattern indices, and
    the same numbers the Cartesian request gives for those quadruples.

    ``along_patterns`` is False here even though the engine underneath runs on
    unit patterns: the caller named COORDINATES and gets coordinates back, and
    the key exists so a reader never has to remember which table the indices
    are into.
    """
    numbers, positions = dihydrogen
    coordinates = [2, 5]
    expected = [
        [2, 2, 2, 2],
        [2, 2, 2, 5],
        [2, 2, 5, 5],
        [2, 5, 5, 5],
        [5, 5, 5, 5],
    ]
    block = gxtb_native.analytic_quartic_force_constants_block(
        numbers, positions, coordinates
    )
    assert block["quadruples"] == expected
    assert block["along_patterns"] is False
    assert block["converged"] is True
    assert block["values"].shape == (len(expected),)
    assert np.all(np.isfinite(block["values"]))
    assert block["max_abs"] > 1.0e-4

    cartesian = gxtb_native.analytic_quartic_force_constants(
        numbers, positions, expected
    )
    np.testing.assert_array_equal(block["values"], cartesian["values"])


def test_the_molecular_analytic_tensors_are_not_the_periodic_ones():
    """The two families share four words and no code path.

    `cubic_force_constants` / `quartic_force_constants` are the PERIODIC
    finite-difference-of-supercell-Hessian tensors; the `analytic_` ones are
    the molecular 2n+1 / 2n+2 assemblies. They are separate registry rows,
    separate entry points and separate Rust modules, and this asserts the
    surface never collapsed them into one name.
    """
    rows = {row["id"]: row for row in gxtb_rs.gxtb_rs.feature_registry()}
    assert rows["cubic-fc"]["rust_entry"].startswith("phonon::cubic")
    assert rows["quartic-fc"]["rust_entry"].startswith("phonon::quartic")
    assert rows["analytic-cubic-fc"]["rust_entry"].startswith("response::cubic_force")
    assert rows["analytic-quartic-fc"]["rust_entry"].startswith(
        "response::quartic_force"
    )
    assert rows["analytic-cubic-fc"]["python_name"] != rows["cubic-fc"]["python_name"]
    assert (
        rows["analytic-quartic-fc"]["python_name"] != rows["quartic-fc"]["python_name"]
    )
    assert rows["analytic-cubic-fc"]["ase_name"] != rows["cubic-fc"]["ase_name"]
    # ...and `dc` / `periodic-dc` likewise: one molecular, one at Gamma on a
    # torus partition, neither a keyword of the other.
    assert rows["dc"]["python_name"] != rows["periodic-dc"]["python_name"]
    assert rows["dc"]["ase_name"] != rows["periodic-dc"]["ase_name"]


@pytest.mark.parametrize("uhf", [0, 1])
@pytest.mark.parametrize("with_forces", [False, True])
def test_the_free_energy_of_a_cell_holds_the_entropy(uhf, with_forces):
    """In a large cell a molecule has its own free energy, and ``-TS`` with it."""
    numbers = np.array([7, 1, 1])
    positions = np.array([[0.0, 0.05, 0.02], [1.56, 0.1, 1.17], [-1.49, -0.05, 1.26]])
    settings = dict(charge=1 - uhf, uhf=uhf, etemp=12000.0)
    molecule = gxtb_native.single_point(numbers, positions, **settings)
    cell = gxtb_native.periodic_single_point(
        numbers, positions, np.diag([30.0, 31.0, 32.0]), forces=with_forces, **settings
    )
    assert molecule["electronic_entropy"] < -1.0e-3
    # A charge interacts with its images, which moves the levels little.
    assert cell["electronic_entropy"] == pytest.approx(molecule["electronic_entropy"], rel=1e-2)
    assert cell["free_energy"] == pytest.approx(
        cell["energy"] + cell["electronic_entropy"], abs=1e-12
    )
    assert cell["free_energy_per_cell"] == pytest.approx(cell["free_energy"], abs=1e-12)


def test_the_force_of_a_warm_cell_is_the_derivative_of_the_free_energy():
    numbers = np.array([7, 1, 1])
    positions = np.array([[0.0, 0.05, 0.02], [1.56, 0.1, 1.17], [-1.49, -0.05, 1.26]])
    cell = np.array([[5.4, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]])
    settings = dict(uhf=1, etemp=12000.0, scf_energy_tol=1e-11, scf_density_tol=1e-9)
    direction = np.array([[0.3, -0.4, 0.2], [-0.5, 0.1, 0.35], [0.25, 0.3, -0.45]])

    def value(key, step):
        moved = positions + step * direction
        return gxtb_native.periodic_single_point(numbers, moved, cell, **settings)[key]

    forces = gxtb_native.periodic_single_point(numbers, positions, cell, forces=True, **settings)
    slope = -np.sum(np.asarray(forces["forces"]) * direction)
    step = 5e-3
    difference = {
        key: (value(key, step) - value(key, -step)) / (2 * step) for key in ("free_energy", "energy")
    }
    assert difference["free_energy"] == pytest.approx(slope, abs=2e-6)
    assert abs(difference["energy"] - slope) > 1e-4


def test_analytic_mixed_derivatives_match_the_quartic_entry_and_refuse_bad_text(dihydrogen):
    """v0.6.0 `analytic_mixed_derivatives`: a Cartesian quadruple on H2 is the
    value `analytic_quartic_force_constants` returns for the same quadruple
    (the two entries reach the same engine through different parsers), and
    malformed slot text is refused before any SCF."""
    numbers, positions = dihydrogen
    mixed = gxtb_native.analytic_mixed_derivatives(numbers, positions, "c2,c2,c5,c5")
    direct = gxtb_native.analytic_quartic_force_constants(
        numbers, positions, [[2, 2, 5, 5]]
    )
    assert mixed["tuples"] == [["c2", "c2", "c5", "c5"]]
    assert mixed["values"][0] == pytest.approx(direct["values"][0], rel=1e-10, abs=1e-12)
    assert abs(mixed["values"][0]) > 1e-3
    for bad, message in [
        ("c2,c2", "3 or 4"),
        ("c2,c2,c6", "outside 0..6"),
        ("c2,c2,e6", "outside 0..6"),
        ("c2,c2,x0", "unknown kind"),
        ("p0,c2,c2", "no pattern table"),
        ("c2,c2,c2;c2,c2,c2,c2", "mix orders"),
    ]:
        with pytest.raises(ValueError, match=message):
            gxtb_native.analytic_mixed_derivatives(numbers, positions, bad)


def test_analytic_mixed_derivatives_on_an_open_shell_cell():
    """Up to two strain slots per tuple are carried on an unrestricted cell, a
    warning names the strains no difference has been compared with, and a
    third strain slot is refused by name at both orders."""
    numbers = np.array([1], dtype=np.int64)
    positions = np.array([[0.10, 0.05, 0.00]]) * CLI_BOHR_PER_ANGSTROM
    cell = np.array([[3.4, 0.1, 0.0], [0.0, 3.5, 0.1], [0.1, 0.0, 3.6]]) * CLI_BOHR_PER_ANGSTROM
    result = gxtb_native.analytic_mixed_derivatives(
        numbers, positions, "c0,c0,e0", cell=cell, uhf=1
    )
    assert result["tuples"] == [["c0", "c0", "e0"]]
    assert np.isfinite(result["values"]).all()
    assert result["provenance"] == "Analytic"
    warned = "have not been compared with finite differences"
    assert not any(warned in line for line in result["warnings"])

    def mixed(tuples):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = gxtb_native.analytic_mixed_derivatives(
                numbers, positions, tuples, cell=cell, uhf=1
            )
        assert np.isfinite(out["values"]).all()
        return [line for line in out["warnings"] if warned in line]

    assert mixed("c0,e0,e1;c0,e3,e5;c0,c1,e0") == []
    (line,) = mixed("c0,c0,e0;c0,c1,e4;c0,c1,e2")
    assert "RESULT MAY BE WRONG" in line and "e2; e4" in line
    assert mixed("c0,c1,e1,e0;c0,c1,c2,e0") == []
    (line,) = mixed("c0,c1,e1,e0;c0,c1,e0,e4;c0,c1,c2,e3")
    assert "e0,e4; e3" in line
    for tuples in ["e0,e1,e2", "c0,e0,e1,e2", "e0,e0,e0,e0"]:
        with pytest.raises(NotImplementedError, match="STRAIN slot"):
            gxtb_native.analytic_mixed_derivatives(
                numbers, positions, tuples, cell=cell, uhf=1
            )
