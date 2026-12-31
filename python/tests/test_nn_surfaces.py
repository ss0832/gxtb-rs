# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Every property that takes an NN-xTB model takes it from Python and from ASE.

For each: the model changes the number, the two surfaces give the same one, and
a model that predicts nothing leaves the number of g-xTB. The values themselves
are compared with differences in the Rust tests (``validation/nn_xtb_tests.md``).
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from gxtb_rs import gxtb_native
from gxtb_rs import gxtb_rs as native_module
from gxtb_rs.gxtb_ase import Bohr, GxTB

FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures/nn"
MODEL = str(FIXTURES / "density-v008.gxnn")
NUMBERS = [8, 1, 1]
POSITIONS = np.array([[0.02, 0.0, -0.14], [0.1, 1.49, 1.137], [0.0, -1.45, 1.10]])
CRYSTAL_NUMBERS = [8, 1, 1]
CRYSTAL = np.array([[0.0, 0.05, 0.0], [1.43, 0.1, 1.11], [-1.38, -0.05, 1.16]])
CELL = np.array([[7.4, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]])
CRYSTAL_ARGS = (CRYSTAL_NUMBERS, CRYSTAL, CELL)

#: name -> (native call, ASE call, key in both results or one key for each)
Case = tuple[Callable[..., Any], Callable[[GxTB, Atoms], Any], str | tuple[str, str]]

MOLECULE: dict[str, Case] = {
    "excitations": (
        lambda **k: gxtb_native.excitations(NUMBERS, POSITIONS, n_states=3, method="rpa", **k),
        lambda c, a: c.get_excitations(a, n_states=3, method="rpa"),
        "energies",
    ),
    "td_ecd": (
        lambda **k: gxtb_native.td_ecd(NUMBERS, POSITIONS, n_states=3, **k),
        lambda c, a: c.get_td_ecd(a, n_states=3),
        "omega",
    ),
    "polarizability": (
        lambda **k: gxtb_native.polarizability(NUMBERS, POSITIONS, **k),
        lambda c, a: c.get_polarizability(a),
        "tensor",
    ),
    "vibrational_spectra": (
        lambda **k: gxtb_native.vibrational_spectra(NUMBERS, POSITIONS, ir=True, raman=True, **k),
        lambda c, a: c.get_vibrational_spectra(a, ir=True, raman=True),
        "raman_activities",
    ),
    "hyperpolarizability": (
        lambda **k: gxtb_native.hyperpolarizability(NUMBERS, POSITIONS, **k),
        lambda c, a: c.get_hyperpolarizability(a),
        "tensor",
    ),
    "second_hyperpolarizability": (
        lambda **k: gxtb_native.second_hyperpolarizability(NUMBERS, POSITIONS, **k),
        lambda c, a: c.get_second_hyperpolarizability(a),
        "tensor",
    ),
    "anharmonic": (
        lambda **k: gxtb_native.anharmonic(NUMBERS, POSITIONS, **k),
        lambda c, a: c.get_anharmonic(a),
        "fundamental_cm",
    ),
    "lanczos_spectrum": (
        lambda **k: gxtb_native.lanczos_spectrum(NUMBERS, POSITIONS, [0.0, 0.3], **k),
        lambda c, a: c.get_lanczos_spectrum([0.0, 0.3 * 27.211386245988], atoms=a),
        "poles",
    ),
    "magnetizability": (
        lambda **k: gxtb_native.magnetizability(NUMBERS, POSITIONS, **k),
        lambda c, a: c.get_magnetizability(a),
        "chi",
    ),
    "hypermagnetizability": (
        lambda **k: gxtb_native.hypermagnetizability(NUMBERS, POSITIONS, **k),
        lambda c, a: c.get_hypermagnetizability(a),
        "tensor",
    ),
    "response_derivatives": (
        lambda **k: gxtb_native.response_derivatives(NUMBERS, POSITIONS, **k),
        lambda c, a: c.get_response_derivatives(a),
        "dp_dr",
    ),
    "spin_susceptibility": (
        lambda **k: gxtb_native.spin_susceptibility(NUMBERS, POSITIONS, **k),
        lambda c, a: c.get_spin_susceptibility(a),
        "chi",
    ),
    "hyper_raman": (
        lambda **k: gxtb_native.hyper_raman(NUMBERS, POSITIONS, coordinates=[4], **k),
        lambda c, a: c.get_hyper_raman(a, coordinates=[4]),
        "dbeta_dr",
    ),
    "frequencies": (
        lambda **k: gxtb_native.frequencies_report(NUMBERS, POSITIONS, **k),
        lambda c, a: c.get_frequencies(a),
        "frequencies_cm",
    ),
    "optical_activity": (
        lambda **k: gxtb_native.optical_activity(NUMBERS, POSITIONS, [0.05], **k),
        lambda c, a: c.get_optical_activity(a, [0.05]),
        "0/g_prime",
    ),
    "mcd": (
        lambda **k: gxtb_native.mcd(NUMBERS, POSITIONS, n_states=2, **k),
        lambda c, a: c.get_mcd(a, n_states=2),
        "states/0/faraday_b",
    ),
    "td_ecd_giao": (
        lambda **k: gxtb_native.td_ecd_giao(NUMBERS, POSITIONS, n_states=2, **k),
        lambda c, a: c.get_td_ecd_giao(a, n_states=2),
        "states/0/rotatory_length_giao",
    ),
    "fermi_contact_couplings": (
        lambda **k: gxtb_native.fermi_contact_couplings(NUMBERS, POSITIONS, **k),
        lambda c, a: c.get_fermi_contact_couplings(a),
        "pairs/0/fc",
    ),
    "spin_spin_couplings": (
        lambda **k: gxtb_native.spin_spin_couplings(NUMBERS, POSITIONS, **k),
        lambda c, a: c.get_spin_spin_couplings(a),
        "pairs/0/pso",
    ),
    "electronic_structure": (
        lambda **k: gxtb_native.electronic_structure(NUMBERS, POSITIONS, **k),
        lambda c, a: c.get_electronic_structure(a),
        "density",
    ),
    "molecular_multipole": (
        lambda **k: gxtb_native.molecular_multipole(NUMBERS, POSITIONS, 3, **k),
        lambda c, a: c.get_molecular_multipole(3, a),
        "tensor",
    ),
    "cotton_mouton": (
        lambda **k: gxtb_native.cotton_mouton(NUMBERS, POSITIONS, **k),
        lambda c, a: c.get_cotton_mouton(a),
        "eta",
    ),
    "pauli_susceptibility": (
        lambda **k: gxtb_native.pauli_susceptibility(NUMBERS, POSITIONS, etemp=9000.0, **k),
        lambda c, a: c.get_pauli_susceptibility(a),
        "chi",
    ),
}

#: The electronic temperature of a case that has one.
KELVIN = {"pauli_susceptibility": 9000.0}

RADICAL_NUMBERS = [7, 1, 1]
RADICAL = np.array([[0.0, 0.05, 0.02], [1.56, 0.1, 1.17], [-1.49, -0.05, 1.26]])
RADICALS: dict[str, Case] = {
    "hyperfine": (
        lambda **k: gxtb_native.hyperfine(RADICAL_NUMBERS, RADICAL, uhf=1, **k),
        lambda c, a: c.get_hyperfine(a),
        "atoms/0/a_iso_mhz",
    ),
    "magnetoelectric": (
        lambda **k: gxtb_native.magnetoelectric(
            RADICAL_NUMBERS, RADICAL, uhf=1, model="unscreened-hydrogenic", **k
        ),
        lambda c, a: c.get_magnetoelectric(a, model="unscreened-hydrogenic"),
        "tensor",
    ),
}

TORUS = [1, 1, 1]
CRYSTALS: dict[str, Case] = {
    "phonons": (
        lambda **k: gxtb_native.phonons(*CRYSTAL_ARGS, replication=TORUS, **k),
        lambda c, a: c.get_phonons(a, replication=TORUS),
        "frequencies_cm",
    ),
    "born_charges": (
        lambda **k: gxtb_native.born_charges(*CRYSTAL_ARGS, replication=TORUS, **k),
        lambda c, a: c.get_born_charges(a, replication=TORUS),
        "born",
    ),
    "born_charges_dfpt": (
        lambda **k: gxtb_native.born_charges(*CRYSTAL_ARGS, replication=TORUS, source="dfpt", **k),
        lambda c, a: c.get_born_charges(a, replication=TORUS, source="dfpt"),
        "tensors",
    ),
    "quantum_metric": (
        lambda **k: gxtb_native.quantum_metric(*CRYSTAL_ARGS, replication=TORUS, **k),
        lambda c, a: c.get_quantum_metric(TORUS, atoms=a),
        "metric",
    ),
    "dielectric_tensor": (
        lambda **k: gxtb_native.dielectric_tensor(*CRYSTAL_ARGS, replication=TORUS, **k),
        lambda c, a: c.get_dielectric_tensor(a, replication=TORUS),
        "epsilon_infinity",
    ),
    "periodic_hyperpolarizability": (
        lambda **k: gxtb_native.periodic_hyperpolarizability(*CRYSTAL_ARGS, replication=TORUS, **k),
        lambda c, a: c.get_periodic_hyperpolarizability(a, replication=TORUS),
        "tensor",
    ),
    "berry_polarization": (
        lambda **k: gxtb_native.berry_polarization(*CRYSTAL_ARGS, replication=[1, 1, 3], **k),
        lambda c, a: c.get_polarization(a, replication=[1, 1, 3]),
        "atomic_dipole",
    ),
    "elastic_constants": (
        lambda **k: gxtb_native.elastic_constants(*CRYSTAL_ARGS, **k),
        lambda c, a: c.get_elastic_constants(a),
        "voigt",
    ),
    "equation_of_state": (
        lambda **k: gxtb_native.equation_of_state(
            *CRYSTAL_ARGS, scales=[0.98, 0.99, 1.0, 1.01, 1.02], **k
        ),
        lambda c, a: c.get_equation_of_state(a, scales=[0.98, 0.99, 1.0, 1.01, 1.02]),
        "energies",
    ),
}


def _value(result: Any, key: str) -> np.ndarray:
    """The array under ``key``; ``a/0/b`` goes through dicts and lists."""
    if isinstance(result, np.ndarray):
        return np.asarray(result, dtype=float).ravel()
    for part in key.split("/"):
        result = result[int(part) if part.isdigit() else part]
    return np.asarray(result, dtype=float).ravel()


def _compare(case: Case, atoms: Callable[[], Atoms], **setting: Any) -> None:
    native_call, ase_call, keys = case
    native_key, ase_key = (keys, keys) if isinstance(keys, str) else keys
    plain = _value(native_call(), native_key)
    model = _value(native_call(nn_model=MODEL), native_key)
    scale = np.max(np.abs(plain))
    assert np.max(np.abs(model - plain)) > 1.0e-6 * scale, "the model changes nothing"
    # The factor between the units of the two surfaces is that of plain g-xTB.
    ase_plain = _value(ase_call(GxTB(**setting), atoms()), ase_key)
    ase_model = _value(ase_call(GxTB(nn_model=MODEL, **setting), atoms()), ase_key)
    unit = float(ase_plain @ plain) / float(plain @ plain)
    np.testing.assert_allclose(ase_plain, unit * plain, rtol=0, atol=1.0e-9 * abs(unit) * scale)
    np.testing.assert_allclose(ase_model, unit * model, rtol=0, atol=1.0e-8 * abs(unit) * scale)


@pytest.mark.parametrize("name", MOLECULE)
def test_a_property_of_a_molecule_takes_the_model_on_both_surfaces(name: str) -> None:
    setting = {"etemp": KELVIN[name]} if name in KELVIN else {}
    _compare(MOLECULE[name], lambda: Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr), **setting)


@pytest.mark.parametrize("name", RADICALS)
def test_a_property_of_a_radical_takes_the_model_on_both_surfaces(name: str) -> None:
    _compare(
        RADICALS[name],
        lambda: Atoms(numbers=RADICAL_NUMBERS, positions=RADICAL * Bohr),
        uhf=1,
    )


def test_the_exported_orbitals_are_those_of_the_model(tmp_path: Path) -> None:
    files = [tmp_path / name for name in ("plain", "model", "ase")]
    gxtb_native.save_orbitals(NUMBERS, POSITIONS, str(files[0]))
    gxtb_native.save_orbitals(NUMBERS, POSITIONS, str(files[1]), nn_model=MODEL)
    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr)
    GxTB(nn_model=MODEL).save_orbitals(str(files[2]), atoms)
    plain, model, ase = (
        b"".join(p.read_bytes() for p in sorted(tmp_path.glob(f"{f.name}*"))) for f in files
    )
    assert model != plain
    assert len(ase) == len(model)


@pytest.mark.parametrize("name", CRYSTALS)
def test_a_property_of_a_crystal_takes_the_model_on_both_surfaces(name: str) -> None:
    _compare(
        CRYSTALS[name],
        lambda: Atoms(
            numbers=CRYSTAL_NUMBERS, positions=CRYSTAL * Bohr, cell=CELL * Bohr, pbc=True
        ),
    )


def test_a_derivative_that_holds_the_shifts_fixed_says_so() -> None:
    with pytest.raises((ValueError, NotImplementedError), match="NN-xTB"):
        gxtb_native.excitations(NUMBERS, POSITIONS, gradient_state=1, nn_model=MODEL)


def test_every_wrapper_passes_the_model_on() -> None:
    """A wrapper with a fixed list of arguments has ``nn_model`` when its native function has."""
    checked = 0
    for name in gxtb_native.__all__:
        native = getattr(native_module, name, None)
        wrapper = getattr(gxtb_native, name)
        if "nn_model" not in (getattr(native, "__text_signature__", None) or ""):
            continue
        parameters = inspect.signature(wrapper).parameters.values()
        takes = any(p.name == "nn_model" or p.kind is p.VAR_KEYWORD for p in parameters)
        assert takes, f"{name} drops nn_model"
        checked += 1
    assert checked >= 50


UNKNOWN_NUMBERS = [8, 1, 9]
UNKNOWN = np.array([[0.0, 0.05, 0.02], [1.43, 0.1, 1.11], [-1.98, -0.55, 1.86]])
BESIDE = r"1 of 3 atoms .* not trained on \(F\).* as if these were absent"

#: One call for each way an entry point takes the model.
UNKNOWN_CALLS: dict[str, Callable[[], Any]] = {
    "energy": lambda: gxtb_native.single_point(UNKNOWN_NUMBERS, UNKNOWN, nn_model=MODEL),
    "forces": lambda: gxtb_native.single_point(
        UNKNOWN_NUMBERS, UNKNOWN, gradient=True, nn_model=MODEL
    ),
    "cell": lambda: gxtb_native.periodic_single_point(
        UNKNOWN_NUMBERS, UNKNOWN, CELL, nn_model=MODEL
    ),
    "hessian": lambda: gxtb_native.hessian(UNKNOWN_NUMBERS, UNKNOWN, nn_model=MODEL),
    "polarizability": lambda: gxtb_native.polarizability(UNKNOWN_NUMBERS, UNKNOWN, nn_model=MODEL),
    "roks": lambda: gxtb_native.roks(UNKNOWN_NUMBERS, UNKNOWN, charge=1, uhf=1, nn_model=MODEL),
    "ase": lambda: Atoms(
        numbers=UNKNOWN_NUMBERS, positions=UNKNOWN * Bohr, calculator=GxTB(nn_model=MODEL)
    ).get_potential_energy(),
}


@pytest.mark.parametrize("name", UNKNOWN_CALLS)
def test_an_element_outside_the_training_is_said(name: str) -> None:
    with pytest.warns(UserWarning, match=BESIDE):
        UNKNOWN_CALLS[name]()


def test_the_warning_fits_the_structure() -> None:
    pair = [[0.0, 0.0, 0.0], [0.0, 0.0, 2.7]]
    with pytest.warns(UserWarning, match=r"2 of 2 atoms .* that of g-xTB without the model"):
        unknown = gxtb_native.single_point([9, 9], pair, nn_model=MODEL)
    plain = gxtb_native.single_point([9, 9], pair)
    assert unknown["energy"] == pytest.approx(plain["energy"], abs=1.0e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gxtb_native.single_point(NUMBERS, POSITIONS, nn_model=MODEL)


def test_no_entry_point_loads_a_model_without_the_warning() -> None:
    root = Path(__file__).resolve().parents[2] / "src"
    files = [root / "python.rs", *sorted((root / "python").rglob("*.rs"))]
    loads = sum(path.read_text(encoding="utf-8").count("nn::load_model(") for path in files)
    assert loads == 1, "a model is loaded beside load_nn_model, which holds the warning"


def test_an_unverified_result_with_a_model_says_so() -> None:
    """In Python and in ASE, where it applies and nowhere else."""
    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr)
    field = [0.001, 0.0, 0.002]

    def said(call: Callable[..., Any], **keywords: Any) -> int:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            call(**keywords)
        lines = [str(w.message) for w in seen if "WARNING [nn-xtb]" in str(w.message)]
        assert all("likely to be wrong" in line for line in lines)
        return len(lines)

    def native(name: str) -> Callable[..., Any]:
        return lambda **k: getattr(gxtb_native, name)(NUMBERS, POSITIONS, **k)

    assert said(native("spin_susceptibility"), nn_model=MODEL) == 1
    assert said(native("spin_susceptibility")) == 0
    assert said(native("polarizability"), nn_model=MODEL, efield=field) == 0
    assert said(native("hyperpolarizability"), nn_model=MODEL) == 0
    assert said(native("hyperpolarizability"), nn_model=MODEL, efield=field) == 1
    shg = {"process": "shg", "omega": 0.05}
    assert said(native("hyperpolarizability"), nn_model=MODEL, **shg) == 1
    calculator = GxTB(nn_model=MODEL)
    assert said(lambda: calculator.get_spin_susceptibility(atoms)) == 1
    assert said(lambda: calculator.get_polarizability(atoms)) == 0


def test_the_bundled_model_is_the_file_that_ships() -> None:
    """``nn_model="bundled"`` from Python and from ASE: the model in ``data/nn``."""
    file = str(Path(__file__).resolve().parents[2] / "data/nn/nn-xtb.gxnn")
    energies = [
        gxtb_native.single_point(NUMBERS, POSITIONS, nn_model=model)["energy"]
        for model in ("bundled", file, None)
    ]
    assert energies[0] == energies[1]
    assert abs(energies[0] - energies[2]) > 1e-5
    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr)
    ase = {}
    for model in ("bundled", file):
        atoms.calc = GxTB(nn_model=model)
        ase[model] = atoms.get_potential_energy()
    assert ase["bundled"] == ase[file]
