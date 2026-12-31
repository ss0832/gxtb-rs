# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Read the result-dict KEYS of every native entry point out of `src/python.rs`.

Both `test_result_attributes.py` and `test_result_stubs.py` need the same
answer -- "which string keys can `gxtb_rs.<f>(...)` put in its dict" -- and
neither may hand-list them, because a hand list is exactly what goes out of date. This
module is the one parser.

It is deliberately TEXTUAL. Importing the compiled extension tells you nothing
about keys a branch did not take on the fixture you happened to run, and the
whole point is to see EVERY branch, including the ones a test never reaches.

Two mechanical facts the Rust source forces on this reader:

* keys are set on a RECEIVER (`out.set_item(...)`, `entry.set_item(...)`), and
  a function builds several dicts in one body -- the returned one plus its
  nested entries. Only the returned receiver's keys are the TOP-LEVEL key set;
* several entry points build part of their dict in a SHARED HELPER
  (`set_solve_report`, `set_report_log`, `set_report_and_solve`,
  `set_dc_calculation_items`, `phonon_grid_into_dict`, `run_bands_dos`), so a
  function's keys are its own plus its helpers', transitively.

`SOURCES` names, per native function, which `(rust fn, receiver)` pair produces
the dict it returns and which helpers contribute. It is a small explicit table
rather than an inference because "which local variable is returned" is a
judgement about the Rust, not something a regex should guess -- and a wrong
guess would silently weaken both gates. `test_result_stubs.py` asserts the
table covers exactly the dict-returning entry points.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_RS = REPO_ROOT / "src" / "python.rs"
DIAGNOSTIC_RS = REPO_ROOT / "src" / "response" / "diagnostic.rs"

_FN = re.compile(r"^(?:pub(?:\([^)]*\))? )?fn ([A-Za-z0-9_]+)")
_SET_ITEM = re.compile(r'(\w+)\.set_item\(\s*\n?\s*"([^"]+)"')
_KEY_TABLE = re.compile(r"^\s*let\s+(\w+)\b[^\n]*?=\s*\[\s*(.*?)^\s*\];", re.M | re.S)
_TUPLE_KEY = re.compile(r'^\s*\(\s*"([^"]+)"\s*,', re.M)
_TABLE_LOOP = re.compile(
    r"^(?P<indent> +)for\s+\(\s*(?P<key>\w+)\s*,[^)]*\)\s+in\s+(?P<table>\w+)"
    r"\s*\{(?P<body>.*?)^(?P=indent)\}",
    re.M | re.S,
)

#: Helper -> the keys it sets on the dict it is handed.
HELPER_KEYS = {
    "set_solve_report": ("converged", "max_residual", "warnings"),
    "set_report_log": ("messages", "warnings"),
    "set_report_and_solve": (
        "messages",
        "warnings",
        "converged",
        "max_residual",
    ),
}

# The diagnostic result is serialized by serde instead of assembled with
# PyDict::set_item. The general entry point can return any variant.
DIAGNOSTIC_VARIANTS = {
    "response_diagnostic": None,
    "periodic_magnetic_gamma_scf": "MagneticGammaScf",
    "converse_nmr_shieldings": "ConverseNmr",
    "projected_direct_nmr_shieldings": "ProjectedDirectNmr",
}

#: native function -> ((rust fn, receiver variable), (helper, ...))
SOURCES = {
    "calculate": (("calculate", "out"), ("set_solve_report",)),
    "periodic_calculate": (("periodic_calculate", "out"), ()),
    "optimize_periodic": (("optimize_periodic", "out"), ()),
    "hessian_report": (("hessian_report", "out"), ("set_solve_report",)),
    "frequencies_report": (("frequencies_report", "out"), ("set_solve_report",)),
    "vibrational_spectra": (("vibrational_spectra", "out"), ("set_solve_report",)),
    "excitations": (
        ("excitations", "out"), ("diffuse_excitations_dict", "set_solve_report")),
    "nmr_spectrum": (("nmr_spectrum", "out"), ()),
    "ecd_spectrum": (("ecd_spectrum", "out"), ("continuous_cd_dict",)),
    "hypermagnetizability": (("hypermagnetizability", "out"), ("set_solve_report",)),
    "vcd": (("vcd", "out"), ("set_solve_report",)),
    "td_ecd": (("td_ecd", "out"), ("set_solve_report",)),
    "td_ecd_giao": (("td_ecd_giao", "out"), ("set_solve_report",)),
    "mcd": (("mcd", "result"), ("set_solve_report",)),
    "molecular_mcd_curie": (("molecular_mcd_curie", "out"), ()),
    "gks_orbital_magnetization": (
        ("gks_orbital_magnetization", "out"), ("set_solve_report",)),
    "polarizability": (("polarizability", "out"), ("set_solve_report",)),
    "feature_registry": (("feature_registry", "row"), ()),
    "hyperpolarizability": (("hyperpolarizability", "out"), ("set_solve_report",)),
    "second_hyperpolarizability": (
        ("second_hyperpolarizability", "out"), ("set_solve_report",)),
    "anharmonic": (("anharmonic", "out"), ("set_report_and_solve",)),
    "elastic_constants": (("elastic_constants", "out"), ()),
    "third_order_elastic_constants": (
        ("third_order_elastic_constants", "out"), ("set_report_log",)),
    "fourth_order_elastic_constants": (
        ("fourth_order_elastic_constants", "out"), ("set_report_log",)),
    "phonons": (("phonon_grid_into_dict", "out"), ("set_report_and_solve",)),
    "phonon_band": (("phonon_band", "out"), ("set_report_and_solve",)),
    "born_charges": (("born_charges", "out"), ("set_report_and_solve",)),
    "dielectric_tensor": (("dielectric_tensor", "out"), ("set_report_and_solve",)),
    "periodic_hyperpolarizability": (("periodic_hyperpolarizability", "out"), ("set_report_and_solve",)),
    "periodic_raman": (("periodic_raman", "out"), ("set_report_and_solve",)),
    "dielectric_at_q": (("dielectric_at_q", "out"), ("set_report_and_solve",)),
    "berry_polarization": (("berry_polarization", "out"), ("set_report_and_solve",)),
    # `quantum_hall` builds a nested `flux` dict and one `entry` dict per
    # plateau; the RETURNED receiver is `out`, so those nested keys are
    # deliberately not top-level ones.
    "quantum_hall": (("quantum_hall", "out"), ("set_report_log",)),
    # `effective_mass` builds one `entry` dict per multiplet inside the
    # `out` dict, so both scopes are read.
    "effective_mass": (("effective_mass", "out"), ("set_report_log",)),
    # `boltzmann_transport` builds one `entry` dict per temperature inside
    # the `out` dict, so both scopes are read.
    "boltzmann_transport": (("boltzmann_transport", "out"), ("set_report_log",)),
    "wannier_flow": (("wannier_flow", "out"), ("set_report_log",)),
    "berry_curvature_dipole": (("berry_curvature_dipole", "out"), ("set_report_log",)),
    "cubic_force_constants": (
        ("cubic_force_constants", "out"), ("set_report_and_solve",)),
    "cubic_force_constants_along": (
        ("cubic_force_constants_along", "out"), ("set_solve_report",)),
    "quartic_force_constants_along": (
        ("quartic_force_constants_along", "out"), ("set_solve_report",)),
    "magnetic_field": (("magnetic_field", "out"), ("set_solve_report",)),
    "magnetic_field_gradient": (
        ("magnetic_field_gradient", "out"), ("set_solve_report",)),
    "conceptual_dft": (("conceptual_dft", "out"), ("set_solve_report",)),
    "spin_conceptual_dft": (("spin_conceptual_dft", "out"), ("set_solve_report",)),
    "gruneisen": (("gruneisen", "out"), ("set_report_log",)),
    "phonon_thermodynamics": (
        ("phonon_thermodynamics", "out"), ("set_report_and_solve",)),
    "elastic_moduli": (("elastic_moduli", "out"), ("set_report_log",)),
    "christoffel_velocities": (
        ("christoffel_velocities", "out"), ("set_report_log",)),
    "quasi_harmonic": (("quasi_harmonic", "out"), ("set_report_log",)),
    "crystal_ir": (("crystal_ir", "out"), ("set_report_log",)),
    "electron_phonon": (("electron_phonon", "out"), ("set_report_log",)),
    "electrostriction": (("electrostriction", "out"), ("set_report_log",)),
    "piezo_higher": (("piezo_higher", "out"), ("set_report_log",)),
    "equation_of_state": (("equation_of_state", "out"), ("set_report_log",)),
    "quartic_force_constants": (
        ("quartic_force_constants", "out"), ("set_report_and_solve",)),
    "lanczos_spectrum": (("lanczos_spectrum", "out"), ("set_solve_report",)),
    "quantum_metric": (("quantum_metric", "out"), ("set_report_log",)),
    "static_dielectric": (("static_dielectric", "out"), ("set_report_and_solve",)),
    "electronic_structure": (("electronic_structure", "out"), ()),
    "molecular_multipole": (("molecular_multipole", "out"), ()),
    "multipole_gradient": (("multipole_gradient", "out"), ()),
    "orbital_energy_gradients": (("orbital_energy_gradients", "out"), ()),
    "frontier_gap_gradient": (("frontier_gap_gradient", "out"), ()),
    "hyperfine": (("hyperfine", "out"), ()),
    "magnetizability": (("magnetizability", "out"), ("set_solve_report",)),
    "magnetizability_gradient": (("magnetizability_gradient", "out"), ("set_solve_report",)),
    "bands": (("run_bands_dos", "out"), ("band_channel_dict", "set_report_log")),
    "dos": (("run_bands_dos", "out"), ("band_channel_dict", "set_report_log")),
    "response_derivatives": (
        ("response_derivatives", "out"), ("set_report_and_solve",)),
    "divide_conquer": (
        ("set_dc_calculation_items", "out"), ("set_report_and_solve",)),
    "piezoelectric_tensor": (
        ("piezoelectric_tensor", "out"), ("set_report_and_solve",)),
    "spin_susceptibility": (("spin_susceptibility", "out"), ("set_solve_report",)),
    "pauli_susceptibility": (("pauli_susceptibility", "out"), ("set_solve_report",)),
    "cotton_mouton": (("cotton_mouton", "out"), ("set_solve_report",)),
    "magnon": (("magnon", "out"), ("set_solve_report",)),
    "spin_orbit": (("spin_orbit", "out"), ("set_solve_report",)),
    "g_tensor": (("g_tensor", "out"), ("set_solve_report",)),
    "magnetoelectric": (("magnetoelectric", "out"), ("set_solve_report",)),
    "magneto_optical": (("magneto_optical", "entry"), ("set_solve_report",)),
    "spinor_dynamic_polarizability": (
        ("spinor_dynamic_polarizability", "entry"), ("set_solve_report",)),
    "broken_symmetry_exchange": (("broken_symmetry_exchange", "out"), ()),
    "optical_activity": (("optical_activity", "entry"), ("set_solve_report",)),
    "roa": (("roa", "out"), ("set_solve_report",)),
    "spin_spiral": (("spiral_energy_into_dict", "out"), ("set_solve_report",)),
    "dmi": (("dmi", "out"), ("set_solve_report",)),
    "magnetic_anisotropy": (("magnetic_anisotropy", "out"), ("set_solve_report",)),
    "stability": (("stability", "out"), ("set_solve_report",)),
    # MRSF-g-xTB (theory §31): the ROKS reference and the MRSF states.
    "roks": (("roks", "out"), ("set_roks_reference", "set_harmonic_items", "set_solve_report")),
    "gks": (("gks", "out"), ("set_reference", "set_spin_analysis", "set_harmonic_items", "set_solve_report")),
    "mrsf": (("mrsf", "out"), ()),
    "fermi_contact_couplings": (
        ("fermi_contact_couplings", "out"), ("set_solve_report",)),
    "spin_spin_couplings": (
        ("spin_spin_couplings", "out"), ("set_solve_report",)),
    "nmr_shieldings": (("nmr_shieldings", "out"), ("set_solve_report",)),
    "dynamic_polarizability": (
        ("dynamic_polarizability", "entry"), ("set_solve_report",)),
    "periodic_dc": (
        ("periodic_dc", "out"),
        ("set_report_and_solve", "set_dc_calculation_items"),
    ),
    "dc_stress": (("dc_stress", "out"), ("set_report_and_solve",)),
    "hyper_raman": (("hyper_raman", "out"), ("set_report_and_solve",)),
    "analytic_quartic_force_constants": (
        ("analytic_quartic_force_constants", "out"), ("set_report_and_solve",)),
    "analytic_mixed_derivatives": (
        ("analytic_mixed_derivatives", "out"), ("set_report_and_solve",)),
    "analytic_cubic_force_constants": (
        ("analytic_cubic_force_constants", "out"), ("set_report_and_solve",)),
    "analytic_cubic_force_constants_along": (
        ("analytic_cubic_force_constants_along", "out"), ("set_report_and_solve",)),
    "analytic_cubic_force_constants_block": (
        ("analytic_cubic_force_constants_block", "out"), ("set_report_and_solve",)),
    "analytic_quartic_force_constants_block": (
        ("analytic_quartic_force_constants_block", "out"), ("set_report_and_solve",)),
    "analytic_quartic_force_constants_tensor": (
        ("analytic_quartic_force_constants_tensor", "out"), ("set_report_and_solve",)),
    "anharmonic_intensities": (
        ("anharmonic_intensities", "out"), ("set_report_and_solve",)),
    "optimize_excited_state": (
        ("optimize_excited_state", "out"), ("set_report_and_solve",)),
    "franck_condon": (("franck_condon", "out"), ("set_report_and_solve",)),
    "hall_conductivity": (("hall_conductivity", "out"), ("set_solve_report",)),
    "vibronic_absorption": (("vibronic_absorption", "out"), ("set_solve_report",)),
    "exafs": (("exafs", "out"), ("set_report_and_solve",)),
    "nexafs": (("nexafs", "out"), ("set_solve_report",)),
    "ionic_attachment_excitations": (("ionic_attachment_excitations", "out"), ("set_solve_report",)),
    "ionic_energy_gradient": (("ionic_energy_gradient", "out"), ("set_solve_report",)),
    "ionic_energy_hessian": (("ionic_energy_hessian", "out"), ("set_solve_report",)),
    "ionic_parent_excitations": (("ionic_parent_excitations", "out"), ("set_solve_report",)),
    "ionic_spin_orbit_excitations": (("ionic_spin_orbit_excitations", "out"), ("set_solve_report",)),
    "ionic_two_component_excitations": (
        ("ionic_two_component_excitations", "out"), ("set_solve_report",)),
    "ionic_mcd_curie": (("ionic_mcd_curie", "out"), ("set_solve_report",)),
    "extended_excitations": (("extended_excitations", "out"), ("set_solve_report",)),
    "extended_energy_gradient": (("extended_energy_gradient", "out"), ("set_solve_report",)),
    "extended_energy_hessian": (("extended_energy_hessian", "out"), ("set_solve_report",)),
    "ionic_virtual_orbitals": (("ionic_virtual_orbitals", "out"), ("set_solve_report",)),
    "floquet_spectrum": (("spectrum_dict", "out"), ("set_solve_report",)),
    "floquet_multitone": (("spectrum_dict", "out"), ("set_solve_report",)),
    "floquet_dynamics": (("floquet_dynamics", "out"), ("set_solve_report",)),
    "floquet_geometry": (("floquet_geometry", "out"), ("set_solve_report",)),
    "floquet_surface_direction": (("floquet_surface_direction", "out"), ("set_solve_report",)),
    "floquet_scc": (("floquet_scc", "out"), ("set_solve_report",)),
    "floquet_branch_overlap": (("floquet_branch_overlap", "out"), ("set_solve_report",)),
}

#: Native entry points that return something OTHER than a dict, so they have no
#: key set at all. Listed so the coverage assertion in `test_result_stubs.py`
#: can be exhaustive rather than "whatever the table happens to contain".
#:
#: This one is an ALLOWLIST, not a census: an entry here that `src/python.rs`
#: does not define is tolerated, because `pyfunction_names()` reads the source
#: TEXT and cannot evaluate `#[cfg(feature = ...)]`, so a feature-gated entry
#: point (`train_cli_main`, included in standard builds) is
#: present or absent depending on which tree the test runs in. `SOURCES` is
#: still checked in BOTH directions, because a TypedDict for a function that no
#: longer exists is a real defect.
NON_DICT_ENTRY_POINTS = frozenset(
    {
        "hessian",
        "frequencies",
        "cli_main",
        "_profile_snapshot",
        "_profile_reset",
        # The hook of a forked process, registered with `os` and not exported.
        "_renew_pool_after_fork",
        # The name of the instruction set.
        "simd_instruction_set",
        "write_molden",
        "save_orbitals",
        # argv in, exit code out; present in every standard installation.
        "train_cli_main",
        # XANES: a refusal on every surface, because g-xTB is valence-only
        # and has no core shells, so the initial state of a core-level
        # transition does not exist. A MODEL LIMITATION, not a stage that
        # is waiting to be implemented; it never returns a dict.
        "xanes",
    }
)


def _dict_items(body: str) -> list[tuple[int, str, str]]:
    items = [(match.start(), *match.groups()) for match in _SET_ITEM.finditer(body)]
    tables = {
        name: _TUPLE_KEY.findall(rows)
        for name, rows in _KEY_TABLE.findall(body)
    }
    for loop in _TABLE_LOOP.finditer(body):
        keys = tables.get(loop["table"])
        if keys:
            key = re.escape(loop["key"])
            setters = re.finditer(rf"(\w+)\.set_item\(\s*{key}\s*,", loop["body"])
            for setter in setters:
                items.extend((loop.start(), setter[1], name) for name in keys)
    return sorted(items, key=lambda item: item[0])


def _parse():
    """(receiver -> ordered keys) per top-level `fn`, comment lines removed."""
    paths = [PYTHON_RS, *sorted(PYTHON_RS.with_suffix("").rglob("*.rs"))]
    text = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    lines = [
        "" if line.lstrip().startswith("//") else line for line in text.splitlines()
    ]
    starts = [(i, m.group(1)) for i, line in enumerate(lines) if (m := _FN.match(line))]
    assert len(starts) > 50, f"the `fn` scraper collapsed ({len(starts)} found)"
    starts.append((len(lines), "<eof>"))
    parsed = {}
    for index in range(len(starts) - 1):
        begin, name = starts[index]
        body = "\n".join(lines[begin : starts[index + 1][0]])
        groups: dict[str, list[str]] = {}
        for _, receiver, key in _dict_items(body):
            bucket = groups.setdefault(receiver, [])
            if key not in bucket:
                bucket.append(key)
        parsed[name] = groups
    return parsed


_PARSED = None


def parsed_source():
    global _PARSED
    if _PARSED is None:
        _PARSED = _parse()
    return _PARSED


def pyfunction_names():
    """Every `#[pyfunction]` in `src/python.rs`, from the registration list."""
    text = PYTHON_RS.read_text(encoding="utf-8")
    lines = [
        "" if line.lstrip().startswith("//") else line for line in text.splitlines()
    ]
    source = "\n".join(lines)
    names = set(re.findall(r"wrap_pyfunction!\(\s*(?:\w+::)*(\w+)\s*,", source))
    assert len(names) > 40, f"the wrap_pyfunction scraper collapsed ({len(names)})"
    return names


def _diagnostic_keys() -> dict[str, list[str]]:
    source = DIAGNOSTIC_RS.read_text(encoding="utf-8")
    declaration = re.search(
        r'#\[serde\(tag = "(\w+)",[^\n]*\)\]\npub enum DiagnosticResult \{(.*?)^\}',
        source,
        re.M | re.S,
    )
    assert declaration is not None, "The diagnostic result tag and enum were not found"
    tag, body = declaration.groups()
    variants = re.findall(r"^    (\w+) \{(.*?)^    \},", body, re.M | re.S)
    assert variants, "No diagnostic result variants were found"
    return {
        variant: [tag, *re.findall(r"^        (\w+):", fields, re.M)]
        for variant, fields in variants
    }


def top_level_keys(function):
    """The ordered top-level dict keys of one native entry point."""
    if function in DIAGNOSTIC_VARIANTS:
        schema = _diagnostic_keys()
        variant = DIAGNOSTIC_VARIANTS[function]
        if variant is not None:
            return schema[variant]
        return list(dict.fromkeys(key for keys in schema.values() for key in keys))
    (owner, receiver), helpers = SOURCES[function]
    groups = parsed_source()
    assert owner in groups, f"src/python.rs has no `fn {owner}`"
    keys = list(groups[owner].get(receiver, []))
    assert keys, f"no `{receiver}.set_item` in `fn {owner}`"
    for helper in helpers:
        extra = (
            HELPER_KEYS[helper]
            if helper in HELPER_KEYS
            else groups[helper].get("out", [])
        )
        for key in extra:
            if key not in keys:
                keys.append(key)
    return keys


def every_key():
    """EVERY key any native dict can carry, nested ones included.

    The collision check needs the nested keys too: `res.pairs[0].fc` goes
    through the same attribute lookup as `res.pairs`, so a nested key that
    shadows a `dict` method is the same bug one level down.
    """
    keys = {key for fields in _diagnostic_keys().values() for key in fields}
    for groups in parsed_source().values():
        for bucket in groups.values():
            keys.update(bucket)
    assert len(keys) > 200, f"the set_item scraper collapsed ({len(keys)} keys)"
    return keys
