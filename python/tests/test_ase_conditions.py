"""Every getter of the ASE calculator hands on every condition the calculator was given.

A condition set on the calculator (solvent, field, electronic temperature, network,
SCF controls) either reaches the native function or the getter refuses it. The
native functions are replaced by recorders here, so nothing is calculated and all
getters are covered under every condition.
"""

import importlib
import inspect
import pkgutil

import numpy as np
import pytest

ase = pytest.importorskip("ase")

import gxtb_rs  # noqa: E402
from gxtb_rs.gxtb_ase import GxTB  # noqa: E402

CONDITIONS = {
    "etemp": 1234.5,
    "solvent": "water",
    "cpcmx": "water",
    "efield": (0.001, 0.002, -0.003),
    "nn_model": "model.gxnn",
    "scf_max_cycles": 123,
    "scf_energy_tol": 1.5e-9,
    "scf_density_tol": 1.5e-8,
    "scf_residual_tol": 1.5e-7,
    "mixer": "broyden",
}
REFUSALS = (ValueError, NotImplementedError)

#: Arguments of the getters that need some, by parameter name.
ARGUMENTS = {
    "field": (0.0, 0.01, 0.02), "magnetic_field": (0.0, 0.01, 0.02), "energies": [5.0, 9.0],
    "omegas": [0.05], "omega": 0.05, "rank": 2, "replication": [1, 1, 1], "kpts": (1, 1, 1),
    "mesh": (1, 1, 1), "grid": (1, 1, 1), "q": (0.0, 0.0, 0.5), "factors": (1, 1, 2),
    "path": [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], "patterns": np.zeros((1, 3, 3)),
    "probes": [(0, 0, 0)], "triples": [(0, 0, 0)], "temperatures": [300.0], "temperature": 300.0,
    "indices": [0, 4], "coordinates": [0, 4], "frequencies": [0.2], "fields": [0.01],
    "polarizations": [[0.0, 0.0, 1.0]], "duration": 1.0, "steps": 4, "amplitudes": [0.01],
    "amplitude": 0.01, "model": "unscreened-hydrogenic", "axes": [[0.0, 0.0, 1.0]],
    "plane": (0, 1), "flux": (1, 2), "state": 1, "n_states": 2,
}

#: The same where a getter reads a name in its own way.
OWN_ARGUMENTS = {
    "get_crystal_ir": {"epsilon_infinity": 2.0, "damping_cm": 5.0},
    "get_electron_phonon": {"fermi_smearing": 0.01, "phonon_smearing": 0.001, "mu_star": 0.1},
    "get_exafs": {"absorber": 1, "s02": 0.9, "mean_free_path": 6.0, "scattering": "file"},
    "get_floquet_geometry": {"pattern": np.ones((3, 3)), "field": 0.01},
    "get_floquet_hessian": {"field": 0.01},
    "get_floquet_multitone": {"fundamental": 0.1, "frequencies": [1, 2], "fields": [0.01, 0.02],
                              "polarizations": [[0.0, 0.0, 1.0]] * 2},
    "get_floquet_nonlinear": {"amplitudes": [0.001, 0.002, 0.003, 0.004]},
    "get_floquet_path": {"tangents": np.ones((2, 3, 3)), "field": 0.01},
    "get_floquet_scc": {"field": 0.01},
    "get_floquet_spectrum": {"field": 0.01},
    "get_floquet_surface": {"field": 0.01},
    "get_franck_condon": {"excited_atoms": np.ones((3, 3))},
    "get_hall_conductivity": {"offset": (0.0, 0.0), "mesh": 4, "repeat_distance_angstrom": 3.0},
    "get_molecular_mcd_curie": {"guide_charge": 1, "active_orbitals": 2},
    "get_molecular_multipole": {"order": 2},
    "get_multipole_gradient": {"order": 2},
    "get_periodic_magnetic_gamma_scf": {"flux_numerator": 1, "flux_denominator": 2},
    "get_quantum_hall": {"flux": (1, 2), "field": None, "mesh": 4},
    "get_quartic_force_constants_along": {"pairs": [(np.ones((2, 3)), np.ones((2, 3)))]},
    "get_static_dielectric": {"epsilon_infinity": 2.0},
    "get_vibronic_absorption": {"excited_atoms": np.ones((3, 3)), "origin_cm": 30000.0},
    "get_analytic_quartic_force_constants": {"quadruples": [(0, 0, 0, 0)]},
}


class Reached(Exception):
    """A native function was called; carries what it was given."""


class Recorder:
    """Stands for the native module: a call ends in `Reached`."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        value = getattr(self._real, name)
        if not callable(value) or isinstance(value, type) or name.startswith("_"):
            return value

        def call(*arguments, **keywords):
            raise Reached(name, keywords)

        return call


@pytest.fixture
def recorded(monkeypatch):
    """The compiled module is a recorder for every Python layer above it."""
    compiled = importlib.import_module("gxtb_rs.gxtb_rs")
    recorder = Recorder(compiled)
    for info in pkgutil.iter_modules(gxtb_rs.__path__):
        module = importlib.import_module(f"gxtb_rs.{info.name}")
        for name, value in list(vars(module).items()):
            if value is compiled:
                monkeypatch.setattr(module, name, recorder)
            elif callable(value) and getattr(compiled, name, None) is value:
                if not isinstance(value, type) and not name.startswith("_"):
                    monkeypatch.setattr(module, name, getattr(recorder, name))


def _systems():
    water = ase.Atoms("OH2", [[0.0, 0.0, 0.0], [0.0, 0.76, 0.59], [0.0, -0.76, 0.59]])
    amidogen = ase.Atoms("NH2", water.get_positions())
    salt = ase.Atoms("FH", [[0.0, 0.0, 0.0], [0.8, 0.3, 0.3]], cell=[3.0, 3.6, 3.7], pbc=True)
    return [(water, 0), (amidogen, 1), (salt, 0)]


def _getters():
    skipped = {
        # ASE's own, a table, one that takes a whole request, and one that always refuses.
        "get_property", "get_atoms", "get_magnetic_moment", "get_magnetic_moments",
        "get_potential_energies", "get_stresses", "get_default_parameters",
        "get_response_diagnostic", "get_xanes",
    }
    return sorted(
        name
        for name, value in inspect.getmembers(GxTB, callable)
        if name.startswith(("get_", "write_", "save_")) and name not in skipped
    )


def _call(name, atoms, uhf, **condition):
    """`(native function, its keywords)` of the first native call of a getter."""
    calculator = GxTB(uhf=uhf, **condition)
    method = getattr(calculator, name)
    keywords, own = {}, OWN_ARGUMENTS.get(name, {})
    for parameter in inspect.signature(method).parameters.values():
        if parameter.name == "atoms":
            keywords["atoms"] = atoms
        elif parameter.name == "images":
            keywords["images"] = [atoms, atoms]
        elif parameter.name in own:
            keywords[parameter.name] = own[parameter.name]
        elif parameter.name in ("filename", "path_out", "prefix"):
            keywords[parameter.name] = "/nonexistent/never-written"
        elif parameter.name in ARGUMENTS and parameter.kind is not parameter.VAR_KEYWORD:
            keywords[parameter.name] = ARGUMENTS[parameter.name]
        elif parameter.default is parameter.empty and parameter.kind in (
            parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY,
        ):
            raise LookupError(parameter.name)
    if "atoms" not in keywords:
        atoms.calc = calculator
    try:
        method(**keywords)
    except Reached as reached:
        return reached.args
    return None


def _reachable(name):
    """The systems on which the getter gets as far as the native function."""
    found = []
    for atoms, uhf in _systems():
        try:
            if _call(name, atoms, uhf) is not None:
                found.append((atoms, uhf))
        except Exception:  # noqa: BLE001 - this system is not one for this getter
            continue
    return found


def test_every_condition_reaches_the_native_function_or_is_refused(recorded):
    unreached, dropped = [], []
    for name in _getters():
        systems = _reachable(name)
        if not systems:
            unreached.append(name)
        for atoms, uhf in systems:
            for condition, value in CONDITIONS.items():
                try:
                    native, keywords = _call(name, atoms, uhf, **{condition: value})
                except REFUSALS:
                    continue
                given = keywords.get(condition)
                if given is None or not np.all(np.asarray(given) == np.asarray(value)):
                    dropped.append(f"{name}({atoms.symbols}) -> {native}: {condition}")
    print("not reached:", unreached)
    assert not dropped, "\n".join(dropped)
    assert not unreached, unreached
