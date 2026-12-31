# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""The whole electron-hole attraction through Python, ASE and the command line."""

import numpy as np
import pytest
from ase import Atoms
from gxtb_rs import (
    BOHR_PER_ANGSTROM,
    GxTB,
    cli_main,
    dynamic_polarizability,
    excitations,
    mcd,
    polarizability,
    td_ecd,
    td_ecd_giao,
)

NUMBERS = [6, 8, 1, 1]
FORMALDEHYDE = np.array([
    [0.0, 0.0, -1.12], [0.0, 0.0, 1.16], [0.0, 1.77, -2.22], [0.0, -1.77, -2.22]])
CASES = [
    (method, triplets, uhf, charge)
    for method in ("tda", "rpa")
    for triplets, uhf, charge in ((False, 0, 0), (True, 0, 0), (False, 1, 1))
]


@pytest.mark.parametrize("method, triplets, uhf, charge", CASES)
def test_every_interface_takes_the_same_option(method, triplets, uhf, charge, tmp_path, capfd):
    request = {"n_states": 3, "method": method, "triplets": triplets}
    half, whole = (
        excitations(NUMBERS, FORMALDEHYDE, charge=charge, uhf=uhf, time_odd_exchange=flag, **request)
        for flag in (False, True)
    )
    assert (half["time_odd_exchange"], whole["time_odd_exchange"]) == (False, True)
    for result, count in ((half, 0), (whole, 1)):
        assert sum("RESULT LIKELY WRONG" in line for line in result["warnings"]) == count
    assert whole["energies"][0] < half["energies"][0] - 1e-3
    atoms = Atoms(NUMBERS, positions=FORMALDEHYDE / BOHR_PER_ANGSTROM)
    ase = GxTB(charge=charge, uhf=uhf).get_excitations(atoms, time_odd_exchange=True, **request)
    np.testing.assert_allclose(ase["energies"], whole["energies_ev"], atol=1e-4)
    if not triplets:
        circular = td_ecd(NUMBERS, FORMALDEHYDE, charge=charge, uhf=uhf, time_odd_exchange=True, **request)
        assert circular["time_odd_exchange"] is True
        np.testing.assert_allclose(circular["omega"], whole["energies"], atol=1e-7)
        circular = GxTB(charge=charge, uhf=uhf).get_td_ecd(atoms, time_odd_exchange=True, **request)
        assert circular["time_odd_exchange"] is True
    xyz = tmp_path / "formaldehyde.xyz"
    rows = "".join(f"{s} {x} {y} {z}\n" for s, (x, y, z) in zip("COHH", FORMALDEHYDE))
    xyz.write_text(f"4\nbohr\n{rows}")
    command = [str(xyz), "--bohr", "--td", "3", "--charge", str(charge), "--uhf", str(uhf)]
    command += ["--td-full"] * (method == "rpa") + ["--td-triplet"] * triplets
    for flag, expected in ([], half), (["--time-odd-exchange"], whole):
        assert cli_main(command + flag) == 0
        out, err = capfd.readouterr()
        assert (out + err).count("RESULT LIKELY WRONG") == len(flag)
        rows = out.split("dominant\n")[1].splitlines()[:3]
        np.testing.assert_allclose([float(row.split()[1]) for row in rows], expected["energies"], atol=2e-6)
        assert ("time-odd exchange included" in out) is bool(flag)


def test_the_sum_over_states_keeps_the_static_polarizability():
    alpha = polarizability(NUMBERS, FORMALDEHYDE)["tensor"]
    for flag in (False, True):
        states = excitations(NUMBERS, FORMALDEHYDE, method="rpa", n_states=1000, time_odd_exchange=flag)
        dipoles = states["transition_dipoles"]
        total = 2 * np.einsum("nx,ny,n->xy", dipoles, dipoles, 1 / states["energies"])
        np.testing.assert_allclose(total, alpha, atol=1e-5)


@pytest.mark.parametrize("name", ["gradient_state", "hessian_state"])
def test_derivatives_refuse_the_option(name):
    with pytest.raises(ValueError, match="antisym"):
        excitations(NUMBERS, FORMALDEHYDE, time_odd_exchange=True, **{name: 1})


@pytest.mark.parametrize("charge, uhf", [(0, 0), (1, 1)])
def test_one_exchange_kernel_serves_the_excitations_the_response_and_the_magnetic_solvers(charge, uhf):
    """Four solvers build the antisymmetric sector on their own. They must have the same poles
    and residues: the excitations use the real stage of the exchange, the others the Fock of a
    complex density."""
    state = {"charge": charge, "uhf": uhf}
    exact = excitations(
        NUMBERS, FORMALDEHYDE, method="rpa", n_states=1000, time_odd_exchange=True, **state
    )
    energies, dipoles = np.asarray(exact["energies"]), np.asarray(exact["transition_dipoles"])
    first = energies.min()
    for omega in (0.3 * first, 0.6 * first):
        response = dynamic_polarizability(
            NUMBERS, FORMALDEHYDE, [omega], time_odd_exchange=True, **state
        )[0]
        assert response["lowest_excitation"] == pytest.approx(first, abs=1e-8)
        total = 2 * np.einsum("nx,ny,n->xy", dipoles, dipoles, energies / (energies**2 - omega**2))
        np.testing.assert_allclose(response["tensor"], total, atol=2e-5)
    faraday = mcd(NUMBERS, FORMALDEHYDE, n_states=4, method="rpa", **state)
    np.testing.assert_allclose(
        sorted(line["omega"] for line in faraday["states"]), np.sort(energies)[:4], atol=1e-7
    )
    if uhf == 0:
        circular = td_ecd_giao(NUMBERS, FORMALDEHYDE, n_states=4, method="rpa")
        np.testing.assert_allclose(
            [line["omega"] for line in circular["states"]], np.sort(energies)[:4], atol=1e-7
        )
