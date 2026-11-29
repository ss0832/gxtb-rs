# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""g-xTB 2.0.1 core tables, read from the pinned axtb source (never legacy TSV)."""
from __future__ import annotations

import re
from pathlib import Path

from .common import read_json, read_rust_value, record

PARAMS = "crates/gxtb/tests/reference_v2/params/"
HAM = PARAMS + "hamiltonian.json"
ES = PARAMS + "electrostatics_spin.json"
CD = PARAMS + "classical_disp.json"
EX = PARAMS + "exchange.json"
MODEL = "crates/gxtb/src/model.rs"


def build(upstream: Path) -> dict[str, dict]:
    ham, es, cd, ex = [read_json(upstream, p) for p in (HAM, ES, CD, EX)]
    result = {}
    for name in """pa_nshell pa_cn_rcov pa_cn_average pa_rvdw_scale
        ps_h0_selfenergy ps_h0_selfenergy_cn pg_h0_kshell pa_h0_shpoly2 pg_h0_shpoly2
        ps_h0_diat_scale ps_h0_qvszp_exp_scal pa_h0_qvszp_k0_scal pa_h0_qvszp_k2_scal
        pa_h0_qvszp_k3_scal pa_h0_dip_scale ps_acp_level ps_acp_exp pa_nacp pa_l_acp
        ps_reference_occ ps_tb1_zeffsh""".split():
        result[name] = record(ham["gxtb"][name], HAM, "gxtb." + name,
                              kind="int32" if name in ("pa_nshell", "pa_nacp", "pa_l_acp") else "float64")
    for name in """pa_increment pa_rep_alpha pa_rep_zeff pa_rep_cn pa_rep_q
        pa_rep_roffset pa_rep_k1""".split():
        result[name] = record(cd["arrays"][name]["values"], CD, "arrays." + name + ".values")
    for name in """ps_tb1_ipea ps_tb2_shell_hubbard pa_tb1_ipea_cn pa_tb2_hubbard_cn
        pa_hubbard_parameter pa_tb3_hubbard_derivs pa_aes_dip_scale pa_wll_scale
        pg_tb3_kshell pg_tb4_kshell""".split():
        result[name] = record(es["arrays"][name], ES, "arrays." + name)
    for name in "pg_fock_offdiag_l pg_fock_kq ps_fock_shell_hubbard ps_fock_avg_exp pa_fock_cscale pa_fock_crad".split():
        result[name] = record(ex[name], EX, name)
    for key in "chi eta rad kcnchi kqchi cap cov_radii avg_cn rvdw_scale".split():
        result["eeqbc_" + key] = record(ham["eeqbc"][key], HAM, "eeqbc." + key)

    for target, section, key in (
        ("tb1_switch_kdis", "first_order", "k_dis"),
        ("tb1_switch_kx", "first_order", "k_x"),
        ("tb1_switch_ks", "first_order", "k_s"),
        ("charge_effective_gexp", "second_order", "gexp"),
        ("pg_tb4_scale", "fourth_order", "k4"),
    ):
        result[target] = record([es["constants"][section][key]], ES, f"constants.{section}.{key}")
    for target, prefix in (("aes_multipole_damping_amplitude", "k"), ("aes_multipole_damping_exponent", "s")):
        keys = [prefix + str(i) for i in (3, 5, 7, 9)]
        result[target] = record([es["constants"]["aes"][k] for k in keys], ES,
                                "constants.aes." + ",".join(keys),
                                transform="assemble rank order 3,5,7,9")
    for target, key in {
        "exchange_alpha": "alpha_frscale", "exchange_omega": "omega",
        "exchange_one_minus_alpha": "lrscale", "exchange_mfx_scalar_1": "same_shell_factor",
        "exchange_mfx_scalar_2": "kx1", "exchange_literal_3": "gexp",
        "exchange_literal_4": "kx2_per_bohr", "exchange_literal_5": "aatoau",
    }.items():
        result[target] = record([ex["global_constants"][key]], EX, "global_constants." + key)
    for target, key in {
        "repulsion_pair_power1": "exponent_1", "repulsion_pair_power2": "exponent_2",
        "repulsion_pair_scale2": "k_a (Gaussian exponent factor)",
        "repulsion_pair_coeff2": "k_s (Gaussian prefactor)",
        "repulsion_pair_k2_light": "k_pen_Z_le_2", "repulsion_pair_k2_heavy": "k_pen_Z_gt_2",
        "repulsion_pair_k3": "k3", "repulsion_pair_k4": "k4", "repulsion_ncoord_cutoff": "cn_kcn",
    }.items():
        transform = ("compatibility mapping: historical ncoord_cutoff name stores CN steepness (2.068), "
                     "not the 25-bohr cutoff" if target == "repulsion_ncoord_cutoff" else "identity")
        result[target] = record([cd["scalars"]["repulsion"][key]], CD, "scalars.repulsion." + key, transform)

    h0_source = "crates/gxtb/src/h0.rs"
    result["pa_h0_anisotropy_alpha"] = record(
        [read_rust_value(upstream, h0_source, "ANISO_STEEP")], h0_source, "ANISO_STEEP")

    # The legacy name denotes the H0 shell-polynomial radius, not the pair
    # anisotropy damping radius. Preserve source arithmetic order and overrides.
    factors = ham["constants"]["h0_rad_factor"]
    if len(factors) != 3:
        raise ValueError("expected three H0 radius conversion factors")
    radii = [x * factors[0] / factors[1] * factors[2]
             for x in cd["arrays"]["d4_covalent_rad_d3"]["values"][:103]]
    text = (upstream / MODEL).read_text(encoding="utf-8")
    method = re.search(r"pub fn h0_rad\([^)]*\)[^{]*\{(.*?)\n    \}", text, re.S)
    if method is None:
        raise ValueError("cannot locate Model::h0_rad")
    overrides = re.findall(r"\b(\d+)\s*=>\s*([0-9]+\.[0-9]+(?:[eE][+-]?\d+)?),", method.group(1))
    if {int(z) for z, _ in overrides} != {1, 9, 10} or len(overrides) != 3:
        raise ValueError("unexpected H0 radius overrides")
    for z, value in overrides:
        radii[int(z) - 1] = float(value)
    result["pa_h0_anisotropy_radius"] = record(
        radii, MODEL, "Model::h0_rad",
        transform="H0 shell-polynomial radius: covalent_rad_d3*0.75/aatoau*1.889725949 "
                  "in that order, with H/F/Ne literal overrides read from Model::h0_rad")
    result["pa_h0_anisotropy_radius"]["sources"] += [
        {"path": CD, "symbol": "arrays.d4_covalent_rad_d3.values"},
        {"path": HAM, "symbol": "constants.h0_rad_factor"},
    ]
    return result
