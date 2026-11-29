# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Import g-xTB 2.0.1 dispersion and vdW data from the pinned axtb source.

All numerical inputs come from axtb source files or mathematical definitions.
This module never reads the previous gxtb-rs parameter set.  Alternative D4
diagnostic charge models omitted by axtb are reported in UNAVAILABLE; they
must not be replaced by zeros or relabelled legacy values.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from .common import flatten, read_json, read_rust_array, read_rust_value, record


CLASSICAL = "crates/gxtb/tests/reference_v2/params/classical_disp.json"
D4_DATA = "crates/d4/src/data.rs"
NCOORD = "crates/d4/src/ncoord.rs"
ELEMENTS = "crates/base/src/elements.rs"
UNITS = "crates/base/src/units.rs"
V1_DATA = "crates/gxtb/src/data/v1_1.rs"

# axtb's D4 generator explicitly ignores these source arrays.  The baseline
# g-xTB model uses gxtbq/gxtbh, not these optional diagnostic alternatives.
# seccnd3 has no consumer in gxtb-rs 0.4.8.
UNAVAILABLE = {
    name: {
        "reason": "Not included in axtb 0.2.0; explicitly skipped by its D4 table generator",
        "source": "crates/d4/scripts/gen_tables.py",
        "usage": "unused legacy table" if name == "seccnd3" else "optional D4 diagnostic charge model",
    }
    for name in ("seccnd3", "dftq", "dfth", "gffq", "gffh", "pbcq", "pbch", "eeqbcq", "eeqbch")
}


def _json_array(data, name):
    entry = data["arrays"][name]
    values = flatten(entry["values"])
    shape = entry["shape"]
    if any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError(f"{CLASSICAL}:{name}: invalid shape {shape!r}")
    if math.prod(shape) != len(values):
        raise ValueError(f"{CLASSICAL}:{name}: shape does not match values")
    return values


def _mctc_aatoau(upstream):
    # Operation order matches axtb_base::units::reference, which preserves
    # mctc-lib's CODATA 2018 parametrization rather than adopting CODATA 2022.
    h = read_rust_value(upstream, UNITS, "PLANCK_2018")
    me = read_rust_value(upstream, UNITS, "ELECTRON_MASS_2018")
    c = read_rust_value(upstream, UNITS, "SPEED_OF_LIGHT")
    alpha = read_rust_value(upstream, UNITS, "FINE_STRUCTURE_2018")
    hbar = h / (2.0 * math.pi)
    bohr_meter = hbar / (me * c * alpha)
    return 1.0 / (bohr_meter * 1.0e10)


def build(upstream: Path) -> dict[str, dict]:
    """Return supported parameter records, indexed by the gxtb-rs array name."""
    data = read_json(upstream, CLASSICAL)
    result = {}
    names = {
        "gxtbq": "d4srev_gxtbq",
        "gxtbh": "d4srev_gxtbh",
        "refcovcn": "d4srev_refcovcn",
        "refcn": "d4srev_refcn",
        "refn": "d4srev_refn",
        "refsys": "d4srev_refsys",
        "ascale": "d4srev_ascale",
        "hcount": "d4srev_hcount",
        "sscale": "d4srev_sscale",
        "secaiw": "d4srev_secaiw",
        "alphaiw": "d4srev_alphaiw",
        "tanh_params": "d4_tanh_params",
        "mctc_covrad_d3": "d4_covalent_rad_d3",
        "weight_factors": "d4_weight_factors",
        "r4r2": "d4_sqrt_z_r4_over_r2",
        "freq": "d4_freq",
    }
    for name, symbol in names.items():
        result[name] = record(
            _json_array(data, symbol), CLASSICAL, f"arrays.{symbol}.values",
            transform="identity; JSON is already flattened in Fortran storage order",
            kind="int32" if name in ("refn", "refsys") else "float64",
        )

    # These two conventional reference charge sets remain supported by the
    # diagnostic interface.  They are explicit arrays in axtb-d4, not aliases
    # of the g-xTB charge set.
    for name, symbol in {
        "refq": "REFQ_GFN2", "refh": "REFH_GFN2",
        "clsq": "REFQ_EEQ", "clsh": "REFH_EEQ",
        "secq": "SECQ", "seccn": "SECCN",
    }.items():
        result[name] = record(
            read_rust_array(upstream, D4_DATA, symbol), D4_DATA, symbol,
            transform="flatten element then reference; secondary arrays retain explicit order",
        )

    result["mctc_pauling_en"] = record(
        read_rust_array(upstream, ELEMENTS, "PAULING_EN"), ELEMENTS, "PAULING_EN"
    )
    for name, symbol in {
        "d4_erf_en_shift": "K5", "d4_erf_en_denominator": "K6", "d4_erf_en_scale": "K4",
    }.items():
        result[name] = record(
            [read_rust_value(upstream, NCOORD, symbol)], NCOORD, symbol,
            transform="evaluate literal arithmetic in source order",
        )
    result["d4_erf_denominator_exponent"] = record(
        [1.0], "crates/base/src/ncoord.rs", "impl Count for Erf::count",
        transform="mathematical exponent 1: the upstream denominator is rc, with no power transform",
    )

    # The gxtb-rs TSV stores converted radii; axtb stores the same pair table
    # in angstrom and converts it at runtime in Model::vdw_pair.  Keep the
    # historical parameter-loader contract, including exact conversion bits.
    aatoau = _mctc_aatoau(upstream)
    result["vdw_pair_radii_packed"] = record(
        [x * aatoau for x in read_rust_array(upstream, V1_DATA, "VDW_RAD_PACKED")],
        V1_DATA, "VDW_RAD_PACKED",
        transform="packed lower triangle unchanged; angstrom to bohr via MCTC_AATOAU in source operation order",
    )
    result["vdw_pair_radii_packed"]["sources"] += [
        {"path": UNITS, "symbol": "reference::MCTC_AATOAU and its CODATA 2018 inputs"},
        {"path": "crates/gxtb/src/model.rs", "symbol": "Model::vdw_pair"},
    ]

    scalar = data["scalars"]["revD4"]
    selectors = [re.fullmatch(r"screened \(id ([0-9]+)\)", scalar[k]) for k in ("damping_2b", "damping_3b")]
    if not all(selectors) or selectors[0].group(1) != selectors[1].group(1):
        raise ValueError("inconsistent revD4 damping selectors")
    result["d4srev_selector_default"] = record(
        [int(selectors[0].group(1))], CLASSICAL, "scalars.revD4.damping_2b;scalars.revD4.damping_3b",
        transform="parse explicitly documented integer selector", kind="int32",
    )
    for key in ("s6", "s8", "s9", "a1", "a2", "a3", "a4"):
        result["d4srev_" + key] = record([scalar[key]], CLASSICAL, "scalars.revD4." + key)
    pack = ("s6", "a1", "a2", "a3", "a4", "s9", "cn_kcn")
    result["d4srev_scalar_pack"] = record(
        [scalar[k] for k in pack], CLASSICAL, "scalars.revD4",
        transform="assemble existing constructor order [s6,a1,a2,a3,a4,s9,cn_kcn]",
    )
    # These are historical gxtb-rs field names, not axtb's physical names.
    # In 0.4.8 they are only checked for finiteness/positivity; the CN paths
    # choose their steepness/cutoff independently.  A parameter provenance
    # migration must not silently turn them into a change of the model.
    result["d4srev_kcn"] = record(
        [scalar["alp"]], CLASSICAL, "scalars.revD4.alp",
        transform="compatibility mapping: legacy kcn field holds ATM damping exponent alp (16), not CN steepness",
    )
    result["d4srev_ncoord_cutoff"] = record(
        [scalar["cn_kcn"]], CLASSICAL, "scalars.revD4.cn_kcn",
        transform="compatibility mapping: legacy ncoord_cutoff field holds CN steepness (7.5), not the 30-bohr cutoff",
    )
    return result
