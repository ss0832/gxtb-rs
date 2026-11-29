# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Import q-vSZP, onsite exchange, spin and mathematical compatibility tables.

The complete q-vSZP table lives in axtb's v2 JSON, including polarization
shells whose reference occupation is zero.  Its compiled ``data/qvszp.rs``
only contains the occupied subset and is not an interchangeable input here.
No legacy TSV is read by this module.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path


PARAMS = "crates/gxtb/tests/reference_v2/params/"
LOCAL = "tools/scripts/axtb_import/basis.py"


def _flatten(value):
    if isinstance(value, list):
        return [item for child in value for item in _flatten(child)]
    return [value]


def _shape(value, dimensions, location):
    """Reject truncated, ragged and overlong upstream arrays before flattening."""
    if not dimensions:
        if isinstance(value, (list, dict, bool)) or not isinstance(value, (int, float)):
            raise ValueError(f"{location}: expected a numeric scalar")
        if not math.isfinite(value):
            raise ValueError(f"{location}: non-finite parameter")
        return
    if not isinstance(value, list) or len(value) != dimensions[0]:
        raise ValueError(f"{location}: expected shape {dimensions}")
    for index, child in enumerate(value):
        _shape(child, dimensions[1:], f"{location}[{index}]")


def _record(values, kind, path, symbol, transform, *, local=False):
    flattened = _flatten(values)
    if kind == "int32" and any(type(value) is not int for value in flattened):
        raise ValueError(f"{symbol}: integer parameter has a non-integer value")
    if kind == "float64":
        flattened = [float(value) for value in flattened]
    source = {"path": path, "symbol": symbol}
    if local:
        source["origin"] = "local"
    return {
        "values": flattened,
        "kind": kind,
        "sources": [source],
        "transform": transform,
    }


# Symbolic Cartesian monomials define the legacy integral-table ordering.
# These are an interface convention, not fitted chemical parameters or an
# axtb data table.  The high-l order is kept even though production integrals
# generate their own angular tuples and only validate this table's shape.
# The p shell follows the spherical y,z,x order; l>=2 uses the established
# Cartesian component order.  Every degree-l monomial appears exactly once.
_CARTESIAN_MONOMIALS = (
    ("1",),
    ("y", "z", "x"),
    ("xx", "yy", "zz", "xy", "xz", "yz"),
    ("xxx", "yyy", "zzz", "xxy", "xxz", "xyy", "yyz", "xzz", "yzz", "xyz"),
    (
        "xxxx", "yyyy", "zzzz", "xxxy", "xxxz", "xyyy", "yyyz", "xzzz", "yzzz",
        "xxyy", "xxzz", "yyzz", "xxyz", "xyyz", "xyzz",
    ),
    (
        "xxxxx", "yyyyy", "zzzzz", "xxxyy", "xxxzz", "xxyyy", "xxzzz", "yyyzz", "yyzzz",
        "xxxxy", "xxxxz", "xyyyy", "yyyyz", "yzzzz", "xzzzz", "xyzzz", "xxxyz", "xyyyz",
        "xxyyz", "xxyzz", "xyyzz",
    ),
    (
        "xxxxxx", "yyyyyy", "zzzzzz", "xxxyyy", "xxxzzz", "yyyzzz", "xxxxxy", "xxxxxz",
        "xzzzzz", "yzzzzz", "yyyyyz", "xyyyyy", "xxxxyy", "xxxxzz", "xxzzzz", "yyzzzz",
        "xxyyyy", "yyyyzz", "xxxyyz", "xxxyzz", "xyyyzz", "xxyzzz", "xxyyyz", "xyyzzz",
        "xxxxyz", "xyyyyz", "xyzzzz", "xxyyzz",
    ),
)


def _cartesian_indices():
    values = []
    for degree, monomials in enumerate(_CARTESIAN_MONOMIALS):
        triples = [tuple(word.count(axis) for axis in "xyz") for word in monomials]
        expected = {
            (x, y, degree - x - y)
            for x in range(degree + 1)
            for y in range(degree - x + 1)
        }
        if len(triples) != len(expected) or set(triples) != expected:
            raise ValueError(f"invalid Cartesian monomial definition for l={degree}")
        if any(word != "1" and set(word) - set("xyz") for word in monomials):
            raise ValueError(f"invalid Cartesian monomial character for l={degree}")
        values.extend(component for triple in triples for component in triple)
    if len(values) != 252:
        raise ValueError("Cartesian integral table must contain 84 triples")
    return values


def _double_factorials(upstream):
    """Generate (2*l-1)!! and require equality with axtb's explicit math table."""
    generated = [float(math.prod(range(1, 2 * l, 2))) for l in range(8)]
    text = (upstream / "crates/base/src/math.rs").read_text(encoding="utf-8")
    matches = re.findall(r"pub\s+const\s+DFACTORIAL\s*:\s*\[f64;\s*8\]\s*=\s*(\[[^;]+\]);", text)
    if len(matches) != 1:
        raise ValueError("cannot uniquely locate axtb DFACTORIAL")
    if json.loads(matches[0]) != generated:
        raise ValueError("axtb DFACTORIAL disagrees with (2*l-1)!!")
    return generated


def build(upstream: Path) -> dict[str, dict]:
    """Return complete records for five TSV files, without reading old data."""
    upstream = Path(upstream)
    ham_path = PARAMS + "hamiltonian.json"
    exchange_path = PARAMS + "exchange.json"
    spin_path = PARAMS + "electrostatics_spin.json"
    ham = json.loads((upstream / ham_path).read_text(encoding="utf-8"))["qvszp"]
    exchange = json.loads((upstream / exchange_path).read_text(encoding="utf-8"))
    spin = json.loads((upstream / spin_path).read_text(encoding="utf-8"))["arrays"]
    records = {}

    basis_arrays = {
        "qvszp_cov_radii": ("cov_radii", "float64", [103]),
        "ang_shell": ("ang_shell", "int32", [103, 4]),
        "coefficients": ("c0", "float64", [103, 4, 12]),
        "coefficients_env": ("c1", "float64", [103, 4, 12]),
        "exponents": ("exponents", "float64", [103, 4, 12]),
        "n_prim": ("n_prim", "int32", [103, 4]),
        "nshell": ("nshell_table", "int32", [103]),
        "p_k0": ("k0", "float64", [103]),
        "p_k1": ("k1", "float64", [103]),
        "p_k2": ("k2", "float64", [103]),
        "p_k3": ("k3", "float64", [103]),
        "principal_quantum_number": ("principal_quantum_number", "int32", [103, 4]),
    }
    for target, (key, kind, dimensions) in basis_arrays.items():
        _shape(ham[key], dimensions, "qvszp/" + key)
        records[target] = _record(
            ham[key], kind, ham_path, "qvszp/" + key,
            "Flatten [Z-1][shell][primitive] in row-major order where present; "
            "retain all four shell slots, twelve primitive slots and zero-reference polarization shells; "
            "no unit conversion.",
        )

    _shape(exchange["onecxints"], [103, 10], "onecxints")
    records["onecxints"] = _record(
        _flatten(exchange["onecxints"]) + [0.0, 0.0], "float64", exchange_path, "onecxints",
        "Flatten [Z-1][ss,sp,sd,sf,pp,pd,pf,dd,df,ff]; append two explicitly generated "
        "zero padding slots to preserve the 1032-entry legacy storage shape. "
        "The padding is outside every supported element's ten-entry block.",
    )
    for target, document, source_path, key, dimensions, kind in (
        ("onecx_lidx", exchange, exchange_path, "onecxints_lidx", [4, 4], "int32"),
        ("spin_lidx", spin, spin_path, "spin_lidx", [4, 4], "int32"),
        ("spin_constants_wb97mv", spin, spin_path, "spin_constants_wb97mv", [103, 10], "float64"),
    ):
        _shape(document[key], dimensions, key)
        symbol = "arrays/" + key if source_path == spin_path else key
        records[target] = _record(
            document[key], kind, source_path, symbol,
            "Row-major flattening; preserve one-based packed angular indices and "
            "double-precision g-xTB 2.0.1 spin constants without rescaling.",
        )

    mathematical_tables = {
        "integral_multipole_lx": (_cartesian_indices(), "_CARTESIAN_MONOMIALS", "Cartesian monomial exponents in the documented local component order."),
        "integral_multipole_lmap": ([l * (l + 1) * (l + 2) // 6 for l in range(7)], "build:lmap", "Cumulative Cartesian shell offset C(l+2,3), l=0..6."),
        "integral_multipole_smap": ([l * l for l in range(7)], "build:smap", "Cumulative spherical shell offset l^2, l=0..6."),
        "integral_multipole_sdim": ([(l + 1) ** 2 for l in range(7)], "build:sdim", "Cumulative spherical dimension (l+1)^2, l=0..6."),
        "integral_multipole_mlao": ([(l + 1) * (l + 2) // 2 for l in range(7)], "build:mlao", "Cartesian shell size (l+1)(l+2)/2, l=0..6."),
        "integral_multipole_msao": ([2 * l + 1 for l in range(7)], "build:msao", "Spherical shell size 2*l+1, l=0..6."),
    }
    for target, (values, symbol, transform) in mathematical_tables.items():
        records[target] = _record(values, "int32", LOCAL, symbol, transform, local=True)

    factorials = _double_factorials(upstream)
    for target in ("dfactorial", "integral_multipole_dfactorial"):
        records[target] = _record(
            factorials, "float64", "crates/base/src/math.rs", "DFACTORIAL",
            "Generate (2*l-1)!! for l=0..7 with (-1)!!=1 and require exact equality "
            "with axtb's DFACTORIAL; all results are exactly representable integers.",
        )
    return records
