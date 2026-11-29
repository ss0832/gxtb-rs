# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""The `.pyi` result TypedDicts are a parallel copy of `src/python.rs`.

`python/gxtb_rs/gxtb_rs.pyi` used to type every dict-returning entry point as
`dict[str, Any]`, which type-checks `result["tensro"]` as happily as
`result["tensor"]`. It now carries one `TypedDict` per entry point -- and that
makes it a HAND-KEPT PARALLEL COPY of the `set_item("...")` literals in the
Rust, i.e. the exact shape of thing that drifts.

This module is the gate. It reads the keys back out of `src/python.rs`
(`_native_keys.py`), resolves each `def`'s return annotation in the stub to its
`TypedDict`, and fails when the two disagree in either direction. A key renamed
in Rust and not in the stub fails here rather than reaching a user as a silent
`KeyError`.

SCOPE, stated rather than assumed: only the TOP-LEVEL dict is compared. Nested
dicts (`excitations`' `dominant` entries, `fermi_contact_couplings`' `pairs`,
the `identities` / `sum_rules` sub-dicts) are typed `Any` in the stub and are
outside this gate. Functions that build their dict through a shared HELPER
rather than inline `set_item`s are handled explicitly in `_native_keys.SOURCES`
/ `HELPER_KEYS` -- `phonons` (`phonon_grid_into_dict`), `bands` / `dos`
(`run_bands_dos`), `divide_conquer` / `periodic_dc`
(`set_dc_calculation_items`), and every report-carrying entry point
(`set_solve_report` / `set_report_log` / `set_report_and_solve`).
Diagnostic bindings use the fields of the tagged Rust enum instead.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from _native_keys import (
    DIAGNOSTIC_VARIANTS,
    NON_DICT_ENTRY_POINTS,
    SOURCES,
    pyfunction_names,
    top_level_keys,
)

PYI = Path(__file__).resolve().parents[1] / "gxtb_rs" / "gxtb_rs.pyi"

_DEF = re.compile(r"^def (\w+)\(")
_RESULT_FUNCTIONS = SOURCES.keys() | DIAGNOSTIC_VARIANTS.keys()


def _stub_typed_dicts():
    """class name -> ordered field names, from the stub."""
    classes: dict[str, list[str]] = {}
    tree = ast.parse(PYI.read_text(encoding="utf-8"), filename=str(PYI))
    for declaration in tree.body:
        if not isinstance(declaration, ast.ClassDef):
            continue
        bases = [base.id for base in declaration.bases if isinstance(base, ast.Name)]
        if not any(base == "TypedDict" or base in classes for base in bases):
            continue
        classes[declaration.name] = [
            *(key for base in bases if base in classes for key in classes[base]),
            *(field.target.id for field in declaration.body
              if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name)),
        ]
    assert len(classes) > 40, f"the TypedDict scraper collapsed ({len(classes)} found)"
    return classes


def _stub_returns():
    """native function -> the TypedDict its stub returns, or None."""
    text = PYI.read_text(encoding="utf-8")
    lines = text.splitlines()
    returns: dict[str, str | None] = {}
    for index, line in enumerate(lines):
        match = _DEF.match(line)
        if not match:
            continue
        name = match.group(1)
        # Walk to the `... -> RET: ...` line (one-line or multi-line def).
        for candidate in lines[index:]:
            if "->" in candidate:
                annotation = candidate.split("->", 1)[1].strip().rstrip(": .")
                inner = re.fullmatch(r"list\[(\w+)\]", annotation)
                returns[name] = inner.group(1) if inner else annotation
                break
        else:  # pragma: no cover - a def with no return annotation
            returns[name] = None
    assert len(returns) > 40, f"the `def` scraper collapsed ({len(returns)} found)"
    return returns


def test_the_source_table_covers_every_native_entry_point():
    """`SOURCES` must name exactly the dict-returning `#[pyfunction]`s.

    Without this, a NEW entry point could be added to `src/python.rs` with no
    TypedDict and no gate, and every assertion below would still pass -- the
    failure mode the blanket `dict[str, Any]` had in the first place.
    """
    registered = pyfunction_names()
    covered = _RESULT_FUNCTIONS | NON_DICT_ENTRY_POINTS
    missing = sorted(registered - covered)
    assert not missing, (
        f"these #[pyfunction]s have neither a result schema nor an entry in "
        f"NON_DICT_ENTRY_POINTS: {missing}"
    )
    # Only `SOURCES` is checked in the other direction. `NON_DICT_ENTRY_POINTS`
    # is an allowlist that may name a feature-gated entry point absent from this
    # tree (see its comment); a stale `SOURCES` key is a TypedDict for a
    # function that no longer exists, which IS a defect.
    stale = sorted(_RESULT_FUNCTIONS - registered)
    assert not stale, f"Result schemas name entry points that no longer exist: {stale}"


def test_every_dict_returning_entry_point_has_a_typed_dict():
    classes = _stub_typed_dicts()
    returns = _stub_returns()
    for function in sorted(_RESULT_FUNCTIONS):
        assert function in returns, f"gxtb_rs.pyi has no `def {function}(`"
        annotation = returns[function]
        assert annotation in classes, (
            f"gxtb_rs.pyi types `{function}` as `{annotation}`, which is not a "
            "TypedDict in that file; every dict-returning entry point needs one"
        )
    for function in sorted(NON_DICT_ENTRY_POINTS):
        annotation = returns.get(function)
        assert annotation not in classes, (
            f"`{function}` does not return a dict, but the stub types it as the "
            f"TypedDict `{annotation}`"
        )


def test_typed_dict_keys_match_the_rust_set_item_literals():
    classes = _stub_typed_dicts()
    returns = _stub_returns()
    compared = 0
    for function in sorted(_RESULT_FUNCTIONS):
        expected = set(top_level_keys(function))
        actual = set(classes[returns[function]])
        assert expected, function
        assert actual == expected, (
            f"`{returns[function]}` (the stub for gxtb_rs.{function}) and "
            f"src/python.rs disagree:\n"
            f"  only in the stub: {sorted(actual - expected)}\n"
            f"  only in Rust:     {sorted(expected - actual)}"
        )
        compared += 1
    assert compared >= 40, f"only {compared} result types were compared"


def test_the_stub_declares_no_blanket_result_alias():
    """The blanket `_Result = dict[str, Any]` may not come back.

    It is the thing this gate replaced; re-adding it would silently switch a
    function back to "every key type-checks" without failing anything else.
    """
    text = PYI.read_text(encoding="utf-8")
    assert "_Result" not in text, "the blanket `_Result` alias is back in gxtb_rs.pyi"
