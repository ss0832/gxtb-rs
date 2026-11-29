#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Read-only comparison of two shipped SMD tables with numsa 0.2.0 sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct


SOURCE_HASHES = {
    "src/smd/init.f90": "9b3e14ddc09c0e775826077a5bb6c5b07185c4b5431fb242d4bc071183cce771",
    "src/numsa/data.f90": "24e348a58602d22a1cc9c03d6a0f4b41c0214d07c1cb7490a8da979689143e0e",
}
NUMSA_COMMIT = "3145b756c05883cec9698142b436c057546e2ac7"
HEADER = f"# numsa v0.2.0, {NUMSA_COMMIT}; LGPL-3.0-or-later\n"
SYMBOLS = (
    "h he li be b c n o f ne na mg al si p s cl ar k ca sc ti v cr mn fe co ni cu zn "
    "ga ge as se br kr rb sr y zr nb mo tc ru rh pd ag cd in sn sb te i xe cs ba la "
    "ce pr nd pm sm eu gd tb dy ho er tm yb lu hf ta w re os ir pt au hg tl pb bi po "
    "at rn fr ra"
).split()
NUMBER = re.compile(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?)_wp", re.I)


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def bits(value: float) -> bytes:
    return struct.pack(">d", value)


def numeric_literal(token: str) -> str:
    match = NUMBER.fullmatch(token.strip())
    if not match:
        raise ValueError(f"Not a supported literal _wp constant: {token!r}")
    return match.group(1).replace("d", "e").replace("D", "E")


def descriptor_cases(source: str, subroutine: str) -> tuple[dict, list, list]:
    match = re.search(
        rf"(?ims)^\s*subroutine\s+{subroutine}\([^\n]*\)(.*?)"
        rf"^\s*end\s+subroutine\s+{subroutine}\s*$",
        source,
    )
    if not match:
        raise ValueError(f"Cannot locate {subroutine}")
    body = match.group(1)
    cases = list(re.finditer(
        r"(?im)^\s*case\s*\(([^)]+)\)\s*\n\s*call\s+"
        r"(init_smd_ot|init_smd_h2o)\s*\(([^\n]*)\)\s*$",
        body,
    ))
    case_count = len(re.findall(r"(?im)^\s*case\s*\(", body))
    if len(cases) != case_count:
        raise ValueError(f"Unrecognized case branch in {subroutine}")
    records = {}
    aliases = []
    separate_water = []
    for case in cases:
        names = re.findall(r"'([^']+)'", case.group(1))
        if not names:
            raise ValueError("Empty source case label")
        if case.group(2).lower() == "init_smd_h2o":
            separate_water.extend(names)
            continue
        args = [arg.strip() for arg in case.group(3).split(",")]
        expected_argc = 7 if subroutine == "init_smd_def" else 8
        if len(args) != expected_argc or args[0].lower() != "param":
            raise ValueError(f"Unexpected source call arguments for {names}")
        if expected_argc == 8 and args[-1].lower() != "trim(hd)":
            raise ValueError(f"Unexpected optional argument for {names}")
        values = [numeric_literal(arg) for arg in args[1:7]]
        if len(names) > 1:
            aliases.append(names)
        for name in names:
            if name in records:
                raise ValueError(f"Repeated key within {subroutine}: {name}")
            records[name] = values
    return records, aliases, separate_water


def read_tsv(path: Path, value_columns: int) -> tuple[dict, list]:
    records = {}
    order = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != value_columns + 1 or fields[0] in records:
            raise ValueError(f"Malformed or repeated TSV record: {path.name}:{number}")
        if not all(math.isfinite(float(value)) for value in fields[1:]):
            raise ValueError(f"Non-finite TSV record: {path.name}:{number}")
        records[fields[0]] = fields[1:]
        order.append(fields[0])
    return records, order


def compare_records(expected: dict, actual: dict) -> dict:
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    differences = []
    count = 0
    for key in sorted(expected.keys() & actual.keys()):
        if len(expected[key]) != len(actual[key]):
            raise ValueError(f"Value-count mismatch for {key}")
        for column, (wanted, found) in enumerate(zip(expected[key], actual[key])):
            count += 1
            a, b = float(wanted), float(found)
            if bits(a) != bits(b):
                differences.append({
                    "key": key,
                    "column_zero_based": column,
                    "source_literal": wanted,
                    "shipped_literal": found,
                    "source_binary64_hex": a.hex(),
                    "shipped_binary64_hex": b.hex(),
                })
    return {
        "source_keys": len(expected),
        "shipped_keys": len(actual),
        "missing_keys": missing,
        "extra_keys": extra,
        "compared_values": count,
        "bit_identical_values": count - len(differences),
        "differing_values": len(differences),
        "differences": differences,
    }


def check_numsa(project_root: Path, upstream_root: Path) -> dict:
    """Return evidence for the two assets; never change either input tree."""
    project_root, upstream_root = Path(project_root), Path(upstream_root)
    source_texts = {}
    sources = []
    for relative, expected_hash in SOURCE_HASHES.items():
        raw = (upstream_root / relative).read_bytes()
        actual_hash = sha256(raw)
        if actual_hash != expected_hash:
            raise ValueError(f"numsa 0.2.0 source hash mismatch: {relative}")
        source_texts[relative] = raw.decode("utf-8")
        sources.append({"path": relative, "sha256": actual_hash, "bytes": len(raw)})

    init = source_texts["src/smd/init.f90"]
    default, aliases, water = descriptor_cases(init, "init_smd_def")
    home, home_aliases, home_water = descriptor_cases(init, "init_smd_self")
    if default != home or aliases != home_aliases or water != home_water:
        raise ValueError("The two upstream descriptor branches disagree")
    if sorted(water) != ["h2o", "water"]:
        raise ValueError("Unexpected separate water path")

    table_directory = project_root / "data/parameters/solvation/cosmors"
    descriptor_path = table_directory / "smd_descriptors.tsv"
    shipped, descriptor_order = read_tsv(descriptor_path, 6)
    descriptor_result = compare_records(default, shipped)
    descriptor_rendered = (
        HEADER
        + "# solvent n alpha beta gamma arom fclbr (last two are squared again by upstream)\n"
        + "\n".join("\t".join([key, *values]) for key, values in sorted(default.items()))
        + "\n"
    ).encode("utf-8")

    # Verify what is stored and what is squared separately. This is not an
    # execution of compiled Fortran or Rust, nor an energy-parity check.
    normalized_init = re.sub(r"\s+", "", re.sub(r"!.*", "", init)).lower()
    upstream_square_expression = (
        "param%s_m=ref_sg*msurft+ref_sr2*(arom**2)"
        "+ref_sp2*(fclbr**2)+ref_sb2*(beta**2)"
    )
    if upstream_square_expression not in normalized_init:
        raise ValueError("Unexpected upstream molecular surface-tension expression")
    rust = (project_root / "src/solvation/smd_complete.rs").read_text(encoding="utf-8")
    normalized_rust = re.sub(r"\s+", "", re.sub(r"//[^\n]*", "", rust))
    rust_square_expression = (
        "parameters.molecular=number(&molecular[0][0])?*values[3]"
        "+number(&molecular[1][0])?*values[4].powi(2)"
        "+number(&molecular[2][0])?*values[5].powi(2)"
        "+number(&molecular[3][0])?*values[2].powi(2);"
    )
    if rust_square_expression not in normalized_rust:
        raise ValueError("Unexpected Rust molecular surface-tension expression")
    square_differences = []
    square_count = 0
    for key in sorted(default.keys() & shipped.keys()):
        for column in (4, 5, 2):
            a, b = float(default[key][column]), float(shipped[key][column])
            square_count += 1
            if bits(a * a) != bits(b * b):
                square_differences.append({"key": key, "column_zero_based": column})

    data = source_texts["src/numsa/data.f90"]
    stub_match = re.search(r"(?im)^\s*real\(wp\),\s*parameter\s*::\s*smdstub\s*=\s*(\S+)", data)
    if not stub_match:
        raise ValueError("Cannot locate upstream smdstub")
    stub_literal = numeric_literal(stub_match.group(1))
    array_match = re.search(r"(?is)vdw_rad_smd\(88\)\s*=\s*aatoau\s*\*\s*\[(.*?)\]", data)
    if not array_match:
        raise ValueError("Cannot locate 88-entry SMD radius array")
    body = re.sub(r"!.*", "", array_match.group(1)).replace("&", "")
    tokens = [token.strip() for token in body.split(",") if token.strip()]
    if len(tokens) != 88 or len(SYMBOLS) != 88:
        raise ValueError("Unexpected SMD radius or element count")
    radius_records = {}
    stub_elements = []
    for z, (symbol, token) in enumerate(zip(SYMBOLS, tokens), 1):
        if token.lower() == "smdstub":
            literal = stub_literal
            stub_elements.append({"atomic_number": z, "symbol": symbol})
        else:
            literal = numeric_literal(token)
        radius_records[symbol] = [literal]
    radius_path = table_directory / "smd_radii.tsv"
    shipped_radii, radius_order = read_tsv(radius_path, 1)
    radius_result = compare_records(radius_records, shipped_radii)
    radius_rendered = (
        HEADER
        + "# element radius/Angstrom; missing radii use upstream's 2.000 stub\n"
        + "\n".join(f"{symbol}\t{radius_records[symbol][0]}" for symbol in SYMBOLS)
        + "\n"
    ).encode("utf-8")

    assets = []
    for path, result, rendered in (
        (descriptor_path, descriptor_result, descriptor_rendered),
        (radius_path, radius_result, radius_rendered),
    ):
        raw = path.read_bytes()
        result.update({
            "path": path.relative_to(project_root).as_posix(),
            "sha256": sha256(raw),
            "bytes": len(raw),
            "matches_import_recipe_bytes": raw == rendered,
            "regenerated_sha256": sha256(rendered),
        })
        result["passed"] = not (
            result["missing_keys"] or result["extra_keys"]
            or result["differing_values"] or not result["matches_import_recipe_bytes"]
        )
        assets.append(result)
    order_ok = descriptor_order == sorted(default) and radius_order == SYMBOLS
    passed = all(asset["passed"] for asset in assets) and order_ok and not square_differences
    return {
        "schema_version": 1,
        "source": "numsa 0.2.0",
        "archive_commit_metadata": NUMSA_COMMIT,
        "archive_sha256_as_supplied": "cc2b44afabb700108977935b58168453f640e59142d0d72563c127f86732a4c5",
        "method": "Independent read-only parsing of pinned Fortran literals and TSV rows; exact key, order, binary64 and import-recipe-byte comparisons.",
        "sources": sources,
        "import_recipe": {
            "path": "tools/import_numsa_smd.py",
            "sha256": sha256((project_root / "tools/import_numsa_smd.py").read_bytes()),
            "execution": "The mutating historical importer was not executed. Its two TSV output transformations were reproduced in memory.",
        },
        "assets": assets,
        "descriptors": {
            "column_order": ["n", "alpha", "beta", "gamma", "arom", "fclbr"],
            "upstream_branches_checked": ["init_smd_def", "init_smd_self"],
            "branches_identical": True,
            "source_case_count_per_branch_excluding_water": len(default) - sum(len(group) - 1 for group in aliases),
            "alias_groups": aliases,
            "separate_water_aliases_not_descriptor_rows": water,
            "ordered_keys": descriptor_order,
            "zero_literals": sum(float(value) == 0.0 for values in default.values() for value in values),
            "stored_values_are_unsquared_source_arguments": True,
            "squared_at_contraction": ["arom", "fclbr", "beta"],
            "upstream_and_rust_square_expressions_confirmed_by_static_inspection": True,
            "squared_input_comparisons": square_count,
            "squared_input_differences": square_differences,
        },
        "radii": {
            "atomic_number_range": [1, 88],
            "comparison_unit": "angstrom, before upstream aatoau multiplication",
            "stub_literal": stub_literal,
            "stub_count": len(stub_elements),
            "stub_elements": stub_elements,
            "explicit_non_stub_count": 88 - len(stub_elements),
            "zero_values": sum(float(values[0]) == 0.0 for values in radius_records.values()),
            "outside_table": "Upstream get_vdw_rad_smd returns its separate missing=-1.0 sentinel outside Z=1..88; no such sentinel is inserted into the TSV.",
        },
        "all_key_and_element_orders_match": order_ok,
        "compared_assets": len(assets),
        "compared_values": sum(asset["compared_values"] for asset in assets),
        "differing_values": sum(asset["differing_values"] for asset in assets),
        "passed": passed,
        "limitations": "This compares stored parameter inputs and inspected transformations. No compiled Fortran/Rust calculation, radius conversion parity, SMD energy regression or legal determination is claimed.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--numsa-upstream", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = check_numsa(args.project_root, args.numsa_upstream)
    text = json.dumps(result, ensure_ascii=True, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
