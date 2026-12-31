#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Compare embedded and stored charge-model tables with multicharge 0.6.0.

multicharge is not vendored. --source names a checkout of its public v0.6.0
tag; the files read are checked against pinned SHA-256 values first. Equal
numbers do not establish the route by which a table entered this project.
The default mode writes nothing; --report writes the comparison as JSON.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from check_embedded_parameter_sources import read_array
from import_axtb_parameters import ROOT, json_bytes, sha256

COMMIT = "576f499b49eb57f8c2dc1ba6f7017800f1e332d9"
EEQ2019 = "src/multicharge/param/eeq2019.f90"
EEQBC2025 = "src/multicharge/param/eeqbc2025.f90"
PINNED = {
    EEQ2019: "0c2c3cf1c57ec2175fed4a15980ced496d56bbb34ce7667110fea798fbfdcfeb",
    EEQBC2025: "b10fe96bf23ebe335a36b697ce1195d26e3e464dc844538e618e5e03208bf1e8",
}
ELEMENTS = 103
CHARGE_RS = "src/formula/charge.rs"
CHARGE_TSV = "data/parameters/charge.tsv"
ELEMENT_TSV = "data/parameters/element.tsv"
# multicharge file and symbol, local file and symbol, compared element prefix.
TABLES = (
    (EEQ2019, "eeq_chi", CHARGE_RS, "D4_EN_CHI", 86),
    (EEQ2019, "eeq_eta", CHARGE_RS, "D4_EN_GAM", 86),
    (EEQ2019, "eeq_kcnchi", CHARGE_RS, "D4_EN_KCN", 86),
    (EEQ2019, "eeq_rad", CHARGE_RS, "D4_EN_ALP", 86),
    (EEQBC2025, "eeqbc_avg_cn", CHARGE_TSV, "eeqbc_avg_cn", ELEMENTS),
    (EEQBC2025, "eeqbc_avg_cn", ELEMENT_TSV, "pa_cn_average", ELEMENTS),
    (EEQBC2025, "eeqbc_chi", CHARGE_TSV, "eeqbc_chi", ELEMENTS),
    (EEQBC2025, "eeqbc_eta", CHARGE_TSV, "eeqbc_eta", ELEMENTS),
    (EEQBC2025, "eeqbc_rad", CHARGE_TSV, "eeqbc_rad", ELEMENTS),
    (EEQBC2025, "eeqbc_kcnchi", CHARGE_TSV, "eeqbc_kcnchi", ELEMENTS),
    (EEQBC2025, "eeqbc_kqchi", CHARGE_TSV, "eeqbc_kqchi", ELEMENTS),
    (EEQBC2025, "eeqbc_cap", CHARGE_TSV, "eeqbc_cap", ELEMENTS),
    (EEQBC2025, "eeqbc_cov_radii", CHARGE_TSV, "eeqbc_cov_radii", ELEMENTS),
)
WITHOUT_COUNTERPART = ("eeqbc_kqeta",)


def fortran_array(text, symbol):
    """Read one element table; a leading scalar factor scales every literal."""
    code = re.sub(r"![^\n]*", "", text)
    match = re.search(
        rf"\b{symbol}\(max_elem\)\s*=\s*(?:([0-9.]+)_wp\s*\*\s*)?\[([^\]]*)\]", code)
    if match is None:
        raise ValueError(f"{symbol}: table not found")
    factor = float(match[1] or 1.0)
    values = [factor * float(item) for item in
              re.sub(r"[&\s]", "", match[2]).replace("_wp", "").split(",")]
    if len(values) != ELEMENTS:
        raise ValueError(f"{symbol}: {len(values)} values, expected {ELEMENTS}")
    return values


def local_array(path, symbol, count):
    if path.endswith(".rs"):
        return read_array(ROOT / path, symbol, count)
    rows = (line.split("\t") for line in (ROOT / path).read_text(encoding="utf-8").splitlines())
    return [float(row[3]) for row in rows if row[0] == symbol]


def compare(source):
    texts = {}
    for name, expected in PINNED.items():
        data = (source / name).read_bytes()
        if sha256(data) != expected:
            raise ValueError(f"{name}: SHA-256 differs from the public v0.6.0 tag")
        texts[name] = data.decode("utf-8")
    tables = []
    for public_file, public_symbol, local_file, local_symbol, count in TABLES:
        public = fortran_array(texts[public_file], public_symbol)[:count]
        local = local_array(local_file, local_symbol, count)[:count]
        if len(local) != count:
            raise ValueError(f"{local_file}::{local_symbol}: {len(local)} values")
        equal = sum(a == b for a, b in zip(public, local))
        tables.append({
            "compared_count": count,
            "equal_count": equal,
            "identical": equal == count,
            "local_file": local_file,
            "local_symbol": local_symbol,
            "max_absolute_difference": max(abs(a - b) for a, b in zip(public, local)),
            "public_file": public_file,
            "public_symbol": public_symbol,
        })
    return {
        "note": "Numerical comparison only. The historical import route is not established by it.",
        "public_commit": COMMIT,
        "public_files_sha256": PINNED,
        "public_license": "Apache-2.0",
        "public_repository": "https://github.com/grimme-lab/multicharge",
        "public_tables_without_local_counterpart": list(WITHOUT_COUNTERPART),
        "public_version": "0.6.0",
        "tables": tables,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="checkout of multicharge v0.6.0")
    parser.add_argument("--report", type=Path, help="write the comparison as JSON")
    arguments = parser.parse_args()
    report = compare(arguments.source)
    for table in report["tables"]:
        print(f"{table['public_symbol']:16} {table['local_symbol']:16} "
              f"equal {table['equal_count']}/{table['compared_count']} "
              f"max |difference| {table['max_absolute_difference']:.6g}")
    if arguments.report:
        arguments.report.write_bytes(json_bytes(report))


if __name__ == "__main__":
    main()
