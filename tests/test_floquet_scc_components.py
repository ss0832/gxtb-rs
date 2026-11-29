# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
# See docs/floquet-validation.md for the literature and the independent comparison protocols.
"""Validate all independent molecular SCC optical components from the deposited amplitude scan."""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/scripts"))
from floquet_scc_components import analyze

WATER = ROOT / "validation/floquet/water.json"


def test_molecular_scc_against_density_expansion_and_conventional_td(
    tmp_path: Path,
) -> None:
    records = analyze(
        WATER.with_name("scc-rays.csv"), WATER, tmp_path / "components.csv"
    )
    archive = list(
        csv.DictReader(WATER.with_name("scc-components.csv").read_text().splitlines())
    )
    assert len(records) == len(archive) == 114
    errors = (1e-8, 1e-7, 5e-5)
    for row, stored in zip(records, archive):
        for key in ("kernel", "output", "inputs"):
            assert row[key] == stored[key]
        order = int(row["order"])
        for column in ("richardson", "liouville", "traditional_td"):
            np.testing.assert_allclose(
                float(row[column]), float(stored[column]), rtol=0, atol=1e-10
            )
        assert abs(float(row["error"])) < errors[order - 1]
        if row["kernel"] == "real_symmetric":
            assert abs(float(row["td_difference"])) < errors[order - 1]
        if (
            row["kernel"] == "full_complex"
            and row["output"] == "x"
            and row["inputs"] == "x"
        ):
            assert 0.008 < float(row["td_difference"]) < 0.009
    with WATER.with_name("scc-rays.csv").open(newline="") as source:
        for datum in csv.DictReader(source):
            assert float(datum["residual"]) < 1e-8
            assert float(datum["charge_error"]) < 1e-8
