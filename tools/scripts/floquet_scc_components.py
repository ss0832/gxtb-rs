# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
# See docs/floquet-validation.md for the literature and the independent comparison protocols.
"""Recover all independent SCC Floquet optical components from the deposited polarization scan."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np


def analyze(raw: Path, reference: Path, output: Path) -> list[dict[str, float | str]]:
    with raw.open(newline="") as source:
        rows = list(csv.DictReader(source))
    water = json.loads(reference.read_text())
    fields = sorted({float(row["field"]) for row in rows}, reverse=True)
    if len(fields) != 4 or not np.allclose(np.array(fields[:-1]) / fields[1:], 2):
        raise ValueError("the optical audit requires four successive halved fields")
    by_key = {
        (
            r["kernel"],
            int(r["ray"]),
            float(r["field"]),
            int(r["order"]),
            int(r["axis"]),
        ): r
        for r in rows
    }
    if len(by_key) != 2 * 13 * 4 * 3 * 3 or len(by_key) != len(rows):
        raise ValueError(
            "expected one raw result per kernel, ray, field, order and output"
        )
    data = []
    for kernel in ["full_complex", "real_symmetric"]:
        rays = np.array(
            [
                [
                    float(by_key[kernel, r, fields[0], 1, 0][v])
                    for v in ("px", "py", "pz")
                ]
                for r in range(13)
            ]
        )
        for k in range(1, 4):
            combinations = list(itertools.combinations_with_replacement(range(3), k))
            multiplicity = np.array(
                [
                    math.factorial(k)
                    / math.prod(math.factorial(ix.count(j)) for j in range(3))
                    for ix in combinations
                ]
            )
            design = np.column_stack(
                [
                    np.prod(rays[:, ix], axis=1) * m
                    for ix, m in zip(combinations, multiplicity)
                ]
            )
            if np.linalg.matrix_rank(design) != len(combinations):
                raise ValueError("rank-deficient angular scan")
            factorial = [2, 8, 48][k - 1]
            target_key = {
                1: "screened_alpha",
                2: "screened_beta_shg",
                3: "screened_gamma_thg",
            }[k]
            for axis in range(3):
                finite = (
                    np.array(
                        [
                            np.linalg.lstsq(
                                design,
                                [
                                    float(by_key[kernel, r, f, k, axis]["normalized"])
                                    for r in range(13)
                                ],
                                rcond=None,
                            )[0]
                            for f in fields
                        ]
                    )
                    * factorial
                )
                oracle = (
                    np.linalg.lstsq(
                        design,
                        [
                            float(by_key[kernel, r, fields[0], k, axis]["oracle"])
                            for r in range(13)
                        ],
                        rcond=None,
                    )[0]
                    * factorial
                )
                rich = (4 * finite[-1] - finite[-2]) / 3
                for col, ix in enumerate(combinations):
                    casida = float(np.asarray(water[target_key])[(axis, *ix)])
                    err = np.maximum(abs(finite[:, col] - oracle[col]), 1e-30)
                    y = np.log(err)
                    slope, intercept = np.polyfit(np.log(fields), y, 1)
                    r2 = 1 - np.sum(
                        (y - intercept - slope * np.log(fields)) ** 2
                    ) / max(np.sum((y - y.mean()) ** 2), 1e-30)
                    data.append(
                        {
                            "kernel": kernel,
                            "order": k,
                            "output": "xyz"[axis],
                            "inputs": "".join("xyz"[j] for j in ix),
                            **{f"A={f}": v for f, v in zip(fields, finite[:, col])},
                            "richardson": rich[col],
                            "liouville": oracle[col],
                            "error": rich[col] - oracle[col],
                            "traditional_td": casida,
                            "td_difference": rich[col] - casida,
                            "order_fit": slope,
                            "r2": r2,
                            "prefactor": np.exp(intercept),
                        }
                    )
    with output.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = analyze(args.raw, args.reference, args.output)
    for kernel, k in itertools.product(("full_complex", "real_symmetric"), (1, 2, 3)):
        rows = [r for r in data if r["kernel"] == kernel and r["order"] == k]
        print(
            kernel,
            k,
            len(rows),
            max(abs(float(r["error"])) for r in rows),
            max(abs(float(r["td_difference"])) for r in rows),
        )


if __name__ == "__main__":
    main()
