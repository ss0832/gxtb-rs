#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Run paired performance probes and compare every numeric output entry."""

from __future__ import annotations

import argparse
import csv
import filecmp
import math
import os
import subprocess
import sys
from array import array
from pathlib import Path


def read_values(path: Path) -> array[float]:
    values = array("d")
    if values.itemsize != 8:
        raise RuntimeError("the comparison requires an eight-byte double")
    with path.open("rb") as stream:
        values.frombytes(stream.read())
    if sys.byteorder == "big":
        values.byteswap()
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("parameters", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--case",
        nargs=5,
        metavar=("STAGE", "FIXTURE", "GROUPS", "BOUNDARY", "REPLICAS"),
        action="append",
        required=True,
    )
    parser.add_argument("--cpu", required=True, help="fixed taskset CPU list")
    parser.add_argument("--workers", type=int, default=1, help="Rayon workers")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--timeout", type=int, default=300, help="limit per subprocess in seconds"
    )
    parser.add_argument(
        "--profile", action="store_true", help="collect stage timings in a separate run"
    )
    args = parser.parse_args()
    if min(args.repeats, args.timeout, args.workers) < 1:
        parser.error("--repeats, --timeout, and --workers must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    samples = output / "samples.tsv"
    comparisons = output / "comparisons.tsv"
    settings = dict(
        os.environ,
        RAYON_NUM_THREADS=str(args.workers),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        RUST_GXTB_PROFILE=str(int(args.profile)),
    )
    binaries = {
        "before": args.before.resolve(strict=True),
        "after": args.after.resolve(strict=True),
    }
    parameters = args.parameters.resolve(strict=True)
    with (output / "settings.tsv").open("w", newline="") as settings_file:
        metadata = csv.writer(settings_file, delimiter="\t", lineterminator="\n")
        metadata.writerows(
            (
                ("cpu_list", args.cpu),
                ("workers", args.workers),
                ("timeout_seconds", args.timeout),
                ("profile_enabled", args.profile),
                ("parameters", parameters),
                *binaries.items(),
            )
        )
    all_complete = True
    with (
        samples.open("w", newline="") as sample_file,
        comparisons.open("w", newline="") as pair_file,
    ):
        summary = csv.writer(sample_file, delimiter="\t", lineterminator="\n")
        pairs = csv.writer(pair_file, delimiter="\t", lineterminator="\n")
        summary.writerow(
            (
                "case",
                "repeat",
                "version",
                "exit",
                "wall_seconds",
                "rss_kib",
                "build_seconds",
                "compute_seconds",
                "export_seconds",
                "entries",
                "converged",
                "scf_cycles",
                "residual_1",
                "residual_2",
                "provenance",
            )
        )
        pairs.writerow(
            (
                "case",
                "repeat",
                "entries",
                "bitwise_equal",
                "max_abs_error",
                "relative_to_max_abs_reference",
                "worst_flat_index",
                "provenance_equal",
                "text_equal",
                "gradient_run_energy_abs_error_eh",
            )
        )
        for index, case in enumerate(args.case):
            stage, fixture, groups, boundary, replicas = case
            label = "_".join(case)
            for repeat in range(args.repeats):
                outputs: dict[str, tuple[Path, list[str]]] = {}
                order = ("before", "after") if repeat % 2 == 0 else ("after", "before")
                for side in order:
                    prefix = output / f"{index:02d}-{repeat:02d}-{side}"
                    timing = prefix.with_suffix(".time")
                    command = [
                        "timeout",
                        "--kill-after=5",
                        str(args.timeout),
                        "/usr/bin/time",
                        "-o",
                        str(timing),
                        "-f",
                        "%e\t%M",
                        "taskset",
                        "-c",
                        args.cpu,
                        str(binaries[side]),
                        stage,
                        fixture,
                        groups,
                        boundary,
                        replicas,
                        str(parameters),
                        str(prefix),
                    ]
                    log = prefix.with_suffix(".log")
                    with log.open("w") as stream:
                        result = subprocess.run(
                            command,
                            env=settings,
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                            check=False,
                        )
                    timing_rows = (
                        timing.read_text().splitlines() if timing.exists() else []
                    )
                    time_fields = (
                        timing_rows[-1].split("\t") if timing_rows else ["", ""]
                    )
                    notes = [
                        row.split("\t")
                        for row in log.read_text().splitlines()
                        if row.startswith("sample\t")
                    ]
                    fields = notes[0][6:] if len(notes) == 1 else []
                    summary.writerow(
                        (
                            label,
                            repeat,
                            side,
                            result.returncode,
                            *time_fields,
                            *(fields or [""] * 9),
                        )
                    )
                    sample_file.flush()
                    if (
                        result.returncode == 0
                        and len(fields) == 9
                        and fields[4] == "true"
                    ):
                        outputs[side] = prefix.with_suffix(".f64"), fields
                if len(outputs) < 2:
                    all_complete = False
                    continue
                left_path, left_fields = outputs["before"]
                right_path, right_fields = outputs["after"]
                left, right = read_values(left_path), read_values(right_path)
                if not (
                    len(left)
                    == len(right)
                    == int(left_fields[3])
                    == int(right_fields[3])
                ):
                    raise ValueError(f"{label}: mismatched numeric output shapes")
                scale = 0.0
                worst = 0.0
                energy_error = None
                worst_index = None
                for flat, (reference, candidate) in enumerate(zip(left, right)):
                    if not (math.isfinite(reference) and math.isfinite(candidate)):
                        raise ValueError(
                            f"{label}: nonfinite output at flat index {flat}"
                        )
                    error = abs(candidate - reference)
                    # The first entry of an energy + gradient run is in hartree.
                    # Force differences and their scale use hartree/bohr.
                    if flat == 0 and stage == "gradient":
                        energy_error = f"{error:.17e}"
                        continue
                    scale = max(scale, abs(reference))
                    if error > worst:
                        worst, worst_index = error, flat
                relative = worst / scale if scale else None
                same_text = None
                if stage in {"fc3", "fc4"}:
                    same_text = filecmp.cmp(
                        left_path.with_suffix(".txt"),
                        right_path.with_suffix(".txt"),
                        shallow=False,
                    )
                pairs.writerow(
                    (
                        label,
                        repeat,
                        len(left),
                        filecmp.cmp(left_path, right_path, shallow=False),
                        f"{worst:.17e}",
                        relative,
                        worst_index,
                        left_fields[-1] == right_fields[-1],
                        same_text,
                        energy_error,
                    )
                )
                pair_file.flush()
    return 0 if all_complete else 1


if __name__ == "__main__":
    sys.exit(main())
