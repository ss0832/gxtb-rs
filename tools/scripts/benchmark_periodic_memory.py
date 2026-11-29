#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Measure process peak RSS and numerical parity on five ionic k-point jobs.

RSS includes the allocator, SCF and integral buffers. Ratios describe these
specific jobs, not a universal scaling guarantee. /usr/bin/time supplies RSS.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from validate_properties import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = prepare(out)
    records = []
    binaries = {label: binary.resolve() for label, binary in
                [("before", args.before), ("after", args.after)]}
    for name in ["lif", "naf", "nacl", "kf", "kcl"]:
        row = {"substance": name}
        for label, binary in binaries.items():
            log = out / f"{name}_{label}.log"
            timing = out / f"{name}_{label}.time.txt"
            command = ["/usr/bin/time", "-v", "-o", str(timing), str(binary),
                       str(inputs / (name + ".xyz")), "--kpoints", "2", "2", "2",
                       "--dos", "--dos-points", "51", "--params", str(ROOT / "data/parameters")]
            with log.open("w") as stream:
                completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                           env={**os.environ, "RAYON_NUM_THREADS": "2"}, timeout=240)
            content = log.read_text()
            rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", timing.read_text())
            energies = re.findall(r"^total = ([-+\d.eE]+)", content, re.M)
            row[label] = {"exit_code": completed.returncode,
                          "peak_rss_kib": int(rss.group(1)) if rss else None,
                          "energy_eh": float(energies[-1]) if energies else None,
                          "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                          "command": command, "log": log.name}
            if completed.returncode:
                raise RuntimeError(f"{name} {label}: inspect {log}")
        before = (out / f"{name}_before.log").read_text()
        after = (out / f"{name}_after.log").read_text()
        # Ignore elapsed/profiler output only; retain all printed SCF and DOS values.
        clean = lambda value: "\n".join(line for line in value.splitlines()
                                          if not re.search(r"elapsed|wall time|profiler", line, re.I))
        row["all_scientific_output_identical"] = clean(before) == clean(after)
        row["energy_difference_eh"] = row["after"]["energy_eh"] - row["before"]["energy_eh"]
        row["peak_rss_reduction_percent"] = 100 * (
            1 - row["after"]["peak_rss_kib"] / row["before"]["peak_rss_kib"])
        records.append(row)
        (out / "memory-comparison.json").write_text(json.dumps(records, indent=2) + "\n")
        print(json.dumps(row), flush=True)
        assert abs(row["energy_difference_eh"]) < 1.0e-9
        assert row["all_scientific_output_identical"], f"{name}: inspect complete outputs"


if __name__ == "__main__":
    main()
