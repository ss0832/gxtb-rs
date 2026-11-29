#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Official g-xTB single points on the DELIBERATELY DISTORTED structures of
validation/oracle/ (tier A: every element with its bonds scaled by +-10..25 %;
B: distorted familiar molecules; C: ions and radicals; D: intermolecular pairs).

No optimization: these geometries exist to test the method away from
equilibrium. For every row the official program's energy terms, gradient,
charges, dipole and gap go to validation/oracle/official-v2.0.1/distorted/<id>.json,
and the total energy with its provenance fills the reference_* columns of
validation/oracle/energies.csv (the columns tests/oracle_energies.rs reads).
A row the official program cannot run keeps an empty reference, and its JSON
says why.

Usage (WSL, the miniconda python):  python oracle_distorted.py [--jobs N]
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import oracle160 as o

ROOT = o.ROOT
CSV = ROOT / "validation" / "oracle" / "energies.csv"
OUT = o.OUT / "distorted"


def rows():
    text = CSV.read_text()
    comments = [line for line in text.splitlines() if line.startswith("#")]
    body = [line for line in text.splitlines() if line and not line.startswith("#")]
    reader = csv.DictReader(io.StringIO("\n".join(body)))
    return comments, reader.fieldnames, list(reader)


def run_row(row, binary_sha, date):
    xyz = ROOT / "validation" / "oracle" / row["file"]
    charge = int(row["charge"])
    uhf = int(row["multiplicity"]) - 1
    accuracy = "0.001"
    command, text, seconds = o.run_official(o.WORK / "distorted" / row["id"], xyz, charge, uhf,
                                            ["--grad", "--acc", accuracy])
    parsed = o.parse_official(o.WORK / "distorted" / row["id"], xyz.stem, text)
    if parsed.get("total_eh") is None or not parsed.get("normal_termination"):
        # The tight SCF (density 2e-8) did not converge in the reference's 250
        # cycles; its default accuracy (density 2e-5) is recorded as such.
        accuracy = "default"
        command, text, seconds = o.run_official(o.WORK / "distorted" / row["id"], xyz, charge, uhf,
                                                ["--grad"])
        parsed = o.parse_official(o.WORK / "distorted" / row["id"], xyz.stem, text)
    parsed["official_accuracy"] = accuracy
    record = {
        "id": row["id"], "set": "distorted", "tier": row["tier"], "formula": row["formula"],
        "charge": charge, "uhf": uhf, "note": row["note"],
        "source": "validation/oracle/" + row["file"] + " (validation/oracle/scripts/make_oracle_structures.py)",
        "program": {"name": "xtb 6.7.1 (26dd68d) with --gxtb: g-xTB v2.0.1 (preliminary)",
                    "binary_sha256": binary_sha, "date": date},
        "input": {"geometry": o.geometry(o.read_xyz(xyz)), "command": " ".join(command[1:]),
                  "seconds": round(seconds, 2)} | parsed,
    }
    if parsed.get("total_eh") is None or not parsed.get("normal_termination"):
        record["failure"] = [line for line in text.splitlines() if "error" in line.lower()
                             or "abnormal" in line.lower()][-5:]
    (OUT / f"{row['id']}.json").write_text(json.dumps(record, indent=1) + "\n")
    return row["id"], record, " ".join(command[1:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    comments, fields, table = rows()
    binary_sha = hashlib.sha256(o.XTB.read_bytes()).hexdigest()
    date = datetime.date.today().isoformat()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = {rid: (record, command) for rid, record, command in
                   pool.map(lambda r: run_row(r, binary_sha, date), table)}
    filled = failed = 0
    for row in table:
        record, command = results[row["id"]]
        total = record["input"].get("total_eh")
        if total is not None and record["input"].get("normal_termination"):
            row["reference_energy_eh"] = f"{total:.12f}"
            row["reference_program"] = "xtb 6.7.1 (26dd68d) --gxtb (grimme-lab/g-xtb release)"
            row["reference_version"] = f"g-xTB v2.0.1 (preliminary); binary sha256 {binary_sha[:16]}"
            row["reference_command"] = "xtb " + command
            row["reference_date"] = date
            filled += 1
        else:
            failed += 1
            print(f"{row['id']}: NO REFERENCE ({record.get('failure')})")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    CSV.write_text("\n".join(comments) + "\n" + out.getvalue())
    print(json.dumps({"rows": len(table), "filled": filled, "no_reference": failed}))


if __name__ == "__main__":
    main()
