#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Per-set worst deviations of validation/oracle/official-v2.0.1/comparison.json (markdown)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / "validation" / "oracle" / "official-v2.0.1"
data = json.loads((OUT / "comparison.json").read_text())
terms = ["core_increment_eh", "dispersion_eh", "electronic_eh", "total_eh",
         "gradient_eh_per_bohr", "charges", "homo_lumo_gap_eh"]
print(f"gxtb-rs binary sha256 {data['gxtb_rs_sha256'][:16]}, compared {data['date']}\n")
print("| set | geometry | n | " + " | ".join(terms) + " |")
print("|---|---|---:|" + "---:|" * len(terms))
for cset in ("drug", "organometallic", "noncovalent"):
    for geometry in ("input", "optimized"):
        rows = [r for r in data["results"] if r["set"] == cset and geometry in r]
        cells = []
        for term in terms:
            values = [(r[geometry]["comparison"].get(term) or {}).get("max_abs_diff") for r in rows]
            values = [(v, r["id"]) for v, r in zip(values, rows) if v is not None]
            if values:
                worst = max(values)
                cells.append(f"{worst[0]:.1e} ({worst[1].split('_', 1)[1]})")
            else:
                cells.append("-")
        print(f"| {cset} | {geometry} | {len(rows)} | " + " | ".join(cells) + " |")
failed = [(r["id"], g, t) for r in data["results"] for g in ("input", "optimized") if g in r
          for t, c in r[g]["comparison"].items() if c and c.get("pass") is False]
print(f"\nbar failures: {failed or 'none'}")
print("bars:", data["bars"])
