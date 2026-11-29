#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Summarize executed cohorts without equating process success with accuracy."""
import argparse
import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NUMBER = r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    records = []
    groups = collections.defaultdict(list)
    for path in sorted(out.glob("*.json")):
        record = json.loads(path.read_text())
        if not isinstance(record, dict) or "case" not in record:
            continue
        content = (out / record["log"]).read_text(errors="replace")
        record["declared_unconverged"] = bool(re.search(r"converged[ =:]+false|NOT converged", content, re.I))
        record["classification"] = (
            "timeout: no accuracy conclusion" if record["status"] == "timeout" else
            "returned with unconverged diagnostics" if record["declared_unconverged"] else
            "returned: inspect numerical and model diagnostics" if record["status"] == "returned" else
            "electronic reference instability" if "REFERENCE STATE IS NOT A MINIMUM" in content else
            "applicability/model restriction" if "not implemented" in content or "requires" in content else
            "numerical/implementation issue requiring diagnosis")
        record["diagnostic_tail"] = content.splitlines()[-4:] if record["status"] != "returned" else []
        records.append(record)
        series, material = record["case"].rsplit("_", 1)
        groups[series].append((material, record))
    coverage = []
    for series, cases in sorted(groups.items()):
        successful = [name for name, r in cases if r["status"] == "returned" and not r["declared_unconverged"]]
        coverage.append({"series": series, "attempted_substances": [name for name, _ in cases],
                         "returned_without_unconverged_marker": successful,
                         "five_substances_attempted": len(cases) >= 5,
                         "five_substances_returned": len(successful) >= 5,
                         "note": "These counts do not certify numerical accuracy or experimental agreement."})
    refs = json.loads((ROOT / "docs/data/v0.4.8-experimental-references.json").read_text())
    experiment = []
    for name, ref in refs["molecules"].items():
        def read(prop):
            path = out / f"molecular_{prop}_{name}.log"
            return path.read_text(errors="replace") if path.exists() else ""
        geometry = out / "optimized" / (name + ".xyz")
        optimized = geometry.exists() and "converged=true" in geometry.read_text().splitlines()[1]
        alpha_match = re.search(r"isotropic polarizability = (" + NUMBER + ") a.u.", read("polarizability"))
        dipole_match = re.search(r"\|mu\| = .*?\((" + NUMBER + r") D\)", read("energy"))
        mode_lines = read("spectra").splitlines()
        modes = []
        rigid = []
        for line in mode_lines:
            match = re.match(r"\s*\d+\s+(" + NUMBER + r")\s+(" + NUMBER + r")\s+(" + NUMBER + r")\s+(" + NUMBER + r")", line)
            if match:
                values = list(map(float, match.groups()))
                (rigid if "rigid-body" in line else modes).append(values)
        calculated = sorted(m[0] for m in modes)
        harmonic_reference = ref["harmonic_cm1"]
        harmonic_error = [a-b for a,b in zip(calculated, harmonic_reference)] if harmonic_reference and len(calculated) == len(harmonic_reference) else None
        alpha = float(alpha_match.group(1)) * 0.529177210903**3 if alpha_match else None
        dipole = float(dipole_match.group(1)) if dipole_match else None
        experiment.append({"substance": name, "optimized_converged": optimized,
                           "harmonic_calculated_cm1": calculated,
                           "harmonic_reference_cm1": harmonic_reference,
                           "harmonic_error_cm1": harmonic_error,
                           "fundamental_reference_cm1": ref["fundamental_cm1"],
                           "polarizability_calculated_a3": alpha,
                           "polarizability_reference_a3": ref["isotropic_polarizability_a3"],
                           "polarizability_error_percent": 100*(alpha/ref["isotropic_polarizability_a3"]-1) if alpha is not None else None,
                           "dipole_calculated_debye": dipole, "dipole_reference_debye": ref["dipole_debye"],
                           "dipole_error_debye": dipole-ref["dipole_debye"] if dipole is not None else None,
                           "rigid_ir_raman_max": max((abs(v) for m in rigid for v in m[1:3]), default=None),
                           "source": ref["source"],
                           "interpretation": "Compare only a converged minimum. Independent Hessian and field-derivative checks assess implementation; residual experiment differences can include basis, Hamiltonian and averaging limits."})
    summary = {"release": "0.4.8", "cases": len(records), "process_status_counts": dict(collections.Counter(r["status"] for r in records)),
               "binary_hashes": sorted(set(r.get("binary_sha256", "unrecorded") for r in records)),
               "coverage": coverage, "experimental_comparisons": experiment, "case_diagnostics": records,
               "scope": "Raw execution is separate from numerical validation and experiment. Specialized absent models and undefined state derivatives are not claimed to be physical predictions."}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n")
    lines = ["gxtb-rs v0.4.8 calculation summary", "An exit code of 0 does not establish experimental accuracy. Unconverged, rejected, and timed-out cases are counted separately.", "",
             f"Cases executed: {len(records)}; statuses: {summary['process_status_counts']}", "", "Property groups: substances attempted / substances returned without an unconverged marker"]
    lines.extend(f"{r['series']}: {len(r['attempted_substances'])} / {len(r['returned_without_unconverged_marker'])}; {', '.join(r['returned_without_unconverged_marker'])}" for r in coverage)
    lines.extend(["", "Experimental comparison (optimized geometries, no corrections)"])
    for item in experiment:
        lines.extend([f"{item['substance']}: converged={item['optimized_converged']}",
                      f"  Harmonic frequencies cm^-1: calculated {item['harmonic_calculated_cm1']} / experimental {item['harmonic_reference_cm1']}",
                      f"  Isotropic polarizability angstrom^3: calculated {item['polarizability_calculated_a3']} / experimental {item['polarizability_reference_a3']}",
                      f"  Dipole D: calculated {item['dipole_calculated_debye']} / experimental {item['dipole_reference_debye']}",
                      f"  source: {item['source']}"])
    (out / "report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps({"cases":len(records), "statuses":summary["process_status_counts"],
                      "series":len(coverage), "under_five_returned":[r["series"] for r in coverage if not r["five_substances_returned"]]}, ensure_ascii=False))

if __name__ == "__main__":
    main()
