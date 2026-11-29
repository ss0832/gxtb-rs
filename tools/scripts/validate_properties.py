#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Run reproducible five-substance property cohorts and retain all raw output.

Exit status alone does not establish that a property was calculated. The JSON
ledger records refusals, timeouts and warnings separately for later assessment.
No experimental reference is used to alter model parameters.
"""
import argparse
import concurrent.futures
import json
import hashlib
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
MOLECULES = {
    "h2o": "3\nwater\nO 0 0 0\nH 0.758602 0 0.504284\nH -0.758602 0 0.504284\n",
    "ch4": "5\nmethane\nC 0 0 0\nH 0.6291 0.6291 0.6291\nH -0.6291 -0.6291 0.6291\nH -0.6291 0.6291 -0.6291\nH 0.6291 -0.6291 -0.6291\n",
    "n2": "2\nnitrogen\nN 0 0 0\nN 0 0 1.0977\n",
    "co": "2\ncarbon monoxide\nC 0 0 0\nO 0 0 1.128\n",
    "hf": "2\nhydrogen fluoride\nH 0 0 0\nF 0 0 0.917\n",
    "nh3": "4\nammonia\nN 0 0 0\nH 0.9377 0 -0.3816\nH -0.46885 0.81206 -0.3816\nH -0.46885 -0.81206 -0.3816\n",
    "h2": "2\nhydrogen\nH 0 0 0\nH 0 0 0.7414\n",
    "co2": "3\ncarbon dioxide\nO 0 0 -1.162\nC 0 0 0\nO 0 0 1.162\n",
    "h2co": "4\nformaldehyde\nC 0 0 0\nO 0 0 1.21\nH 0 0.94 -0.54\nH 0 -0.94 -0.54\n",
    "c2h4": "6\nethylene\nC 0 0 0.67\nC 0 0 -0.67\nH 0 0.94 1.24\nH 0 -0.94 1.24\nH 0 0.94 -1.24\nH 0 -0.94 -1.24\n",
}
RADICALS = {
    "h": ("1\nhydrogen atom\nH 0 0 0\n", 2),
    "ch3": ("4\nmethyl radical\nC 0 0 0\nH 1.079 0 0\nH -0.5395 0.9345 0\nH -0.5395 -0.9345 0\n", 2),
    "nh": ("2\nNH triplet\nN 0 0 0\nH 0 0 1.032\n", 3),
    "o2": ("2\noxygen triplet\nO 0 0 0\nO 0 0 1.208\n", 3),
    "no": ("2\nnitric oxide\nN 0 0 0\nO 0 0 1.151\n", 2),
    "oh": ("2\nhydroxyl radical\nO 0 0 0\nH 0 0 0.970\n", 2),
}
for name, a, b, length in [("sh", "S", "H", 1.344), ("clo", "Cl", "O", 1.566), ("bro", "Br", "O", 1.720)]:
    RADICALS[name] = (f"2\npi radical\n{a} 0 0 0\n{b} 0 0 {length}\n", 2)
CRYSTALS = {"lih": ("Li", "H", 4.083), "lif": ("Li", "F", 4.027),
            "naf": ("Na", "F", 4.635), "nacl": ("Na", "Cl", 5.640),
            "mgo": ("Mg", "O", 4.212), "kf": ("K", "F", 5.347), "kcl": ("K", "Cl", 6.291)}

def prepare(out):
    inputs = out / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    (inputs / "probe_zeta.tsv").write_text(
        "# provenance: supplied 0.001 Eh diagnostic coupling; not an experimental fit\n"
        + "".join(f"{z} {l} 0.001\n" for z in [1, 6, 7, 8, 16, 17, 35] for l in [1, 2, 3]))
    for name, xyz in MOLECULES.items():
        (inputs / (name + ".xyz")).write_text(xyz)
        lines = xyz.splitlines()
        box = 'Lattice="12 0 0 0 12 0 0 0 12" pbc="T T T"'
        lines[1] = box
        # A deliberately stretched bond supplies a nonzero relaxation force.
        atom = lines[3].split()
        atom[3] = str(float(atom[3]) + 0.12)
        lines[3] = " ".join(atom)
        (inputs / (name + "_box.xyz")).write_text("\n".join(lines) + "\n")
    for name, (xyz, _) in RADICALS.items():
        (inputs / (name + ".xyz")).write_text(xyz)
    for name, (a, b, length) in CRYSTALS.items():
        for variant, scale, shift in [("", 1, 0), ("_dist", 1.03, 0.04),
                                      ("_compressed", 0.97, 0)]:
            h = length * scale / 2
            xyz = (f'2\nLattice="0 {h} {h} {h} 0 {h} {h} {h} 0" pbc="T T T"\n'
                   f'{a} {shift} 0 0\n{b} {h} {h} {h}\n')
            (inputs / (name + variant + ".xyz")).write_text(xyz)
    return inputs

def jobs_for(group, out, inputs):
    closed = ["h2o", "ch4", "n2", "co", "hf", "h2", "nh3"]
    specs = {
        "molecular": {
            "energy": [], "hessian": ["--hessian"],
            "spectra": ["--ir", "--raman"], "polarizability": ["--polarizability"],
            "excitations": ["--td", "3", "--td-ecd"],
            "dynamic": ["--alpha-omega", "0.05"],
            "beta": ["--beta"], "gamma": ["--gamma"],
            "magnetizability": ["--magnetizability"], "nmr": ["--nmr-shielding"],
            "j": ["--j-couplings"], "stability": ["--stab"],
            "spin": ["--spin-susceptibility"], "solvation": ["--alpb", "water"],
            "cpcmx": ["--cpcmx", "water"], "efield": ["--efield", "0,0,0.001"],
            "multipoles": ["--multipole-rank", "4"],
            "multipole-gradient": ["--multipole-gradient", "1"],
            "vcd": ["--vcd"], "optical-activity": ["--optical-activity", "0.05"],
            "hypermagnetizability": ["--hypermagnetizability"],
            "cotton-mouton": ["--cotton-mouton"], "dc": ["--dc"],
            "roa": ["--roa", "0.05"], "hyper-raman": ["--hyper-raman"],
            "dynamic-beta": ["--beta", "--beta-process", "shg", "--beta-omega", "0.05"],
            "td-gradient": ["--td", "1", "--td-state", "1"],
            "td-hessian": ["--td", "1", "--td-hessian", "1"],
            "mrsf": ["--mrsf", "1"],
            "spin-couplings": ["--spin-couplings"],
            "orbitals": ["--orbitals"],
            "bfield": ["--bfield", "0,0,0.01"],
            "anharmonic-intensities": ["--anharm-intensities"],
        },
        "radicals": {"hyperfine": ["--hyperfine"], "g-tensor": ["--g-tensor", "--soc-zeta", str(inputs / "probe_zeta.tsv")],
                     "spin": ["--spin-susceptibility"], "magnetizability": ["--magnetizability"],
                     "roks": ["--roks"], "roks-hessian": ["--roks", "--roks-hessian"], "stability": ["--stab"],
                     "spin-orbit": ["--spin-orbit", "--soc-zeta", str(inputs / "probe_zeta.tsv")],
                     "magnetoelectric": ["--magnetoelectric", "--soc-zeta", str(inputs / "probe_zeta.tsv")],
                     "mcd": ["--mcd", "--td", "3"],
                     "moke": ["--moke", "0.05", "--soc-zeta", str(inputs / "probe_zeta.tsv")],
                     "spinor-alpha": ["--spinor-alpha", "0.05", "--soc-zeta", str(inputs / "probe_zeta.tsv")]},
        "periodic": {"energy": [], "stress": ["--stress"], "elastic": ["--elastic"],
                     "phonons": ["--phonons", "1", "1", "1"],
                     "dielectric": ["--dielectric-tensor", "1", "1", "1"],
                     "born-model": ["--born-charges", "1", "1", "1"],
                     "born-dfpt": ["--born-charges", "1", "1", "1", "--born-charges-source", "dfpt"],
                     "periodic-beta": ["--periodic-beta", "1", "1", "1"],
                     "moduli": ["--elastic-moduli"], "christoffel": ["--christoffel"],
                     "eos": ["--eos"]},
        "anharmonic": {"anharm": ["--anharm", "--anharm-route", "mode-differenced"],
                       "cubic-along": ["--cubic-along", "1,1,1"],
                       "quartic-along": ["--quartic-along", "1,1,1,1"]},
    }
    if group == "periodic-extra":
        specs[group] = {
            "bands": ["--kpoints", "2", "2", "2", "--bands", "G:0.5,0,0:G", "--bands-points", "3"],
            "dos": ["--kpoints", "2", "2", "2", "--dos", "--dos-points", "51"],
            "transport": ["--transport", "2", "2", "2", "--transport-mesh", "2", "--transport-temperature", "300"],
            "berry": ["--berry-polarization", "3", "3", "3"],
            "phonon-thermo": ["--phonon-thermo", "1", "1", "1", "--phonon-thermo-exclude-imaginary"],
            "gruneisen": ["--gruneisen", "1", "1", "1", "--gruneisen-bulk-modulus", "30"],
            "toec": ["--toec", "--toec-route", "stress-differences"],
        }
    if group == "periodic-higher":
        specs[group] = {
            "periodic-raman": ["--periodic-raman", "1", "1", "1"],
            "dielectric-q": ["--dielectric-q", "2", "2", "2", "--dielectric-q-point", "0.5,0,0"],
            "piezo": ["--piezo", "3", "3", "3", "--piezo-columns", "xx"],
            "piezo-higher": ["--piezo-higher", "3", "3", "3", "--piezo-higher-columns", "xx", "--piezo-higher-directions", "xx"],
            "electrostriction": ["--electrostriction", "1", "1", "1", "--electrostriction-columns", "xx"],
            "crystal-ir": ["--crystal-ir", "1", "1", "1", "--crystal-ir-epsilon", "2.0", "--crystal-ir-damping", "10"],
            "static-dielectric": ["--static-dielectric", "1", "1", "1", "--static-dielectric-epsilon", "2.0"],
            "effective-mass": ["--effective-mass", "2", "2", "2"],
            "wannier": ["--wannier-flow", "2", "2", "2", "--wannier-flow-loop", "3", "--wannier-flow-points", "3"],
            "berry-dipole": ["--berry-dipole", "2", "2", "2", "--berry-dipole-temperature", "300", "--berry-dipole-mesh", "7"],
        }
    if group in specs:
        cohort = list(CRYSTALS) if group.startswith("periodic") else list(RADICALS) if group == "radicals" else closed
        if group in ("periodic-extra", "periodic-higher"):
            cohort = ["lif", "naf", "nacl", "kf", "kcl"]
        for prop, flags in specs[group].items():
            for name in cohort:
                xyz = inputs / (name + ".xyz")
                opt = out / "optimized" / (name + ".xyz")
                if group in ("molecular", "anharmonic") and opt.exists():
                    xyz = opt
                extra = ["--multiplicity", str(RADICALS[name][1])] if group == "radicals" else []
                if group == "anharmonic" and prop in ("cubic-along", "quartic-along"):
                    mode = "1"
                    flags = [flags[0], ",".join([mode] * (3 if prop == "cubic-along" else 4))]
                yield f"{group}_{prop}_{name}", [str(xyz), *flags, *extra]
    elif group in ("optimize", "pbc-fixed", "pbc-box", "cell-opt"):
        dest = out / "optimized"
        dest.mkdir(exist_ok=True)
        cohort = closed if group in ("optimize", "pbc-box") else list(CRYSTALS)
        for name in cohort:
            suffix = "" if group == "optimize" else "_box" if group == "pbc-box" else "_dist"
            stem = name if group == "optimize" else name + "_" + group
            yield f"{group}_{name}", [str(inputs / (name + suffix + ".xyz")),
                                     "--cell-opt" if group == "cell-opt" else "--opt",
                                     "--opt-output", str(dest / (stem + ".xyz")),
                                     "--opt-traj", str(dest / (stem + ".traj.xyz"))]
    else:
        raise ValueError(group)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--filter", default="")
    args = parser.parse_args()
    binary_bytes = args.binary.read_bytes()
    binary_hash = hashlib.sha256(binary_bytes).hexdigest()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Pin the executable for the whole cohort: a concurrent build must not
    # change later subprocesses after their binary identity was recorded.
    snapshot = out / "bin" / ("gxtb-rs-" + binary_hash)
    snapshot.parent.mkdir(exist_ok=True)
    if not snapshot.exists():
        snapshot.write_bytes(binary_bytes)
        snapshot.chmod(0o755)
    inputs = prepare(out)
    jobs = [(n, a) for n, a in jobs_for(args.group, out, inputs) if args.filter in n]
    def run(job):
        name, flags = job
        log = out / (name + ".log")
        record_path = out / (name + ".json")
        command = [str(snapshot), *flags, "--params", str(ROOT / "data/parameters")]
        if record_path.exists():
            prior = json.loads(record_path.read_text())
            if prior.get("binary_sha256") == binary_hash and prior.get("command") == command:
                return prior
        started = time.monotonic()
        env = dict(os.environ, RAYON_NUM_THREADS="2")
        with log.open("w") as stream:
            try:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                        timeout=args.timeout, env=env, cwd=ROOT)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 124
        content = log.read_text(errors="replace")
        record = {"case": name, "command": command, "exit_code": code,
                  "binary_sha256": binary_hash,
                  "elapsed_seconds": round(time.monotonic() - started, 3),
                  "status": "timeout" if code == 124 else "returned" if code == 0 else "refused_or_failed",
                  "warnings": [line for line in content.splitlines() if "WARNING" in line],
                  "log": log.name}
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        print(f'{name}: {record["status"]} ({record["elapsed_seconds"]} s)', flush=True)
        return record
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        records = list(executor.map(run, jobs))
    (out / (args.group + "_ledger.json")).write_text(json.dumps(records, indent=2) + "\n")

if __name__ == "__main__":
    main()
