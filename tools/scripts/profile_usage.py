#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Isolate usage calls; retain timing, Linux peak RSS, output and failures.

Run with the Python environment of the wheel under test. No third-party
monitoring dependency. A timeout is a recorded failure, never a passing case.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
CALLS = {
    "phonons": "gxtb_native.phonons(nacl_z, nacl, nacl_cell, replication=(2,2,2))",
    "band": 'gxtb_native.phonon_band(nacl_z, nacl, nacl_cell, "0,0,0:0.5,0,0.5", replication=(2,2,2))',
    "thermo": "gxtb_native.phonon_thermodynamics(nacl_z, nacl, nacl_cell, replication=(2,2,2), temperatures=[100.,298.15])",
    "gruneisen": "gxtb_native.gruneisen(nacl_z, nacl, nacl_cell, replication=(2,2,2))",
    "dielectric": "gxtb_native.static_dielectric(nacl_z, nacl, nacl_cell, 2.3, replication=(2,2,2))",
    "elastic": "gxtb_native.elastic_moduli(nacl16_z, nacl16, nacl16_cell)",
    "eos": "gxtb_native.equation_of_state(nacl16_z, nacl16, nacl16_cell, scales=np.linspace(.93,1.01,9))",
    "relax": "gxtb_native.optimize_periodic(nacl16_z, nacl16, nacl16_cell, relax_cell=True)",
}

# The same geometry and SCF defaults are used for energy and gradient runs.
# Water clusters provide a size series without changing charge or spin.
for size in (1, 2, 4):
    for gradient in (False, True):
        kind = "gradient" if gradient else "energy"
        CALLS[f"water{size}_{kind}"] = (
            f"gxtb_native.single_point(np.tile(water_z,{size}), "
            f"np.vstack([water+np.array([7.0*i,0.,0.]) for i in range({size})]), "
            f"gradient={gradient})"
        )
for gradient in (False, True):
    kind = "gradient" if gradient else "energy"
    CALLS[f"oh_{kind}"] = (
        "gxtb_native.single_point(np.array([8,1]), np.array([[0.,0.,0.],[0.,0.,1.83]]), "
        f"uhf=1, gradient={gradient})"
    )
    for size, names in [(2, "nacl_z,nacl,nacl_cell"), (16, "nacl16_z,nacl16,nacl16_cell")]:
        CALLS[f"nacl{size}_{kind}"] = f"gxtb_native.periodic_single_point({names}, forces={gradient})"


def child(case):
    setup = re.findall(r"^```python\n(.*?)^```", (ROOT / "docs/guide.md").read_text(), re.M | re.S)[0]
    scope = {}
    exec(compile(setup, "usage.md:setup", "exec"), scope)
    print("native_module:", scope["gxtb_native"].__file__, flush=True)
    extension = pathlib.Path(scope["gxtb_native"].gxtb_rs.__file__)
    print("extension_sha256:", hashlib.sha256(extension.read_bytes()).hexdigest(), flush=True)
    if hasattr(scope["gxtb_native"].gxtb_rs, "_profile_reset"):
        scope["gxtb_native"].gxtb_rs._profile_reset()
    start = time.perf_counter()
    result = eval(CALLS[case], scope)
    print("call_seconds:", time.perf_counter() - start, flush=True)
    if hasattr(scope["gxtb_native"].gxtb_rs, "_profile_snapshot"):
        print("profile:", json.dumps(scope["gxtb_native"].gxtb_rs._profile_snapshot()), flush=True)
    for key in ("energy", "gradient", "forces", "iterations", "scf_iterations", "converged", "warnings", "messages", "stable", "frequencies_cm", "epsilon_static", "birch_murnaghan"):
        if key in result:
            print(key, result[key], flush=True)
    if sys.platform.startswith("linux"):
        import resource
        print("child_peak_rss_kib:", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", default=list(CALLS))
    parser.add_argument("--output", type=pathlib.Path, default=ROOT / ".scratch/profile-usage")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--child", choices=CALLS)
    args = parser.parse_args()
    if args.child:
        child(args.child)
        return
    if args.threads < 1 or args.timeout <= 0:
        parser.error("threads and timeout must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RAYON_NUM_THREADS=str(args.threads), RUST_GXTB_PROFILE="1", DIAG_HESSIAN_TIMING="1")
    for case in args.cases:
        if case not in CALLS:
            parser.error(f"unknown case {case}")
        start = time.perf_counter()
        peak_kib = 0
        timed_out = False
        with (args.output / f"{case}.log").open("w") as log:
            proc = subprocess.Popen([sys.executable, __file__, "--child", case], stdout=log, stderr=subprocess.STDOUT, env=env)
            while proc.poll() is None:
                status = pathlib.Path(f"/proc/{proc.pid}/status")
                try:
                    text = status.read_text()
                    match = re.search(r"^VmHWM:\s+(\d+)", text, re.M)
                    if match:
                        peak_kib = max(peak_kib, int(match[1]))
                except (FileNotFoundError, ProcessLookupError):
                    pass
                if time.perf_counter() - start >= args.timeout:
                    timed_out = True
                    proc.kill()
                    break
                time.sleep(.05)
            proc.wait()
        # Some DIAG_* developer switches intentionally exit(0) before SCF.
        # Successful process exit alone is therefore not a completed call.
        captured = (args.output / f"{case}.log").read_text()
        completed = proc.returncode == 0 and re.search(r"^call_seconds:", captured, re.M) is not None
        child_peak = re.search(r"^child_peak_rss_kib:\s+(\d+)", captured, re.M)
        if child_peak:
            peak_kib = max(peak_kib, int(child_peak[1]))
        row = dict(case=case, seconds=time.perf_counter()-start, peak_rss_kib=peak_kib or None,
                   exit_code=proc.returncode, completed=completed, timed_out=timed_out, threads=args.threads,
                   python=sys.executable, pythonpath=env.get("PYTHONPATH"), command=CALLS[case])
        with (args.output / "results.jsonl").open("a") as out:
            out.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
