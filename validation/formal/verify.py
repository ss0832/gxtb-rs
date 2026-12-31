#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Check the machine-verified properties of the gxtb-rs sources.

    python3 validation/formal/verify.py                 all claims and faults
    python3 validation/formal/verify.py --only torus    claims whose name contains "torus"
    python3 validation/formal/verify.py --list          names and statements
    python3 validation/formal/verify.py --write         also refresh results.md and proved-sources.txt
    python3 validation/formal/verify.py --compare       run the pasted functions with rustc as well

Needs Python 3.9 or later and the packages in requirements.txt. The library
and its users never need them.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import z3

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gxtb_formal import record
from gxtb_formal.claims import REGISTRY
from gxtb_formal.differential import compare
from gxtb_formal.harness import run_claim, run_fault
from gxtb_formal.rustsrc import Tree


def job(root, key, fault, timeout, seed=0):
    for name in ("smt.random_seed", "sat.random_seed", "nlsat.seed"):
        z3.set_param(name, seed)
    tree = Tree(root)
    return run_claim(key, tree, timeout) if fault is None else run_fault(key, fault, tree, timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(HERE.parent.parent), help="repository to read")
    parser.add_argument("--only", default="", help="part of a claim name")
    parser.add_argument("--jobs", type=int, default=None, help="parallel processes")
    parser.add_argument("--timeout", type=int, default=120, help="seconds per solver question")
    parser.add_argument("--seed", type=int, default=0, help="random seed of the solver")
    parser.add_argument("--no-faults", action="store_true", help="skip the deliberate faults")
    parser.add_argument("--list", action="store_true", help="print the claims and stop")
    parser.add_argument("--write", action="store_true", help="refresh results.md and proved-sources.txt")
    parser.add_argument("--compare", action="store_true",
                        help="only compare the evaluator with rustc on the recorded functions")
    options = parser.parse_args()
    if options.compare:
        different, functions, calls, skipped = compare(Tree(options.root), HERE)
        print("\n".join(different))
        print(f"{functions} functions, {calls} calls, {len(different)} differences; "
              f"{len(skipped)} functions with other argument types are not compared")
        return 1 if different else 0

    chosen = [item for item in REGISTRY if options.only in item.key]
    if options.list:
        for item in chosen:
            print(f"{item.key} [{item.domain}]\n    {item.statement}")
        return 0
    if not chosen:
        print(f"no claim matches {options.only!r}")
        return 2
    if options.write and (options.only or options.no_faults):
        print("--write needs a complete run")
        return 2

    work = [(item.key, None) for item in chosen]
    if not options.no_faults:
        work += [(item.key, index) for item in chosen for index in range(len(item.faults))]
    outcomes = {}
    with ProcessPoolExecutor(options.jobs) as pool:
        running = {pool.submit(job, options.root, key, fault, options.timeout * 1000, options.seed): (key, fault)
                   for key, fault in work}
        for done in as_completed(running):
            key, fault = running[done]
            outcome = done.result()
            outcomes[(key, fault)] = outcome
            good = outcome.status == ("proved" if fault is None else "caught")
            label = key if fault is None else f"{key} with fault: {outcome.note}"
            print(f"{'ok  ' if good else 'FAIL'} {outcome.status:9} {outcome.seconds:7.1f}s  {label}", flush=True)
            if outcome.detail and (not good or fault is not None):
                print("      " + outcome.detail.strip().replace("\n", "\n      ")[:1500], flush=True)
    bad = [key for key, outcome in outcomes.items()
           if outcome.status != ("proved" if key[1] is None else "caught")]
    claims = sum(1 for key in outcomes if key[1] is None)
    steps = sum(len(outcome.steps) for key, outcome in outcomes.items() if key[1] is None)
    print(f"{claims} claims ({steps} statements), {len(outcomes) - claims} deliberate faults, {len(bad)} failures")
    if not bad and options.write:
        record.write(HERE, REGISTRY, outcomes)
        print("results.md and proved-sources.txt written")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
