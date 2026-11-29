#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Retain LiF primitive-cell optimization status separately from time limits."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from validate_properties import ROOT
from validate_crystal_systems import metrics, read_xyz


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--timeout",default=1800,type=int)
    parser.add_argument("--grid",default=0,type=int,help="0 runs Gamma and 222; select 1 or 2 otherwise")
    args=parser.parse_args(); out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(args.binary.read_bytes()).hexdigest()
    binary=out/("lif-kopt-"+digest); binary.write_bytes(args.binary.read_bytes()); binary.chmod(0o755)
    def run(job):
        n,mode=job; case=f"k{n}_{mode}"; command=[str(binary),str(n),mode]
        start=time.monotonic(); log=out/(case+".log")
        with log.open("w") as stream:
            try:
                result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT,
                    env={**os.environ,"RAYON_NUM_THREADS":"2"},timeout=args.timeout or None)
                code=result.returncode
            except subprocess.TimeoutExpired: code=124
        text=log.read_text(errors="replace")
        result=re.search(r'result grid=(\d+) mode=(\w+) converged=(true|false) iterations=(\d+) E=([-+\d.eE]+) max_force=([-+\d.eE]+) max_stress=([-+\d.eE]+)',text)
        record={"case":case,"command":command,"binary_sha256":digest,"elapsed_seconds":time.monotonic()-start,
            "exit_code":code,"status":"timeout" if code==124 else "returned" if code==0 else "failed","converged":False}
        if result:
            record.update(converged=result[3]=="true",iterations=int(result[4]),energy_per_lif_eh=float(result[5]),max_force=float(result[6]),max_stress=float(result[7]))
            xyz=re.search(r'^2\nLattice=.*',text,re.M|re.S)
            if xyz:
                destination=out/(case+".xyz"); destination.write_text(xyz[0])
                rows,atoms,_=read_xyz(destination); record["geometry"]=metrics(rows,atoms)
        curvature=re.search(r'curvature_energy=([-+\d.eE]+) curvature_gradient=([-+\d.eE]+)',text)
        if curvature: record["reference_curvature_eh_bohr2"]={"energy":float(curvature[1]),"gradient":float(curvature[2])}
        record["termination_evidence"]=text.splitlines()[-6:] if not record["converged"] else []
        (out/(case+".json")).write_text(json.dumps(record,indent=2)+"\n"); print(json.dumps(record),flush=True)
        return record
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[(2,"fixed"),(2,"cell"),(1,"fixed"),(1,"cell")]
        if args.grid: jobs=[job for job in jobs if job[0]==args.grid]
        results=list(pool.map(run,jobs))
    (out/"kopt-summary.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":main()
