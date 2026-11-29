#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Compare LiF energies/stress across k grids and explicitly normalized cells."""
import argparse, concurrent.futures, hashlib, json, os, re, subprocess, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(args.binary.read_bytes()).hexdigest(); binary=out/('gxtb-rs-'+digest)
    if not binary.exists(): binary.write_bytes(args.binary.read_bytes()); binary.chmod(0o755)
    geometries={
        'experimental':ROOT/'validation/final-v048/inputs/lif.xyz',
        'gamma_distorted':ROOT/'validation/final-v048/optimized/lif_cell-opt.xyz',
        'gamma_collision_boundary':ROOT/'validation/lif-domain-v048/optimized/lif_pbc-fixed.xyz',
    }
    jobs=[]
    for name,path in geometries.items():
        if not path.exists(): raise FileNotFoundError(path)
        target=out/(name+'.xyz'); target.write_bytes(path.read_bytes())
        for grid in (1,2,3):
            if name=='gamma_collision_boundary' and grid==3: continue
            jobs.append((name,grid,target))
    def run(job):
        name,grid,xyz=job; case=f'{name}_k{grid}'; log=out/(case+'.log')
        command=[str(binary),str(xyz),'--stress','--params',str(ROOT/'data/parameters')]
        if grid>1: command+=['--kpoints',str(grid),str(grid),str(grid)]
        start=time.monotonic()
        with log.open('w') as stream:
            try:
                process=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT,
                    env={**os.environ,'RAYON_NUM_THREADS':'2'},timeout=900)
                code=process.returncode
            except subprocess.TimeoutExpired: code=124
        text=log.read_text(errors='replace'); energy=re.search(r'^total_energy\s*=\s*([-+\d.eE]+)',text,re.M)
        if not energy: energy=re.search(r'^total\s*=\s*([-+\d.eE]+)',text,re.M)
        record={'case':case,'command':command,'binary_sha256':digest,'exit_code':code,
            'elapsed_seconds':time.monotonic()-start,'primitive_cells':grid**3,
            'energy_per_formula_eh':float(energy[1])/grid**3 if energy else None,
            'status':'timeout' if code==124 else 'returned' if code==0 else 'failed',
            'diagnostic_tail':text.splitlines()[-5:] if code else []}
        (out/(case+'.json')).write_text(json.dumps(record,indent=2)+'\n'); print(json.dumps(record),flush=True)
        return record
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool: records=list(pool.map(run,jobs))
    (out/'sampling-summary.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
