#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Compare scalar reuse with its diagnostic bypass on five real molecules."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from validate_properties import MOLECULES

root=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--target-dir',required=True,type=Path)
parser.add_argument('--output',required=True,type=Path)
parser.add_argument('--threads',type=int,default=2)
parser.add_argument('--timeout',type=int,default=1800)
args=parser.parse_args()
deps=args.target_dir.resolve()/'release/deps'
out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
worker=args.target_dir.resolve()/'anharmonic-benchmark048'
library=deps/'libgxtb_rs.rlib'
library_hash=hashlib.sha256(library.read_bytes()).hexdigest()
subprocess.run(['rustc','--edition=2024',str(root/'tools/examples/anharmonic_benchmark048.rs'),
    '--extern','gxtb_rs='+str(library),'-L','dependency='+str(deps),'-O','-o',str(worker)],check=True,cwd=root)
records=[]
for name in ['h2o','ch4','n2','co','hf']:
    path=out/(name+'.xyz');path.write_text(MOLECULES[name])
    record={'substance':name,'library_sha256':library_hash,'threads':args.threads}
    for mode in ['bypass','reuse']:
        environment={**os.environ,'RAYON_NUM_THREADS':str(args.threads)}
        environment.pop('DIAG_QUARTIC_DISABLE_SCALAR_REUSE',None)
        if mode=='bypass':environment['DIAG_QUARTIC_DISABLE_SCALAR_REUSE']='1'
        start=time.monotonic()
        run=subprocess.run([str(worker),str(path)],cwd=root,env=environment,
            capture_output=True,text=True,timeout=args.timeout)
        seconds=time.monotonic()-start
        (out/(name+'-'+mode+'.log')).write_text(run.stdout+run.stderr)
        result=next((json.loads(line[7:]) for line in run.stdout.splitlines() if line.startswith('RESULT ')),None)
        record[mode]={'seconds':seconds,'exit_code':run.returncode,'result':result}
        assert run.returncode==0 and result is not None,(name,mode,run.stderr[-1000:])
    record['values_exactly_equal']=record['bypass']['result']==record['reuse']['result']
    record['speedup']=record['bypass']['seconds']/record['reuse']['seconds']
    (out/(name+'.json')).write_text(json.dumps(record,indent=2)+'\n')
    records.append(record)
    print(name,'exact:',record['values_exactly_equal'],'speedup:',record['speedup'],flush=True)
    assert record['values_exactly_equal'],name
(out/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
