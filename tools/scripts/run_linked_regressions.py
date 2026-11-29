#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Run isolated integration targets against an identified release library."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil

ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--target-dir',type=Path,default=ROOT/'target')
parser.add_argument('--binary',type=Path)
parser.add_argument('--library',type=Path,help='Use an explicitly pinned library during a concurrent build')
parser.add_argument('--output',type=Path,default=ROOT/'validation'/'linked-v048')
parser.add_argument('--tests',nargs='+',default=['periodic_scf_continuation','cli_optimization_outputs','pbc_geometry_domain','periodic_linear_response_cohorts'])
parser.add_argument('--include-ignored',action='store_true',help='Run explicitly selected expensive integration targets as well')
parser.add_argument('--test-filter',default='',help='Select tests by the Rust test runner substring filter')
args=parser.parse_args()
DEPS=args.target_dir.resolve()/'release'/'deps'
WORK=args.target_dir.resolve()/'linked-v048'; WORK.mkdir(exist_ok=True)
args.output.mkdir(parents=True,exist_ok=True)
cli=args.binary or args.target_dir.resolve()/'release'/'gxtb-rs'
environment={**os.environ,'RAYON_NUM_THREADS':'2','CARGO_BIN_EXE_gxtb-rs':str(cli),'CARGO_MANIFEST_DIR':str(ROOT)}
faer=max(DEPS.glob('libfaer-*.rlib'),key=lambda p:p.stat().st_mtime)
library=args.library.resolve() if args.library else DEPS/'libgxtb_rs.rlib'
library_hash=hashlib.sha256(library.read_bytes()).hexdigest()
# Pin the library before running any target. A concurrent Cargo build may
# replace its unversioned output between two regression compilations.
pinned=WORK/('libgxtb_rs_'+library_hash+'.rlib')
if not pinned.exists(): shutil.copyfile(library,pinned)
library=pinned
failed=False
for name in args.tests:
    if not name.replace('_','').isalnum(): raise ValueError('invalid test target')
    binary=WORK/(name+'-v048')
    log=args.output/(name+'.log')
    source=ROOT/'tests'/(name+'.rs')
    command=['rustc','--edition=2024','--test',str(source),
        '--extern','gxtb_rs='+str(library),'--extern','faer='+str(faer),
        '-L','dependency='+str(DEPS),'-O','-o',str(binary)]
    record={'test':name,'library_sha256':library_hash,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'compile_command':command}
    with log.open('w') as stream:
        compile_result=subprocess.run(command,
            cwd=ROOT,env=environment,stdout=stream,stderr=subprocess.STDOUT)
        if compile_result.returncode:
            record['compile_exit_code']=compile_result.returncode; failed=True
        else:
            record['binary_sha256']=hashlib.sha256(binary.read_bytes()).hexdigest()
            record['run_command']=[str(binary),'--nocapture','--test-threads=1']
            if args.test_filter: record['run_command'].append(args.test_filter)
            if args.include_ignored: record['run_command'].append('--include-ignored')
            result=subprocess.run(record['run_command'],cwd=ROOT,env=environment,
                stdout=stream,stderr=subprocess.STDOUT)
            record['exit_code']=result.returncode; failed|=result.returncode!=0
    (args.output/(name+'.json')).write_text(json.dumps(record,indent=2)+'\n')
    print(name,record,flush=True)
raise SystemExit(1 if failed else 0)
