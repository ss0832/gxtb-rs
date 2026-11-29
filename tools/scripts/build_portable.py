#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Build a release executable without embedding local source or home paths.

Run from any directory. Rust and Cargo must be available on PATH. Parameters
remain external data distributed with the source; no machine path is compiled
into the native Python fallback. Extra Cargo arguments may follow '--'.
"""
import argparse
import os
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--target-dir',type=Path,default=root/'target')
parser.add_argument('--jobs',type=int,default=4)
parser.add_argument('cargo_args',nargs=argparse.REMAINDER)
args=parser.parse_args()
environment=os.environ.copy()
# Encoded flags preserve spaces in Windows and macOS paths.
flags=environment.get('CARGO_ENCODED_RUSTFLAGS','').split('\x1f') if environment.get('CARGO_ENCODED_RUSTFLAGS') else []
for old,new in [(root,'/source'),(Path.home(),'/build-home'),(args.target_dir.resolve(),'/build-target')]:
    flags.append('--remap-path-prefix='+str(old)+'='+new)
environment.pop('RUSTFLAGS',None)
environment['CARGO_ENCODED_RUSTFLAGS']='\x1f'.join(flags)
extra=args.cargo_args
if extra and extra[0]=='--': extra=extra[1:]
command=['cargo','build','--release','--lib','--bin','gxtb-rs','--target-dir',str(args.target_dir.resolve()),'-j',str(args.jobs),*extra]
subprocess.run(command,cwd=root,env=environment,check=True)
