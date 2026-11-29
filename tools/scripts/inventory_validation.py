#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Export declared feature wiring separately from executed validation evidence."""
import argparse
import hashlib
import json
import pathlib
from gxtb_rs import gxtb_rs as extension
from gxtb_rs.gxtb_ase import GxTB

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', required=True, type=pathlib.Path)
args = parser.parse_args()
root = pathlib.Path(__file__).resolve().parents[2]
tests = {str(p.relative_to(root)): p.read_text(encoding='utf-8')
         for directory, pattern in [('tests', '*.rs'), ('python/tests', '*.py')]
         for p in (root/directory).rglob(pattern)}
rows = extension.feature_registry()
for row in rows:
    python_name, ase_name = row['python_name'], row['ase_name']
    row['python_symbol_exists'] = bool(python_name and hasattr(extension, python_name))
    row['ase_declared_property'] = bool(ase_name and ase_name in GxTB.implemented_properties)
    row['ase_symbol_exists'] = bool(ase_name and (
        hasattr(GxTB, ase_name) or hasattr(GxTB, 'get_'+ase_name)))
    terms = [t for t in (python_name, ase_name, row['rust_entry'].split('::')[-1]) if t]
    row['test_files_mentioning_symbol'] = [name for name, text in tests.items()
                                           if any(term+'(' in text for term in terms)]
    row['validation_status'] = 'not individually executed by this inventory'
    row['cli_status'] = 'not inferred from feature id; CLI flags require separate audit'
report = dict(extension_sha256=hashlib.sha256(pathlib.Path(extension.__file__).read_bytes()).hexdigest(),
              note='Symbol presence and source mentions are not numerical validation or a test pass.',
              features=rows)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
print(json.dumps(dict(features=len(rows), output=str(args.output))))
