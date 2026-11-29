#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Add inferred zero-force labels only for documented optimized geometries.

This is a sidecar to corpus v2: source XYZs, references and splits are unchanged.
The targets describe stationarity at the geometry-optimization method, not
measured CCSD(T)/CBS gradients. Unverified subsets and extracted monomers are
excluded. No source module is executed. Uses only the Python standard library.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shlex
import tomllib


RULES = {
    "GMTKN55_W4-11": {
        "method": "CCSD(T)/cc-pV(Q+d)Z (W4 reference geometries)",
        "source": "https://arxiv.org/html/2312.09062v2#S2",
        "scope": "closed-shell polyatomic/diatomic molecules only",
    },
    "W4-17_W4-17": {
        "method": "CCSD(T)/cc-pV(Q+d)Z, valence correlation",
        "source": "https://arxiv.org/html/2312.09062v2#S2",
        "scope": "closed-shell polyatomic/diatomic molecules only",
    },
    "GMTKN55_MB16-43": {
        "method": "TPSS-D3/def2-TZVP",
        "source": "https://www.chemie.uni-bonn.de/grimme/de/software/gmtkn/si_gmtkn55.pdf",
        "scope": "SI.1.1, optimized 16-atom artificial molecules only; not decomposition products",
    },
    "psi4_S22": {
        "method": "S22 original optimized dimer geometries (CCSD(T) or CP-MP2)",
        "source": "https://www.pnnl.gov/publications/comparative-study-selected-wave-function-and-density-functional-methods-noncovalent",
        "scope": "whole equilibrium dimer only; not monomers extracted at dimer geometry",
    },
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def frames(path):
    """Read exactly the corpus XYZ/extxyz schema, without importing chemistry code."""
    with path.open() as stream:
        while line := stream.readline():
            if not line.strip():
                continue
            n = int(line)
            if n < 1:
                raise ValueError(f"{path}: invalid atom count")
            comment = stream.readline().rstrip('\n')
            tags = dict(t.split('=', 1) for t in shlex.split(comment) if '=' in t)
            atoms = []
            for _ in range(n):
                fields = stream.readline().split()
                if len(fields) not in (4, 7):
                    raise ValueError(f"{path}: malformed atom line")
                coords = tuple(float(v) for v in fields[1:4])
                if not all(math.isfinite(v) for v in coords):
                    raise ValueError(f"{path}: nonfinite coordinates")
                atoms.append((fields[0], coords))
            yield tags, atoms


def identity(tags, atoms):
    # Same geometry fingerprint as corpus v2: invariant to rotation,
    # translation and atom order, with distances rounded to 1e-5 Angstrom.
    pairs = sorted((min(a, b), max(a, b), round(math.dist(x, y), 5))
                   for i, (a, x) in enumerate(atoms)
                   for b, y in atoms[i + 1:])
    return sha256(repr((sorted(a for a, _ in atoms), int(tags.get('charge', 0)),
                       int(tags.get('multiplicity', 1)), pairs)).encode())


def prepare(root, output):
    if output.exists():
        raise ValueError(f"output already exists; choose a new directory: {output}")
    corpus = json.loads((root / 'provenance.json').read_text())
    hashes = corpus['outputs_sha256']
    checked = {}

    def check(path):
        relative = path.relative_to(root).as_posix()
        actual = sha256(path.read_bytes())
        if actual != hashes.get(relative):
            raise ValueError(f"corpus provenance SHA256 mismatch: {relative}")
        checked[relative] = actual

    artificial = {
        key.split(':', 1)[1].replace('/', '_').replace(':', '_') + '.xyz'
        for reaction in corpus['reactions']
        if reaction['dataset'] == 'GMTKN55' and reaction['subset'] == 'MB16-43'
        for key in reaction.get('principal', [])
    }
    # Genuine force references always take precedence, even in another split.
    authentic = set()
    for split in ('train', 'validation', 'test'):
        manifest = root / 'forces' / split / 'manifest.toml'
        check(manifest)
        parsed = tomllib.loads(manifest.read_text())
        path = manifest.parent / parsed['dataset']['frames']
        check(path)
        authentic.update(identity(tags, atoms) for tags, atoms in frames(path))

    excluded, selected, seen = [], {s: [] for s in ('train', 'validation', 'test')}, {}
    # Keep held-out geometries before training copies if a small geometry was
    # shared in the original reaction corpus. Never create cross-split force duplicates.
    for split in ('test', 'validation', 'train'):
        for kind in ('reactions', 'noncovalent'):
            manifest = root / kind / split / 'manifest.toml'
            check(manifest)
            for subset in tomllib.loads(manifest.read_text())['subset']:
                for path in sorted((manifest.parent / subset['structures']).glob('*.xyz')):
                    relative = path.relative_to(root).as_posix()
                    reason = None
                    name = subset['name']
                    if name not in RULES:
                        reason = 'stationarity not verified for this subset/geometry'
                    elif name == 'psi4_S22' and not path.stem.endswith('_dimer'):
                        reason = 'monomer extracted from a dimer; isolated stationarity not established'
                    elif name == 'GMTKN55_MB16-43' and path.name not in artificial:
                        reason = 'MB16-43 decomposition product, not a verified artificial molecule'
                    if reason is not None:
                        excluded.append(dict(path=relative, reason=reason))
                        continue
                    check(path)
                    loaded = list(frames(path))
                    if len(loaded) != 1:
                        raise ValueError(f"{path}: expected one reaction geometry")
                    tags, atoms = loaded[0]
                    if len(atoms) == 1:
                        reason = 'single atom: translational force is identically zero'
                    elif int(tags.get('multiplicity', 1)) != 1:
                        reason = 'open-shell deployed-force training is not implemented'
                    elif name == 'GMTKN55_MB16-43' and len(atoms) != 16:
                        reason = 'not a 16-atom artificial molecule'
                    key = identity(tags, atoms)
                    if reason is None and key in authentic:
                        reason = 'genuine force reference already present in the corpus'
                    if reason is None and key in seen:
                        reason = f'duplicate geometry already kept from {seen[key]}'
                    if reason is not None:
                        excluded.append(dict(path=relative, reason=reason))
                        continue
                    seen[key] = relative
                    selected[split].append(dict(path=relative, sha256=checked[relative], identity=key,
                                                subset=name, tags=tags, atoms=atoms,
                                                target='inferred stationary force, not a measured gradient',
                                                evidence=RULES[name]))
    # Require a usable train/validation pair before writing any outputs.
    if not selected['train'] or not selected['validation']:
        raise ValueError('selection must contain both training and validation structures')
    counts = {s: dict(Counter(r['subset'] for r in rows)) for s, rows in selected.items()}
    report = dict(corpus=str(root), corpus_provenance_sha256=sha256((root / 'provenance.json').read_bytes()),
                  units=dict(coordinates='angstrom', forces='Eh/bohr'), rules=RULES,
                  energy_labels='absent; energy_weight must remain zero in this mixed run',
                  selected={s: [{k: v for k, v in r.items() if k not in ('tags', 'atoms')} for r in rows]
                            for s, rows in selected.items()}, excluded=excluded,
                  inputs_sha256=checked, counts=counts)
    output.mkdir(parents=True)
    outputs = {}
    for split, rows in selected.items():
        folder = output / split
        folder.mkdir()
        with (folder / 'frames.xyz').open('w') as stream:
            for row in rows:
                atoms, tags = row['atoms'], row['tags']
                stream.write(f"{len(atoms)}\ncharge={int(tags.get('charge', 0))} multiplicity=1 "
                             f"label={row['path']} comment=stationary_zero_force\n")
                for symbol, (x, y, z) in atoms:
                    stream.write(f'{symbol} {x:.17g} {y:.17g} {z:.17g} 0 0 0\n')
        (folder / 'manifest.toml').write_text(
            f'[dataset]\nname="stationary-zero-force-{split}"\nkind="frame"\nframes="frames.xyz"\n')
        for path in folder.iterdir():
            outputs[path.relative_to(output).as_posix()] = sha256(path.read_bytes())
    report['outputs_sha256'] = outputs
    (output / 'provenance.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(output=str(output), counts=counts,
                         totals={s: len(rows) for s, rows in selected.items()},
                         exclusions=len(excluded)), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.corpus.resolve(), args.output.resolve())
