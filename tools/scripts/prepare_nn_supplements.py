#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Prepare DES370K and corrected BH9 without changing the frozen run1 corpus.

Dependencies: numpy, ASE; the sibling prepare_nn_corpus_v2.py provides the exact
same identity/family definitions as the base corpus. Raw archives are not executed.
BH9 DB text is parsed as a literal grammar, with charge, spin and coefficients.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tomllib
import zipfile

import numpy as np
from prepare_nn_corpus_v2 import Structure, read_xyz_text, digest, order_key, UnionFind, stratified, SPLITS, same_geometry

BH9_METHOD = 'CAM-B3LYP-D3(BJ)/6-311++G** optimized stationary geometry; inferred zero force'
BH9_PAPER = 'https://doi.org/10.1021/acs.jctc.1c00694'
BH9_CORRECTION = 'https://doi.org/10.1021/acs.jctc.2c00362'
BH9_ZIP_MD5 = 'f8bdf744fb15c6f885c134027adb1b4c'


class Anchors:
    def __init__(self, base):
        self.identities = defaultdict(set)
        self.families = defaultdict(set)
        self.pairs = defaultdict(set)
        self.geometry = defaultdict(list)
        self.frames = defaultdict(set)
        self.base_hashes = {}
        # Store all reaction structure geometries, but only principal families.
        for split in SPLITS:
            for kind in ('reactions', 'noncovalent'):
                manifest = base / kind / split / 'manifest.toml'
                config = tomllib.loads(manifest.read_text())
                self.base_hashes[str(manifest)] = digest(manifest.read_bytes())
                for subset in config['subset']:
                    folder = manifest.parent / subset['structures']
                    structures = {}
                    for path in sorted(folder.glob('*.xyz')):
                        text = path.read_text()
                        comment = text.splitlines()[1]
                        charge = int(re.search(r'charge=(-?\d+)', comment)[1])
                        spin = int(re.search(r'multiplicity=(\d+)', comment)[1])
                        s = read_xyz_text(text, charge, spin, str(path))
                        structures[path.stem] = s
                        self.identities[s.identity].add(split)
                        key = (tuple(sorted(s.symbols)), s.charge, s.multiplicity)
                        self.geometry[key].append((s, split))
                    rows = csv.reader((manifest.parent / subset['reactions']).open())
                    for row in rows:
                        ss = [structures[k] for k in row[:-1:2]]
                        largest = max(s.nat for s in ss)
                        for s in ss:
                            if s.nat == largest:
                                self.families[s.family].add(split)
                        if kind == 'noncovalent' and len(ss) == 3:
                            self.pairs[tuple(sorted((ss[1].family, ss[2].family)))].add(split)
        import ase.io
        for split in SPLITS:
            for corpus in (base, base.with_name(base.name + '-stationary-forces')):
                path = corpus / ('forces' if corpus == base else '') / split / 'frames.xyz'
                if not path.exists():
                    continue
                for atoms in ase.io.iread(path, format='extxyz'):
                    s = Structure(atoms.get_chemical_symbols(), atoms.positions,
                                  int(atoms.info.get('charge', 0)), int(atoms.info.get('multiplicity', 1)), str(path))
                    self.frames[s.identity].add(split)
        print('loaded frozen base split anchors', flush=True)

    def geometry_splits(self, s):
        result = set(self.identities.get(s.identity, ()))
        key = (tuple(sorted(s.symbols)), s.charge, s.multiplicity)
        for other, split in self.geometry.get(key, ()):
            if same_geometry(s, other):
                result.add(split)
        return result


def parse_db(text, source):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    first = lines.pop(0).split()
    assert len(first) == 2 and first[0] == 'ref', source
    ref = float(first[1])
    blocks = []
    while lines:
        header = lines.pop(0).split()
        assert len(header) == 4 and header[0] == 'molc', (source, header)
        coefficient = float(header[1])
        assert coefficient.is_integer(), (source, coefficient)
        rows = []
        while lines and lines[0] != 'end':
            rows.append(lines.pop(0).split())
        assert lines.pop(0) == 'end' and rows, source
        assert all(len(row) == 4 for row in rows), source
        s = Structure([r[0] for r in rows], [[float(v) for v in r[1:]] for r in rows],
                      int(header[2]), int(header[3]), source)
        assert np.isfinite(s.coords).all() and s.multiplicity >= 1
        blocks.append((s, int(coefficient)))
    assert np.isfinite(ref)
    return ref, blocks


def bh9(raw, max_atoms, exclusions):
    path = raw / 'ct2c00362_si_001.zip'
    assert hashlib.md5(path.read_bytes()).hexdigest() == BH9_ZIP_MD5
    reactions, structures = [], {}
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        table = {}
        for line in z.read('BH9_SI/Reference.org').decode().splitlines()[1:]:
            cells = [c.strip() for c in line.split('|')[1:-1]]
            if cells and cells[0].isdigit():
                table[int(cells[0])] = cells
        assert len(table) == 449
        for number, cells in table.items():
            records = []
            for kind, file in (('forward', f'BH/BH9-BH_{number}_forward.db'),
                               ('reverse', f'BH/BH9-BH_{number}_reverse.db'),
                               ('reaction', f'RE/BH9-RE_{number}.db')):
                name = 'BH9_SI/DB_files/' + file
                ref, blocks = parse_db(z.read(name).decode(), name)
                column = {'forward': 4, 'reverse': 5, 'reaction': 6}[kind]
                assert abs(ref - float(cells[column])) < 1e-8, name
                keys, coeffs = [], []
                for s, coefficient in blocks:
                    key = 'BH9_' + s.identity[:24]
                    structures.setdefault(key, s)
                    keys.append(key)
                    coeffs.append(coefficient)
                assert abs(sum(s.charge*c for s, c in blocks)) < 1e-8, name
                assert abs(sum(s.nat*c for s, c in blocks)) < 1e-8, name
                records.append(dict(id=f'BH9_{number}_{kind}', dataset='BH9', subset=f'BH9_type{cells[1]}_{kind}',
                                    group=f'BH9_reaction_{number}', structures=keys, coefficients=coeffs,
                                    reference=ref, source=name, system=cells[3], reaction_type=cells[1],
                                    reference_method='DLPNO-CCSD(T)/CBS focal-point, 2022 correction'))
            # Independent rounding of three reference columns, not an identity to impose.
            assert abs(records[0]['reference']-records[1]['reference']-records[2]['reference']) <= 0.025
            if any(structures[k].nat > max_atoms for r in records for k in r['structures']):
                exclusions.append(dict(dataset='BH9', system=cells[3], reason=f'whole reaction exceeds {max_atoms} atoms'))
                continue
            reactions.extend(records)
    return reactions, structures


def des370k(raw, max_atoms, per_pair, anchors, exclusions):
    path = raw / 'DES370K.zip'
    assert hashlib.md5(path.read_bytes()).hexdigest() == 'b2b2bf8bc0dd436cfc1ab159d86421fd'
    assert 1 <= per_pair <= 32
    # First pass stores only small scalar records. No 370k geometry objects.
    buckets, signatures, rejected = defaultdict(list), {}, Counter()
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        metadata = {row['column']: row for row in csv.DictReader(io.StringIO(z.read('DES370K_meta.csv').decode()))}
        assert metadata['cbs_CCSD(T)_all']['units'] == 'kcal/mol'
        assert metadata['xyz']['units'] == 'angstrom'
        (raw / 'DES370K-LICENSE.txt').write_bytes(z.read('LICENSE.txt'))
        total = 0
        for row in csv.DictReader(io.TextIOWrapper(z.open('DES370K.csv'))):
            total += 1
            n0, n1 = int(row['natoms0']), int(row['natoms1'])
            if n0 + n1 > max_atoms:
                rejected['atom limit'] += 1
                continue
            energy = float(row['cbs_CCSD(T)_all'])
            if not np.isfinite(energy):
                rejected['nonfinite CCSD(T) energy'] += 1
                continue
            # The actual monomer order/charge distinguishes pairs; never split
            # a dissociation curve or conformer group across held-out sets.
            pair = tuple(sorted(((row['smiles0'], int(row['charge0'])), (row['smiles1'], int(row['charge1'])))))
            pair_key = digest(repr(pair).encode())
            buckets[pair_key].append((energy, int(row['geom_id']), int(row['k_index']), row['group_orig']))
            if pair_key not in signatures:
                signatures[pair_key] = dict(smiles_charge_pair=pair, system_ids=set())
            signatures[pair_key]['system_ids'].add(int(row['system_id']))
    # Energy quantiles cover attractive, weak, and repulsive configurations.
    # Ties are broken by geometry id; all selected IDs are recorded below.
    selected = {}
    for pair, records in buckets.items():
        records.sort()
        positions = np.linspace(0, len(records)-1, min(per_pair, len(records)))
        for index in sorted({int(round(x)) for x in positions}):
            record = records[index]
            assert record[1] not in selected
            selected[record[1]] = pair
    print(f'DES370K raw {total}; eligible {sum(map(len,buckets.values()))}; pairs {len(buckets)}; representatives {len(selected)}', flush=True)
    reactions, structures = [], {}
    with zipfile.ZipFile(path) as z:
        for row in csv.DictReader(io.TextIOWrapper(z.open('DES370K.csv'))):
            geom = int(row['geom_id'])
            if geom not in selected:
                continue
            symbols = row['elements'].split()
            coords = np.asarray([float(x) for x in row['xyz'].split()]).reshape(-1, 3)
            n0, n1 = int(row['natoms0']), int(row['natoms1'])
            assert len(symbols) == len(coords) == n0+n1
            assert np.isfinite(coords).all()
            q0, q1 = int(row['charge0']), int(row['charge1'])
            # DES370K consists of closed-shell monomers. Structure validates
            # electron parity for both monomers and their combined dimer.
            source = f'DES370K.csv:geom_id={geom}'
            ss = [Structure(symbols, coords, q0+q1, 1, source),
                  Structure(symbols[:n0], coords[:n0], q0, 1, source+':A'),
                  Structure(symbols[n0:], coords[n0:], q1, 1, source+':B')]
            pair = tuple(sorted((ss[1].family, ss[2].family)))
            # Apply pair anchors before new-group unions to avoid teaching
            # S66 holdout chemistry at another intermolecular separation.
            if anchors.pairs.get(pair, set()) & {'validation','test'}:
                exclusions.append(dict(dataset='DES370K', id=f'DES370K_{geom}', reason='dimer pair overlaps frozen validation/test'))
                continue
            keys = []
            for role, s in zip(('dimer','A','B'), ss):
                key = f'DES370K_{geom}_{role}'
                structures[key] = s
                keys.append(key)
            charge_kind = 'neutral' if q0 == q1 == 0 else 'ion_neutral' if (q0 == 0) != (q1 == 0) else 'ion_ion'
            # Ionic and neutral energy scales differ by orders of magnitude;
            # keep them as separate WTMAD subsets rather than a single mean.
            subset = 'DES370K_' + charge_kind
            reactions.append(dict(id=f'DES370K_{geom}', dataset='DES370K', subset=subset,
                                  group='DES370K_pair_'+selected[geom], structures=keys,
                                  coefficients=[1,-1,-1], reference=float(row['cbs_CCSD(T)_all']),
                                  reference_method='CCSD(T)/CBS, cbs_CCSD(T)_all (not SNS-MP2)',
                                  source=source, pair=pair, source_system=int(row['system_id']),
                                  group_orig=row['group_orig'], group_id=int(row['group_id']), k_index=int(row['k_index'])))
    stats = dict(raw_rows=total, eligible_rows=sum(map(len,buckets.values())), eligible_pairs=len(buckets),
                 representatives_before_holdout_filter=len(selected), max_geometries_per_pair=per_pair,
                 selection='equally spaced quantiles of CCSD(T) interaction energy per unordered SMILES/charge pair; ties geometry-id',
                 preselection_rejections=dict(rejected), selected_geometry_ids=sorted(selected))
    return reactions, structures, stats


def assign_splits(reactions, structures, anchors, exclusions):
    groups, by_identity, by_family = UnionFind(), defaultdict(list), defaultdict(list)
    for r in reactions:
        groups.union(r['id'], r['group'])
        largest = max(structures[k].nat for k in r['structures'])
        r['principal'] = [k for k in r['structures'] if structures[k].nat == largest]
        for key in r['structures']:
            s = structures[key]
            if s.heavy >= 3:
                by_identity[s.identity].append(r['id'])
        for key in r['principal']:
            by_family[structures[key].family].append(r['id'])
    for members in list(by_identity.values()) + list(by_family.values()):
        for member in members[1:]:
            groups.union(members[0], member)
    members_of = defaultdict(list)
    for r in reactions:
        members_of[groups.find(r['id'])].append(r)
    retained, forced_train, free = {}, {}, {}
    for group, members in members_of.items():
        touched = set()
        for r in members:
            for key in r['principal']:
                touched.update(anchors.families.get(structures[key].family, ()))
            for key in r['structures']:
                if structures[key].heavy >= 3:
                    touched.update(anchors.geometry_splits(structures[key]))
            if 'pair' in r:
                touched.update(anchors.pairs.get(tuple(r['pair']), ()))
        if touched & {'validation', 'test'}:
            exclusions.extend(dict(dataset=r['dataset'], id=r['id'], reason='group overlaps frozen validation/test geometry, principal family or dimer pair') for r in members)
        elif 'train' in touched:
            forced_train[group] = members
        else:
            free[group] = members
    subset_of = lambda g: {r['subset'] for r in free[g]}
    size_of = lambda g, subset: sum(r['subset'] == subset for r in free[g])
    assignment = stratified(list(free), subset_of, size_of)
    for group, members in (forced_train | free).items():
        for r in members:
            r['split'] = 'train' if group in forced_train else assignment[group]
            r['group'] = group
            retained[r['id']] = r
    return list(retained.values())


def write_reactions(root, name, reactions, structures):
    for split in SPLITS:
        folder = root / name / split
        folder.mkdir(parents=True, exist_ok=True)
        manifest = ['[dataset]', f'name="{name}-{split}"', 'kind="reaction"', 'energy_unit="kcal/mol"']
        chosen = [r for r in reactions if r['dataset'] == name and r['split'] == split]
        for subset in sorted({r['subset'] for r in chosen}):
            sub = folder / subset
            (sub / 'structures').mkdir(parents=True, exist_ok=True)
            rows = [r for r in chosen if r['subset'] == subset]
            with (sub / 'reactions.csv').open('w', newline='') as f:
                w = csv.writer(f)
                for r in rows:
                    w.writerow([v for key, coeff in zip(r['structures'], r['coefficients']) for v in (key, coeff)] + [r['reference']])
            for key in sorted({key for r in rows for key in r['structures']}):
                s = structures[key]
                (sub / 'structures' / (key+'.xyz')).write_text(s.xyz(f'charge={s.charge} multiplicity={s.multiplicity}'))
            manifest.extend(['', '[[subset]]', f'name="{subset}"', f'structures="{subset}/structures"', f'reactions="{subset}/reactions.csv"'])
        (folder / 'manifest.toml').write_text('\n'.join(manifest)+'\n')


def write_bh9_forces(root, reactions, structures, anchors, exclusions):
    # Keep a shared small-molecule force geometry in only one split (test priority).
    assignments = defaultdict(set)
    for r in reactions:
        if r['dataset'] == 'BH9':
            for key in r['structures']:
                assignments[key].add(r['split'])
    force_split = {}
    for key, splits in assignments.items():
        s = structures[key]
        existing = anchors.geometry_splits(s) | anchors.frames.get(s.identity, set())
        if existing:
            exclusions.append(dict(dataset='BH9_force', structure=key, reason='existing base geometry/force label retained; no duplicate zero target'))
            continue
        force_split[key] = next(split for split in ('test', 'validation', 'train') if split in splits)
    for split in SPLITS:
        folder = root / 'BH9_forces' / split
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / 'frames.xyz').open('w') as out:
            for key in sorted(force_split):
                if force_split[key] != split:
                    continue
                s = structures[key]
                out.write(f'{s.nat}\ncharge={s.charge} multiplicity={s.multiplicity} label={key} comment=stationary_zero_force_BH9\n')
                for symbol, coord in zip(s.symbols, s.coords):
                    out.write(f'{symbol} '+ ' '.join(f'{x:.10f}' for x in coord)+' 0 0 0\n')
        (folder / 'manifest.toml').write_text(f'[dataset]\nname="BH9-stationary-{split}"\nkind="frame"\nframes="frames.xyz"\n')
        # Retain the historical closed-shell view for baseline comparisons.
        # Production force training uses the complete BH9_forces dataset.
        closed = root / 'BH9_forces_closed_shell' / split
        closed.mkdir(parents=True, exist_ok=True)
        with (closed / 'frames.xyz').open('w') as out:
            for key in sorted(force_split):
                if force_split[key] != split or structures[key].multiplicity != 1:
                    continue
                s = structures[key]
                out.write(f'{s.nat}\ncharge={s.charge} multiplicity=1 label={key} comment=stationary_zero_force_BH9\n')
                for symbol, coord in zip(s.symbols, s.coords):
                    out.write(f'{symbol} '+ ' '.join(f'{x:.10f}' for x in coord)+' 0 0 0\n')
        (closed / 'manifest.toml').write_text(f'[dataset]\nname="BH9-stationary-closed-shell-{split}"\nkind="frame"\nframes="frames.xyz"\n')
    return dict(Counter(force_split.values())), force_split, dict(Counter(split for key, split in force_split.items() if structures[key].multiplicity == 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-atoms', default=40, type=int)
    parser.add_argument('--des-per-pair', default=8, type=int)
    parser.add_argument('--only-bh9', action='store_true')
    args = parser.parse_args()
    assert not (args.output / 'provenance.json').exists(), 'use a fresh output path'
    args.output.mkdir(parents=True, exist_ok=True)
    anchors = Anchors(args.base)
    exclusions = []
    reactions, structures = bh9(args.raw, args.max_atoms, exclusions)
    if not args.only_bh9:
        des_reactions, des_structures, des_stats = des370k(args.raw, args.max_atoms, args.des_per_pair, anchors, exclusions)
        reactions.extend(des_reactions)
        structures.update(des_structures)
    else:
        des_stats = {'status': 'not requested'}
    reactions = assign_splits(reactions, structures, anchors, exclusions)
    for name in ('BH9', 'DES370K'):
        if any(r['dataset'] == name for r in reactions):
            write_reactions(args.output, name, reactions, structures)
    force_counts, force_split, closed_counts = write_bh9_forces(args.output, reactions, structures, anchors, exclusions)
    counts = {name: dict(Counter(r['split'] for r in reactions if r['dataset'] == name)) for name in ('BH9', 'DES370K')}
    stats = dict(reaction_counts=counts, bh9_force_counts=force_counts, bh9_closed_shell_force_counts=closed_counts, des370k=des_stats,
                 bh9_systems=len({r['system'] for r in reactions if r['dataset'] == 'BH9'}),
                 exclusions_by_reason=dict(Counter(e['reason'] for e in exclusions)))
    sources = []
    for name in ('ct2c00362_si_001.zip', 'DES370K.zip'):
        path = args.raw / name
        if path.exists():
            sources.append(dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path.read_bytes())))
    provenance = dict(sources=sources, stats=stats, base_manifests_sha256=anchors.base_hashes,
                      reactions=reactions, force_splits=force_split, exclusions=exclusions,
                      bh9_force_reference_method=BH9_METHOD, bh9_force_origin='inferred stationary; not published force vectors; not DLPNO force labels',
                      split_rule='frozen old validation/test protected; overlapping old train groups stay train; otherwise 85/5/10 whole groups',
                      outputs_sha256={str(p.relative_to(args.output)): digest(p.read_bytes()) for p in sorted(args.output.rglob('*')) if p.is_file()})
    (args.output / 'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    (args.output / 'summary.json').write_text(json.dumps(stats, indent=2)+'\n')
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == '__main__':
    main()
