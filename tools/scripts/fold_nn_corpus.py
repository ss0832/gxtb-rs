#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Grouped cross-validation folds of the NN-xTB training reactions.

A validation split of 5 % holds one reaction of most GMTKN55 subsets, which says
nothing about a subset. This splits the TRAINING reactions into K folds, so that
every one of them is predicted once by a model that saw neither it nor its
relatives, and a subset is judged on all of its reactions.

Two reactions are related when they share the bond-graph family of a largest
structure, a monomer pair, or a geometry with three or more heavy atoms: the
keys that separate the corpus splits. Related reactions of different databases
are held out together. The validation and test splits are not touched.

The NCI Atlas and SPICE have large splits of their own and are not folded. Their
training records and force frames serve every fold, except those related to a
reaction the fold holds out.

    fold_nn_corpus.py --corpus corpus --output corpus/folds --folds 4

writes `fold<k>/{train,held}.toml`, which point into the corpus with reaction
tables of their own, and the force frames `fold<k>/forces/`.
"""
import argparse
import csv
import os
import pathlib
import re
from concurrent.futures import ProcessPoolExecutor

import prepare_nn_corpus_v2 as v2

FOLDED = ("reactions", "noncovalent", "mgcdb84")
ALWAYS = ("atlas", "spice")
FORCES = ("atlas_forces_1", "spice_forces")


def read_subset(folder):
    species = {}
    for path in (folder / "structures").glob("*.xyz"):
        text = path.read_text()
        charge, multiplicity = (int(re.search(rf"{key}=(-?\d+)", text.splitlines()[1])[1]) for key in ("charge", "multiplicity"))
        s = v2.read_xyz_text(text, charge, multiplicity, path.stem)
        species[path.stem] = (s.nat, s.heavy, s.family, s.identity)
    rows = []
    for line in csv.reader((folder / "reactions.csv").open()):
        names, coefficients = line[:-1:2], [int(float(c)) for c in line[1:-1:2]]
        pieces = [species[name] for name in names]
        largest = max(p[0] for p in pieces)
        keys = {f"family:{p[2]}" for p in pieces if p[0] == largest and largest > 1}
        keys |= {f"geometry:{p[3]}" for p in pieces if p[1] >= 3}
        if sorted(coefficients) == [-1, -1, 1]:
            whole = pieces[coefficients.index(1)]
            parts = [p for p, c in zip(pieces, coefficients) if c == -1]
            if sum(p[0] for p in parts) == whole[0]:
                keys.add("pair:" + "|".join(sorted(p[2] for p in parts)))
        rows.append((line, sorted(keys)))
    return rows


def read_frames(path):
    """(family of the structure, the lines of its frame) of a force file."""
    lines, cursor, out = path.read_text().splitlines(), 0, []
    while cursor < len(lines):
        nat = int(lines[cursor])
        block = lines[cursor:cursor + 2 + nat]
        charge, multiplicity = (int(re.search(rf"{key}=(-?\d+)", block[1])[1]) for key in ("charge", "multiplicity"))
        text = "\n".join([str(nat), ""] + [" ".join(line.split()[:4]) for line in block[2:]])
        out.append((v2.read_xyz_text(text, charge, multiplicity, "frame").family, block))
        cursor += 2 + nat
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--skip", nargs="*", default=["MOR41_MOR41"], help="subsets left out (MOR41 declares no licence)")
    parser.add_argument("--cap", type=int, default=0,
                        help="at most this many reactions of a subset that is not folded, and three times as many "
                             "force frames in all: a smaller set for comparing networks (0: everything)")
    parser.add_argument("--add", nargs="*", default=[],
                        help="further sources of the corpus that no fold holds out (`spice_more_1` ...): written beside each "
                             "fold as `<source>/manifest.toml` and `<source>/forces/`, without what is related to its held-out reactions")
    args = parser.parse_args()

    def thin(items, cap):
        order = sorted(range(len(items)), key=lambda i: v2.order_key(f"thin:{i}"))
        return [items[i] for i in sorted(order[:cap] if cap else order)]
    root, output = args.corpus.resolve(), args.output.resolve()
    folders = [f for source in FOLDED + ALWAYS if (root / source / "train").is_dir()
               for f in sorted((root / source / "train").iterdir()) if f.is_dir() and f.name not in args.skip]
    with ProcessPoolExecutor() as pool:
        tables = dict(zip(folders, pool.map(read_subset, folders)))
    for folder in tables:
        if folder.parts[-3] in ALWAYS:
            tables[folder] = thin(tables[folder], args.cap)
    groups = v2.UnionFind()
    for folder, rows in tables.items():
        for i, (_, keys) in enumerate(rows):
            for key in keys:
                groups.union(f"{folder}:{i}", key)
    folded = [f for f in folders if f.parts[-3] in FOLDED]
    members = {}
    for folder in folded:
        for i in range(len(tables[folder])):
            members.setdefault(groups.find(f"{folder}:{i}"), []).append(folder.name)
    # Largest groups first, each to the fold that has the least of its subsets.
    load = [dict() for _ in range(args.folds)]
    fold_of = {}
    for group in sorted(members, key=lambda g: (-len(members[g]), v2.order_key(g))):
        names = members[group]
        k = min(range(args.folds), key=lambda k: (sum(load[k].get(n, 0) / len(names) for n in names), sum(load[k].values()), k))
        fold_of[group] = k
        for name in names:
            load[k][name] = load[k].get(name, 0) + 1
    frames = [f for source in FORCES if (path := root / source / "train" / "frames.xyz").exists() for f in read_frames(path)]
    frames = thin(frames, 3 * args.cap)
    added = {}
    for source in args.add:
        extra = sorted(f for f in (root / source / "train").iterdir() if f.is_dir())
        with ProcessPoolExecutor() as pool:
            path = root / f"{source}_forces" / "train" / "frames.xyz"
            added[source] = (dict(zip(extra, pool.map(read_subset, extra))), read_frames(path) if path.exists() else [])
    for k in range(args.folds):
        folder = output / f"fold{k}"
        (folder / "forces").mkdir(parents=True, exist_ok=True)
        held_keys = {key for source in folded for i, (_, keys) in enumerate(tables[source])
                     if fold_of[groups.find(f"{source}:{i}")] == k for key in keys}
        counts = {}
        for part in ("train", "held"):
            manifest = ["[dataset]", f'name = "fold{k}-{part}"', 'kind = "reaction"', 'energy_unit = "kcal/mol"']
            counts[part] = 0
            for source, rows in tables.items():
                # A group without a fold holds no folded reaction: it is always trained on.
                chosen = [line for i, (line, _) in enumerate(rows)
                          if (fold_of.get(groups.find(f"{source}:{i}")) == k) == (part == "held")
                          and (part == "train" or source in folded)]
                if not chosen:
                    continue
                counts[part] += len(chosen)
                table = folder / f"{part}-{source.name}.csv"
                with table.open("w", newline="") as out:
                    csv.writer(out).writerows(chosen)
                manifest += ["", "[[subset]]", f'name = "{source.name}"',
                             f'structures = "{os.path.relpath(source / "structures", folder)}"', f'reactions = "{table.name}"']
            (folder / f"{part}.toml").write_text("\n".join(manifest) + "\n")
        kept = [block for family, block in frames if f"family:{family}" not in held_keys]
        (folder / "forces" / "frames.xyz").write_text("\n".join(line for block in kept for line in block) + "\n")
        (folder / "forces" / "manifest.toml").write_text(
            f'[dataset]\nname = "fold{k}-forces"\nkind = "frame"\nframes = "frames.xyz"\n')
        for source, (more, blocks) in added.items():
            place = folder / source
            (place / "forces").mkdir(parents=True, exist_ok=True)
            manifest = ["[dataset]", f'name = "fold{k}-{source}"', 'kind = "reaction"', 'energy_unit = "kcal/mol"']
            total = 0
            for origin, rows in more.items():
                chosen = [line for line, keys in rows if not held_keys.intersection(keys)]
                total += len(chosen)
                if not chosen:
                    continue
                with (place / f"{origin.name}.csv").open("w", newline="") as out:
                    csv.writer(out).writerows(chosen)
                manifest += ["", "[[subset]]", f'name = "{origin.name}"',
                             f'structures = "{os.path.relpath(origin / "structures", place)}"', f'reactions = "{origin.name}.csv"']
            (place / "manifest.toml").write_text("\n".join(manifest) + "\n")
            free = [block for family, block in blocks if f"family:{family}" not in held_keys]
            (place / "forces" / "frames.xyz").write_text("\n".join(line for block in free for line in block) + "\n")
            (place / "forces" / "manifest.toml").write_text(
                f'[dataset]\nname = "fold{k}-{source}-forces"\nkind = "frame"\nframes = "frames.xyz"\n')
            print(f"fold {k}: {source}: {total} reactions and {len(free)} of {len(blocks)} force frames")
        print(f"fold {k}: {counts['train']} training and {counts['held']} held-out reactions, "
              f"{len(kept)} of {len(frames)} force frames")


if __name__ == "__main__":
    main()
