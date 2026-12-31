#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""A sample of SPICE 2.0.1 (CC0, doi:10.5281/zenodo.10975225) as NN-xTB training data.

    prepare_nn_corpus_spice.py fetch   --output slices
    prepare_nn_corpus_spice.py convert --slices slices --corpus corpus --output corpus/spice
    prepare_nn_corpus_spice.py extend --slices slices --corpus corpus --known corpus/spice --output corpus/spice_more --stages 3
    prepare_nn_corpus_spice.py merge --manifests corpus/spice/train/manifest.toml corpus/spice_more_1/train/manifest.toml --output corpus/spice_all/train

`fetch` reads byte ranges of the 37.5 GB file instead of the file and keeps the
molecules that lie completely inside a range (`hdf5_slices.py`). The first 2.77 GB
(solvated amino acids, dipeptides, monomers and dimers) are read whole. The ion
pairs, the water cluster and the molecules of a few atoms are looked up by name.

REFERENCE LEVEL. SPICE is wB97M-D3(BJ)/def2-TZVPPD: the functional and basis
g-xTB was made to reproduce, with another dispersion term, and exactly the level
of the NCI Atlas gradients of corpus v3. Its total energies are never compared
with those of another source. A record is the energy of one conformation
relative to the lowest one OF THE SAME MOLECULE, or a force frame.

HELD-OUT DATA. A molecule whose bond-graph family (`prepare_nn_corpus_v2.py`)
occurs in a validation or test reaction of the corpus, as its largest structure
or as a species with three or more heavy atoms, is dropped. The family of a
complex is that of its set of monomers. The rest is split by family, 85/5/10.

WHAT `extend` ADDS. The first sample (`convert`) stops at 36 atoms and holds no
dipeptide, solvated molecule, ion pair or water cluster. `extend` samples every
subset by `PLAN`, up to 110 atoms, without the molecules of the first sample. It
takes many molecules with few conformations each. At most two fifths of a subset
are molecules with a net charge or one of the elements of `RARE`, chosen first,
so that they are not lost in the average. The molecules are dealt into stages of
equal composition, for measuring the error against the size of the set.

`merge` joins manifests that share subset names, as the stages do, so that each
subset stays one subset with one weight. The trainer refuses a name used twice.
"""
import argparse
import collections
import csv
import json
import pathlib
import pickle
import re
import time
import tomllib
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

import prepare_nn_corpus_v2 as v2
from hdf5_slices import Remote, Slice

URL = "https://zenodo.org/api/records/10975225/files/SPICE-2.0.1.hdf5/content"
SIZE = 37_479_271_148
KEEP = ("atomic_numbers", "conformations", "dft_total_energy", "dft_total_gradient", "scf_dipole")
# (name, ranges, first and last position in GB): where the subsets lie in the file.
# "pubchem2" lies half way between the ranges of "pubchem".
REGIONS = (("pubchem", 205, 2.73, 26.2), ("pubchem2", 204, 2.7874, 26.1421), ("bsi", 23, 26.02, 28.86), ("solvated", 16, 28.8, 30.1), ("ligand", 30, 30.1, 37.47))
WHOLE = 2_770_000_000
RANGE = 32_000_000
SUBSETS = {"DES370K": "SPICE_dimers", "DES Monomers": "SPICE_small", "Dipeptides": "SPICE_dipeptides",
           "PubChem Boron": "SPICE_BSi", "PubChem": "SPICE_pubchem", "Amino Acid Ligand": "SPICE_ligand",
           "Ion Pairs": "SPICE_ions", "Water Clusters": "SPICE_water",
           "Solvated Amino Acids": "SPICE_solvated_aa", "Solvated PubChem": "SPICE_solvated"}
# subset: (molecules, energies relative to the lowest conformation, force frames)
PLAN = {"SPICE_pubchem": (1500, 2, 1), "SPICE_dimers": (1200, 2, 1), "SPICE_ligand": (1100, 1, 1),
        "SPICE_dipeptides": (500, 2, 1), "SPICE_small": (374, 2, 1), "SPICE_BSi": (250, 2, 1),
        "SPICE_solvated": (150, 1, 1), "SPICE_solvated_aa": (26, 1, 1), "SPICE_ions": (28, 6, 2), "SPICE_water": (1, 24, 6)}
RARE = {3, 5, 11, 12, 14, 15, 19, 20, 35, 53}  # Li B Na Mg Si P K Ca Br I


def fetch_range(start, size):
    stop = min(start + size, SIZE) - 1
    for attempt in range(5):
        try:
            request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{stop}", "User-Agent": "gxtb-corpus"})
            with urllib.request.urlopen(request, timeout=90) as response:
                data = response.read()
            if len(data) == stop - start + 1:
                return data
        except OSError as error:
            print("retry", start, error, flush=True)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"range {start}")


def fetch_one(job):
    start, path = job
    if path.exists():
        return
    data = Slice(fetch_range(start, RANGE), start)
    found = [row for row in rows(data, (entries for _, entries in data.groups())) if isinstance(row["smiles"], str)]
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(pickle.dumps(found))
    temporary.rename(path)


def rows(data, groups):
    for entries in groups:
        try:
            row = {key: data.dataset(entries[key])[0].copy() for key in KEEP}
            for key in ("smiles", "subset"):
                row[key] = data.vlen_strings(data.dataset(entries[key])[0])[0]
            yield row
        except (EOFError, ValueError, KeyError, IndexError):
            yield entries


def fetch_head(folder):
    """The first `WHOLE` bytes, and by name what the ranges cannot show."""
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "head.pkl").exists():
        return
    starts = range(0, WHOLE, RANGE)
    with ThreadPoolExecutor(5) as pool:
        blob = b"".join(pool.map(lambda start: fetch_range(start, min(RANGE, WHOLE - start)), starts))
    local = Slice(blob, 0)
    remote = Remote(lambda start, size: blob[start:start + size] if start + size <= WHOLE else fetch_range(start, size))
    found = []
    for row in rows(local, (entries for _, entries in local.groups())):
        # A group whose data lie outside the head comes back as its table: follow the addresses.
        found += [row] if "smiles" in row and isinstance(row["smiles"], str) else list(rows(remote, [row]))
    tree, text, names = remote.root()
    pairs = re.compile(rb"\[[a-z]+[+-]:1\]\.\[[a-z]+[+-]:2\]|water")
    small = re.compile(rb"[a-z\[\]()=#+\-0-9@/\\]+ [a-z\[\]()=#+\-0-9@/\\]+")
    wanted = [n for n in names.values() if pairs.fullmatch(n)
              or small.fullmatch(n) and not n[:1].isdigit() and len(re.findall(rb"cl|br|[a-gi-z]", n)) <= 5]
    found += rows(remote, (remote.find(n, tree, text) for n in sorted(set(wanted))))
    unique = {(r["subset"], r["smiles"], len(r["atomic_numbers"])): r for r in found if isinstance(r.get("smiles"), str)}
    (folder / "head.pkl").write_bytes(pickle.dumps(list(unique.values())))


def fetch(args):
    if not args.only:
        fetch_head(args.output / "head")
    jobs = []
    for name, count, first, last in REGIONS:
        if args.only and name not in args.only:
            continue
        folder = args.output / name
        folder.mkdir(parents=True, exist_ok=True)
        step = ((last - first) * 1e9 - RANGE) / (count - 1)
        jobs += [(int(first * 1e9 + i * step), folder / f"{int(first * 1e9 + i * step):011d}.pkl") for i in range(count)]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch_one, jobs))


def net_charge(smiles):
    return sum((1 if m[1] == "+" else -1) * int(m[2] or 1) for m in re.finditer(r"([+-])(\d*)(?=[:\]])", smiles))


def prepare(job):
    row, conformations, frames, seed, least = job
    numbers = {z: s for s, z in v2.NUMBERS.items()}
    symbols = [numbers[int(z)] for z in row["atomic_numbers"]]
    charge = net_charge(row["smiles"])
    energy, gradient = row["dft_total_energy"], row["dft_total_gradient"]
    good = [k for k in range(len(energy)) if np.isfinite(energy[k]) and np.abs(gradient[k]).max() < 0.2]
    if len(good) < least:
        return None
    try:
        items = [v2.Structure(symbols, row["conformations"][k] * v2.BOHR, charge, 1, f"SPICE:{seed}:{k}") for k in good]
    except ValueError:
        return None
    # A conformation whose bond graph differs broke a bond, or touches: keep the common graph.
    family = collections.Counter(s.family for s in items).most_common(1)[0][0]
    pairs = [(float(energy[k]), k, s) for k, s in zip(good, items) if s.family == family]
    if len(pairs) < least:
        return None
    pairs.sort(key=lambda t: t[:2])
    lowest = pairs[0]
    conformations = min(conformations, len(pairs) - 1)
    # Evenly over the energy-ordered list, the highest one included.
    picks = [pairs[round(i * (len(pairs) - 1) / conformations)] for i in range(1, conformations + 1)]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(pairs), size=min(frames, len(pairs)), replace=False)
    return dict(family=family, charge=charge, reference=lowest[2], picks=[(s, (e - lowest[0]) * v2.HARTREE_KCAL) for e, _, s in picks],
                frames=[(pairs[i][2], pairs[i][0], -gradient[pairs[i][1]].astype(float)) for i in chosen])


def held_out(corpus):
    """Families of the held-out reactions: the principal structures and every species of >= 3 heavy atoms."""
    held = set()
    for kind in ("reactions", "noncovalent", "mgcdb84", "atlas"):
        for split in ("validation", "test"):
            for folder in sorted((corpus / kind / split).iterdir()):
                if not folder.is_dir():
                    continue
                species = {}
                for path in (folder / "structures").glob("*.xyz"):
                    text = path.read_text()
                    comment = text.splitlines()[1]
                    charge, multiplicity = (int(re.search(rf"{key}=(-?\d+)", comment)[1]) for key in ("charge", "multiplicity"))
                    species[path.stem] = v2.read_xyz_text(text, charge, multiplicity, path.stem)
                for line in csv.reader((folder / "reactions.csv").open()):
                    pieces = [species[name] for name in line[:-1:2]]
                    largest = max(p.nat for p in pieces)
                    held |= {p.family for p in pieces if (p.nat == largest and p.nat > 1) or p.heavy >= 3}
    return held


def split_of_family(family):
    """The split of a family. It depends on nothing else, so a later batch never
    trains on a family that an earlier one holds out."""
    x = int(v2.digest(("spice" + family).encode())[:8], 16) / 2**32
    return "train" if x < 0.85 else "validation" if x < 0.90 else "test"


def convert(args):
    rows, seen = [], set()
    for path in sorted(args.slices.glob("*/*.pkl")):
        for row in pickle.loads(path.read_bytes()):
            name = next((new for old, new in SUBSETS.items() if f"SPICE {old}" in row["subset"]), None)
            if name and len(row["atomic_numbers"]) <= args.max_atoms and row["smiles"] not in seen:
                seen.add(row["smiles"])
                rows.append((name, row))
    order = sorted(range(len(rows)), key=lambda i: v2.order_key(rows[i][1]["smiles"]))
    count, chosen = collections.Counter(), []
    for i in order:
        if count[rows[i][0]] < args.per_subset:
            count[rows[i][0]] += 1
            chosen.append(rows[i])
    held, dropped = held_out(args.corpus), collections.Counter()
    with ProcessPoolExecutor() as pool:
        ready = list(pool.map(prepare, [(row, args.conformations, args.frames, seed, 4) for seed, (_, row) in enumerate(chosen)], chunksize=8))
    split_of, kept = {}, []
    for (name, row), item in zip(chosen, ready):
        if item is None:
            dropped["no usable set of conformations"] += 1
        elif item["family"] in held:
            dropped["held out in the corpus"] += 1
        else:
            split_of[item["family"]] = split_of_family(item["family"])
            kept.append((name, row["smiles"], item))
    write(args, args.output, kept, split_of, dropped)


def write(args, output, kept, split_of, dropped):
    summary = {}
    for split in v2.SPLITS:
        here = [k for k in kept if split_of[k[2]["family"]] == split]
        if not here:
            continue
        manifest = ["[dataset]", f'name = "spice-{split}"', 'kind = "reaction"', 'energy_unit = "kcal/mol"']
        for name in sorted({k[0] for k in here}):
            folder = output / split / name
            (folder / "structures").mkdir(parents=True, exist_ok=True)
            with (folder / "reactions.csv").open("w", newline="") as out:
                writer = csv.writer(out)
                for number, (_, _, item) in enumerate(k for k in here if k[0] == name):
                    for label, s in [("r", item["reference"])] + [(f"c{i}", s) for i, (s, _) in enumerate(item["picks"])]:
                        (folder / "structures" / f"m{number:05d}{label}.xyz").write_text(
                            s.xyz(f"charge={s.charge} multiplicity=1 provenance={s.provenance}"))
                    for i, (_, energy) in enumerate(item["picks"]):
                        writer.writerow([f"m{number:05d}c{i}", 1, f"m{number:05d}r", -1, f"{energy:.6f}"])
                        summary[f"{split}/{name}"] = summary.get(f"{split}/{name}", 0) + 1
            manifest += ["", "[[subset]]", f'name = "{name}"', f'structures = "{name}/structures"', f'reactions = "{name}/reactions.csv"']
        (output / split / "manifest.toml").write_text("\n".join(manifest) + "\n")
        folder = output.parent / (output.name + "_forces") / split
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "frames.xyz").open("w") as out:
            for name, _, item in here:
                for s, energy, forces in item["frames"]:
                    out.write(f"{s.nat}\nenergy={energy:.12f} charge={s.charge} multiplicity=1 {name}:{s.provenance}\n")
                    for symbol, r, f in zip(s.symbols, s.coords, forces):
                        out.write(symbol + " " + " ".join(f"{v:.10f}" for v in (*r, *f)) + "\n")
                    summary[f"{split}/forces"] = summary.get(f"{split}/forces", 0) + 1
        (folder / "manifest.toml").write_text(f'[dataset]\nname="spice-forces-{split}"\nkind="frame"\nframes="frames.xyz"\n')
    record = dict(summary=summary, dropped=dict(dropped), licence="CC0-1.0", source=URL, reference="wB97M-D3(BJ)/def2-TZVPPD",
                  molecules=[dict(subset=n, smiles=s, atoms=i["reference"].nat, split=split_of[i["family"]]) for n, s, i in kept])
    (output / "provenance.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(dict(summary=summary, dropped=dict(dropped)), indent=1))


def deal(kept, split_of, count):
    """The molecules `(subset, smiles, item)` in `count` stages: the training
    molecules of each subset dealt out in turn, in the order of their hash, and
    every held-out molecule in the first stage."""
    stages, counter = [[] for _ in range(count)], collections.Counter()
    for entry in sorted(kept, key=lambda k: v2.order_key(k[1])):
        stage = 0
        if split_of[entry[2]["family"]] == "train":
            stage = counter[entry[0]] % count
            counter[entry[0]] += 1
        stages[stage].append(entry)
    return stages


def check_stages(records):
    """What the learning curve rests on, for the provenance records of the stages in order.
    Returns the training molecules per subset and stage, or raises ValueError."""
    counts, seen = collections.defaultdict(lambda: [0] * len(records)), {}
    for number, record in enumerate(records):
        for molecule in record["molecules"]:
            key = (molecule["subset"], molecule["smiles"], molecule.get("atoms"))
            if key in seen:
                raise ValueError(f"{molecule['smiles']} is in stages {seen[key] + 1} and {number + 1}")
            seen[key] = number
            if molecule["split"] == "train":
                counts[molecule["subset"]][number] += 1
            elif number:
                raise ValueError(f"{molecule['smiles']} is held out but in stage {number + 1}")
    for subset, row in counts.items():
        if max(row) - min(row) > 1:
            raise ValueError(f"{subset}: {row} training molecules in the stages")
    return dict(counts)


def extend(args):
    known = {m["smiles"] for folder in args.known for m in json.loads((folder / "provenance.json").read_text())["molecules"]}
    pool, seen = collections.defaultdict(list), set()
    for path in sorted(args.slices.glob("*/*.pkl")):
        for row in pickle.loads(path.read_bytes()):
            name = next((new for old, new in SUBSETS.items() if f"SPICE {old}" in row["subset"]), None)
            # Solvated molecules with other numbers of water molecules share a SMILES.
            key = (row["smiles"], len(row["atomic_numbers"]))
            if name and row["smiles"] not in known and key not in seen:
                seen.add(key)
                pool[name].append(row)
    held, dropped, jobs, names = held_out(args.corpus), collections.Counter(), [], []
    for name, rows in sorted(pool.items()):
        molecules, energies, frames = PLAN[name]
        rows.sort(key=lambda r: v2.order_key(r["smiles"]))
        first = [r for r in rows if net_charge(r["smiles"]) or RARE & set(map(int, r["atomic_numbers"]))]
        ids = {id(r) for r in first[: 2 * molecules // 5]}
        rows = [r for r in rows if id(r) in ids] + [r for r in rows if id(r) not in ids]
        for row in rows[:molecules]:
            jobs.append((row, energies, frames, int(v2.digest(row["smiles"].encode())[:8], 16), 2))
            names.append(name)
    with ProcessPoolExecutor() as workers:
        ready = list(workers.map(prepare, jobs, chunksize=8))
    split_of, kept = {}, []
    for name, job, item in zip(names, jobs, ready):
        if item is None:
            dropped[f"{name}: no usable set of conformations"] += 1
        elif item["family"] in held:
            dropped[f"{name}: held out in the corpus"] += 1
        else:
            split = split_of_family(item["family"])
            if args.train_only and split != "train":
                dropped[f"{name}: would be held out"] += 1
                continue
            split_of[item["family"]] = split
            kept.append((name, job[0]["smiles"], item))
    stages = deal(kept, split_of, args.stages)
    for number, entries in enumerate(stages, 1):
        write(args, args.output.parent / f"{args.output.name}_{number}", entries, split_of, dropped if number == 1 else {})


def read_manifest(path):
    """[(subset, structure folder, reaction table)] of a reaction manifest."""
    data = tomllib.loads(path.read_text())
    return [(s["name"], (path.parent / s["structures"]).resolve(), path.parent / s["reactions"]) for s in data["subset"]]


def merge_manifests(manifests, output, keep=lambda subset: True):
    """One manifest with every subset once. Structures keep their file, under a name that says where it is from."""
    groups = collections.defaultdict(list)
    for number, path in enumerate(manifests):
        for subset, structures, table in read_manifest(path):
            if keep(subset):
                groups[subset].append((number, structures, table))
    lines = ["[dataset]", f'name = "{output.name}"', 'kind = "reaction"', 'energy_unit = "kcal/mol"']
    for subset, parts in sorted(groups.items()):
        folder = output / subset / "structures"
        folder.mkdir(parents=True)
        rows, placed = [], set()
        for number, structures, table in parts:
            for row in csv.reader(line for line in table.open() if line.strip() and not line.startswith("#")):
                row = [field.strip() for field in row]
                for i in range(0, len(row) - 1, 2):
                    name = f"p{number}_{row[i]}"
                    if name not in placed:
                        placed.add(name)
                        (folder / f"{name}.xyz").symlink_to(structures / f"{row[i]}.xyz")
                    row[i] = name
                rows.append(row)
        with (output / subset / "reactions.csv").open("w", newline="") as out:
            csv.writer(out).writerows(rows)
        lines += ["", "[[subset]]", f'name = "{subset}"', f'structures = "{subset}/structures"', f'reactions = "{subset}/reactions.csv"']
    (output / "manifest.toml").write_text("\n".join(lines) + "\n")
    return {subset: sum(1 for _ in (output / subset / "reactions.csv").open()) for subset in groups}


def merge(args):
    print(json.dumps(merge_manifests(args.manifests, args.output), indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("fetch")
    get.add_argument("--output", required=True, type=pathlib.Path)
    get.add_argument("--only", nargs="+", choices=[r[0] for r in REGIONS], help="these regions only")
    make = commands.add_parser("convert")
    make.add_argument("--slices", required=True, type=pathlib.Path)
    make.add_argument("--corpus", required=True, type=pathlib.Path)
    make.add_argument("--output", required=True, type=pathlib.Path)
    make.add_argument("--max-atoms", type=int, default=36)
    make.add_argument("--per-subset", type=int, default=500, help="molecules of each subset")
    make.add_argument("--conformations", type=int, default=3, help="relative energies per molecule")
    make.add_argument("--frames", type=int, default=1, help="force frames per molecule")
    more = commands.add_parser("extend")
    for option in ("--slices", "--corpus", "--output"):
        more.add_argument(option, required=True, type=pathlib.Path)
    more.add_argument("--known", required=True, nargs="+", type=pathlib.Path, help="the samples that exist")
    more.add_argument("--train-only", action="store_true", help="leave the held-out sets as they are")
    more.add_argument("--stages", type=int, default=3)
    join = commands.add_parser("merge")
    join.add_argument("--manifests", required=True, nargs="+", type=pathlib.Path)
    join.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args()
    {"fetch": fetch, "convert": convert, "extend": extend, "merge": merge}[args.command](args)


if __name__ == "__main__":
    main()
