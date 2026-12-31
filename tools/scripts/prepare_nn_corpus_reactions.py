#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Barriers (RDB7) and atomization energies (TAE25) for the NN-xTB corpus.

SOURCES. Nothing of either is part of this repository.

* RDB7: K. A. Spiekermann, L. Pattanaik, W. H. Green, Sci. Data 9, 417 (2022),
  https://doi.org/10.5281/zenodo.6618262, CC BY 4.0. Electronic energies of
  reactant, transition state and products of 11,926 reactions of H, C, N, O,
  CCSD(T)-F12a/cc-pVDZ-F12, read from `ccsdtf12_dz.tar.gz`. The table
  `ccsdtf12_dz.csv` gives the bonds that change; its energies hold the
  zero-point energy and are not used.
* TAE25: S. Ehlert et al., MSR-ACC/TAE25, https://doi.org/10.5281/zenodo.17629321,
  CDLA-Permissive-2.0. Atomization energies of 72k closed-shell molecules of the
  elements up to Cl with at most five heavy atoms, CCSD(T)/CBS (W1-F12).

    prepare_nn_corpus_reactions.py rdb7  --logs qm_logs --table ccsdtf12_dz.csv --corpus corpus --output corpus/rdb7
    prepare_nn_corpus_reactions.py tae25 --molecules msr-acc/tae25 --corpus corpus --output corpus/tae25

LEFT OUT. A reaction or molecule that any split of the reaction corpus contains
(as a species of three or more heavy atoms, or, for an atomization energy, as
any molecule), so that no benchmark is trained on. Species whose single-reference
energy is in doubt: a T1 diagnostic above 0.02 (RDB7), more than 3.5 % of the
atomization energy from the triples or a singlet-triplet gap below 0.05 Eh (TAE25).

CHOICE. A third is drawn at random; the rest one by one, each time what holds the
features seen least so far: the bonds that break and form (RDB7), the bonds and
the coordination of the elements (TAE25). Isomers stay together: a tenth of the
compositions is set aside for validation.
"""
import argparse
import collections
import csv
import heapq
import json
import pathlib
import re
from concurrent.futures import ProcessPoolExecutor

import prepare_nn_corpus_v2 as v2

MULTIPLICITY = dict(H=2, Li=2, Be=1, B=2, C=3, N=4, O=3, F=2, Na=2, Mg=1, Al=2, Si=3, P=4, S=3, Cl=2)


def composition(symbols):
    return "".join(f"{s}{n}" for s, n in sorted(collections.Counter(symbols).items()))


def split_of(symbols):
    return "validation" if int(v2.digest(("reactions" + composition(symbols)).encode())[:8], 16) % 10 == 0 else "train"


def bonds(smiles):
    """{(i, j)} of the atom-map numbers in a SMILES string whose atoms are all in brackets, and {i: element}."""
    found, elements, stack, rings, last, i = set(), {}, [], {}, None, 0
    while i < len(smiles):
        c = smiles[i]
        if c == "[":
            j = smiles.index("]", i)
            atom = re.fullmatch(r"\d*([A-Z][a-z]?|[a-z])[^:]*:(\d+)", smiles[i + 1:j])
            number = int(atom[2])
            elements[number] = atom[1].capitalize()
            if last is not None:
                found.add((min(last, number), max(last, number)))
            last, i = number, j
        elif c == "(":
            stack.append(last)
        elif c == ")":
            last = stack.pop()
        elif c == ".":
            last = None
        elif c.isdigit() or c == "%":
            label = smiles[i + 1:i + 3] if c == "%" else c
            i += 2 * (c == "%")
            if label in rings:
                other = rings.pop(label)
                found.add((min(last, other), max(last, other)))
            else:
                rings[label] = last
        elif c not in "-=#:/\\$~":
            raise ValueError(f"'{c}' in {smiles}")
        i += 1
    if stack or rings:
        raise ValueError(f"open branch or ring in {smiles}")
    return found, elements


def changed_bonds(reactant, product):
    (before, elements), (after, _) = bonds(reactant), bonds(product)
    name = lambda pair: "-".join(sorted(elements[k] for k in pair))
    return sorted(["breaks " + name(p) for p in before - after] + ["forms " + name(p) for p in after - before])


def read_log(path):
    """Structure, CCSD(T)-F12a energy (Hartree) and T1 diagnostic of a MOLPRO output."""
    text = path.read_text(errors="replace")
    atoms = [line.split() for line in re.search(r"geometry=\{angstrom;?\s*\n(.*?)\}", text, re.S)[1].strip().splitlines()]
    spin, charge = map(int, re.search(r"spin=(\d+),charge=(-?\d+)", text).groups())
    energies = re.findall(r"!CCSD\(T\)-F12a total energy\s+(-?[\d.]+)", text)
    t1 = re.findall(r"T1 diagnostic:\s+([\d.]+)", text)
    structure = v2.Structure([a[0] for a in atoms], [[float(x) for x in a[1:4]] for a in atoms], charge, spin + 1, "RDB7:" + path.stem)
    return structure, float(energies[-1]), float(t1[-1])


def read_reaction(job):
    folder, row = job
    number = f"{int(row['idx']):06d}"
    r, ts = read_log(folder / f"r{number}.log"), read_log(folder / f"ts{number}.log")
    products = [read_log(p) for p in sorted(folder.glob("p*.log"))]
    everything = [r, ts, *products]
    if collections.Counter(r[0].symbols) != sum((collections.Counter(p[0].symbols) for p in products), collections.Counter()):
        raise ValueError(f"{folder}: the products are not made of the atoms of the reactant")
    return dict(name=number, symbols=r[0].symbols, t1=max(e[2] for e in everything), species=[e[0] for e in everything],
                rows=[("RDB7_barrier", [(0, -1), (1, 1)], (ts[1] - r[1]) * v2.HARTREE_KCAL),
                      ("RDB7_energy", [(0, -1)] + [(k, 1) for k in range(2, len(everything))],
                       (sum(p[1] for p in products) - r[1]) * v2.HARTREE_KCAL)],
                features=changed_bonds(row["rsmi"], row["psmi"]))


def read_molecule(path):
    data = json.loads(path.read_text())
    extras, symbols = data["extras"], data["symbols"]
    energy, triples = extras.get("tae@w1-f12"), extras.get("tae:frac[(T)]@w1-f12")
    gap = extras.get("singlet-triplet-gap-s0-t1@b3lyp/def2-tzvp")
    if energy is None or triples is None or gap is None or abs(triples) > 0.035 or gap < 0.05 or data["molecular_charge"]:
        return None
    flat = data["geometry"]
    molecule = v2.Structure(symbols, [[x * v2.BOHR for x in flat[3 * k:3 * k + 3]] for k in range(len(symbols))], 0,
                            data["molecular_multiplicity"], "TAE25:" + path.stem[:12])
    counts = sorted(collections.Counter(symbols).items())
    atoms = [v2.Structure([s], [[0.0, 0.0, 0.0]], 0, MULTIPLICITY[s], f"atom:{s}") for s, _ in counts]
    degree = collections.Counter(k for pair in extras["graph:all"] for k in pair)
    features = ["-".join(sorted((symbols[i], symbols[j]))) for i, j in extras["graph:all"]]
    features += [f"{s}{degree[k]}" for k, s in enumerate(symbols)]
    return dict(name=path.stem[:12], symbols=symbols, species=[molecule, *atoms], features=sorted(set(features)),
                rows=[("TAE25", [(0, -1)] + [(k, n) for k, (_, n) in enumerate(counts, 1)], energy * v2.HARTREE_KCAL)])


def benchmark_families(corpus):
    """Families of every molecule in the reaction corpus, all splits: (any size, three or more heavy atoms)."""
    every, large = set(), set()
    for kind in ("reactions", "noncovalent", "mgcdb84"):
        for path in sorted((corpus / kind).glob("*/*/structures/*.xyz")):
            text = path.read_text()
            charge, multiplicity = (int(re.search(rf"{key}=(-?\d+)", text.splitlines()[1])[1]) for key in ("charge", "multiplicity"))
            s = v2.read_xyz_text(text, charge, multiplicity, path.stem)
            if s.nat > 1:
                every.add(s.family)
            if s.heavy >= 3:
                large.add(s.family)
    return every, large


def choose(items, count):
    """A third at random, the rest by the mean of 1/(1 + times seen) over the features."""
    order = sorted(items, key=lambda item: v2.order_key(item["name"]))
    chosen, rest = order[:count // 3], order[count // 3:]
    seen = collections.Counter(f for item in chosen for f in item["features"])
    gain = lambda item: sum(1 / (1 + seen[f]) for f in item["features"]) / max(len(item["features"]), 1)
    heap = [(-gain(item), k) for k, item in enumerate(rest)]
    heapq.heapify(heap)
    while heap and len(chosen) < count:
        _, k = heapq.heappop(heap)
        value = -gain(rest[k])  # a gain only falls, so the first one that is up to date is the largest
        if heap and value > heap[0][0]:
            heapq.heappush(heap, (value, k))
            continue
        chosen.append(rest[k])
        seen.update(rest[k]["features"])
    return chosen


def write(output, split, items):
    tables = collections.defaultdict(list)
    for item in items:
        for subset, terms, reference in item["rows"]:
            folder = output / split / subset / "structures"
            folder.mkdir(parents=True, exist_ok=True)
            line = []
            for k, coefficient in terms:
                s = item["species"][k]
                name = s.symbols[0] if s.nat == 1 else f"m{item['name']}s{k}"
                (folder / f"{name}.xyz").write_text(s.xyz(f"charge={s.charge} multiplicity={s.multiplicity} provenance={s.provenance}"))
                line += [name, coefficient]
            tables[subset].append(line + [f"{reference:.6f}"])
    lines = ["[dataset]", f'name = "{output.name}-{split}"', 'kind = "reaction"', 'energy_unit = "kcal/mol"']
    for subset, rows in sorted(tables.items()):
        with (output / split / subset / "reactions.csv").open("w", newline="") as out:
            csv.writer(out).writerows(rows)
        lines += ["", "[[subset]]", f'name = "{subset}"', f'structures = "{subset}/structures"', f'reactions = "{subset}/reactions.csv"']
    (output / split / "manifest.toml").write_text("\n".join(lines) + "\n")
    return {f"{split}/{subset}": len(rows) for subset, rows in sorted(tables.items())}


def build(items, args, licence, source):
    """Leave out what the corpus holds, split, choose, write."""
    every, large = benchmark_families(args.corpus)
    dropped, parts = collections.Counter(), dict(train=[], validation=[])
    for item in items:
        first = item["species"][0]
        molecules = [s for s in item["species"] if s.nat > 1]
        if args.command == "tae25" and first.family in every or any(s.family in large for s in molecules):
            dropped["in the reaction corpus"] += 1
        else:
            parts[split_of(item["symbols"])].append(item)
    summary, features = {}, {}
    for split, count in (("train", args.count), ("validation", args.count // 10)):
        chosen = choose(parts[split], count)
        summary.update(write(args.output, split, chosen))
        features[split] = collections.Counter(f for item in chosen for f in set(item["features"]))
    record = dict(summary=summary, dropped=dict(dropped), available={k: len(v) for k, v in parts.items()}, licence=licence, source=source,
                  features={k: dict(v.most_common()) for k, v in features.items()})
    (args.output / "provenance.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "features"}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, count, inputs in (("rdb7", 1500, ("--logs", "--table")), ("tae25", 2500, ("--molecules",))):
        command = commands.add_parser(name)
        for option in (*inputs, "--corpus", "--output"):
            command.add_argument(option, required=True, type=pathlib.Path)
        command.add_argument("--count", type=int, default=count, help="training reactions or molecules")
    args = parser.parse_args()
    with ProcessPoolExecutor() as pool:
        if args.command == "rdb7":
            table = list(csv.DictReader(args.table.open()))
            items = pool.map(read_reaction, [(args.logs / f"rxn{int(r['idx']):06d}", r) for r in table], chunksize=64)
            items = [item for item in items if item["t1"] <= 0.02]
            build(items, args, "CC-BY-4.0", "https://doi.org/10.5281/zenodo.6618262")
        else:
            items = [item for item in pool.map(read_molecule, sorted(args.molecules.glob("*.json")), chunksize=512) if item]
            build(items, args, "CDLA-Permissive-2.0", "https://doi.org/10.5281/zenodo.17629321")


if __name__ == "__main__":
    main()
