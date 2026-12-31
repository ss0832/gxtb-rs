#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""NN-xTB training corpus, v3: corpus v2 plus the Non-Covalent Interactions Atlas and MGCDB84.

Everything here can be downloaded from GitHub and has a stated licence:

  * the v2 reactions and force frames (`prepare_nn_corpus_v2.py`), with the SAME splits,
  * NCIAtlas (CC-BY-4.0): CCSD(T)/CBS interaction energies of seven sets, and the
    wB97M-D3BJ/def2-TZVPPD gradients of the same dimers,
  * MGCDB84 (ACCDB, GPL-3.0): the subsets GMTKN55 does not carry.

HELD-OUT DATA. A validation or test reaction of v2 stays exactly what it was. A new record
is DROPPED when it shares a bond-graph family of a principal structure, a monomer pair or a
geometry of >= 3 heavy atoms with one of them, and joins TRAINING when it shares one with a
training reaction only. The remaining groups are split 85/5/10 by the v2 rule. The split unit
of an interaction energy is the unordered PAIR OF MONOMERS (bond graphs with charge and
multiplicity), so all points of a dissociation curve, and one complex met in two databases,
stay together. MOR41 declares no licence: `reactions/train/manifest-licensed.toml` lists the
v2 training reactions without it.

Run `prepare_nn_corpus_v2.py` into the same output directory first. This script adds
`atlas/`, `mgcdb84/` and `atlas_forces/`, each with a manifest per split, and
`provenance-v3.json`.
"""
import argparse
import csv
import json
import pathlib
import re

import numpy as np

import prepare_nn_corpus_v2 as v2

ATLAS_SETS = {"D1200": "d1200", "D442x10": "d442x10", "HB300SPXx10": "hb300spxx10", "HB375x10": "hb375x10",
              "IHB100x10": "ihb100x10", "R739x5": "rep739x5", "SH250x10": "sh250x10"}
# Subsets of MGCDB84 that GMTKN55, the psi4 databases or W4-17 already carry
# (same reference values), absolute atomic energies, and the rare-gas curves below.
MGCDB84_SKIP = {
    "S22", "S66", "S66x8", "NBC10", "TAE140", "ACONF", "Butanediol65", "BHPERI26", "BH76RC", "HTBH38", "NHTBH38",
    "G21IP", "G21EA", "WATER27", "ISOMERIZATION20", "NBPRC", "PX13", "BSR36", "CYCONF", "AE18", "HAT707", "BDE99",
    "AlkBind12", "DBH24", "C20C24", "WCPT27",
}


def pair_key(a, b):
    return "|".join(sorted((a.family, b.family)))


def atlas_record(path, subset):
    lines = path.read_text().splitlines()
    nat = int(lines[0])
    tags = dict(token.split("=", 1) for token in lines[1].split() if "=" in token)
    rows = [line.split() for line in lines[2:2 + nat]]
    symbols, coords = [r[0] for r in rows], [[float(v) for v in r[1:4]] for r in rows]

    def selection(text):
        first, _, last = text.partition("-")
        return range(int(first) - 1, int(last or first))

    pieces = []
    for role, charge, indices in (("ab", tags["charge"], range(nat)),
                                  ("a", tags["charge_a"], selection(tags["selection_a"])),
                                  ("b", tags["charge_b"], selection(tags["selection_b"]))):
        pieces.append(v2.Structure([symbols[i] for i in indices], [coords[i] for i in indices],
                                   int(charge), 1, f"NCIAtlas:{subset}:{path.stem}:{role}"))
    if tags["benchmark_unit"] != "kcal/mol":
        raise ValueError("unexpected energy unit")
    return pieces, float(tags["benchmark_Eint"])


def gradient_frames(path):
    """The records of an atlas gradient file: a name line, then an extended-XYZ block."""
    lines = path.read_text().splitlines()
    cursor = 0
    while cursor < len(lines):
        if len(lines[cursor].split()) != 1 or not lines[cursor].strip().isdigit():
            cursor += 1
            continue
        nat = int(lines[cursor])
        tags = dict(re.findall(r"(\w+)=(\S+)", lines[cursor + 1]))
        rows = [line.split() for line in lines[cursor + 2:cursor + 2 + nat]]
        yield tags, [r[0] for r in rows], np.array([[float(v) for v in r[1:7]] for r in rows])
        cursor += 2 + nat


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", required=True, type=pathlib.Path)
    parser.add_argument("--atlas", required=True, type=pathlib.Path, help="a checkout of Honza-R/NCIAtlas")
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--max-atoms", type=int, default=40)
    args = parser.parse_args()
    raw, atlas, root = args.raw.resolve(), args.atlas.resolve(), args.output.resolve()
    sources, exclusions = [], []

    def raw_bytes(relative):
        data = (raw / relative).read_bytes()
        sources.append(dict(path=relative, bytes=len(data), sha256=v2.digest(data)))
        return data

    base, structures, _ = v2.reaction_corpus(raw, args.max_atoms, raw_bytes, exclusions)

    # what the v2 splits own ------------------------------------------------------------------
    owned = {}   # key -> set of splits
    def own(key, split):
        owned.setdefault(key, set()).add(split)
    def keys_of(pieces, coefficients):
        """The leakage keys of one record: big geometries, principal families, the monomer pair."""
        keys = {f"geometry:{s.identity}" for s in pieces if s.nat > 1 and s.heavy >= 3}
        largest = max(s.nat for s in pieces)
        keys |= {f"family:{s.family}" for s in pieces if s.nat == largest and largest > 1}
        if sorted(coefficients) == [-1, -1, 1] and len(pieces) == 3:
            dimer = pieces[coefficients.index(1)]
            rest = [s for s, c in zip(pieces, coefficients) if c == -1]
            if sum(s.nat for s in rest) == dimer.nat:
                keys.add(f"pair:{pair_key(*rest)}")
        return keys
    for r in base:
        for key in keys_of([structures[k] for k in r["structures"]], r["coefficients"]):
            own(key, r["split"])

    # new records --------------------------------------------------------------------------------
    records = []
    for name in ATLAS_SETS:
        for path in sorted((atlas / "geometries" / f"NCIA_{name}").glob("*.xyz")):
            try:
                pieces, reference = atlas_record(path, name)
                if pieces[0].nat > args.max_atoms:
                    raise ValueError(f"{pieces[0].nat} atoms exceeds {args.max_atoms}")
                records.append(dict(id=f"NCIAtlas:{name}:{path.stem}", corpus="atlas", subset=f"NCIA_{name}",
                                    pieces=pieces, coefficients=[1, -1, -1], reference=reference))
            except (ValueError, KeyError) as error:
                exclusions.append(dict(source=f"NCIAtlas:{name}:{path.name}", reason=str(error)))
    accdb = v2.tar_files(raw / "accdb.tar.gz", v2.ACCDB_TOP)
    for row in csv.reader(accdb["Databases/MGCDB84/DatasetEval_kcal.csv"].decode().splitlines()):
        if not row:
            continue
        subset = row[0].rsplit("_", 1)[0]
        if subset in MGCDB84_SKIP:
            continue
        try:
            merged = {}
            for coefficient, name in zip(row[1:-1:2], row[2:-1:2]):
                merged[name] = merged.get(name, 0) + int(coefficient)
            merged = {name: coefficient for name, coefficient in merged.items() if coefficient}
            if len(merged) < 2:
                raise ValueError("the species cancel; nothing is left to compare")
            pieces = []
            for name in merged:
                text = accdb[f"Geometries/{name}.xyz"].decode()
                charge, multiplicity = (int(v) for v in text.splitlines()[1].split()[:2])
                piece = v2.read_xyz_text(text, charge, multiplicity, f"ACCDB:{name}")
                if piece.nat > args.max_atoms:
                    raise ValueError(f"{name}: {piece.nat} atoms exceeds {args.max_atoms}")
                pieces.append(piece)
            records.append(dict(id=f"MGCDB84:{row[0]}", corpus="mgcdb84", subset=f"MGCDB84_{subset}", pieces=pieces,
                                coefficients=list(merged.values()), reference=float(row[-1])))
        except (ValueError, KeyError) as error:
            exclusions.append(dict(source=f"ACCDB:MGCDB84:{row[0]}", reason=str(error)))

    # groups and splits ----------------------------------------------------------------------------
    groups = v2.UnionFind()
    for r in records:
        r["keys"] = keys_of(r["pieces"], r["coefficients"])
        for key in r["keys"]:
            groups.union(r["id"], key)
    members = {}
    for r in records:
        r["group"] = groups.find(r["id"])
        members.setdefault(r["group"], []).append(r)
    inherited = {}
    for r in records:
        for key in r["keys"]:
            inherited.setdefault(r["group"], set()).update(owned.get(key, ()))
    kept_groups = []
    for group, rows in members.items():
        touched = inherited.get(group, set())
        if touched & {"validation", "test"}:
            # Only the records that themselves share a key with the held-out data are leaks;
            # the rest of a chained group is left out as well, because it is one unit.
            for r in rows:
                r["split"] = None
                exclusions.append(dict(source=r["id"], reason="shares a structure family with a v2 held-out reaction"))
        elif touched:
            for r in rows:
                r["split"] = "train"
        else:
            kept_groups.append(group)
    assignment = v2.stratified(kept_groups, lambda g: {r["subset"] for r in members[g]},
                               lambda g, s: sum(1 for r in members[g] if r["subset"] == s))
    for group in kept_groups:
        for r in members[group]:
            r["split"] = assignment[group]

    # reaction manifests -----------------------------------------------------------------------------
    for corpus in ("atlas", "mgcdb84"):
        for split in v2.SPLITS:
            folder = root / corpus / split
            manifest = ["[dataset]", f'name = "{corpus}-{split}"', 'kind = "reaction"', 'energy_unit = "kcal/mol"']
            chosen = [r for r in records if r["corpus"] == corpus and r["split"] == split]
            for subset in sorted({r["subset"] for r in chosen}):
                directory = folder / subset / "structures"
                directory.mkdir(parents=True, exist_ok=True)
                written = {}
                with (folder / subset / "reactions.csv").open("w", newline="") as out:
                    writer = csv.writer(out)
                    for r in (r for r in chosen if r["subset"] == subset):
                        fields = []
                        for piece, coefficient in zip(r["pieces"], r["coefficients"]):
                            # one file per geometry: rigid monomers repeat along a curve
                            exact = v2.digest(repr((piece.symbols, piece.charge, piece.multiplicity,
                                                    (piece.distances.round(6)).tolist())).encode())
                            if exact not in written:
                                written[exact] = f"s{len(written):05d}"
                                (directory / f"{written[exact]}.xyz").write_text(piece.xyz(
                                    f"charge={piece.charge} multiplicity={piece.multiplicity} "
                                    f"provenance={piece.provenance}"))
                            fields += [written[exact], coefficient]
                        writer.writerow(fields + [r["reference"]])
                manifest += ["", "[[subset]]", f'name = "{subset}"', f'structures = "{subset}/structures"',
                             f'reactions = "{subset}/reactions.csv"']
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "manifest.toml").write_text("\n".join(manifest) + "\n")

    licensed = root / "reactions" / "train" / "manifest.toml"
    if licensed.exists():
        blocks = licensed.read_text().split("\n[[subset]]\n")
        kept = [block for block in blocks if 'name = "MOR41' not in block]
        (licensed.parent / "manifest-licensed.toml").write_text("\n[[subset]]\n".join(kept))

    # atlas gradients: the dimer frames, in the split of their interaction energy -------------------------
    split_of = {}
    for r in records:
        if r["corpus"] == "atlas":
            split_of[(r["pieces"][0].identity)] = r["split"]
    writers = {}
    for split in v2.SPLITS:
        folder = root / "atlas_forces" / split
        folder.mkdir(parents=True, exist_ok=True)
        writers[split] = (folder / "frames.xyz").open("w")
        (folder / "manifest.toml").write_text(
            f'[dataset]\nname="atlas-forces-{split}"\nkind="frame"\nframes="frames.xyz"\n')
    frames = dict.fromkeys(v2.SPLITS, 0)
    unmatched = 0
    for name, stem in ATLAS_SETS.items():
        path = atlas / "gradient" / "wB97M-D3BJ_def2-TZVPPD" / f"{stem}.xyz"
        for tags, symbols, block in gradient_frames(path):
            if not tags["system"].endswith("_ab"):
                continue
            if (tags["energy_unit"], tags["gradients_unit"]) != ("kcal/mol", "kcal/mol/A"):
                raise ValueError(f"{path}: unexpected units")
            try:
                s = v2.Structure(symbols, block[:, :3], int(tags["charge"]), 1, tags["system"])
            except ValueError as error:
                exclusions.append(dict(source=f"{stem}:{tags['system']}", reason=str(error)))
                continue
            split = split_of.get(s.identity)
            if split is None:
                unmatched += 1
                continue
            forces = -block[:, 3:] * v2.BOHR / v2.HARTREE_KCAL
            out = writers[split]
            out.write(f'{s.nat}\nenergy={float(tags["dft_energy"]) / v2.HARTREE_KCAL:.17g} charge={s.charge} '
                      f'multiplicity=1 NCIAtlas:{name}:{tags["system"]}\n')
            for symbol, r, f in zip(s.symbols, s.coords, forces):
                out.write(symbol + " " + " ".join(format(float(v), ".12g") for v in (*r, *f)) + "\n")
            frames[split] += 1
    for out in writers.values():
        out.close()

    per_subset = {}
    for r in records:
        if r["split"]:
            per_subset.setdefault(r["subset"], dict.fromkeys(v2.SPLITS, 0))[r["split"]] += 1
    summary = dict(new_reactions={s: sum(1 for r in records if r["split"] == s) for s in v2.SPLITS},
                   dropped_for_leakage=sum(1 for r in records if r["split"] is None), atlas_force_frames=frames,
                   force_frames_without_a_kept_energy=unmatched, per_subset=per_subset)
    (root / "provenance-v3.json").write_text(json.dumps(dict(
        summary=summary, sources=sources, exclusions=exclusions, split_rule=__doc__,
        licenses={"NCIAtlas": "CC-BY-4.0", "ACCDB (MGCDB84)": "GPL-3.0"},
        reactions=[dict(id=r["id"], split=r["split"], group=r["group"]) for r in records]), indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
