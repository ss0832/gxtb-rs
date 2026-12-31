#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""NN-xTB training corpus, v2: GMTKN55 + MOR41 + W4-17 + psi4 reactions, BOTNet + rMD17 frames.

Never executes a source file (GMTKN55/MOR41 `.res` are parsed by a literal grammar,
psi4 databases by `psi4_database.py`). Every raw file's SHA256, every exclusion and
every split decision is written to `provenance.json`.

SPLIT (the paper's style, system-wise and stratified by subset):
  * A split unit ("group") is a union of reactions that share a structure GEOMETRY
    of >= 3 heavy atoms, a psi4 complex (a dissociation curve and its equilibrium
    point), or the CHEMICAL FAMILY of their PRINCIPAL structure: the same bond graph
    (connectivity from covalent radii, Weisfeiler-Lehman hash, with charge and
    multiplicity) at any geometry, where the principal structure of a reaction is its
    largest species (the dimer of an interaction energy, the molecule of an
    atomization energy, the conformers of a conformer energy). Shared small
    geometries (< 3 heavy atoms: H2O, CH4, ...) and families shared only through a
    non-principal species (a reactant, a monomer) are not unions -- they would chain
    most of the corpus into one group -- and are REPORTED by the audit.
  * Within every subset, whole groups go to train/validation/test in a deterministic
    hashed order, each to the split furthest below its 85/5/10 target.
  * Force frames: a published TEST file is test-only; the frames of every other file
    are split 85/5/10 per file in the same deterministic way. Identical frames across
    sources (rMD17 frames that BOTNet already carries) are kept once, test first.

Dedupe: a W4-17 molecule whose geometry matches a GMTKN55 W4-11 structure (same
composition, sorted interatomic distances within 2e-3 A) is excluded with the
GMTKN55 entry kept.
"""
import argparse
import csv
import hashlib
import io
import json
import pathlib
import re
import tarfile
import zipfile

import numpy as np

import psi4_database

GMTKN = "8d485b37a1ca8837e395042671ca5ba4e0714691"
BOTNET = "29e6d467317e4b5967b7ea5cbee54de953fa0d45"
MOR41_TOP = "benchmark-MOR41-089ca8ea4b350e2024a2ed013aed4927cda72b9f"
ACCDB_TOP = "ACCDB-bd1f68947daab2370edccd4339cc0390dc562c29"
BOHR = 0.529177210903          # Angstrom per bohr
HARTREE_EV = 27.211386245988
HARTREE_KCAL = 627.5094740631
TARGET = (("train", 0.85), ("validation", 0.05), ("test", 0.10))
SPLITS = ("train", "validation", "test")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def order_key(text):
    return digest(("2026:" + text).encode())


def brace_expand(value):
    match = re.search(r"\{([^{}]+)\}", value)
    if not match:
        if any(c in value for c in "$`;&|><()"):
            raise ValueError("unsupported shell expression")
        return [value]
    return [result for item in match[1].split(",")
            for result in brace_expand(value[:match.start()] + item + value[match.end():])]


def parse_reaction(line):
    match = re.fullmatch(r"\$tmer\s+(.+?)\s+x\s+(.+?)\s+\$w\s+([-+\d.eE]+)\s*(?:#.*)?", line.strip())
    if not match:
        raise ValueError("unsupported .res grammar")
    species = [s for token in match[1].split() for s in brace_expand(token.replace("/$f", ""))]
    coefficients = [int(x) for x in match[2].split()]
    if len(species) != len(coefficients):
        raise ValueError("coefficient count mismatch")
    return species, coefficients, float(match[3])


# --- structures ---------------------------------------------------------------------------

# Covalent radii of Cordero et al., Dalton Trans. 2832 (2008), doi:10.1039/b801115j,
# in angstrom (carbon sp3; the low-spin values of Mn, Fe and Co): the table
# `ase.data.covalent_radii` carries. Written out so that the script needs numpy only.
SYMBOLS = ("X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
           "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
           "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm").split()
RADII = [0.2, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02,
         1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22, 1.22, 1.20, 1.19, 1.20, 1.20,
         1.16, 2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39, 1.39, 1.38, 1.39,
         1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87, 1.87,
         1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48, 1.40, 1.50, 1.50, 2.60, 2.21, 2.15,
         2.06, 2.00, 1.96, 1.90, 1.87, 1.80, 1.69]
NUMBERS = {symbol: z for z, symbol in enumerate(SYMBOLS)}
assert len(RADII) == len(SYMBOLS)


class Structure:
    """One geometry (Angstrom) with its charge and multiplicity."""

    def __init__(self, symbols, coords, charge, multiplicity, provenance):
        self.symbols = [s.capitalize() for s in symbols]
        self.coords = np.asarray(coords, dtype=float)
        self.charge = int(charge)
        self.multiplicity = int(multiplicity)
        self.provenance = provenance
        self.nat = len(self.symbols)
        z = [NUMBERS[s] for s in self.symbols]
        electrons = sum(z) - self.charge
        if (electrons + self.multiplicity - 1) % 2 != 0:
            raise ValueError(f"{provenance}: {electrons} electrons cannot have multiplicity {self.multiplicity}")
        d = np.linalg.norm(self.coords[:, None, :] - self.coords[None, :, :], axis=-1)
        self.distances = d
        pairs = sorted((min(a, b), max(a, b), round(float(d[i, j]), 5))
                       for i, a in enumerate(self.symbols) for j, b in enumerate(self.symbols) if j > i)
        self.identity = digest(repr((sorted(self.symbols), self.charge, self.multiplicity, pairs)).encode())
        self.heavy = sum(1 for s in self.symbols if s != "H")
        self.family = self._family(z, d)

    def _family(self, z, d):
        """Weisfeiler-Lehman hash of the bond graph (bond: d < 1.25 (r_i + r_j))."""
        n = self.nat
        neighbours = [[j for j in range(n) if j != i and d[i, j] < 1.25 * (RADII[z[i]] + RADII[z[j]])]
                      for i in range(n)]
        labels = [self.symbols[i] for i in range(n)]
        for _ in range(4):
            labels = [digest((labels[i] + "|" + ",".join(sorted(labels[j] for j in neighbours[i]))).encode())[:16]
                      for i in range(n)]
        return digest(repr((sorted(labels), self.charge, self.multiplicity)).encode())

    def xyz(self, comment):
        lines = [str(self.nat), comment]
        lines += [f"{s} {x:.10f} {y:.10f} {w:.10f}" for s, (x, y, w) in zip(self.symbols, self.coords)]
        return "\n".join(lines) + "\n"


def read_xyz_text(text, charge, multiplicity, provenance):
    lines = text.splitlines()
    nat = int(lines[0].split()[0])
    rows = [line.split() for line in lines[2:2 + nat]]
    if len(rows) != nat or any(len(row) < 4 for row in rows):
        raise ValueError(f"{provenance}: invalid XYZ shape")
    return Structure([r[0] for r in rows], [[float(v) for v in r[1:4]] for r in rows],
                     charge, multiplicity, provenance)


def same_geometry(a, b, tolerance=2.0e-3):
    if sorted(a.symbols) != sorted(b.symbols) or a.charge != b.charge or a.multiplicity != b.multiplicity:
        return False
    da = np.sort(a.distances[np.triu_indices(a.nat, 1)])
    db = np.sort(b.distances[np.triu_indices(b.nat, 1)])
    return da.shape == db.shape and (da.size == 0 or float(np.max(np.abs(da - db))) < tolerance)


# --- readers ------------------------------------------------------------------------------

def tar_files(path, top):
    with tarfile.open(path, "r:gz") as archive:
        return {m.name.split("/", 1)[1]: archive.extractfile(m).read()
                for m in archive.getmembers() if m.isfile() and "/" in m.name and m.name.startswith(top)}


def gmtkn_like(files, source, dataset, geometry_file, method, structures, reactions, exclusions, max_atoms):
    for path, data in sorted(files.items()):
        if not path.endswith(".res"):
            continue
        # Species are named relative to the `.res` file's directory.
        prefix = path.rsplit("/", 1)[0] if "/" in path else ""
        subset = prefix or dataset
        for number, line in enumerate(data.decode().splitlines(), 1):
            if not line.strip().startswith("$tmer"):
                continue
            try:
                names, coefficients, reference = parse_reaction(line)
                if len(names) < 2:
                    raise ValueError("single-species reference; no species or label is synthesized")
                keys = []
                for name in names:
                    folder = f"{prefix}/{name}" if prefix else name
                    key = f"{dataset}:{folder}"
                    if key not in structures:
                        text = files[f"{folder}/{geometry_file}"].decode()
                        charge = int(files.get(f"{folder}/.CHRG", b"0").strip() or 0)
                        uhf = int(files.get(f"{folder}/.UHF", b"0").strip() or 0)
                        structure = read_xyz_text(text, charge, uhf + 1, f"{source}:{name}")
                        if structure.nat > max_atoms:
                            raise ValueError(f"{name}: {structure.nat} atoms exceeds {max_atoms}")
                        structures[key] = structure
                    keys.append(key)
                comment = line.split("#", 1)[1].strip() if "#" in line else ""
                reactions.append(dict(id=f"{dataset}:{subset}:{number}", dataset=dataset, subset=subset,
                                      structures=keys, coefficients=coefficients, reference=reference,
                                      reference_method=method or comment or "subset-specific (see source)",
                                      source=f"{source}:{path}:{number}"))
            except (ValueError, KeyError) as error:
                exclusions.append(dict(source=f"{source}:{path}", line=number, reason=str(error)))


def w417(files, structures, reactions, exclusions, w411):
    rows = files["Databases/W4-17/DatasetEval.W4-17_kcal.csv"].decode().splitlines()
    for row in csv.reader(rows):
        if not row or not row[0].startswith("TAE"):
            continue
        pairs, reference = row[1:-1], float(row[-1])
        coefficients = [int(c) for c in pairs[0::2]]
        names = pairs[1::2]
        try:
            keys = []
            for name in names:
                key = f"W4-17:{name}"
                if key not in structures:
                    text = files[f"Geometries/{name}.xyz"].decode()
                    lines = text.splitlines()
                    charge, multiplicity = (int(v) for v in lines[1].split()[:2])
                    structures[key] = read_xyz_text(text, charge, multiplicity, f"ACCDB:{name}")
                keys.append(key)
            molecule = [k for k in keys if structures[k].nat > 1]
            duplicate = [(k, g) for k in molecule for g in w411 if same_geometry(structures[k], structures[g])]
            if duplicate:
                raise ValueError(f"duplicate of GMTKN55 {duplicate[0][1]} (W4-11 kept)")
            reactions.append(dict(id=f"W4-17:{row[0]}", dataset="W4-17", subset="W4-17", structures=keys,
                                  coefficients=coefficients, reference=reference,
                                  reference_method="W4 total atomization energy (ACCDB DatasetEval, kcal/mol)",
                                  source=f"ACCDB:{row[0]}"))
        except (ValueError, KeyError) as error:
            exclusions.append(dict(source=f"ACCDB:W4-17:{row[0]}", reason=str(error)))


# --- grouping and the stratified split ----------------------------------------------------

class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def stratified(units, subset_of, size_of):
    """Assign whole units per subset, each to the split furthest below its target."""
    assignment = {}
    subsets = sorted({s for u in units for s in subset_of(u)})
    for subset in subsets:
        members = sorted((u for u in units if subset in subset_of(u)), key=order_key)
        counts = dict.fromkeys(SPLITS, 0)
        for u in members:
            if u in assignment:
                counts[assignment[u]] += size_of(u, subset)
        for u in members:
            if u in assignment:
                continue
            size = size_of(u, subset)
            done = sum(counts.values()) + size
            split = max(TARGET, key=lambda t: t[1] * done - counts[t[0]])[0]
            assignment[u] = split
            counts[split] += size
    return assignment


def reaction_corpus(raw, max_atoms, raw_bytes, exclusions):
    """Every reaction with its structures, split and group (no file is written).

    `tools/scripts/prepare_nn_corpus_v3.py` imports this, so that its held-out
    reactions are the ones of this corpus.
    """
    reactions, structures = [], {}
    # GMTKN55, MOR41, W4-17 --------------------------------------------------------------------
    raw_bytes("gmtkn55.tar.gz")
    gmtkn = tar_files(raw / "gmtkn55.tar.gz", "GMTKN55")
    gmtkn_like(gmtkn, f"GMTKN55:{GMTKN}", "GMTKN55", "struc.xyz", None,
               structures, reactions, exclusions, max_atoms)
    raw_bytes("mor41.tar.gz")
    mor41 = tar_files(raw / "mor41.tar.gz", MOR41_TOP)
    gmtkn_like(mor41, "MOR41", "MOR41", "mol.xyz", "DLPNO-CCSD(T)/CBS (MOR41 .res)",
               structures, reactions, exclusions, max_atoms)
    for r in reactions:
        if r["dataset"] == "MOR41":
            r["subset"] = "MOR41"
    raw_bytes("accdb.tar.gz")
    accdb = tar_files(raw / "accdb.tar.gz", ACCDB_TOP)
    w411 = [k for k in structures if k.startswith("GMTKN55:W4-11/") and structures[k].nat > 1]
    w417(accdb, structures, reactions, exclusions, w411)

    # psi4 non-covalent ---------------------------------------------------------------------------
    psi4_family = {"S22": "S22", "S22by5": "S22", "S66": "S66", "S66by8": "S66", "HBC6": "HBC6"}
    for database in ("S22", "S22by5", "S66", "S66by8", "HBC6"):
        path = raw / "psi4" / f"{database}.py"
        if not path.exists():
            exclusions.append(dict(source=f"psi4/{database}.py", reason="raw file absent"))
            continue
        raw_bytes(f"psi4/{database}.py")
        records, skipped = psi4_database.interaction_records(path)
        exclusions += [dict(source=f"psi4/{database}.py", reason=reason) for reason in skipped]
        for record in records:
            label = record["reaction"].split("-", 1)[1]
            complex_id = label.rsplit("-", 1)[0] if database == "HBC6" else label.split("-")[0]
            keys = []
            for role, text in zip(("dimer", "A", "B"), [record["dimer"], *record["monomers"]]):
                lines = text.splitlines()
                charge, multiplicity = 0, 1
                for token in lines[1].split():
                    if token.startswith("charge="):
                        charge = int(token.split("=")[1])
                    if token.startswith("multiplicity="):
                        multiplicity = int(token.split("=")[1])
                key = f"psi4:{database}:{record['reaction']}:{role}"
                structures[key] = read_xyz_text(text, charge, multiplicity, key)
                keys.append(key)
            reactions.append(dict(id=f"psi4:{database}:{record['reaction']}", dataset="psi4", subset=database,
                                  structures=keys, coefficients=[1, -1, -1], reference=record["reference"],
                                  reference_method=f"psi4 {database} canonical table {record['table']}",
                                  source=f"psi4:{database}", complex=f"psi4:{psi4_family[database]}:{complex_id}"))

    # groups: geometry, psi4 complex, the principal structure's chemical family ----------------------
    groups = UnionFind()
    by_identity, by_family = {}, {}
    for r in reactions:
        groups.find(r["id"])
        if "complex" in r:
            groups.union(r["id"], r["complex"])
        largest = max(structures[k].nat for k in r["structures"])
        r["principal"] = [k for k in r["structures"] if structures[k].nat == largest and largest > 1]
        for key in r["structures"]:
            s = structures[key]
            if s.nat > 1 and s.heavy >= 3:
                by_identity.setdefault(s.identity, []).append(r["id"])
        for key in r["principal"]:
            by_family.setdefault(structures[key].family, []).append(r["id"])
    for members in list(by_identity.values()) + list(by_family.values()):
        for other in members[1:]:
            groups.union(members[0], other)
    group_of = {r["id"]: groups.find(r["id"]) for r in reactions}
    members_of = {}
    for r in reactions:
        members_of.setdefault(group_of[r["id"]], []).append(r)
    subset_of = lambda g: {f'{r["dataset"]}:{r["subset"]}' for r in members_of[g]}
    size_of = lambda g, subset: sum(1 for r in members_of[g] if f'{r["dataset"]}:{r["subset"]}' == subset)
    assignment = stratified(list(members_of), subset_of, size_of)
    for r in reactions:
        r["split"] = assignment[group_of[r["id"]]]
        r["group"] = group_of[r["id"]]

    return reactions, structures, members_of


def read_frames(path):
    """The frames of an extended-XYZ file with an `energy=` tag and force columns:
    `(symbols, coordinates, energy, forces)` in the file's own units."""
    lines = path.read_text().splitlines()
    cursor = 0
    while cursor < len(lines):
        if not lines[cursor].strip():
            cursor += 1
            continue
        nat, comment = int(lines[cursor]), lines[cursor + 1]
        properties = re.search(r"Properties=(\S+)", comment)
        fields, column = {}, 0
        for name, _, width in zip(*[iter(properties[1].split(":"))] * 3):
            fields[name] = (column, column + int(width))
            column += int(width)
        rows = [line.split() for line in lines[cursor + 2:cursor + 2 + nat]]
        force = next(k for k in ("forces", "force") if k in fields)
        block = lambda name: np.array([[float(v) for v in row[slice(*fields[name])]] for row in rows])
        energy = float(re.search(r"(?:^|\s)energy=(\S+)", comment)[1])
        yield [row[fields["species"][0]] for row in rows], block("pos"), energy, block(force)
        cursor += 2 + nat


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--max-atoms", type=int, default=40)
    parser.add_argument("--rmd17-split", default="01")
    args = parser.parse_args()
    raw, root = args.raw.resolve(), args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    sources, exclusions = [], []

    def raw_bytes(relative):
        data = (raw / relative).read_bytes()
        sources.append(dict(path=str(raw / relative), bytes=len(data), sha256=digest(data)))
        return data

    reactions, structures, members_of = reaction_corpus(raw, args.max_atoms, raw_bytes, exclusions)

    # write the reaction datasets ------------------------------------------------------------------
    for split in SPLITS:
        for kind, datasets in (("reactions", ("GMTKN55", "MOR41", "W4-17")), ("noncovalent", ("psi4",))):
            folder = root / kind / split
            manifest = ['[dataset]', f'name = "{kind}-{split}"', 'kind = "reaction"', 'energy_unit = "kcal/mol"']
            selected = [r for r in reactions if r["split"] == split and r["dataset"] in datasets]
            for subset in sorted({(r["dataset"], r["subset"]) for r in selected}):
                name = f"{subset[0]}_{subset[1]}".replace("/", "_").replace(":", "_")
                subdir = folder / name
                (subdir / "structures").mkdir(parents=True, exist_ok=True)
                rows = [r for r in selected if (r["dataset"], r["subset"]) == subset]
                stem = lambda key: key.split(":", 1)[1].replace("/", "_").replace(":", "_")
                with (subdir / "reactions.csv").open("w", newline="") as out:
                    writer = csv.writer(out)
                    for r in rows:
                        writer.writerow([v for k, c in zip(r["structures"], r["coefficients"]) for v in (stem(k), c)]
                                        + [r["reference"]])
                for key in sorted({k for r in rows for k in r["structures"]}):
                    s = structures[key]
                    comment = f"charge={s.charge} multiplicity={s.multiplicity} provenance={s.provenance}"
                    (subdir / "structures" / (stem(key) + ".xyz")).write_text(s.xyz(comment))
                manifest += ['', '[[subset]]', f'name = "{name}"', f'structures = "{name}/structures"',
                             f'reactions = "{name}/reactions.csv"']
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "manifest.toml").write_text("\n".join(manifest) + "\n")

    # force frames: BOTNet and rMD17 ethanol -------------------------------------------------------
    botnet_files = {
        "dataset_ethanol/train.xyz": False, "dataset_ethanol/train_eth_meth.xyz": False,
        "dataset_acac/train_300K.xyz": False, "dataset_acac/train_600K.xyz": False,
        "dataset_3BPA/train_300K.xyz": False, "dataset_3BPA/train_mixedT.xyz": False,
        "dataset_ethanol/test_MD.xyz": True, "dataset_acac/test_MD_300K.xyz": True,
        "dataset_3BPA/test_300K.xyz": True,
    }
    frames = []  # dict(source, index, symbols, coords (A), energy (Eh), forces (Eh/bohr), test, method)
    for name, published_test in botnet_files.items():
        raw_bytes(f"botnet/{name}")
        for index, (symbols, coords, energy, forces) in enumerate(read_frames(raw / "botnet" / name)):
            frames.append(dict(source=f"BOTNet:{name}", subset=f"BOTNet:{name}", index=index,
                               symbols=symbols, coords=coords,
                               energy=energy / HARTREE_EV,
                               forces=forces * BOHR / HARTREE_EV, test=published_test,
                               method=("PBE-D3/def2-SVP; ORCA VeryTightSCF" if "acac" in name else
                                       "PBE/def2-SVP (rMD17)" if "ethanol" in name else "see BOTNet (3BPA)")))
    # rMD17 lives on figshare; a machine that cannot reach it builds the rest.
    if (raw / "rmd17" / "rmd17_ethanol.npz").exists():
        raw_bytes("rmd17/rmd17_ethanol.npz")
        raw_bytes("rmd17/splits.zip")
        data = np.load(raw / "rmd17" / "rmd17_ethanol.npz")
        symbols = [SYMBOLS[int(z)] for z in data["nuclear_charges"]]
        with zipfile.ZipFile(raw / "rmd17" / "splits.zip") as archive:
            index_sets = {kind: [int(float(v)) for v in archive.read(f"splits/index_{kind}_{args.rmd17_split}.csv")
                                 .decode().split()] for kind in ("train", "test")}
        for kind, indices in index_sets.items():
            for index in indices:
                frames.append(dict(source=f"rMD17:ethanol:{kind}_{args.rmd17_split}", subset=f"rMD17:ethanol:{kind}",
                                   index=index, symbols=symbols, coords=data["coords"][index].copy(),
                                   energy=float(data["energies"][index]) / HARTREE_KCAL,
                                   forces=data["forces"][index] * BOHR / HARTREE_KCAL, test=(kind == "test"),
                                   method="PBE/def2-SVP (rMD17; ORCA)"))
    else:
        exclusions.append(dict(source="rMD17", reason="raw files absent"))
    # Dedupe (1e-5 A), published tests first; then the per-file stratified frame split.
    seen, kept = {}, []
    for frame in sorted(frames, key=lambda f: (not f["test"], f["source"], f["index"])):
        identity = digest(repr((frame["symbols"], np.round(frame["coords"], 5).tolist())).encode())
        frame["identity"] = identity
        if identity in seen:
            exclusions.append(dict(source=frame["source"], frame=frame["index"],
                                   reason=f"identical frame already kept from {seen[identity]}"))
            continue
        seen[identity] = f'{frame["source"]}:{frame["index"]}'
        kept.append(frame)
    for frame in kept:
        frame["key"] = f'{frame["source"]}:{frame["index"]}'
    frame_by_key = {f["key"]: f for f in kept}
    assignment = stratified([f["key"] for f in kept if not f["test"]],
                            lambda k: {frame_by_key[k]["subset"]}, lambda k, s: 1)
    for frame in kept:
        frame["split"] = "test" if frame["test"] else assignment[frame["key"]]
    for split in SPLITS:
        folder = root / "forces" / split
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "frames.xyz").open("w") as out:
            for f in (f for f in kept if f["split"] == split):
                # The provenance is a bare token: the frame reader treats every
                # `key=value` as a reference tag and refuses unknown ones.
                out.write(f'{len(f["symbols"])}\nenergy={f["energy"]:.17g} charge=0 multiplicity=1 '
                          f'{f["key"]}\n')
                for s, r, g in zip(f["symbols"], f["coords"], f["forces"]):
                    out.write(s + " " + " ".join(format(float(v), ".17g") for v in (*r, *g)) + "\n")
        (folder / "manifest.toml").write_text(f'[dataset]\nname="forces-{split}"\nkind="frame"\nframes="frames.xyz"\n')

    # the audit ------------------------------------------------------------------------------------
    geometry_splits, principal_splits, family_splits = {}, {}, {}
    for r in reactions:
        for key in r["structures"]:
            s = structures[key]
            if s.nat == 1:
                continue
            geometry_splits.setdefault(s.identity, dict(splits=set(), heavy=s.heavy, example=key))["splits"].add(r["split"])
            family_splits.setdefault(s.family, dict(splits=set(), heavy=s.heavy, example=key))["splits"].add(r["split"])
        for key in r["principal"]:
            principal_splits.setdefault(structures[key].family, set()).add(r["split"])
    frame_splits = {}
    for f in kept:
        frame_splits.setdefault(f["identity"], set()).add(f["split"])
    assert all(len(v["splits"]) == 1 for v in geometry_splits.values() if v["heavy"] >= 3), "geometry leakage"
    assert all(len(v) == 1 for v in principal_splits.values()), "principal chemical family leakage"
    assert all(len(v) == 1 for v in frame_splits.values()), "force frame leakage"
    small_shared = sorted(((v["example"], v["heavy"], sorted(v["splits"])) for v in geometry_splits.values()
                           if v["heavy"] < 3 and len(v["splits"]) > 1))
    # Families shared only through a NON-principal species (a reactant, a monomer):
    # which evaluation reactions contain a family some training reaction also contains.
    train_families = {structures[k].family for r in reactions if r["split"] == "train"
                      for k in r["structures"] if structures[k].nat > 1}
    shared_reactant = {split: sum(1 for r in reactions if r["split"] == split
                                  and any(structures[k].nat > 1 and structures[k].family in train_families
                                          for k in r["structures"]))
                       for split in ("validation", "test")}
    sizes = sorted((len(m) for m in members_of.values()), reverse=True)
    per_subset = {}
    for r in reactions:
        per_subset.setdefault(f'{r["dataset"]}:{r["subset"]}', dict.fromkeys(SPLITS, 0))[r["split"]] += 1
    frames_per_subset = {}
    for f in kept:
        frames_per_subset.setdefault(f["subset"], dict.fromkeys(SPLITS, 0))[f["split"]] += 1
    outputs = {str(p.relative_to(root)): digest(p.read_bytes())
               for directory in ("reactions", "noncovalent", "forces")
               for p in sorted((root / directory).rglob("*")) if p.is_file()}
    audit = dict(
        geometry="no geometry of >= 3 heavy atoms in two splits",
        chemical_family="no PRINCIPAL-structure bond-graph family (a reaction's largest species: the "
                        "dimer, the molecule of an atomization energy, a conformer set) in two splits",
        small_geometry_exception=[dict(example=e, heavy_atoms=h, splits=s) for e, h, s in small_shared],
        evaluation_reactions_sharing_a_family_with_train_through_any_species=shared_reactant,
        frames="no frame in two splits; identical frames across sources kept once (tests first)",
        largest_groups=sizes[:10], groups=len(sizes),
        reactions_per_subset=per_subset, frames_per_subset=frames_per_subset)
    report = dict(sources=sources, exclusions=exclusions, audit=audit, outputs_sha256=outputs,
                  reactions=[{k: v for k, v in r.items()} for r in reactions],
                  frames=[dict(key=f["key"], split=f["split"], identity=f["identity"], method=f["method"])
                          for f in kept],
                  units=dict(coordinates="angstrom", forces="Eh/bohr", energies="Eh", reactions="kcal/mol"),
                  licenses={"GMTKN55": "CC-BY-4.0", "BOTNet": "MIT", "MOR41": "see source repository",
                            "ACCDB (W4-17)": "see source repository", "rMD17": "CC0 (figshare)",
                            "psi4": "LGPL-3.0 (database files)"},
                  split_rule=__doc__)
    (root / "provenance.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps(dict(reactions=len(reactions), frames=len(kept), exclusions=len(exclusions),
                          groups=len(sizes), largest_groups=sizes[:5],
                          small_geometry_exception=len(small_shared), shared_reactant=shared_reactant,
                          reaction_splits={s: sum(1 for r in reactions if r["split"] == s) for s in SPLITS},
                          frame_splits={s: sum(1 for f in kept if f["split"] == s) for s in SPLITS})))


if __name__ == "__main__":
    main()
