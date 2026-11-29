#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Fetch pinned public references; never execute GMTKN55's shell .res files.

Raw bytes, SHA256, citations, parsed records and exclusions remain auditable.
Molecular corpus: GMTKN55 and BOTNet (including rMD17 geometries), and the
psi4 non-covalent interaction databases (S22, S22by5, S66, S66by8, HBC6),
read without executing them (`psi4_database.py`) from the raw files
`fetch_nn_corpus_sources.py` placed under `<output>/raw/psi4/`.
Generated data are external artifacts; this script does not download weights.
"""
import argparse
import csv
import hashlib
import io
import json
import pathlib
import re
import tarfile
import urllib.request

import psi4_database

GMTKN = "8d485b37a1ca8837e395042671ca5ba4e0714691"
BOTNET = "29e6d467317e4b5967b7ea5cbee54de953fa0d45"
BOHR = 0.529177210903
HARTREE = 27.211386245988


def fetch(url, path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        temporary = path.with_suffix(path.suffix + ".partial")
        temporary.write_bytes(data)
        temporary.replace(path)
    data = path.read_bytes()
    records.append(dict(url=url, path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    return data


def brace_expand(value):
    match = re.search(r"\{([^{}]+)\}", value)
    if not match:
        if any(c in value for c in "$`;&|><()"):
            raise ValueError("unsupported shell expression")
        return [value]
    return [result for item in match[1].split(",")
            for result in brace_expand(value[:match.start()] + item + value[match.end():])]


def parse_reaction(line):
    # The only accepted grammar is literal species + integer coefficients +
    # one reference number. Unknown constructs are logged, never evaluated.
    match = re.fullmatch(r"\$tmer\s+(.+?)\s+x\s+(.+?)\s+\$w\s+([-+\d.eE]+)\s*(?:#.*)?", line.strip())
    if not match:
        raise ValueError("unsupported .res grammar")
    species = [s for token in match[1].split() for s in brace_expand(token.replace("/$f", ""))]
    coefficients = [int(x) for x in match[2].split()]
    if len(species) != len(coefficients):
        raise ValueError("coefficient count mismatch")
    return species, coefficients, float(match[3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--max-atoms", type=int, default=40)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    sources, exclusions, reactions, groups = [], [], [], {}
    raw = fetch(f"https://codeload.github.com/grimme-lab/GMTKN55/tar.gz/{GMTKN}", root/"raw/gmtkn55.tar.gz", sources)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        files = {m.name.split("/",1)[1]: archive.extractfile(m).read()
                 for m in archive.getmembers() if m.isfile() and "/" in m.name}
    structures = {}
    for path, data in sorted(files.items()):
        if not path.endswith("/.res"):
            continue
        subset = path.split("/")[0]
        for number, line in enumerate(data.decode().splitlines(), 1):
            if not line.strip().startswith("$tmer"):
                continue
            try:
                names, coefficients, reference = parse_reaction(line)
                if len(names) < 2:
                    raise ValueError("single-species reference unsupported by native reaction dataset; no missing species/label synthesized")
                ids = []
                for name in names:
                    key = f"{subset}/{name}"
                    xyz = files[key+"/struc.xyz"].decode()
                    lines = xyz.splitlines()
                    nat = int(lines[0])
                    if nat > args.max_atoms:
                        raise ValueError(f"{key}: {nat} atoms exceeds {args.max_atoms}")
                    charge = int(files.get(key+"/.CHRG", b"0").strip())
                    uhf = int(files.get(key+"/.UHF", b"0").strip())
                    atom_lines = [line.split() for line in lines[2:2+nat]]
                    if len(atom_lines) != nat or any(len(row)!=4 for row in atom_lines):
                        raise ValueError("invalid XYZ shape")
                    # Same composition/relative distances identify a geometry
                    # across source subsets, including rigid rotations.
                    pairs = sorted((min(a[0],b[0]), max(a[0],b[0]), round(sum((float(a[k])-float(b[k]))**2 for k in range(1,4))**.5, 5))
                                   for i,a in enumerate(atom_lines) for b in atom_lines[i+1:])
                    identity = hashlib.sha256(repr((sorted(a[0] for a in atom_lines),charge,uhf,pairs)).encode()).hexdigest()
                    structures[key] = dict(xyz=xyz, charge=charge, multiplicity=uhf+1, nat=nat, identity=identity)
                    ids.append(key)
                reactions.append(dict(id=f"{subset}:{number}", subset=subset, structures=ids,
                                      coefficients=coefficients, reference=reference, source=path, line=number,
                                      reference_method="GMTKN55 subset-specific; method mapping pending",
                                      method_verified=False))
            except (ValueError, KeyError) as error:
                exclusions.append(dict(source=path, line=number, reason=str(error)))
    # Union all shared non-atomic structures AND whole subsets. This keeps
    # conformer families and dissociation curves together conservatively.
    parent = {r["subset"]: r["subset"] for r in reactions}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for reaction in reactions:
        for key in reaction["structures"]:
            entry = structures[key]
            if entry["nat"] == 1:
                continue  # declared shared isolated-atom reference exception
            identity = entry["identity"]
            if identity in groups:
                parent[find(reaction["subset"])] = find(groups[identity])
            else:
                groups[identity] = reaction["subset"]
    unique = sorted({find(x) for x in parent}, key=lambda x: hashlib.sha256(("2026:"+x).encode()).hexdigest())
    count = len(unique)
    held = max(1, round(count*.1)) if count >= 3 else 0
    assignments = {x: "test" if i<held else "validation" if i<2*held else "train" for i,x in enumerate(unique)}
    for split in ("train", "validation", "test"):
        selected = [r for r in reactions if assignments[find(r["subset"])] == split]
        folder = root/"reactions"/split
        folder.mkdir(parents=True, exist_ok=True)
        manifest = ['[dataset]', f'name = "GMTKN55-{split}"', 'kind = "reaction"', 'energy_unit = "kcal/mol"']
        for subset in sorted({r["subset"] for r in selected}):
            subdir = folder/subset
            (subdir/"structures").mkdir(parents=True, exist_ok=True)
            rows = [r for r in selected if r["subset"]==subset]
            with (subdir/"reactions.csv").open("w", newline="") as out:
                writer = csv.writer(out)
                for r in rows:
                    writer.writerow([v for k,c in zip(r["structures"],r["coefficients"]) for v in (k.split("/",1)[1].replace("/","_"),c)]+[r["reference"]])
            for key in sorted({k for r in rows for k in r["structures"]}):
                s = structures[key]
                lines = s["xyz"].splitlines()
                lines[1] = f'charge={s["charge"]} multiplicity={s["multiplicity"]} provenance=GMTKN55:{GMTKN}:{key}'
                (subdir/"structures"/(key.split("/",1)[1].replace("/","_")+".xyz")).write_text("\n".join(lines)+"\n")
            manifest += ['', '[[subset]]', f'name = "{subset}"', f'structures = "{subset}/structures"', f'reactions = "{subset}/reactions.csv"']
        (folder/"manifest.toml").write_text("\n".join(manifest)+"\n")
    # BOTNet public train/test are retained. No random frame split is made:
    # reserve acac as validation chemistry, train on ethanol/methanol, and
    # use 3BPA as independent chemistry plus the published test trajectories.
    import ase.io
    force_records = []
    force_files = {
        "dataset_ethanol/train.xyz": "train", "dataset_ethanol/train_eth_meth.xyz": "train",
        "dataset_acac/train_300K.xyz": "validation", "dataset_acac/train_600K.xyz": "validation",
        "dataset_3BPA/train_300K.xyz": "test", "dataset_3BPA/train_mixedT.xyz": "test",
        "dataset_ethanol/test_MD.xyz": "test", "dataset_acac/test_MD_300K.xyz": "test",
        "dataset_3BPA/test_300K.xyz": "test",
    }
    force_outputs = {split: [] for split in ("train","validation","test")}
    seen = set()
    for name, split in sorted(force_files.items(), key=lambda item: (item[1] != "test", item[0])):
        path = root/"raw/botnet"/name
        fetch(f"https://raw.githubusercontent.com/davkovacs/BOTNet-datasets/{BOTNET}/{name}", path, sources)
        for index, atoms in enumerate(ase.io.iread(path)):
            positions = atoms.positions  # loader reads Angstrom; forces are Eh/bohr
            identity = hashlib.sha256(atoms.numbers.tobytes()+atoms.positions.round(7).tobytes()).hexdigest()
            if identity in seen:
                exclusions.append(dict(source=name, frame=index, reason="duplicate BOTNet frame; test partition takes precedence"))
                continue
            seen.add(identity)
            forces = atoms.get_forces()*BOHR/HARTREE
            labels = atoms.get_chemical_symbols()
            energy = atoms.get_potential_energy()/HARTREE
            lines = [str(len(atoms)), f'energy={energy:.17g} charge=0 multiplicity=1 BOTNet:{name}:{index}']
            lines += [symbol+" "+" ".join(format(float(v),".17g") for v in (*r,*f)) for symbol,r,f in zip(labels,positions,forces)]
            force_outputs[split].append("\n".join(lines)+"\n")
            force_records.append(dict(source=name, frame=index, split=split, identity=identity,
                                      nat=len(atoms), charge=0, multiplicity=1,
                                      reference_method=("PBE-D3/def2-SVP; ORCA VeryTightSCF" if "acac" in name else "method mapping pending"),
                                      method_verified="acac" in name,
                                      method_source="https://arxiv.org/html/2205.06643#the generic overlap value path.Sthe generic charge value paths"))
    for split, frames in force_outputs.items():
        folder=root/"forces"/split
        folder.mkdir(parents=True,exist_ok=True)
        (folder/"frames.xyz").write_text("".join(frames))
        (folder/"manifest.toml").write_text(f'[dataset]\nname="BOTNet-{split}"\nkind="frame"\nframes="frames.xyz"\n')
    # Audit the actual retained records, not only the requested assignments.
    splits_by_identity = {}
    for record in force_records:
        splits_by_identity.setdefault(record["identity"], set()).add(record["split"])
    assert all(len(v) == 1 for v in splits_by_identity.values()), "force duplicate leakage"
    reaction_splits = {}
    for reaction in reactions:
        split = assignments[find(reaction["subset"])]
        for key in reaction["structures"]:
            entry = structures[key]
            if entry["nat"] > 1:
                reaction_splits.setdefault(entry["identity"], set()).add(split)
    assert all(len(v) == 1 for v in reaction_splits.values()), "reaction geometry leakage"
    outputs = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
               for directory in (root/"forces", root/"reactions")
               for path in sorted(directory.rglob("*")) if path.is_file()}
    report = dict(sources=sources, exclusions=exclusions, reactions=reactions, force_records=force_records,
                  outputs_sha256=outputs,
                  geometry_split_audit="passed; chemical graph/family audit remains pending",
                  isolated_atom_reference_exception=True,
                  reaction_groups={s:dict(group=find(s),split=assignments[find(s)]) for s in parent},
                  units=dict(coordinates="angstrom",forces="Eh/bohr", energies="Eh", reactions="kcal/mol"),
                  licenses={"GMTKN55":"CC-BY-4.0", "BOTNet":"MIT"},
                  notes=["Force frames retain authentic absolute DFT energies for provenance; energy_weight=0 for force training.",
                         "Force validation/test includes disjoint chemistry; published test trajectories are test-only.",
                         "Psi4, MOR41, W4-17 and NIST expansion remains separate from this initial corpus."])
    # --- psi4 non-covalent interaction energies ---------------------------------
    # One reaction per dimer: E_int = E(dimer) - E(A) - E(B) with the monomers
    # at the dimer geometry (psi4's unCP definition), reference in kcal/mol from
    # the database's canonical BIND table. The split unit is the COMPLEX: a
    # dissociation curve (S22by5, S66by8, HBC6) and its equilibrium point in
    # S22/S66 share one complex and one split.
    psi4_family = {"S22": "S22", "S22by5": "S22", "S66": "S66", "S66by8": "S66", "HBC6": "HBC6"}
    psi4_records = []
    for database in ("S22", "S22by5", "S66", "S66by8", "HBC6", "NBC10"):
        path = root/"raw/psi4"/f"{database}.py"
        if not path.exists():
            exclusions.append(dict(source=f"psi4/{database}.py", reason="raw file absent (run fetch_nn_corpus_sources.py)"))
            continue
        data = path.read_bytes()
        sources.append(dict(url=f"psi4 share/psi4/databases/{database}.py (see raw/sources.json)",
                            path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        records, skipped = psi4_database.interaction_records(path)
        for reason in skipped:
            exclusions.append(dict(source=f"psi4/{database}.py", reason=reason))
        if database == "NBC10":
            exclusions.append(dict(source="psi4/NBC10.py", reason="geometries are Z-matrix templates filled by a loop "
                                   "(`% vars()`); not read without executing the module"))
            continue
        for record in records:
            label = record["reaction"].split("-", 1)[1]
            complex_id = label if database == "HBC6" else label.split("-")[0]
            if database == "HBC6":
                complex_id = label.rsplit("-", 1)[0]
            record["group"] = f"psi4:{psi4_family[database]}:{complex_id}"
            psi4_records.append(record)
    psi4_groups = sorted({r["group"] for r in psi4_records}, key=lambda g: hashlib.sha256(("2026:"+g).encode()).hexdigest())
    psi4_held = max(1, round(len(psi4_groups)*.1)) if len(psi4_groups) >= 3 else 0
    psi4_split = {g: "test" if i<psi4_held else "validation" if i<2*psi4_held else "train" for i,g in enumerate(psi4_groups)}
    psi4_rows = []
    for split in ("train", "validation", "test"):
        folder = root/"noncovalent"/split
        manifest = ['[dataset]', f'name = "psi4-{split}"', 'kind = "reaction"', 'energy_unit = "kcal/mol"']
        for database in sorted({r["database"] for r in psi4_records}):
            rows = [r for r in psi4_records if r["database"]==database and psi4_split[r["group"]]==split]
            if not rows:
                continue
            subdir = folder/database
            (subdir/"structures").mkdir(parents=True, exist_ok=True)
            with (subdir/"reactions.csv").open("w", newline="") as out:
                writer = csv.writer(out)
                for r in rows:
                    stem = r["reaction"].replace("/", "_")
                    names = [f"{stem}_dimer", f"{stem}_A", f"{stem}_B"]
                    texts = [r["dimer"], *r["monomers"]]
                    for name, text in zip(names, texts):
                        lines = text.splitlines()
                        lines[1] += f' provenance=psi4:{database}:{r["reaction"]}'
                        (subdir/"structures"/(name+".xyz")).write_text("\n".join(lines)+"\n")
                    writer.writerow([names[0], 1, names[1], -1, names[2], -1, r["reference"]])
                    psi4_rows.append(dict(id=r["reaction"], database=database, split=split, group=r["group"],
                                          reference=r["reference"], table=r["table"],
                                          reference_method=f"psi4 {database} canonical table {r['table']}",
                                          method_verified=False))
            manifest += ['', '[[subset]]', f'name = "{database}"', f'structures = "{database}/structures"',
                         f'reactions = "{database}/reactions.csv"']
        folder.mkdir(parents=True, exist_ok=True)
        (folder/"manifest.toml").write_text("\n".join(manifest)+"\n")
    assert all(len({psi4_split[r["group"]] for r in psi4_records if r["group"]==g}) == 1 for g in psi4_groups), \
        "psi4 complex leakage"
    report["psi4_reactions"] = psi4_rows
    report["licenses"]["psi4"] = "LGPL-3.0 (database files); values are cited numerical facts"
    report["notes"][-1] = "MOR41, W4-17 and NIST CCCBDB conversion remain separate from this corpus; NBC10 is excluded (see exclusions)."
    report["outputs_sha256"].update({str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                                     for path in sorted((root/"noncovalent").rglob("*")) if path.is_file()})
    (root/"provenance.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(dict(reactions=len(reactions),forces=len(force_records),psi4_reactions=len(psi4_rows),
                          psi4_complexes=len(psi4_groups),exclusions=len(exclusions),groups=count)))


if __name__ == "__main__":
    main()
