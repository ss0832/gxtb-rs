#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Read-only source comparison for the 97 CPCM-X-derived solvation assets."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
from pathlib import Path

CRS_KEYS = ("rav", "aprime", "fcorr", "chb", "shb", "aeff", "lambda", "omega", "eta", "shift")
ELEMENTS = "h he li be b c n o f ne na mg al si p s cl ar k ca sc ti v cr mn fe co ni cu zn ga ge as se br kr rb sr y zr nb mo tc ru rh pd ag cd in sn sb te i xe cs ba la ce pr nd pm sm eu gd tb dy ho er tm yb lu hf ta w re os ir pt au hg tl pb bi po at rn fr ra ac th pa u np pu am cm bk cf es fm md no lr rf db sg bh hs mt ds rg cn nh fl mc lv ts og".split()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bits(value):
    return struct.pack("<d", float(value))


def payload(path):
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]


def source_surface(path):
    sections = {}
    active = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("$"):
            active = line.strip()
            sections.setdefault(active, [])
        elif active is not None and line.strip() and not line.lstrip().startswith("#"):
            sections[active].append(line.split())
    atoms = []
    for row in sections["$coord_rad"]:
        if len(row) != 6:
            raise ValueError(f"{path.name}: unexpected atom layout")
        index = int(row[0])
        if index != len(atoms) + 1:
            raise ValueError(f"{path.name}: nonconsecutive atom")
        atoms.append((index, row[4].lower(), *map(float, row[1:4])))
    segments = []
    for row in sections["$segment_information"]:
        if len(row) != 9:
            raise ValueError(f"{path.name}: unexpected segment layout")
        index, owner = int(row[0]), int(row[1])
        if index != len(segments) + 1 or not 1 <= owner <= len(atoms):
            raise ValueError(f"{path.name}: invalid segment identity")
        segments.append((owner, *map(float, row[2:5]), float(row[6]), float(row[7])))
    return atoms, segments


def sections(path):
    result = {}
    active = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            active = line.split()[0]
            result.setdefault(active, [])
        elif line.strip():
            if active is None:
                raise ValueError(f"{path.name}: data outside a section")
            result[active].append(line.split())
    return result


def sparse_smd(path):
    parts = sections(path)
    expected, source_count, omitted_zeros = {}, 0, 0
    for row in parts["#Zk"]:
        if len(row) != 2:
            raise ValueError("invalid atomic tension row")
        key = ("sigma_z", row[0].lower())
        value = float(row[1])
        expected[key] = value
        source_count += 1
    for section, target in (("#Zkk", "sigma_zz"), ("#rzkk", "r_zz"), ("#drzkk", "dr_zz")):
        rows = parts[section]
        labels = [row[0].lower() for row in rows]
        for row in rows:
            if len(row) != len(rows) + 1:
                raise ValueError(f"{path.name}: non-square {section}")
            for label, token in zip(labels, row[1:]):
                value = float(token)
                source_count += 1
                if value != 0.0:
                    expected[(target, row[0].lower(), label)] = value
                else:
                    omitted_zeros += 1
    nc = parts["#NC3"]
    if len(nc) != 3 or any(len(row) != 1 for row in nc):
        raise ValueError(f"{path.name}: malformed NC3")
    for key, row in zip(("sigma_nc3", "r_nc3", "dr_nc3"), nc):
        expected[(key,)] = float(row[0])
        source_count += 1
    return expected, source_count, omitted_zeros


def source_metadata(path):
    text = re.sub(r"!.*", "", path.read_text(encoding="utf-8"))
    mass_block = re.search(r"atomicMassNist\s*\(1:118\)\s*=\s*\[(.*?)\]", text, re.S).group(1)
    masses = [float(token) for token in re.findall(r"([-+0-9.eE]+)_wp", mass_block)]
    if len(masses) != 118:
        raise ValueError("expected 118 source atomic masses")
    name_block = text.split("function solvent_name(solvent)", 1)[1].split("end function solvent_name", 1)[0]
    aliases = {}
    for names, canonical in re.findall(r"(?:^|\n)\s*case\s*\(([^)]*)\)\s*solvent_name\s*=\s*'([^']*)'", name_block, re.I):
        for alias in re.findall(r"'([^']*)'", names):
            if alias != canonical:
                aliases[alias] = canonical
    density_block = text.split("function density(solvent)", 1)[1].split("end function density", 1)[0]
    densities = {}
    for names, value in re.findall(r"(?:^|\n)\s*case\s*\(([^)]*)\)\s*density\s*=\s*([-+0-9.eE]+)_wp", density_block, re.I):
        for name in re.findall(r"'([^']*)'", names):
            densities[name] = float(value)
    default = float(re.search(r"case\s+default\s*density\s*=\s*([-+0-9.eE]+)_wp", density_block, re.I).group(1))
    return dict(zip(ELEMENTS, masses)), aliases, densities, default


def check_covalent_radii(root, upstream):
    """Compare the embedded 22 radii without reading any TSV/DAT assets.

    The caller verifies its pinned source lock before invoking this reader.
    """
    root, upstream = Path(root), Path(upstream)
    init = (upstream / "src/cpcmx/initialize.f90").read_text(encoding="utf-8")
    cov_block = init.split("subroutine setup_cov", 1)[1].split("end subroutine setup_cov", 1)[0]
    source_cov = [(symbol, float(value)) for value, symbol in re.findall(
        r"data1%param\s*=\s*([-+0-9.]+)_wp\s*call\s+dict_(?:create|add_key)\(cov_r,\s*'([^']+)'", cov_block, re.I)]
    if [symbol for symbol, value in source_cov] != ELEMENTS[:22]:
        raise ValueError("unexpected covalent-radius element order")
    local_cov_path = root / "src/solvation/cosmors.rs"
    local_match = re.search(r"const COVALENT_RADII:\s*\[f64;\s*22\]\s*=\s*\[(.*?)\]", local_cov_path.read_text(encoding="utf-8"), re.S)
    if local_match is None:
        raise ValueError("expected the declared 22-entry COVALENT_RADII array")
    local_cov = [float(token.strip()) for token in local_match.group(1).split(",") if token.strip()]
    if len(local_cov) != 22:
        raise ValueError("COVALENT_RADII has a different literal entry count")
    changed = [i for i, (a, (_, b)) in enumerate(zip(local_cov, source_cov)) if bits(a) != bits(b)]
    return {"path": "src/solvation/cosmors.rs", "symbol": "COVALENT_RADII",
            "file_sha256": sha(local_cov_path.read_bytes()), "source_file": "src/cpcmx/initialize.f90",
            "source_symbol": "setup_cov", "count": 22, "bit_differences": len(changed),
            "changed_indices_0based": changed}


def check_cpcmx(root, upstream):
    root, upstream = Path(root), Path(upstream)
    local_dir = root / "data/parameters/solvation/cosmors"
    inputs = set()
    def use(relative):
        inputs.add(relative)
        return upstream / relative
    globals_text = use("src/cpcmx/globals.f90").read_text(encoding="utf-8")
    btoa = float(re.search(r"\bBtoA\s*=\s*([-+0-9.eE]+)", globals_text, re.I).group(1))
    init = use("src/cpcmx/initialize.f90").read_text(encoding="utf-8")
    masses, aliases, densities, default_density = source_metadata(use("src/cpcmx/data.f90"))
    tables, surfaces = [], {}
    local_names = {p.stem for p in (local_dir / "segments").glob("*.tsv")}
    source_names = {p.stem for p in (upstream / "DB/gtb").glob("*.cosmo")}
    if len(local_names) != 88 or local_names != source_names:
        raise ValueError("the local and upstream 88-surface name sets differ")

    def table_record(local, source_files, family):
        relative = local.relative_to(root).as_posix()
        return {"path": relative, "family": family, "file_sha256": sha(local.read_bytes()),
                "source_files": source_files}

    for name in sorted(local_names):
        source_relative = f"DB/gtb/{name}.cosmo"
        atoms, segments = source_surface(use(source_relative))
        surfaces[name] = (atoms, segments)
        local = local_dir / "segments" / f"{name}.tsv"
        expected, raw_values, rounded_values = [], [], []
        for index, element, x, y, z in atoms:
            xyz = [x * btoa, y * btoa, z * btoa]
            expected.append("\t".join(["atom", str(index), element, *(f"{v:.10f}" for v in xyz)]))
            raw_values.extend(xyz)
            rounded_values.extend(float(f"{v:.10f}") for v in xyz)
        for owner, x, y, z, area, density in segments:
            values = [x * btoa, y * btoa, z * btoa, area, density]
            expected.append("\t".join(["segment", str(owner), *(f"{v:.8f}" for v in values)]))
            raw_values.extend(values)
            rounded_values.extend(float(f"{v:.8f}") for v in values)
        actual = payload(local)
        if len(actual) != len(expected):
            raise ValueError(f"{name}: different number of surface rows")
        changed_rows = [i for i, (a, b) in enumerate(zip(actual, expected)) if a != b]
        actual_values = []
        identity_differences = []
        for i, (a, b) in enumerate(zip(actual, expected)):
            fields, expected_fields = a.split("\t"), b.split("\t")
            first_numeric = 3 if fields[0] == "atom" else 2
            if fields[:first_numeric] != expected_fields[:first_numeric]:
                identity_differences.append(i)
            actual_values.extend(float(token) for token in fields[first_numeric:])
        if len(actual_values) != len(rounded_values):
            raise ValueError(f"{name}: different number of numeric fields")
        differences = [i for i, (a, b) in enumerate(zip(actual_values, rounded_values)) if bits(a) != bits(b)]
        record = table_record(local, [source_relative, "src/cpcmx/globals.f90", "src/cpcmx/initialize.f90"], "cosmo_surface")
        record.update({
            "atoms": len(atoms), "segments": len(segments), "compared_numeric_values": len(actual_values),
            "transform": "Source atom/segment XYZ times the printed BtoA=0.529177; atom XYZ formatted .10f; segment XYZ, area, charge-density formatted .8f; atom identities and row order preserved",
            "transform_scope": "Decimal-source transformation, not a claim about Fortran compiler rounding of an unsuffixed real literal",
            "changed_rows_0based": changed_rows, "identity_difference_rows_0based": identity_differences,
            "bit_differences_after_transform": len(differences), "changed_numeric_indices_0based": differences,
            "quantized_numeric_values": sum(bits(a) != bits(b) for a, b in zip(raw_values, rounded_values)),
            "max_absolute_quantization": max((abs(a - b) for a, b in zip(raw_values, rounded_values)), default=0),
            "status": "source_transform_verified" if not changed_rows and not differences else "source_difference_found",
        })
        tables.append(record)

    for method in ("gtb", "xtb"):
        for target_kind, source_kind in (("water", "h2o"), ("other", "ot")):
            source_relative = f"DB/{method}/crs.param_{source_kind}"
            values = [float(token) for token in use(source_relative).read_text(encoding="utf-8").split()]
            if len(values) != 10:
                raise ValueError("expected ten COSMO-RS fitted constants")
            expected = dict(zip(CRS_KEYS, values))
            local = local_dir / f"crs_{method}_{target_kind}.tsv"
            rows = payload(local)
            actual = {row.split()[0]: float(row.split()[1]) for row in rows}
            if len(rows) != 10 or len(actual) != 10:
                raise ValueError(f"{local.name}: duplicate or missing CRS fields")
            if set(actual) != set(expected):
                raise ValueError("CRS field names differ")
            changed = [key for key in CRS_KEYS if bits(actual[key]) != bits(expected[key])]
            record = table_record(local, [source_relative, "src/cpcmx/initialize.f90"], "cosmors_fit")
            record.update({"compared_numeric_values": 10, "bit_differences": len(changed), "changed_keys": changed,
                           "transform": "Ten source lines assigned in initialize_param_crs read order",
                           "status": "source_values_verified" if not changed else "source_difference_found"})
            tables.append(record)
        source_relative = f"DB/{method}/smd_h2o"
        expected, source_count, zeros = sparse_smd(use(source_relative))
        local = local_dir / f"smd_{method}_water.tsv"
        actual = {}
        for row in payload(local):
            fields = row.split()
            key = tuple(fields[:-1])
            if key in actual:
                raise ValueError("duplicate sparse SMD key")
            actual[key] = float(fields[-1])
        changed = [list(key) for key in set(actual) & set(expected) if bits(actual[key]) != bits(expected[key])]
        missing, extra = [list(k) for k in set(expected) - set(actual)], [list(k) for k in set(actual) - set(expected)]
        record = table_record(local, [source_relative], "smd_water")
        record.update({"source_numeric_values": source_count, "compared_numeric_values": len(expected),
                       "omitted_explicit_zero_matrix_entries": zeros, "bit_differences": len(changed),
                       "changed_keys": sorted(changed), "missing_keys": sorted(missing), "extra_keys": sorted(extra),
                       "transform": "Explicit atomic values, nonzero matrix entries keyed by source row/column element order, and all three NC3 values; omitted matrix zeros use the local default-zero lookup",
                       "status": "source_values_verified" if not changed and not missing and not extra else "source_difference_found"})
        tables.append(record)
        source_relative = f"DB/{method}/smd_ot"
        source = use(source_relative).read_bytes()
        local = local_dir / f"smd_{method}_other.dat"
        local_lines = local.read_bytes().split(b"\n")
        if len(local_lines) < 4 or not all(line.startswith(b"#") for line in local_lines[:3]):
            raise ValueError(f"{local.name}: expected three local comment lines")
        body = b"\n".join(local_lines[3:])
        number_count = 0
        for row in payload(use(source_relative)):
            for token in row.split():
                try:
                    float(token)
                except ValueError:
                    continue
                number_count += 1
        record = table_record(local, [source_relative], "smd_other")
        record.update({"source_bytes": len(source), "local_prefix_comment_lines": 3,
                       "body_byte_identical": source == body,
                       "compared_numeric_values": number_count,
                       "transform": "Three local provenance comment lines prepended; source body unchanged",
                       "status": "source_body_byte_verified" if source == body else "source_difference_found"})
        tables.append(record)

    local = local_dir / "solvents.tsv"
    records, local_aliases = {}, {}
    for row in payload(local):
        fields = row.split("\t")
        if fields[0] == "alias":
            if len(fields) != 3 or fields[1] in local_aliases:
                raise ValueError("invalid or duplicate solvent alias")
            local_aliases[fields[1]] = fields[2]
        else:
            if len(fields) != 6 or fields[0] in records:
                raise ValueError("invalid solvent metadata row")
            records[fields[0]] = fields[1:]
    if set(records) != local_names:
        raise ValueError("catalogue/surface names differ")
    differences = []
    expected_aliases = {alias: name for alias, name in aliases.items() if name in local_names}
    for name, fields in sorted(records.items()):
        atoms, segments = surfaces[name]
        density = densities.get(name, default_density)
        mass = sum(masses[row[1]] for row in atoms)
        area = sum(row[4] for row in segments)
        expected = [f"{density:.4f}", f"{mass:.6f}", f"{area:.6f}", str(len(segments)), str(len(atoms))]
        for key, old, new in zip(("density_kg_m3", "molar_mass_amu", "cosmo_area_A2", "segments", "atoms"), fields, expected):
            if bits(float(old)) != bits(float(new)):
                differences.append({"solvent": name, "field": key, "local": float(old), "source_derived": float(new)})
    missing_aliases = {k: v for k, v in expected_aliases.items() if k not in local_aliases}
    extra_aliases = {k: v for k, v in local_aliases.items() if k not in expected_aliases}
    changed_aliases = {k: {"local": v, "upstream": expected_aliases[k]} for k, v in local_aliases.items()
                       if k in expected_aliases and v != expected_aliases[k]}
    record = table_record(local, ["src/cpcmx/data.f90"] + [f"DB/gtb/{name}.cosmo" for name in sorted(local_names)], "solvent_metadata")
    record.update({"solvents": len(records), "compared_numeric_values": 5 * len(records),
                   "numeric_differences": differences, "local_alias_count": len(local_aliases),
                   "expected_alias_count_for_shipped_solvents": len(expected_aliases),
                   "missing_aliases": missing_aliases, "extra_aliases": extra_aliases, "changed_aliases": changed_aliases,
                   "transform": "density case values, source atomic masses summed over atom lists, source segment areas summed, explicit counts; densities .4f, mass/area .6f; quoted Fortran case aliases parsed without splitting embedded commas",
                   "status": "source_values_verified" if not (differences or missing_aliases or extra_aliases or changed_aliases) else "source_difference_found"})
    tables.append(record)

    covalent = check_covalent_radii(root, upstream)
    return {
        "schema_version": 1,
        "source": {"name": "CPCM-X", "version": "1.1.0", "repository": "https://github.com/grimme-lab/CPCM-X",
                   "archive_sha256": "1451dd1d847ea2b147264be829d682f153d45c8657fc09d272e6347f2c6882fe",
                   "archive_declared_commit": "e7f894c76d41ee1f703cf6f03e931cbcf046bc7f"},
        "comparison_script_sha256": sha(Path(__file__).read_bytes()),
        "files": {relative: sha((upstream / relative).read_bytes()) for relative in sorted(inputs)},
        "tables": tables,
        "additional_embedded_table": covalent,
        "summary": {"compared_table_files": len(tables), "source_input_files": len(inputs),
                    "source_input_bytes": sum((upstream / p).stat().st_size for p in inputs),
                    "verified_table_files": sum(t["status"] != "source_difference_found" for t in tables),
                    "files_with_source_differences": [t["path"] for t in tables if t["status"] == "source_difference_found"],
                    "compared_numeric_values": sum(t["compared_numeric_values"] for t in tables),
                    "surface_atoms": sum(len(pair[0]) for pair in surfaces.values()),
                    "surface_segments": sum(len(pair[1]) for pair in surfaces.values())},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    report = check_cpcmx(args.root, args.upstream)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(report["summary"]))
