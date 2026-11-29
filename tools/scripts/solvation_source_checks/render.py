# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Render every solvation asset from pinned public source bytes.

The renderer never reads generated files under data/parameters.
Headers below are formatting templates, not numerical fallback inputs.
No upstream program, historical importer or fitted calculation is executed.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from . import cpcmx, numsa, xtb

XTB_LOCK = "tools/scripts/axtb_import/xtb.lock.json"
SOLVATION_LOCK = "tools/scripts/solvation_sources.lock.json"
GTB_PROVENANCE = (
    "# Provenance: reference/cpcmx (grimme-lab/CPCM-X v1.1.0, LGPL-3.0-or-later),\n"
    "# DB/gtb/{source_name} -- fitted against the `gtb` route of\n"
    "# src/cpcmx/qc_calc.f90:134, i.e. a TURBOMOLE ridft COSMO single point\n"
    "# (libxc 117 + 130, vDZP, RI-J, gridsize 1) seeded with the standalone\n"
    "# gtb program's P-gTB density, stopped after 2 SCF iterations and\n"
    "# 2-point extrapolated.  NOT fitted to this crate's g-xTB Mulliken\n"
    "# charges on a SWIG cavity.\n"
)
XTB_PROVENANCE = (
    "# Provenance: reference/cpcmx (grimme-lab/CPCM-X v1.1.0, LGPL-3.0-or-later),\n"
    "# DB/xtb/{source_name} == src/cpcmx/internaldb.f90 {source_symbol}.\n"
    "# Fitted to GFN2-xTB.  src/cpcmx/initialize.f90:322 (load_param) carries\n"
    '# this set for the method "xtb" alone; every other method is a\n'
    "# fatal_error.\n"
)
SOLVENT_HEADER = (
    "# CPCM-X solvent metadata\n"
    "# densities from reference/cpcmx/src/cpcmx/data.f90 `density` (kg/m^3);\n"
    "# molar masses summed over the .cosmo atom list with data.f90's NIST table.\n"
    "# name\tdensity_kg_m3\tmolar_mass_amu\tcosmo_area_A2\tsegments\tatoms\n"
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _local(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"invalid relative source path: {relative}")
    result = (root / path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f"source path escapes its root: {relative}")
    return result


class _Renderer:
    def __init__(self, root: Path):
        root = Path(root).resolve()
        xtb_bytes = (root / XTB_LOCK).read_bytes()
        other_bytes = (root / SOLVATION_LOCK).read_bytes()
        xtb_lock, other_lock = json.loads(xtb_bytes), json.loads(other_bytes)
        if (xtb_lock.get("name"), xtb_lock.get("version")) != ("xtb", "6.8.0"):
            raise ValueError("expected the pinned xtb 6.8.0 source lock")
        if other_lock.get("schema_version") != 1 or set(other_lock.get("sources", {})) != {"cpcmx", "numsa"}:
            raise ValueError("expected CPCM-X and numsa in the solvation source lock")
        self.locks = {"xtb": xtb_lock, **other_lock["sources"]}
        self.roots = {"xtb": _local(root, "third_party/vendor/xtb-6.8.0")}
        self.source_metadata = {}
        for origin, version in (("xtb", "6.8.0"), ("cpcmx", "1.1.0"), ("numsa", "0.2.0")):
            lock = self.locks[origin]
            if lock.get("version") != version:
                raise ValueError(f"unexpected pinned {origin} version")
            if origin != "xtb":
                self.roots[origin] = _local(root, lock["vendor_root"])
            for relative, expected in sorted(lock["files"].items()):
                path = _local(self.roots[origin], relative)
                if not path.is_file() or _sha(path.read_bytes()) != expected:
                    raise ValueError(f"missing or modified pinned {origin} source: {relative}")
            self.source_metadata[origin] = {key: value for key, value in lock.items() if key != "files"}
            self.source_metadata[origin]["verified_files"] = len(lock["files"])
        self.lock_metadata = {
            XTB_LOCK: _sha(xtb_bytes), SOLVATION_LOCK: _sha(other_bytes),
        }
        self.outputs: dict[str, bytes] = {}
        self.provenance: dict[str, dict] = {}

    def source(self, origin: str, relative: str) -> Path:
        if relative not in self.locks[origin]["files"]:
            raise ValueError(f"unlocked {origin} source requested: {relative}")
        return _local(self.roots[origin], relative)

    def add(self, relative: str, data: str | bytes, origin: str,
            inputs: list[tuple[str, str]], transform: str, numeric_fields: int) -> None:
        relative = "solvation/" + relative
        if relative in self.outputs:
            raise ValueError(f"duplicate generated asset: {relative}")
        raw = data.encode("utf-8") if isinstance(data, str) else data
        sources = []
        for path, symbol in inputs:
            self.source(origin, path)
            sources.append({"origin": origin, "path": path, "symbol": symbol,
                            "sha256": self.locks[origin]["files"][path]})
        self.outputs[relative] = raw
        self.provenance[relative] = {"sha256": _sha(raw), "bytes": len(raw), "sources": sources,
                                     "transform": transform, "numeric_fields": numeric_fields}

    def xtb_tables(self) -> None:
        for solvent in xtb.SOLVENTS:
            source = f"include/param_alpb_{solvent}.fh"
            symbol = f"gfn2_alpb_{solvent}"
            arrays = xtb.read_alpb(self.source("xtb", source), solvent)
            text = (
                "# ALPB(GFN2) solvent parameters, transcribed 1:1 from the xtb\n"
                f"# distribution (LGPL-3.0-or-later): {source}, record {symbol}.\n"
                "# Raw gbsa_parameter values; unit conversions live in the Rust loader\n"
                "# (mirroring xtb src/solv/model.f90 paramToModel). Fitted for GFN2\n"
                "# Mulliken charges -- experimental with g-xTB charges (see docs).\n"
                "name\tkind\tindex0\tvalue\n"
            )
            text += "".join(f"{name}\tfloat64\t{i}\t{value!r}\n"
                            for name in (*xtb.SCALARS, *xtb.ARRAYS)
                            for i, value in enumerate(arrays[name]))
            self.add(f"alpb_{solvent}.tsv", text, "xtb", [(source, symbol)],
                     "8 raw scalars, then 3 x 94 raw array values; binary64 repr; no unit conversion", 290)
        source = "src/param/vdwradd3.f90"
        values = xtb.read_d3(self.source("xtb", source))["vdw_rad_d3"]
        text = (
            "# D3 van-der-Waals radii (Angstrom, Z = 1..94), transcribed 1:1 from the\n"
            "# xtb distribution (LGPL-3.0-or-later): src/param/vdwradd3.f90. Consumed by\n"
            "# the ALPB solvation model (Born radii + SASA); the loader converts AA->bohr.\n"
            "name\tkind\tindex0\tvalue\n"
        )
        text += "".join(f"vdw_rad_d3\tfloat64\t{i}\t{value!r}\n" for i, value in enumerate(values))
        self.add("vdw_rad_d3.tsv", text, "xtb", [(source, "vanDerWaalsRadD3")],
                 "94 printed Angstrom values before the Fortran aatoau multiplier; binary64 repr", 94)

    def cpcmx_surfaces(self) -> None:
        globals_path = "src/cpcmx/globals.f90"
        globals_text = self.source("cpcmx", globals_path).read_text(encoding="utf-8")
        btoa = float(re.search(r"\bBtoA\s*=\s*([-+0-9.eE]+)", globals_text, re.I).group(1))
        paths = sorted(self.roots["cpcmx"].joinpath("DB/gtb").glob("*.cosmo"))
        if len(paths) != 88:
            raise ValueError("expected the pinned 88 CPCM-X gtb surfaces")
        surfaces = {}
        for path in paths:
            name = path.stem
            source = f"DB/gtb/{name}.cosmo"
            atoms, segments = cpcmx.source_surface(self.source("cpcmx", source))
            surfaces[name] = atoms, segments
            text = (
                "# CPCM-X solvent COSMO surface, gtb database\n"
                "# Provenance: reference/cpcmx (grimme-lab/CPCM-X v1.1.0, LGPL-3.0-or-later),\n"
                f"# {source} -- TURBOMOLE ridft COSMO (epsilon=infinity) on a P-gTB\n"
                "# guess density, 2 SCF iterations, libxc 117 + 130, vDZP\n"
                "# (src/cpcmx/qc_calc.f90:134-360).\n"
                "# atom\tindex\telement\tx/A\ty/A\tz/A\n"
                "# segment\tatom_index\tx/A\ty/A\tz/A\tarea/A^2\tcharge_density/(e/A^2)\n"
            )
            for index, element, x, y, z in atoms:
                text += "\t".join(["atom", str(index), element, *(f"{v * btoa:.10f}" for v in (x, y, z))]) + "\n"
            for owner, x, y, z, area, density in segments:
                values = (x * btoa, y * btoa, z * btoa, area, density)
                text += "\t".join(["segment", str(owner), *(f"{v:.8f}" for v in values)]) + "\n"
            self.add(f"cosmors/segments/{name}.tsv", text, "cpcmx",
                     [(source, "$coord_rad; $segment_information"), (globals_path, "BtoA"),
                      ("src/cpcmx/initialize.f90", "read_cosmo coordinate conversion")],
                     "XYZ times the printed BtoA constant; atom XYZ .10f; segment XYZ/area/charge-density .8f; source row order",
                     3 * len(atoms) + 5 * len(segments))
        source = "src/cpcmx/data.f90"
        masses, aliases, densities, default = cpcmx.source_metadata(self.source("cpcmx", source))
        text = SOLVENT_HEADER
        for name, (atoms, segments) in sorted(surfaces.items()):
            mass = sum(masses[row[1]] for row in atoms)
            area = sum(row[4] for row in segments)
            density = densities.get(name, default)
            text += f"{name}\t{density:.4f}\t{mass:.6f}\t{area:.6f}\t{len(segments)}\t{len(atoms)}\n"
        selected = {alias: name for alias, name in aliases.items() if name in surfaces}
        if len(selected) != 30:
            raise ValueError("expected 30 complete quoted aliases for the shipped CPCM-X solvents")
        text += "# alias\tcanonical\n"
        text += "".join(f"alias\t{alias}\t{name}\n" for alias, name in sorted(selected.items()))
        inputs = [(source, "density; atomicMassNist; solvent_name")]
        inputs += [(f"DB/gtb/{name}.cosmo", "$coord_rad; $segment_information") for name in sorted(surfaces)]
        self.add("cosmors/solvents.tsv", text, "cpcmx", inputs,
                 "Explicit density cases including inline-comment cases; source atomic-mass and segment-area sums; full quoted aliases preserve embedded commas; .4f densities and .6f mass/area", 5 * len(surfaces))

    def cpcmx_parameters(self) -> None:
        for method in ("gtb", "xtb"):
            for kind, suffix in (("water", "h2o"), ("other", "ot")):
                source = f"DB/{method}/crs.param_{suffix}"
                values = [float(token) for token in self.source("cpcmx", source).read_text(encoding="utf-8").split()]
                if len(values) != 10:
                    raise ValueError("expected ten CPCM-X fitted constants")
                header = (GTB_PROVENANCE.format(source_name="crs.param_*") if method == "gtb"
                          else XTB_PROVENANCE.format(source_name="crs.param_*", source_symbol="xtb_water / xtb_other"))
                text = "# COSMO-RS (CPCM-X) fitted constants\n" + header + "# key\tvalue\n"
                text += "".join(f"{key}\t{value:.8f}\n" for key, value in zip(cpcmx.CRS_KEYS, values))
                self.add(f"cosmors/crs_{method}_{kind}.tsv", text, "cpcmx",
                         [(source, "ten scalar parameter lines"), ("src/cpcmx/initialize.f90", "initialize_param_crs read order")],
                         "Ten source values in declared reader order; .8f formatting", 10)
            source = f"DB/{method}/smd_h2o"
            sparse, count, zeros = cpcmx.sparse_smd(self.source("cpcmx", source))
            header = (GTB_PROVENANCE.format(source_name="smd_h2o") if method == "gtb"
                      else XTB_PROVENANCE.format(source_name="smd_h2o", source_symbol="xtb_water_smd"))
            text = "# SMD CDS surface tensions (water set)\n" + header
            text += "# SMD water set: no solvent-descriptor blocks, so self-contained.\n# record\tkey...\tvalue\n"
            for category in ("sigma_z", "sigma_zz", "r_zz", "dr_zz", "sigma_nc3", "r_nc3", "dr_nc3"):
                for key in sorted(key for key in sparse if key[0] == category):
                    text += "\t".join([*key, f"{sparse[key]:.8f}"]) + "\n"
            self.add(f"cosmors/smd_{method}_water.tsv", text, "cpcmx", [(source, "Zk; Zkk; rzkk; drzkk; NC3")],
                     f"Preserve atomic and NC3 values; sparse nonzero matrices with source row/column identities; {zeros} explicit matrix zeros omitted from {count} source values; .8f", len(sparse))
            source = f"DB/{method}/smd_ot"
            raw = self.source("cpcmx", source).read_bytes()
            fit = ("TURBOMOLE-COSMO-on-a-P-gTB-density fit (the shipped default)" if method == "gtb"
                   else "GFN2-xTB fit")
            prefix = (
                f"# provenance: CPCM-X v1.1.0 reference/cpcmx/DB/{method}/smd_ot, parameter sections copied verbatim; local comments added (LGPL-3.0-or-later)\n"
                f"# TRANSFERRED CONSTANTS: SMD/CDS surface tensions of the {fit}; no g-xTB fit exists.\n"
                "# Units as in numsa: tensions in cal/(mol A^2), cut-offs and widths in A. Do not edit; see docs/solvation.md.\n"
            ).encode("utf-8")
            number_count = 0
            for row in raw.decode("utf-8").splitlines():
                if row.startswith("#"):
                    continue
                for token in row.split():
                    try:
                        float(token)
                    except ValueError:
                        continue
                    number_count += 1
            self.add(f"cosmors/smd_{method}_other.dat", prefix + raw, "cpcmx", [(source, "complete source body")],
                     "Three local provenance comment lines prepended; entire source body copied byte-for-byte", number_count)

    def numsa_tables(self) -> None:
        source = "src/smd/init.f90"
        text = self.source("numsa", source).read_text(encoding="utf-8")
        descriptors, aliases, water = numsa.descriptor_cases(text, "init_smd_def")
        other, other_aliases, other_water = numsa.descriptor_cases(text, "init_smd_self")
        if descriptors != other or aliases != other_aliases or water != other_water or sorted(water) != ["h2o", "water"]:
            raise ValueError("numsa source descriptor branches differ")
        if len(descriptors) != 91:
            raise ValueError("expected 91 numsa descriptor keys")
        rendered = numsa.HEADER + "# solvent n alpha beta gamma arom fclbr (last two are squared again by upstream)\n"
        rendered += "\n".join("\t".join([key, *values]) for key, values in sorted(descriptors.items())) + "\n"
        self.add("cosmors/smd_descriptors.tsv", rendered, "numsa", [(source, "init_smd_def; init_smd_self")],
                 "Sorted quoted source keys; six unsquared source arguments with original decimal spelling; separate water branch omitted", 6 * len(descriptors))
        source = "src/numsa/data.f90"
        text = self.source("numsa", source).read_text(encoding="utf-8")
        match = re.search(r"(?im)^\s*real\(wp\),\s*parameter\s*::\s*smdstub\s*=\s*(\S+)", text)
        if match is None:
            raise ValueError("numsa smdstub definition missing")
        stub = numsa.numeric_literal(match.group(1))
        match = re.search(r"(?is)vdw_rad_smd\(88\)\s*=\s*aatoau\s*\*\s*\[(.*?)\]", text)
        if match is None:
            raise ValueError("numsa SMD radius initializer missing")
        body = re.sub(r"!.*", "", match.group(1)).replace("&", "")
        tokens = [token.strip() for token in body.split(",") if token.strip()]
        if len(tokens) != 88:
            raise ValueError("expected 88 numsa radii")
        literals = [stub if token.lower() == "smdstub" else numsa.numeric_literal(token) for token in tokens]
        rendered = numsa.HEADER + "# element radius/Angstrom; missing radii use upstream's 2.000 stub\n"
        rendered += "\n".join(f"{symbol}\t{literal}" for symbol, literal in zip(numsa.SYMBOLS, literals)) + "\n"
        self.add("cosmors/smd_radii.tsv", rendered, "numsa", [(source, "vdw_rad_smd; smdstub")],
                 "Z=1..88 in source element order; explicit source smdstub substitution; Angstrom literals before aatoau", 88)


def render_solvation_with_provenance(root: Path) -> tuple[dict[str, bytes], dict]:
    """Return 125 generated assets and provenance without reading installed data."""
    renderer = _Renderer(root)
    renderer.xtb_tables()
    renderer.cpcmx_surfaces()
    renderer.cpcmx_parameters()
    renderer.numsa_tables()
    outputs = dict(sorted(renderer.outputs.items()))
    if len(outputs) != 125 or sum(name.endswith(".tsv") for name in outputs) != 123 or sum(name.endswith(".dat") for name in outputs) != 2:
        raise ValueError("unexpected generated solvation asset coverage")
    modules = sorted(Path(__file__).parent.glob("*.py"))
    provenance = {
        "schema_version": 1, "sources": renderer.source_metadata,
        "source_locks": renderer.lock_metadata,
        "files": dict(sorted(renderer.provenance.items())),
        "generator_files": {"tools/scripts/solvation_source_checks/" + path.name: _sha(path.read_bytes()) for path in modules},
        "summary": {"assets": len(outputs), "tsv_files": 123, "dat_files": 2,
                    "numeric_fields": sum(entry["numeric_fields"] for entry in renderer.provenance.values())},
        "inputs": "Pinned public source files and code-defined formatting templates only; installed parameter trees are never read",
    }
    return outputs, provenance


def render_solvation(root: Path) -> dict[str, bytes]:
    """Return paths relative to data/parameters and their generated bytes."""
    return render_solvation_with_provenance(root)[0]
