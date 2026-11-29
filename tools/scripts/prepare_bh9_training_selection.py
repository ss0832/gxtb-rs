#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Select BH9 forward barriers and reaction energies without relabeling data.

The original manifests, including reverse barriers, remain available for full
evaluation. Selected manifests reference the original CSV and geometry files.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tomllib


def prepare(source: Path, output: Path):
    source = source.resolve(strict=True)
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Preserve existing selection: {output}")
    record = {"selection": "forward and reaction; reverse retained in original data",
              "source": str(source), "splits": {}, "source_sha256": {}}
    manifests = {}
    for split in ("train", "validation", "test"):
        original = source / split / "manifest.toml"
        parsed = tomllib.loads(original.read_text())
        counts = {"forward": 0, "reaction": 0, "reverse": 0}
        text = ["[dataset]", f'name="BH9-forward-reaction-{split}"',
                'kind="reaction"', f'energy_unit={json.dumps(parsed["dataset"]["energy_unit"])}']
        record["source_sha256"][str(original)] = hashlib.sha256(original.read_bytes()).hexdigest()
        for subset in parsed["subset"]:
            kind = subset["name"].rsplit("_", 1)[1]
            if kind not in counts:
                raise ValueError(f"Unexpected BH9 target: {subset['name']}")
            table = (original.parent / subset["reactions"]).resolve(strict=True)
            structures = (original.parent / subset["structures"]).resolve(strict=True)
            with table.open(newline="") as handle:
                rows = list(csv.reader(handle))
            counts[kind] += len(rows)
            record["source_sha256"][str(table)] = hashlib.sha256(table.read_bytes()).hexdigest()
            if kind == "reverse":
                continue
            for row in rows:
                if len(row) % 2 != 1:
                    raise ValueError(f"Malformed reaction row in {table}")
                for key, coefficient in zip(row[:-1:2], row[1:-1:2]):
                    int(coefficient)
                    (structures / (key + ".xyz")).resolve(strict=True)
                float(row[-1])
            text.extend(["", "[[subset]]", f'name={json.dumps(subset["name"])}',
                         f'structures={json.dumps(str(structures))}',
                         f'reactions={json.dumps(str(table))}'])
        if len(set(counts.values())) != 1:
            raise ValueError(f"Incomplete forward/reverse/reaction groups: {counts}")
        record["splits"][split] = {**counts, "selected": counts["forward"] + counts["reaction"],
                                    "full_evaluation_manifest": str(original)}
        manifests[split] = "\n".join(text) + "\n"
    # Check the published, rounded labels without changing any target values.
    provenance = source.parent / "provenance.json"
    groups = {}
    for reaction in json.loads(provenance.read_text())["reactions"]:
        if reaction["dataset"] != "BH9":
            continue
        prefix, kind = reaction["id"].rsplit("_", 1)
        group = groups.setdefault(prefix, {})
        group[kind] = reaction["reference"]
        group.setdefault("splits", set()).add(reaction["split"])
    defects = []
    for name, group in groups.items():
        if len(group["splits"]) != 1:
            raise ValueError(f"Split leakage in reaction group {name}")
        defect = abs(group["forward"] - group["reverse"] - group["reaction"])
        if defect > 0.025:
            raise ValueError(f"Inconsistent rounded BH9 labels: {name}, {defect}")
        defects.append(defect)
    record["label_relation"] = "reverse = forward - reaction, subject to published rounding"
    record["maximum_rounding_defect_kcal_mol"] = max(defects)
    record["physical_reaction_groups"] = len(groups)
    for split, content in manifests.items():
        folder = output / split
        folder.mkdir(parents=True)
        (folder / "manifest.toml").write_text(content)
    (output / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"output": str(output), "splits": record["splits"],
                      "maximum_rounding_defect_kcal_mol": max(defects)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    prepare(arguments.source, arguments.output)
