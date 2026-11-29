#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Read a psi4 `share/psi4/databases/<NAME>.py` file WITHOUT executing it.

The database files are Python modules (they import `qcdb` and build tables
with loops). Only two kinds of statement are read here, through `ast`:

* `GEOS[<key>] = qcdb.Molecule(\"\"\"<geometry>\"\"\")` — the geometries;
* `BIND_<X>[<key>] = <number>` and the final alias `BIND = BIND_<X>` — the
  canonical reference interaction energies (kcal/mol); a file that fills
  `BIND[<key>]` directly and aliases nothing uses that table.

A geometry that is not a literal string (NBC10 builds Z-matrix templates in a
loop and fills them with `% vars()`) cannot be read without executing the
module, so it is reported as skipped.

A key is an expression like `'%s-%s-dimer' % (dbse, '1')`; it is evaluated by
a small interpreter that knows string/number constants, the module's own
simple string/number assignments (`dbse = 'S22'`), tuples and the `%`
operator — nothing else. An expression outside that grammar is reported and
the record skipped, never evaluated by Python.

What the corpus uses from a file: every `...-dimer` geometry with exactly two
`--`-separated fragments, its two fragments AS monomers at the dimer geometry
(psi4's `monoA-unCP` / `monoB-unCP`, the definition the interaction energies
are computed with), and the canonical `BIND` entry of the same reaction key
(the dimer key without its `dimer` part).
"""
import ast
import pathlib


class Unsupported(ValueError):
    pass


def _evaluate(node, names):
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.Tuple):
        return tuple(_evaluate(item, names) for item in node.elts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        left = _evaluate(node.left, names)
        right = _evaluate(node.right, names)
        if not isinstance(left, str):
            raise Unsupported("% on a non-string")
        return left % right
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _evaluate(node.operand, names)
        if not isinstance(value, (int, float)):
            raise Unsupported("unary minus on a non-number")
        return -value
    raise Unsupported(f"unsupported expression {ast.dump(node)[:80]}")


def _is_molecule_call(node):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "Molecule"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    )


def read_database(path):
    """`(name, geometries, references, skipped)` of one database file."""
    tree = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))
    names = {}
    geometries = {}
    tables = {}
    alias = None
    skipped = []
    for statement in tree.body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            continue
        target = statement.targets[0]
        value = statement.value
        if isinstance(target, ast.Name):
            if isinstance(value, ast.Constant) and isinstance(value.value, (str, int, float)):
                names[target.id] = value.value
            elif target.id == "BIND" and isinstance(value, ast.Name) and value.id.startswith("BIND_"):
                alias = value.id
            continue
        if not isinstance(target, ast.Subscript) or not isinstance(target.value, ast.Name):
            continue
        table = target.value.id
        try:
            key = _evaluate(target.slice, names)
        except Unsupported as reason:
            skipped.append(f"{table}: {reason}")
            continue
        if table == "GEOS":
            if _is_molecule_call(value):
                geometries[key] = value.args[0].value
            else:
                skipped.append(f"GEOS[{key}]: not a literal qcdb.Molecule")
        elif table == "BIND" or table.startswith("BIND_"):
            try:
                number = _evaluate(value, names)
            except Unsupported as reason:
                skipped.append(f"{table}[{key}]: {reason}")
                continue
            if isinstance(number, (int, float)):
                tables.setdefault(table, {})[key] = float(number)
    # The canonical table: the one `BIND` is finally aliased to, or — in the
    # files that fill `BIND[...]` directly and alias nothing — `BIND` itself.
    if alias is None and "BIND" in tables:
        alias = "BIND"
    references = tables.get(alias, {}) if alias else {}
    return names.get("dbse", pathlib.Path(path).stem), geometries, references, alias, skipped


def parse_geometry(text):
    """`(charge, multiplicity, atoms, fragments)` of a qcdb geometry string:
    atoms as `(symbol, x, y, z)` in Å, fragments as lists of atom indices with
    their own `(charge, multiplicity)` lines."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    fragments = [[]]
    fragment_states = []
    atoms = []
    units = "angstrom"
    for line in lines:
        words = line.split()
        lowered = line.lower()
        if line == "--":
            fragments.append([])
            continue
        if lowered.startswith("units"):
            units = words[1].lower()
            continue
        if lowered.startswith(("no_com", "no_reorient", "symmetry")):
            continue
        if len(words) == 2 and all(w.lstrip("-").isdigit() for w in words):
            fragment_states.append((int(words[0]), int(words[1])))
            continue
        if len(words) == 4:
            symbol = words[0]
            x, y, z = (float(v) for v in words[1:])
            fragments[-1].append(len(atoms))
            atoms.append((symbol, x, y, z))
            continue
        raise Unsupported(f"unrecognized geometry line {line!r}")
    if units not in ("angstrom", "ang", "a"):
        raise Unsupported(f"geometry units {units!r}")
    fragments = [f for f in fragments if f]
    if len(fragment_states) != len(fragments):
        raise Unsupported("fragment charge/multiplicity lines do not match the fragments")
    return fragment_states, atoms, fragments


def xyz(atoms, indices, comment):
    rows = [f"{atoms[i][0]} {atoms[i][1]:.8f} {atoms[i][2]:.8f} {atoms[i][3]:.8f}" for i in indices]
    return "\n".join([str(len(rows)), comment, *rows]) + "\n"


def interaction_records(path):
    """One record per dimer with a canonical reference: the dimer and its two
    unrelaxed monomers as XYZ texts, coefficients (1, −1, −1), the reference
    interaction energy (kcal/mol) and the provenance keys."""
    name, geometries, references, alias, skipped = read_database(path)
    records = []
    for key, text in geometries.items():
        if not key.endswith("dimer"):
            continue
        reaction = key[: -len("dimer")].rstrip("-")
        if reaction not in references:
            skipped.append(f"{key}: no canonical {alias} reference for {reaction}")
            continue
        try:
            states, atoms, fragments = parse_geometry(text)
        except Unsupported as reason:
            skipped.append(f"{key}: {reason}")
            continue
        if len(fragments) != 2:
            skipped.append(f"{key}: {len(fragments)} fragments")
            continue
        charge = sum(c for c, _ in states)
        unpaired = sum(m - 1 for _, m in states)
        records.append(dict(
            database=name, reaction=reaction, reference=references[reaction], table=alias,
            dimer=xyz(atoms, range(len(atoms)), f"charge={charge} multiplicity={unpaired + 1}"),
            monomers=[xyz(atoms, fragment, f"charge={c} multiplicity={m}")
                      for fragment, (c, m) in zip(fragments, states)],
        ))
    return records, skipped


if __name__ == "__main__":
    import sys
    for argument in sys.argv[1:]:
        records, skipped = interaction_records(argument)
        print(f"{argument}: {len(records)} dimers with references, {len(skipped)} skipped")
        for reason in skipped[:5]:
            print("   skipped:", reason)
