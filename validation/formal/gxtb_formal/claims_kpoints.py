# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Time-reversal reduction of k grids."""

import itertools
from fractions import Fraction

import z3

from .evaluate import (
    NONE,
    ContinueSignal,
    Int,
    Real,
    Sequence,
    Struct,
    SymbolicFlags,
    Variant,
)
from .harness import CASES, EXACT, Fault, claim, typed, usize

KPOINTS = "src/periodic/kpoints.rs"
REDUCE = "time_reversal_reduce"


def index_after(context):
    """Range of the reduced index and of its negative, read from the source."""
    machine = context.evaluator()
    raw, size, n = z3.Ints("raw size n")
    given = [size >= 1, size <= 2**40, raw > -(2**62), raw < 2**62]
    text = context.tree[KPOINTS].function(REDUCE).text
    lines = {line.split(" = ", 1)[0].strip(): line.split(" = ", 1)[1].strip().rstrip(";")
             for line in text.splitlines() if " = " in line and "rem_euclid" in line}
    here = machine.expression(KPOINTS, REDUCE, lines["indices[axis]"],
                              {"raw": typed(raw, "i64"), "grid": [usize(size)], "axis": usize(0)})[0]
    back = machine.expression(KPOINTS, REDUCE, lines["out[axis]"],
                              {"indices": [typed(n, "i64")], "grid": [usize(size)], "axis": usize(0)})[0]
    return raw, size, n, given, here, back


@claim(
    "k-negation",
    EXACT,
    "In units of 1/(2N) the reduced index of -k is the negative of that of k modulo 2N. Negating twice gives the point "
    "back, and a point is its own partner exactly when every coordinate of 2k is a reciprocal lattice vector.",
    [Fault("modulus N for the negative", KPOINTS, "out[axis] = (-indices[axis]).rem_euclid(2 * grid[axis] as i64);", "out[axis] = (-indices[axis]).rem_euclid(grid[axis] as i64);")],
)
def k_negation(context):
    raw, size, n, given, here, back = index_after(context)
    context.safe("index", given, here.obligations)
    context.prove("index range", given, z3.And(here.value.value >= 0, here.value.value < 2 * size))
    inside = [size >= 1, size <= 2**40, n >= 0, n < 2 * size]
    context.safe("negative", inside, back.obligations)
    minus = back.value.value
    context.prove("negative of a reduced index", inside,
                  z3.And(minus >= 0, minus < 2 * size, z3.If(n == 0, minus == 0, minus == 2 * size - n)))
    twice = z3.substitute(minus, (n, minus))
    context.prove("twice", inside, twice == n)
    context.prove("fixed points", inside, (minus == n) == z3.Or(n == 0, n == size))


@claim(
    "k-reduction-loop",
    EXACT,
    "For a grid of any size whose points are different and closed under k -> -k, the loop keeps the earlier point of "
    "every pair {k, -k} once with the weight of both, and every self-paired point once with its own weight.",
    [
        Fault("self-paired points counted twice", KPOINTS,
              "if partner != all[slot]\n            && let Some(&other) = position.get(&partner)\n            && other != slot\n            && !consumed[other]\n        {\n            consumed[other] = true;\n            weight += kpoints[other].weight;\n        }",
              "if let Some(&other) = position.get(&partner)\n        {\n            consumed[other] = true;\n            weight += kpoints[other].weight;\n        }"),
        Fault("partner not marked", KPOINTS, "            consumed[other] = true;\n            weight +=", "            weight +="),
    ],
    limits="Induction over the loop index: the loop body is executed once on a symbolic state that satisfies the "
           "invariant. The hash map is modelled as the function from a point to its position.",
)
def reduction_loop(context):
    count, slot = z3.Ints("count slot")
    integer, flag = z3.IntSort(), z3.BoolSort()
    partner = z3.Function("partner", integer, integer)
    weight = z3.Function("weight", integer, z3.RealSort())
    before = z3.Array("consumed", integer, flag)
    k = z3.Int("k")

    def everywhere(statement, pattern, bound):
        """The statement for all points; for a fixed small grid, written out."""
        if bound is not None:
            return z3.And(*[statement(z3.IntVal(i)) for i in range(bound)])
        return z3.ForAll([k], z3.Implies(z3.And(k >= 0, k < count), statement(k)), patterns=[pattern(k)])

    def closed(bound):
        return everywhere(lambda i: z3.And(partner(i) >= 0, partner(i) < count, partner(partner(i)) == i),
                          partner, bound)

    def invariant(state, reached, bound):
        return everywhere(lambda i: z3.Select(state, i) == z3.Or(i < reached, partner(i) < reached),
                          lambda i: z3.Select(state, i), bound)

    text = context.tree[KPOINTS].function(REDUCE).text
    head = "for (slot, kpoint) in kpoints.iter().enumerate() {"
    body = text[text.index(head) + len(head):]
    depth = 1
    for position, character in enumerate(body):
        depth += (character == "{") - (character == "}")
        if depth == 0:
            body = body[:position]
            break
    # The solver sees quantifiers in the hypotheses, so branches are not pruned by it.
    machine = context.evaluator(assumptions=[], overrides={
        # A point is represented by its position: all[slot] = slot, negate = partner, position.get = identity.
        "negate": lambda point: Int(partner(point.value), "usize"),
        "get": lambda table, point: Variant("Some", point),
    })
    machine.used[(KPOINTS, REDUCE, None)] = context.tree[KPOINTS].function(REDUCE)

    def run():
        flags = SymbolicFlags(count, before)
        kept = []
        environment = {
            "slot": usize(slot),
            "kpoint": Struct("KPoint", {"weight": Real(weight(slot))}),
            "kpoints": Sequence(count, lambda i: Struct("KPoint", {"weight": Real(weight(i))})),
            "all": Sequence(count, lambda i: usize(i)),
            "consumed": flags,
            "position": Struct("Position", {}),
            "kept": kept,
        }
        try:
            machine.in_scope(KPOINTS, None, environment, body)
        except ContinueSignal:
            pass
        return flags.state, kept

    # A grid of four points first: it yields readable counterexamples and shows that the
    # hypotheses can be met. Then any number of points.
    outcomes = machine.explore(run)
    for bound in (4, None):
        base = [count == bound] if bound else [count >= 1, count < 2**60]
        given = [*base, slot >= 0, slot < count, closed(bound), invariant(before, slot, bound)]
        check_paths(context, outcomes, given, slot, count, partner, weight, bound)


def check_paths(context, outcomes, given, slot, count, partner, weight, bound):
    t = z3.Int("t")
    size = "4 points" if bound else "any grid"
    reached = 0

    def prove(label, hypotheses, goal):
        context.prove(f"{size}, {label}", hypotheses, goal, known_consistent=bound is None)

    for number, item in enumerate(outcomes):
        here = [*given, *item.condition]
        solver = z3.Solver()
        solver.set("timeout", 5000)
        solver.add(*here)
        if solver.check() == z3.unsat:
            continue
        reached += 1
        after, kept = item.value
        for kind, condition, wanted, _ in item.obligations:
            prove(f"path {number}: {kind}", [*given, *condition], wanted)
        prove(f"path {number}: invariant", [*here, t >= 0, t < count],
                      z3.Select(after, t) == z3.Or(t < slot + 1, partner(t) < slot + 1))
        first = partner(slot) >= slot
        if not kept:
            prove(f"path {number}: skipped only behind its partner", here, z3.Not(first))
            continue
        context.check(f"path {number}: one point kept", len(kept) == 1, str(len(kept)))
        total = kept[0].fields["weight"].value
        prove(f"path {number}: weight", here, z3.And(first, total == z3.If(
            partner(slot) == slot, weight(slot), weight(slot) + weight(partner(slot)))))
    context.check("skipped, paired and self-paired points occur", reached >= 3, str(reached))


@claim(
    "k-reduction-grids",
    CASES,
    "For every grid up to 6 x 6 x 6 and both grid kinds, the reduction returns each pair {k, -k} once with the summed "
    "weight. The whole function is executed, with exact fractions as coordinates.",
    [
        Fault("lookup in units of 1/N, as before 0.6.0", KPOINTS,
              "let divisions = 2.0 * grid[axis] as f64;", "let divisions = grid[axis] as f64;",
              ("indices[axis] = raw.rem_euclid(2 * grid[axis] as i64);", "indices[axis] = raw.rem_euclid(grid[axis] as i64);"),
              ("(-indices[axis]).rem_euclid(2 * grid[axis] as i64);", "(-indices[axis]).rem_euclid(grid[axis] as i64);")),
        Fault("weight of the partner dropped", KPOINTS, "weight += kpoints[other].weight;", "weight += 0.0;"),
    ],
)
def reduction_grids(context):
    sizes = range(1, 7)
    grids = [grid for grid in itertools.product(sizes, repeat=3) if grid[0] * grid[1] * grid[2] <= 48 or grid == (6, 6, 6)]
    table = {}
    machine = context.evaluator(exact=False, overrides={
        "with_capacity": lambda *_: table,
        "entry": lambda held, key: (held, tuple(item.value for item in key)),
        "or_insert": lambda pair, value: pair[0].setdefault(pair[1], value) or (),
        "get": lambda held, key: Variant("Some", held[tuple(item.value for item in key)])
        if tuple(item.value for item in key) in held else NONE,
    })
    for kind in ("GammaCentered", "MonkhorstPack"):
        for grid in grids:
            exact = []
            for n in itertools.product(*[range(size) for size in grid]):
                if kind == "GammaCentered":
                    exact.append(tuple(Fraction(i, size) for i, size in zip(n, grid)))
                else:
                    exact.append(tuple(Fraction(2 * i + 1 - size, 2 * size) for i, size in zip(n, grid)))
            weights = {point: Fraction(position + 1) for position, point in enumerate(exact)}
            points = [Struct("KPoint", {"fractional": [Real(float(part)) for part in point],
                                        "cartesian": [Real(0.0)] * 3, "weight": Real(float(weights[point]))})
                      for point in exact]
            table.clear()
            result = machine.paths(KPOINTS, REDUCE, [points, [usize(size) for size in grid]])[0]
            context.check(f"{kind} {grid}: no panic", not result.panicked, "panic")
            found = {tuple(part.value for part in item.fields["fractional"]): item.fields["weight"].value
                     for item in result.value}
            expected, done = {}, set()
            for point in exact:
                if point in done:
                    continue
                minus = next(other for other in exact
                             if all((a + b).denominator == 1 for a, b in zip(point, other)))
                done |= {point, minus}
                expected[tuple(float(part) for part in point)] = float(
                    weights[point] + (weights[minus] if minus != point else 0))
            context.check(f"{kind} {grid}", found == expected and len(result.value) == len(expected),
                          f"kept {len(result.value)} points, expected {len(expected)}; first difference "
                          f"{sorted(set(found.items()) ^ set(expected.items()))[:2]}")
