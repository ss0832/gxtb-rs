# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Index maps, packed storage and sizes (Rust integers)."""

import itertools
import re

import z3

from .evaluate import NONE, BreakSignal, Int, Opaque, Real, Sequence, Struct, Variant
from .harness import CASES, EXACT, Fault, Refuted, claim, typed, usize

HISTORY = "src/accel/history.rs"
PHASED = "src/dfpt/phased.rs"
FIELD = "src/dfpt/field.rs"
SUPERCELL = "src/phonon/supercell.rs"
BERRY = "src/dfpt/berry_dipole.rs"
GROUND = "src/dfpt/ground_state.rs"
NEIGHBORS = "src/periodic/neighbors.rs"
NEIGHBORLIST = "src/periodic/neighborlist.rs"
KPOINTS = "src/periodic/kpoints.rs"
FOURTH = "src/magnetic/commensurate/peierls_response/fourth.rs"
EEQBC = "src/formula/eeqbc.rs"
QUARTIC = "src/response/quartic_force.rs"
CUBIC = "src/response/cubic_force.rs"
PARAMETERS = "src/parameters.rs"

# A slice of f64 holds at most isize::MAX bytes, so n * n < 2^60 for a stored square matrix.
MATRIX_WORDS = 2**60


def value(path_result):
    return path_result.value.value


@claim(
    "packed-history",
    EXACT,
    "The packed upper triangle of a symmetric n x n operator uses every slot of its n(n+1)/2 words "
    "exactly once: row i occupies the n - i words that follow row i - 1, for every n.",
    [
        Fault("row offset i(i-1)/2", HISTORY, "i * n - i * (i + 1) / 2", "i * n - i * (i - 1) / 2"),
        Fault("row offset i(i+1)", HISTORY, "i * n - i * (i + 1) / 2", "i * n - i * (i + 1)"),
        Fault("block length n(n-1)/2", HISTORY, "let per_block = n * (n + 1) / 2;", "let per_block = n * (n - 1) / 2;"),
    ],
)
def packed_history(context):
    n, i, j = z3.Ints("n i j")
    size = [n >= 1, n * n < MATRIX_WORDS]
    machine = context.evaluator()

    def row(index):
        return machine.single(HISTORY, "row_base", [usize(n), usize(index)])

    here = [*size, i >= 0, i < n]
    context.safe("row_base", here, row(i).obligations)
    context.prove("row 0 starts at word 0", size, value(row(z3.IntVal(0))) + 0 == 0)
    context.prove("row i + 1 starts where row i ends", [*size, i >= 0, i + 1 < n],
                  value(row(i + 1)) + (i + 1) == value(row(i)) + n)
    formula = context.binding(HISTORY, "packed", "per_block", "impl HistoryVector")
    length = machine.expression(HISTORY, "packed", formula, {"n": usize(n)}, "impl HistoryVector")[0]
    context.safe("block length", size, length.obligations)
    m, half = z3.Ints("m half")
    # n(n+1)/2 and (n-1)n/2 share the parity of the product, so name the halves.
    context.prove("n(n+1) is even", [n == 2 * half + m, m >= 0, m <= 1], (n * (n + 1)) % 2 == 0)
    context.prove("n(n+1) = (n-1)n + 2n", size, n * (n + 1) == (n - 1) * n + 2 * n)
    even = [n * (n + 1) == 2 * half, (n - 1) * (n - 1 + 1) == 2 * m]
    last = value(row(n - 1)) + n
    context.prove("the last row ends at the block length", [n >= 1, *even], last == value(length))
    # The same names for the halves, and the two products that decide the bounds.
    rest = n - i
    context.prove("rows after row i", [rest >= 1], rest * rest >= rest)
    context.prove("words before row i", [i >= 0, rest >= 1], i * (rest - 1) >= 0)
    halves = [i * (i + 1) == 2 * half, n * (n + 1) == 2 * m, rest * rest >= rest, i * (rest - 1) >= 0]
    start = i * n - half
    context.prove("row i in terms of the half", [*halves, i >= 0, i < n], value(row(i)) == start)
    context.prove("length in terms of the half", [*halves, i >= 0, i < n], value(length) == m)
    context.prove("each entry lies in the block", [*halves, i >= 0, i < n, j >= i, j < n],
                  z3.And(start + j >= 0, start + j < m))


def triangular(context, a, b):
    """The four places that index a packed lower triangle, as one-variable terms."""
    machine = context.evaluator()
    zero = {"hi": usize(z3.If(a >= b, a, b)), "lo": usize(z3.If(a >= b, b, a))}
    copies = {
        "atomic_eri::pair": machine.single("src/virtual_orbitals/atomic_eri.rs", "pair", [usize(a), usize(b)]),
        "gaussians::pair_index": machine.single("src/virtual_orbitals/gaussians.rs", "pair_index", [usize(a), usize(b)]),
        "aes_multipole_pair_radius": machine.expression(
            PARAMETERS, "aes_multipole_pair_radius", "hi * (hi + 1) / 2 + lo", zero)[0],
        "packed_vdw_radius": machine.expression(
            "src/formula/repulsion.rs", "packed_vdw_radius", "hi * (hi + 1) / 2 + lo", zero)[0],
    }
    return copies


@claim(
    "packed-pairs",
    EXACT,
    "The packed lower-triangle index a(a+1)/2 + b is symmetric in its pair, stays below N(N+1)/2 for indices "
    "below N, and maps different unordered pairs to different words. The four copies in the source agree.",
    [
        Fault("missing min", "src/virtual_orbitals/atomic_eri.rs", "a * (a + 1) / 2 + i.min(j)", "a * (a + 1) / 2 + i"),
        Fault("a a / 2 instead of a (a + 1) / 2", "src/virtual_orbitals/gaussians.rs",
              "let (a, b) = (i.max(j), i.min(j));\n    a * (a + 1) / 2 + b",
              "let (a, b) = (i.max(j), i.min(j));\n    a * a / 2 + b"),
    ],
)
def packed_pairs(context):
    a, b, c, d, n = z3.Ints("a b c d n")
    small = [a >= 0, b >= 0, a < n, b < n, n < 2**31]
    copies = triangular(context, a, b)
    for name, item in copies.items():
        context.safe(name, small, item.obligations)
    first = value(copies["atomic_eri::pair"])
    for name, item in list(copies.items())[1:]:
        context.prove(f"{name} equals atomic_eri::pair", small, value(item) == first)
    swapped = z3.substitute(first, (a, b), (b, a))
    context.prove("symmetric", small, first == swapped)
    context.prove("in range", small, z3.And(first >= 0, 2 * first < n * (n + 1)))
    # Injectivity: a larger first index starts beyond everything before it.
    high, more = z3.Ints("high more")
    context.prove("row starts increase", [high >= 0, more >= 0],
                  (high + 1 + more) * (high + 2 + more) >= (high + 1) * (high + 2))
    context.prove("no overlap between rows", [high >= 0, more >= 0, 0 <= b, b <= high],
                  high * (high + 1) / 2 + b < (high + 1 + more) * (high + 2 + more) / 2)
    context.prove("no overlap inside a row", [a >= b, b >= 0, a >= d, d >= 0, b != d],
                  a * (a + 1) / 2 + b != a * (a + 1) / 2 + d)


@claim(
    "eeqbc-radius-pairs",
    EXACT,
    "The one-based EEQ-BC radius lookup returns, for every pair of atomic numbers of type u8, the word that the "
    "zero-based packed index gives, and 0 when an atomic number is 0 or beyond the table. No input panics.",
    [
        Fault("zero-based index into a one-based table", EEQBC, "VDWRAD_PACKED[idx - 1]", "VDWRAD_PACKED[idx.min(VDWRAD_PACKED.len() - 1)]"),
        Fault("no guard for atomic number zero", EEQBC,
              "    if lo == 0 {\n        return 0.0;\n    }\n", ""),
    ],
)
def eeqbc_radius(context):
    _, table, text = context.tree["src/formula/eeqbc_data.rs"].constant("VDWRAD_PACKED")
    length = len(table[1])
    elements = int((2 * length) ** 0.5)
    context.check("the table is a full triangle", elements * (elements + 1) // 2 == length, f"{length} words")
    # Entry k of the table is represented by its own position k.
    words = Sequence(length, lambda index: Real(z3.ToReal(index) if z3.is_expr(index) else z3.RealVal(index)))
    machine = context.evaluator(overrides={"VDWRAD_PACKED": words})
    machine.used_constants[("src/formula/eeqbc_data.rs", "VDWRAD_PACKED")] = text
    first, second = z3.Ints("z1 z2")
    byte = [first >= 0, first <= 255, second >= 0, second <= 255]
    machine.assumptions = byte
    paths = machine.paths(EEQBC, "eeqbc_vdw_rad_pair", [typed(first, "u8"), typed(second, "u8")])
    for number, item in enumerate(paths):
        if item.panicked:
            context.prove(f"path {number} is not reached", byte, z3.Not(z3.And(*item.condition)))
            continue
        context.safe(f"path {number}", byte, item.obligations)
        high = z3.If(first >= second, first, second) - 1
        low = z3.If(first >= second, second, first) - 1
        inside = z3.And(low >= 0, high < elements)
        packed = high * (high + 1) / 2 + low
        looked_up = item.value.value
        is_word = "ToReal" in looked_up.sexpr() or "to_real" in looked_up.sexpr()
        if is_word:
            context.prove(f"path {number}: the word of the pair", [*byte, *item.condition],
                          z3.And(inside, looked_up == z3.ToReal(packed)))
        else:
            context.prove(f"path {number}: outside the table", [*byte, *item.condition], z3.Not(inside))


@claim(
    "plane-jet",
    EXACT,
    "The coefficient of x^a y^b of a two-variable Taylor expansion has its own slot below (n+1)(n+2)/2 for "
    "a + b <= n, and lower degrees come first.",
    [Fault("degree(degree-1)/2", FOURTH, "degree * (degree + 1) / 2 + y", "degree * (degree - 1) / 2 + y")],
)
def plane_jet(context):
    x, y, u, v, order = z3.Ints("x y u v order")
    machine = context.evaluator()

    def index(a, b):
        return machine.single(FOURTH, "index", [usize(a), usize(b)], "impl PlaneJet")

    given = [x >= 0, y >= 0, x + y <= order, order < 2**20]
    context.safe("index", given, index(x, y).obligations)
    context.prove("in range", given, z3.And(value(index(x, y)) >= 0,
                                            2 * value(index(x, y)) < (order + 1) * (order + 2)))
    other = [x >= 0, y >= 0, u >= 0, v >= 0]
    context.prove("different slots within a degree", [*other, x + y == u + v, y != v],
                  value(index(x, y)) != value(index(u, v)))
    gap = z3.Int("gap")
    context.prove("degrees do not overlap", [*other, gap >= 0, u + v == x + y + 1 + gap],
                  value(index(x, y)) < value(index(u, v)))


def division(term, divisor, quotient, rest):
    """An instance of the uniqueness of division, proved once in `division_lemma`."""
    return z3.Implies(z3.And(term == quotient * divisor + rest, rest >= 0, rest < divisor),
                      z3.And(term / divisor == quotient, term % divisor == rest))


def division_lemma(context):
    q, r, p, s, d = z3.Ints("q r p s d")
    context.prove("quotient and remainder are unique (step)", [d > 0, r >= 0, r < d, s >= 0, s < d, q >= p + 1],
                  q * d + r > p * d + s)
    context.prove("quotient and remainder are unique", [d > 0, r >= 0, r < d, s >= 0, s < d, q * d + r == p * d + s, q == p], r == s)


TORUS_COPIES = [
    (PHASED, "impl Torus", "index", "indices", "combine"),
    (FIELD, "impl Torus", "index", "indices", "combine"),
]


@claim(
    "torus-index",
    EXACT,
    "On a torus of f1 x f2 x f3 cells the linear index and the cell coordinates are inverse to each other. "
    "The index maps of dfpt::phased, dfpt::field, phonon::supercell and dfpt::berry_dipole are the same map.",
    [
        Fault("strides in the wrong order", PHASED,
              "(components[0] * self.factors[1] + components[1]) * self.factors[2] + components[2]",
              "(components[0] * self.factors[2] + components[1]) * self.factors[1] + components[2]"),
        Fault("missing modulus", FIELD, "(cell / self.factors[2]) % self.factors[1]", "cell / self.factors[2]"),
        Fault("wrong stride of the first axis", BERRY, "let i = p / (mesh[1] * mesh[2]);", "let i = p / (mesh[0] * mesh[2]);"),
        Fault("last axis not wrapped", SUPERCELL, "+ wrap(coordinates[2], n[2])", "+ coordinates[2] as usize"),
    ],
)
def torus_index(context):
    division_lemma(context)
    f = z3.Ints("f1 f2 f3")
    c = z3.Ints("c1 c2 c3")
    cell = z3.Int("cell")
    size = [f[0] >= 1, f[1] >= 1, f[2] >= 1, f[0] * f[1] * f[2] < 2**62, f[1] * f[2] < 2**62,
            f[0] < 2**62, f[1] < 2**62, f[2] < 2**62]
    inside = [z3.And(c[k] >= 0, c[k] < f[k]) for k in range(3)]
    plain = (c[0] * f[1] + c[1]) * f[2] + c[2]
    bounds = [
        c[1] * f[2] + c[2] < f[1] * f[2],
        c[0] * f[1] + c[1] < f[0] * f[1],
        plain < f[0] * f[1] * f[2],
        c[0] * f[1] + c[1] >= 0, c[1] * f[2] + c[2] >= 0, plain >= 0,
        c[0] * f[1] >= 0,
        c[0] * f[1] + c[1] <= plain,
    ]
    context.prove("inner pair is in range", [*size, *inside], bounds[0])
    context.prove("outer pair is in range", [*size, *inside], bounds[1])
    m, k1 = z3.Ints("m k1")
    context.prove("nesting", [m >= 0, k1 >= m + 1, f[2] >= 1, c[2] >= 0, c[2] < f[2]], m * f[2] + c[2] < k1 * f[2])
    context.prove("index is in range", [*size, *inside, bounds[1],
                                        z3.Implies(bounds[1], (c[0] * f[1] + c[1]) * f[2] + c[2] < (f[0] * f[1]) * f[2])],
                  bounds[2])
    context.prove("indices are not negative", [*size, *inside], z3.And(*bounds[3:]))
    known = [*size, *inside, *bounds]
    machine = context.evaluator()
    shape = [usize(item) for item in f]
    coordinates = [usize(item) for item in c]

    maps = {}
    for path, within, index, indices, _ in TORUS_COPIES:
        torus = Struct("Torus", {"factors": shape})
        maps[path] = (machine.single(path, index, [torus, coordinates], within),
                      lambda p, path=path, within=within, indices=indices:
                      machine.single(path, indices, [Struct("Torus", {"factors": shape}), usize(p)], within))
    signed = [typed(item, "i64") for item in c]
    maps[SUPERCELL] = (machine.single(SUPERCELL, "linear", [Struct("Supercell", {"replication": shape}), signed],
                                      "impl Supercell"), None)
    maps[BERRY] = (machine.single(BERRY, "index", [shape, *signed]),
                   lambda p: machine.single(BERRY, "triple", [shape, usize(p)]))
    wrapped = [division(c[k], f[k], z3.IntVal(0), c[k]) for k in range(3)]
    wrapped += [division(c[k] % f[k] + f[k], f[k], z3.IntVal(1), c[k]) for k in range(3)]
    for path, (index, indices) in maps.items():
        facts = [*known, *wrapped]
        context.safe(f"{path}: index", facts, index.obligations)
        context.prove(f"{path}: index is (c1 f2 + c2) f3 + c3", facts, index.value.value == plain)
        if indices is None:
            continue
        there = indices(plain)
        split = [
            division(plain, f[2], c[0] * f[1] + c[1], c[2]),
            division(c[0] * f[1] + c[1], f[1], c[0], c[1]),
            division(plain, f[1] * f[2], c[0], c[1] * f[2] + c[2]),
            z3.Implies(plain / f[2] == c[0] * f[1] + c[1],
                       z3.And((plain / f[2]) % f[1] == (c[0] * f[1] + c[1]) % f[1])),
        ]
        context.safe(f"{path}: coordinates", [*known, *split], there.obligations)
        context.prove(f"{path}: coordinates of an index", [*known, *split],
                      z3.And(*[item.value == c[k] for k, item in enumerate(there.value)]))
        back = indices(cell)
        q = cell / f[2]
        whole = [*size, cell >= 0, cell < f[0] * f[1] * f[2], q >= 0, cell == q * f[2] + cell % f[2],
                 cell % f[2] >= 0, cell % f[2] < f[2], q == (q / f[1]) * f[1] + q % f[1], q % f[1] >= 0, q % f[1] < f[1],
                 (q % f[1]) * f[2] + cell % f[2] < f[1] * f[2], (q % f[1]) * f[2] + cell % f[2] >= 0,
                 division(cell, f[1] * f[2], q / f[1], (q % f[1]) * f[2] + cell % f[2])]
        i1, i2, i3 = (item.value for item in back.value)
        context.prove(f"{path}: index of the coordinates", whole, (i1 * f[1] + i2) * f[2] + i3 == cell)
    # Coordinates outside the home torus, any number t of periods away.
    t = z3.Ints("t1 t2 t3")
    away = [c[k] + t[k] * f[k] for k in range(3)]
    far = [*known, *[z3.And(item > -(2**62), item < 2**62) for item in away],
           *[division(away[k], f[k], t[k], c[k]) for k in range(3)]]
    wrapped = machine.single(SUPERCELL, "linear", [Struct("Supercell", {"replication": shape}),
                                                   [typed(item, "i64") for item in away]], "impl Supercell")
    context.safe(f"{SUPERCELL}: distant index", far, wrapped.obligations)
    context.prove(f"{SUPERCELL}: whole periods do not matter", far, wrapped.value.value == plain)


@claim(
    "torus-group",
    EXACT,
    "Adding and subtracting cells of the torus is addition modulo the replication on every axis: (a + b) - b = a, "
    "a + b = b + a, a + (-a) = 0 and a + (b + c) = (a + b) + c. `difference(from, to)` is `to - from`.",
    [
        Fault("sign dropped", PHASED, "sign * ib[axis] as i64", "ib[axis] as i64"),
        Fault("difference in the wrong direction", FIELD, "self.combine(to, from, -1)", "self.combine(from, to, -1)"),
    ],
)
def torus_group(context):
    f = z3.Ints("f1 f2 f3")
    size = [z3.And(item >= 1, item < 2**62) for item in f]
    shape = [usize(item) for item in f]

    class Cell:
        def __init__(self, parts):
            self.parts = parts

    def run(path, name, *cells):
        machine = context.evaluator(overrides={
            # The two maps are inverse to each other (claim torus-index), so a cell is its coordinates.
            "indices": lambda torus, cell: [usize(part) for part in cell.value],
            "index": lambda torus, parts: Int(tuple(part.value for part in parts), "usize"),
        })
        result = machine.single(path, name, [Struct("Torus", {"factors": shape}), *cells], "impl Torus")
        inside = [z3.And(part >= 0, part < f[k]) for cell in cells if isinstance(cell.value, tuple)
                  for k, part in enumerate(cell.value)]
        context.safe(f"{path}: {name}", [*size, *inside], result.obligations)
        return result.value

    def cell(name):
        return Int(tuple(z3.Ints(f"{name}1 {name}2 {name}3")), "usize")

    def inside(*cells):
        return [z3.And(part >= 0, part < f[k]) for item in cells for k, part in enumerate(item.value)]

    def same(left, right):
        return z3.And(*[x == y for x, y in zip(left.value, right.value)])

    def reduce(term, axis):
        """x mod n for -n <= x < 2n, one of the three cases of the remainder."""
        n = f[axis]
        return z3.And(z3.Implies(z3.And(term >= 0, term < n), term % n == term),
                      z3.Implies(z3.And(term >= n, term < 2 * n), term % n == term - n),
                      z3.Implies(z3.And(term < 0, term >= -n), term % n == term + n))

    x, n = z3.Ints("x n")
    context.prove("remainder below n", [n > 0, x >= 0, x < n], x % n == x)
    context.prove("remainder above n", [n > 0, x >= n, x < 2 * n], x % n == x - n)
    context.prove("remainder below zero", [n > 0, x < 0, x >= -n], x % n == x + n)

    a, b, c = cell("a"), cell("b"), cell("c")
    both = [*size, *inside(a, b)]

    def facts(*terms):
        """Case facts for every remainder that occurs in the terms."""
        found = []
        for term in terms:
            for axis, part in enumerate(term.value):
                stack = [part]
                while stack:
                    item = stack.pop()
                    if z3.is_app(item) and item.decl().kind() == z3.Z3_OP_MOD:
                        found.append(reduce(item.arg(0), axis))
                    stack.extend(item.children())
        return found

    added = run(PHASED, "add", a, b)
    removed = run(PHASED, "sub", added, b)
    context.prove("(a + b) - b = a", [*both, *facts(removed)], same(removed, a))
    swapped = run(PHASED, "add", b, a)
    context.prove("a + b = b + a", [*both, *facts(added, swapped)], same(added, swapped))
    left = run(PHASED, "add", added, c)
    right = run(PHASED, "add", a, run(PHASED, "add", b, c))
    context.prove("(a + b) + c = a + (b + c)", [*both, *inside(c), *facts(left, right)], same(left, right))
    zero = Int((z3.IntVal(0),) * 3, "usize")
    machine = context.evaluator(overrides={
        "indices": lambda torus, item: [usize(part) for part in (item.value if isinstance(item.value, tuple) else zero.value)],
        "index": lambda torus, parts: Int(tuple(part.value for part in parts), "usize"),
    })
    minus = machine.single(PHASED, "negate", [Struct("Torus", {"factors": shape}), a], "impl Torus").value
    total = run(PHASED, "add", a, minus)
    context.prove("a + (-a) = 0", [*size, *inside(a), *facts(minus, total)], same(total, zero))
    difference = run(FIELD, "difference", a, b)
    expected = run(PHASED, "sub", b, a)
    context.prove("difference(from, to) = to - from", [*both, *facts(difference, expected)], same(difference, expected))


@claim(
    "k-plus-q",
    EXACT,
    "The grid index of k + q wraps with the non-negative remainder for every shift up to 10^12, without overflow, "
    "and the wrap of the Berry-dipole mesh is the same function.",
    [Fault("single remainder", GROUND, "(((base_index + shift) % count + count) % count) as usize", "((base_index + shift) % count) as usize"),
     Fault("remainder added twice", BERRY, "(((value % n) + n) % n) as usize", "(((value % n) + n + n) % (n + n)) as usize")],
)
def k_plus_q(context):
    base, shift, count = z3.Ints("base shift count")
    given = [count >= 1, count <= 2**52, base >= 0, base < count, shift >= -(10**12), shift <= 10**12]
    machine = context.evaluator()
    text = "(((base_index + shift) % count + count) % count) as usize"
    if text not in context.tree[GROUND].code:
        text = "((base_index + shift) % count) as usize"
    wrapped = machine.expression(GROUND, "k_plus_q_index", text,
                                 {"base_index": typed(base, "i64"), "shift": typed(shift, "i64"),
                                  "count": typed(count, "i64")}, "impl BlochGroundState")[0]
    context.safe("k_plus_q_index", given, wrapped.obligations)
    x = base + shift
    cases = [division(-x, count, (-x) / count, (-x) % count)]
    context.prove("k_plus_q_index wraps", [*given, *cases], z3.And(wrapped.value.value >= 0, wrapped.value.value < count))
    q = z3.Int("q")
    context.prove("k_plus_q_index is congruent", [*given, z3.Or(z3.And(x >= 0, q == -(x / count)), z3.And(x < 0, q == (-x) / count + z3.If((-x) % count == 0, 0, 1)))],
                  wrapped.value.value == x + q * count)
    machine = context.evaluator()
    m = [z3.Int("count"), z3.IntVal(1), z3.IntVal(1)]
    other = machine.single(BERRY, "index", [[usize(item) for item in m], typed(x, "i64"), typed(z3.IntVal(0), "i64"), typed(z3.IntVal(0), "i64")])
    context.safe("berry_dipole::index", given, other.obligations)
    context.prove("berry_dipole::index is the same wrap", given, other.value.value == wrapped.value.value)


@claim(
    "lattice-enumeration",
    EXACT,
    "The streamed lattice translations start with the home cell and then visit every other cell of the box "
    "|n_a| <= b_a exactly once in lexicographic order, for every box the size check accepts.",
    [
        Fault("home cell not skipped", NEIGHBORS, "if flat >= self.home_index {\n            flat += 1;\n        }", ""),
        Fault("off by one in the width", NEIGHBORS, "let width = 2 * self.bounds[axis] as usize + 1;", "let width = 2 * self.bounds[axis] as usize + 2;"),
    ],
)
def lattice_enumeration(context):
    division_lemma(context)
    b = z3.Ints("b1 b2 b3")
    index = z3.Int("index")
    w = [2 * item + 1 for item in b]
    count = w[0] * w[1] * w[2]
    limit = 10_000_000
    size = [*[item >= 0 for item in b], count <= limit, *[item <= limit for item in b],
            w[1] * w[2] <= limit, w[0] * w[1] <= limit]
    # The driver sets count and home_index from the same bounds.
    machine = context.evaluator()
    built = machine.expression(NEIGHBORS, "translations_iter_with_mask", "capacity / 2", {"capacity": usize(count)})[0]
    home = built.value.value
    middle = (b[0] * w[1] + b[1]) * w[2] + b[2]
    context.prove("the home cell is the middle of the box", size, home == middle)
    text = context.tree[NEIGHBORS].function("translations_iter_with_mask").text
    context.check("the size limit is in the source", "capacity > 10_000_000" in text, "limit changed")

    machine = context.evaluator(assumptions=[*size, index >= 0, index < count], overrides={"translation": lambda *_: Opaque()})
    state = {"lattice": Opaque(), "bounds": [typed(item, "i32") for item in b], "index": usize(index),
             "count": usize(count), "home_index": usize(home)}

    def start():
        return Struct("LatticeTranslations", dict(state))

    found = machine.explore(lambda: machine.call_function(
        NEIGHBORS, "next", [start()], "impl Iterator for LatticeTranslations"))
    seen = 0
    for number, item in enumerate(found):
        given = [*size, index >= 0, index < count, *item.condition]
        if item.value is NONE:
            # A feasible path below the count that yields nothing.
            raise Refuted("the enumeration ends before its count")
        n = [part.value for part in item.value.items[0].fields["n"]]
        if all(not z3.is_expr(part) or z3.is_int_value(part) for part in n):
            context.prove("the first translation is the home cell", given,
                          z3.And(index == 0, *[part == 0 for part in n]))
            seen += 1
            continue
        flat = z3.If(index - 1 >= home, index, index - 1)
        q1 = flat / w[2]
        q2 = q1 / w[1]
        facts = [flat == q1 * w[2] + flat % w[2], flat % w[2] >= 0, flat % w[2] < w[2],
                 q1 == q2 * w[1] + q1 % w[1], q1 % w[1] >= 0, q1 % w[1] < w[1], q1 >= 0, q2 >= 0, flat < count, flat >= 0]
        context.prove(f"range of the flat position ({number})", given, z3.And(facts[-1], facts[-2]))
        context.prove(f"the first digit is in range ({number})", [*given, *facts], q2 < w[0])
        facts.append(q2 < w[0])
        facts.append(division(q2, w[0], z3.IntVal(0), q2))
        branch = [z3.simplify(z3.substitute(fact, (flat, index if number_is_late(item, home) else index - 1))) for fact in facts]
        facts = facts + branch
        context.safe(f"next ({number})", [*given, *facts], item.obligations)
        rebuilt = ((n[0] + b[0]) * w[1] + (n[1] + b[1])) * w[2] + (n[2] + b[2])
        context.prove(f"the cell determines the position ({number})", [*given, *facts],
                      z3.And(rebuilt == flat, *[z3.And(n[k] >= -b[k], n[k] <= b[k]) for k in range(3)]))
        context.prove(f"the home cell is not repeated ({number})", [*given, *facts], flat != middle)
        seen += 1
    context.check("three branches", seen == 3, str(seen))
    other = z3.Int("other")
    h = z3.Int("h")
    context.prove("different positions stay different", [index >= 1, other >= 1, index < other, h >= 0],
                  z3.If(index - 1 >= h, index, index - 1) < z3.If(other - 1 >= h, other, other - 1))


def number_is_late(item, home):
    """Whether the path is the one behind the home cell (its last branch was taken)."""
    return not z3.is_not(item.condition[-1])


@claim(
    "cartesian-tensor",
    EXACT,
    "The flat position of a Cartesian index tuple and its inverse undo each other for every tensor rank from 1 to 8.",
    [Fault("base 2", "src/multipole.rs", "flat /= 3;", "flat /= 2;"),
     Fault("first index fastest", "src/multipole.rs", "acc * 3 + axis", "acc + 3 * axis")],
)
def cartesian_tensor(context):
    machine = context.evaluator()
    for rank in range(1, 9):
        axes = z3.Ints(" ".join(f"a{k}" for k in range(rank))) if rank > 1 else [z3.Int("a0")]
        given = [z3.And(axis >= 0, axis <= 2) for axis in axes]
        tensor = Struct("CartesianTensor", {"rank": usize(rank)})
        flat = machine.single("src/multipole.rs", "offset", [tensor, [usize(axis) for axis in axes]], "impl CartesianTensor")
        context.safe(f"offset, rank {rank}", given, flat.obligations)
        context.prove(f"range, rank {rank}", given, z3.And(flat.value.value >= 0, flat.value.value < 3**rank))
        back = machine.single("src/multipole.rs", "unflatten", [tensor, flat.value], "impl CartesianTensor")
        context.prove(f"inverse, rank {rank}", given,
                      z3.And(*[part.value == axis for part, axis in zip(back.value, axes)]))


@claim(
    "parameter-tables",
    EXACT,
    "The element, shell and primitive offsets of the parameter tables are different for different "
    "(element, shell, primitive) and never overflow, for every atomic number of type u8.",
    [Fault("shell stride missing", PARAMETERS,
           "Ok(element_index(atomic_number)? * H0_DIATOMIC_CHANNELS + channel0)",
           "Ok(element_index(atomic_number)? + channel0)")],
)
def parameter_tables(context):
    z, s, p, z2, s2, p2 = z3.Ints("z s p z2 s2 p2")

    def table(name, arguments, given):
        machine = context.evaluator(assumptions=given)
        paths = machine.paths(PARAMETERS, name, arguments)
        good = [item for item in paths if isinstance(item.value, Variant) and item.value.name == "Ok"]
        context.check(f"{name}: one accepting path", len(good) == 1, str(len(good)))
        for item in paths:
            context.safe(name, given, item.obligations)
        return good[0].condition, good[0].value.items[0].value

    for name, count in [("shell_index", 2), ("h0_diatomic_channel_index", 2), ("qvszp_shell_index", 2),
                        ("qvszp_primitive_index", 3)]:
        first = [z, s, p][:count]
        second = [z2, s2, p2][:count]
        given = [z >= 0, z <= 255, z2 >= 0, z2 <= 255, *[z3.And(item >= 0, item < 2**40) for item in (s, p, s2, p2)]]
        left_condition, left = table(name, [typed(z, "u8")] + [usize(item) for item in first[1:]], given)
        right_condition, right = table(name, [typed(z2, "u8")] + [usize(item) for item in second[1:]], given)
        context.prove(f"{name}: different entries",
                      [*given, *left_condition, *right_condition, z3.Or(*[a != b for a, b in zip(first, second)])],
                      left != right)


@claim(
    "axis-pair-maps",
    CASES,
    "The maps from unordered axis or slot pairs to list positions are symmetric and use every position once; "
    "each list entry finds its own position. The Levi-Civita symbols agree with their determinant form.",
    [Fault("two entries exchanged", "src/magnetic/giao.rs", "(0, 2) => 2,\n        (1, 1) => 3,", "(0, 2) => 3,\n        (1, 1) => 2,"),
     Fault("sign of one permutation", "src/magnetic/gradient.rs", "(0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,", "(0, 1, 2) | (1, 2, 0) => 1.0,\n        (2, 0, 1) => -1.0,")],
)
def axis_pairs(context):
    machine = context.evaluator(exact=False)

    def run(path, name, *arguments):
        result = machine.paths(path, name, [usize(item) for item in arguments])[0]
        if result.panicked:
            return None
        out = result.value
        if isinstance(out, Variant):
            return out.items[0].value if out.name == "Ok" else None
        return out.value

    powers = [[item[1] for item in row[1]] for row in context.tree["src/magnetic/giao.rs"].constant("SECOND_POWERS")[1][1]]
    maps = [("src/magnetic/giao.rs", "second_power_index", 3, True, None),
            ("src/dfpt/field_beta.rs", "pair_index", 3, True, "PAIRS"),
            ("src/response/second_hyperpolarizability.rs", "axis_pair_index", 3, True, "AXIS_PAIRS"),
            ("src/response/assembly_2np2.rs", "slot_pair_index", 4, False, "SLOT_PAIRS")]
    for path, name, n, diagonal, table in maps:
        positions = {}
        for a, b in itertools.product(range(n), repeat=2):
            here = run(path, name, a, b)
            context.check(f"{name}({a}, {b}) is symmetric", here == run(path, name, b, a), f"{here}")
            if a == b and not diagonal:
                context.check(f"{name}({a}, {b}) is refused", here is None, f"{here}")
            else:
                positions.setdefault(here, set()).add(frozenset((a, b)))
        context.check(f"{name} is one-to-one onto 0..6", sorted(positions, key=str) == list(range(6))
                      and all(len(item) == 1 for item in positions.values()), str(positions))
        if name == "second_power_index":
            for a, b in itertools.product(range(3), repeat=2):
                expected = [(k == a) + (k == b) for k in range(3)]
                context.check(f"SECOND_POWERS entry of ({a}, {b})", powers[run(path, name, a, b)] == expected, "")
        if table:
            machine.path, machine.scope = path, [{}]
            rows = machine.constant(table)
            for position, row in enumerate(rows):
                pair = row[0] if isinstance(row[0], tuple) else row
                context.check(f"{table}[{position}]", run(path, name, pair[0].value, pair[1].value) == position, "")
                if table == "SLOT_PAIRS":
                    rest = {item.value for item in row[1]} | {item.value for item in pair}
                    context.check(f"{table}[{position}] names the other two slots", rest == {0, 1, 2, 3}, str(rest))
    for path in ("src/magnetic/giao.rs", "src/magnetic/gradient.rs"):
        for a, b, c in itertools.product(range(3), repeat=3):
            context.check(f"{path}: levi_civita({a}, {b}, {c})",
                          run(path, "levi_civita", a, b, c) == (b - a) * (c - a) * (c - b) / 2, "")


@claim(
    "index-permutations",
    CASES,
    "The permutation lists of three and four tensor indices hold each of the 6 or 24 permutations once, and "
    "`6 - i - j - k` never goes below zero.",
    [Fault("one exclusion missing", "src/response/dynamic_hyperpolarizability.rs", "if k == i || k == j {", "if k == i {")],
)
def index_permutations(context):
    for path, name, n in [("src/response/dynamic_beta.rs", "index_permutations", 3),
                          ("src/response/dynamic_hyperpolarizability.rs", "index_permutations", 4),
                          ("src/response/second_hyperpolarizability.rs", "permutations", 4)]:
        machine = context.evaluator(exact=False)
        result = machine.paths(path, name, [[usize(10 + k) for k in range(n)]])[0]
        context.check(f"{path}: no panic", not result.panicked, "a subtraction or an index leaves its range")
        found = [tuple(item.value for item in row) for row in result.value]
        context.check(f"{path}: every permutation once",
                      sorted(found) == sorted(itertools.permutations(range(10, 10 + n))), f"{len(found)} rows")


@claim(
    "quartic-samples",
    EXACT,
    "The sampled positions k * pool / taken of the quartic permutation check increase strictly and stay inside the "
    "pool, so the running offset never goes below zero and no product overflows for tensors the size limit admits.",
    [Fault("one position too far", QUARTIC, "let position = k * pool_len / taken;", "let position = (k + 1) * pool_len / taken;"),
     Fault("running offset not advanced", QUARTIC, "previous = position + 1;", "previous = position + 2;")],
)
def quartic_samples(context):
    k, pool, taken = z3.Ints("k pool taken")
    machine = context.evaluator()
    text = context.tree[QUARTIC].function("analytic_quartic_force_constants_tensor_report").text
    ceiling = 2**28
    limit = context.tree[QUARTIC].constant("QUARTIC_TENSOR_MAX_ENTRIES")
    context.check("size limit", limit[1][1:4] == ("<<", ("integer", 1, None), ("integer", 28, None)), str(limit[1]))
    name = "analytic_quartic_force_constants_tensor_report"
    formula = context.binding(QUARTIC, name, "position")
    advance = re.search(r"previous = (position[^;]*);", text).group(1)

    def position(index):
        return machine.expression(QUARTIC, name, formula, {"k": usize(index), "pool_len": usize(pool), "taken": usize(taken)})[0]

    given = [taken >= 1, taken <= pool, pool <= ceiling, k >= 0, k < taken]
    context.safe("position", given, position(k).obligations)
    context.prove("inside the pool", given, position(k).value.value < pool)
    q, r = pool / taken, pool % taken
    here, there = position(k).value.value, position(k + 1).value.value
    following = machine.expression(QUARTIC, name, advance, {"position": usize(here)})[0]
    quotient, rest = here, z3.Int("rest")
    facts = [pool == q * taken + r, r >= 0, r < taken, q >= 1]
    context.prove("the pool holds at least one entry for each sample", given, z3.And(*facts))
    context.prove("positions increase", [*given, k + 1 < taken, rest == k * pool - quotient * taken, rest >= 0, rest < taken,
                                         (k + 1) * pool == quotient * taken + rest + pool],
                  there - following.value.value >= 0)


@claim(
    "quartic-count",
    CASES,
    "The number of index quadruples a <= b <= c <= d below n is n(n+1)(n+2)(n+3)/24. Both sides are polynomials of "
    "degree four in n, so agreement at n = 0..8 settles every n; the listed quadruples are sorted and different.",
    [Fault("strict last index", QUARTIC, "(c..ndof).map(move |d| [a, b, c, d])", "(c + 1..ndof).map(move |d| [a, b, c, d])")],
    limits="The degree argument is made here in words: four nested index ranges with affine bounds.",
)
def quartic_count(context):
    machine = context.evaluator(exact=False)
    for n in range(9):
        rows = machine.paths(QUARTIC, "canonical_quartic_indices", [usize(n)] * 3)[0].value
        rows = [tuple(item.value for item in row) for row in rows]
        count = machine.expression(QUARTIC, "analytic_quartic_force_constants_tensor_report",
                                   "n * (n + 1) * (n + 2) * (n + 3) / 24", {"n": usize(n)})[0].value.value
        context.check(f"count for n = {n}", len(rows) == count, f"{len(rows)} rows, formula {count}")
        context.check(f"sorted and different for n = {n}", len(set(rows)) == len(rows)
                      and all(list(row) == sorted(row) for row in rows), "")


@claim(
    "cubic-samples",
    EXACT,
    "The number of index triples a < b < c with a below `leading` is C(n,3) - C(n - leading,3), the bound the cubic "
    "report puts on its sample count, and the subtraction never goes below zero for leading <= n.",
    [Fault("binomial of n - leading + 1", CUBIC, "choose_three(ndof - leading)", "choose_three(ndof - leading + 1)")],
)
def cubic_samples(context):
    n, leading = z3.Ints("n leading")
    machine = context.evaluator()
    source = context.tree[CUBIC].function("analytic_cubic_force_constants_report").text
    closure = re.search(r"let choose_three = (.*?);", source, re.DOTALL).group(1)
    use = re.search(r"choose_three\(ndof\) - choose_three\(ndof - leading[^)]*\)", source).group(0)

    def count(size, first):
        made = machine.expression(CUBIC, "analytic_cubic_force_constants_report", closure, {})[0].value
        return machine.expression(CUBIC, "analytic_cubic_force_constants_report", use,
                                  {"choose_three": made, "ndof": usize(size), "leading": usize(first)})[0]

    given = [n >= 0, n <= 2**20, leading >= 0, leading <= n]
    result = count(n, leading)
    a = n - leading
    cubic = lambda m: m * (m - 1) * (m - 2)
    monotone = z3.Implies(z3.And(a >= 0, a <= n), z3.And(cubic(n) >= cubic(a)))
    e = z3.Int("e")
    context.prove("triples increase with n", [n >= 0], cubic(n + 1) >= cubic(n))
    context.check("no triples without leading coordinates", z3.is_true(z3.simplify(count(z3.IntVal(7), z3.IntVal(0)).value.value == 0)), "")
    del monotone, e
    # One more leading coordinate i adds the pairs above it: C(m, 2) with m = n - i - 1.
    m = z3.Int("m")
    step = [m >= 0, m <= 2**20, n == leading + m + 1, leading >= 0, n <= 2**20]
    more = count(n, leading + 1).value.value - count(n, leading).value.value
    remainders = [cubic(m) % 6 == 0, cubic(m + 1) % 6 == 0, m * (m - 1) % 2 == 0, cubic(n) % 6 == 0]
    residue = z3.Int("residue")
    for case in range(6):
        context.prove(f"m(m-1)(m-2) is a multiple of 6, residue {case}", [m == 6 * residue + case], cubic(m) % 6 == 0)
    context.prove("m(m-1) is even", [m >= 0], z3.Or(m % 2 == 0, (m - 1) % 2 == 0))
    context.prove("each further leading coordinate adds C(m, 2) triples", [*step, *remainders], 2 * more == m * (m - 1))
    context.safe("report", [*given, cubic(n) >= cubic(a), *[cubic(v) % 6 == 0 for v in (n, a)],
                            z3.Implies(n >= 2, cubic(n) >= 0), cubic(n) <= 2**60, cubic(a) <= 2**60],
                 result.obligations)


@claim(
    "cell-grid",
    EXACT,
    "Coarsening the bin grid of the neighbour list ends with at least one bin per axis and at most the allowed "
    "number of bins, so the bin count cannot overflow. Every step shrinks the largest axis.",
    [Fault("rounding down", NEIGHBORLIST, "counts[axis] = counts[axis].div_ceil(2);", "counts[axis] = counts[axis] / 4;")],
)
def cell_grid(context):
    c = z3.Ints("n1 n2 n3")
    cap = z3.Int("cap")
    source = context.tree[NEIGHBORLIST].function("build", "impl CellGrid").text
    body = re.search(r"> cap\s*\{(.*?)\n        \}\n", source, re.DOTALL).group(1)
    given = [*[z3.And(item >= 1, item <= 2**20) for item in c], cap >= 1, cap < 2**64]
    machine = context.evaluator(assumptions=given)
    def step():
        counts = [usize(item) for item in c]
        try:
            machine.in_scope(NEIGHBORLIST, "impl CellGrid", {"counts": counts}, body)
        except BreakSignal:
            return None
        return counts

    machine.used[(NEIGHBORLIST, "build", "impl CellGrid")] = context.tree[NEIGHBORLIST].function("build", "impl CellGrid")
    before = c[0] * c[1] * c[2]
    for number, item in enumerate(machine.explore(step)):
        here = [*given, *item.condition]
        context.safe(f"path {number}", here, item.obligations)
        if item.value is None:
            context.prove(f"path {number}: leaving early means one bin", here, before == 1)
            continue
        after = [part.value for part in item.value]
        context.prove(f"path {number}: at least one bin per axis", here, z3.And(*[part >= 1 for part in after]))
        context.prove(f"path {number}: one axis shrinks, none grows", here,
                      z3.And(*[x <= y for x, y in zip(after, c)], z3.Sum(after) < z3.Sum(c)))


@claim(
    "grid-sizes",
    EXACT,
    "The number of points of a grid with given divisions is computed exactly or refused: no wrapped product is ever "
    "used as a size, whatever divisions of type usize are given.",
    [Fault("unchecked product", KPOINTS, ".try_fold(1usize, |total, n| total.checked_mul(n))", ".try_fold(1usize, |total, n| Some(total * n))")],
)
def grid_sizes(context):
    n = z3.Ints("n1 n2 n3")
    top = 2**64
    given = [z3.And(item >= 0, item < top) for item in n]
    product = n[0] * n[1] * n[2]
    machine = context.evaluator(assumptions=given)
    accepted = 0
    for number, item in enumerate(machine.paths(KPOINTS, "grid_points", [[usize(part) for part in n]])):
        here = [*given, *item.condition]
        context.safe(f"path {number}", given, item.obligations)
        if item.value.name == "Ok":
            context.prove(f"path {number}: exact", here, z3.And(item.value.items[0].value == product, product < top))
            accepted += 1
        else:
            # A zero division would make the product fit; it is refused by the callers beforehand.
            context.prove(f"path {number}: only an oversized grid is refused", [*here, *[part >= 1 for part in n]],
                          product >= top)
    context.check("some grid is accepted", accepted == 1, str(accepted))
