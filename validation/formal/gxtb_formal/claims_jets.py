# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""The truncated Taylor algebra: index tables, product, composition, elementary functions."""

import itertools
import math
import re
from pathlib import Path

import z3

from .evaluate import Int, Real, Struct
from .harness import CASES, REALS, Fault, claim, usize

TABLES = "src/jet/tables.rs"
ALGEBRA = "src/jet/algebra.rs"
ELEMENTARY = "src/jet/elementary.rs"
MODULE = "src/jet/mod.rs"
SPECIAL = "src/formula/special.rs"
HEADER = "impl<const D: usize, const ORDER: usize, const N: usize> Jet<D, ORDER, N>"
FILES = (TABLES, ALGEBRA, ELEMENTARY, MODULE, SPECIAL)


def shapes(root):
    """Every `Jet<D, ORDER, N>` with literal numbers in the library source."""
    found = set()
    for path in sorted((Path(root) / "src").rglob("*.rs")):
        for match in re.finditer(r"\bJet\s*(?:::)?<\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*>", path.read_text(encoding="utf-8")):
            found.add(tuple(map(int, match.groups())))
        for match in re.finditer(r"\bJet<\s*(\d+)\s*,\s*(\d+)\s*,\s*\{\s*ncoef\(", path.read_text(encoding="utf-8")):
            d, order = map(int, match.groups())
            found.add((d, order, math.comb(d + order, order)))
    return sorted(found)


def graded(d, order):
    """All exponent tuples by degree, each degree in descending lexicographic order."""
    out = []
    for total in range(order + 1):
        out += sorted((alpha for alpha in itertools.product(range(total + 1), repeat=d) if sum(alpha) == total), reverse=True)
    return out


def generic(d, order, n):
    return {"D": usize(d), "ORDER": usize(order), "N": usize(n)}


def plain(value):
    return [plain(item) for item in value] if isinstance(value, list) else value.value


def tables(context, d, order, n):
    """The six tables of one shape, run from the source."""
    machine = context.evaluator(search=FILES, generics=generic(d, order, n))

    def run(name, *arguments):
        return machine.single(TABLES, name, list(arguments)).value

    indices = run("multi_indices")
    return {
        "indices": indices, "product": run("product_table", indices), "partners": run("partner_count_table", indices),
        "factorial": run("factorial_table", indices), "pairs": run("pair_index_table"),
        "count": run("ncoef", usize(d), usize(order)),
    }, machine


@claim(
    "jet-tables", CASES,
    "For every Taylor shape Jet<D, ORDER, N> written in the library with at most 100 coefficients, the coefficient "
    "count is binomial(D + ORDER, ORDER), the index list is the complete graded list, the closed-form rank inverts it, "
    "and the product, partner, factorial and pair tables are the ones addition of exponents defines.",
    [Fault("rank without the last leading component", TABLES, "while i + 1 < D {\n        let a = alpha[i] as usize;", "while i + 2 < D {\n        let a = alpha[i] as usize;"),
     Fault("successor loses the tail", TABLES, "alpha[i + 1] += tail + 1;", "alpha[i + 1] += 1;"),
     Fault("one partner too many", TABLES, "let free = ORDER - degree(&indices[i]);", "let free = ORDER;"),
     Fault("factorial stops early", TABLES, "while k > 1 {", "while k > 2 {")],
    limits="A finite check of the shapes in use, not a proof for all D and ORDER. Larger shapes are covered by the "
           "claim jet-rank through the rank formula.",
)
def jet_tables(context):
    checked = [shape for shape in shapes(context.tree.root) if shape[2] <= 100]
    context.check("shapes found", len(checked) >= 10)
    for d, order, n in checked:
        label = f"Jet<{d}, {order}, {n}>"
        wanted = graded(d, order)
        context.check(f"{label}: count", n == len(wanted) == math.comb(d + order, order), f"N = {n}")
        made, machine = tables(context, d, order, n)
        context.check(f"{label}: ncoef", made["count"].value == n)
        context.check(f"{label}: list", [tuple(item) for item in plain(made["indices"])] == wanted)
        place = {alpha: i for i, alpha in enumerate(wanted)}
        product, partners = plain(made["product"]), plain(made["partners"])
        for i, a in enumerate(wanted):
            rank = machine.single(TABLES, "index_of", [made["indices"][i]]).value
            context.check(f"{label}: rank of {a}", rank.name == "Some" and rank.items[0].value == i)
            inside = [j for j, b in enumerate(wanted) if sum(a) + sum(b) <= order]
            context.check(f"{label}: partners of {a}", inside == list(range(partners[i])), f"{partners[i]} partners, not {len(inside)}")
            row = [place.get(tuple(x + y for x, y in zip(a, b)), 65535) for b in wanted]
            context.check(f"{label}: products of {a}", product[i] == row)
            context.check(f"{label}: factorial of {a}", made["factorial"][i].value.as_fraction() == math.prod(map(math.factorial, a)))
        for a, b in itertools.product(range(d), repeat=2):
            pair = tuple((k == a) + (k == b) for k in range(d))
            context.check(f"{label}: pair {a}, {b}", plain(made["pairs"])[a][b] == place.get(pair, 65535))


@claim(
    "jet-rank", CASES,
    "For every larger shape in the library, the closed-form rank enumerates the complete graded list and rejects a "
    "degree above the truncation order; coefficient positions fit the 16-bit table entries.",
    [Fault("degree offset", TABLES, "ncoef(D, total - 1)", "ncoef(D, total)")],
    limits="A finite check of the shapes in use.",
)
def jet_rank(context):
    large = [shape for shape in shapes(context.tree.root) if shape[2] > 100]
    context.check("shapes found", bool(large))
    for d, order, n in large:
        machine = context.evaluator(search=FILES, generics=generic(d, order, n))
        wanted = graded(d, order)
        context.check(f"Jet<{d}, {order}, {n}>: count", n == len(wanted) < 65535)
        for i, alpha in enumerate(wanted):
            rank = machine.single(TABLES, "index_of", [[Int(a, "u8") for a in alpha]]).value
            context.check(f"rank of {alpha}", rank.name == "Some" and rank.items[0].value == i, f"{rank}")
        beyond = [Int(order + 1 if k == 0 else 0, "u8") for k in range(d)]
        context.check("beyond the order", machine.single(TABLES, "index_of", [beyond]).value.name == "None")


class Algebra:
    """Jets with symbolic coefficients of one shape."""

    def __init__(self, context, d, order, **options):
        self.wanted = graded(d, order)
        self.order, self.n = order, len(self.wanted)
        made, _ = tables(context, d, order, self.n)
        overrides = {"PRODUCT_REF": made["product"], "PARTNERS_REF": made["partners"], "_OK": ()}
        overrides.update(options.pop("overrides", {}))
        self.machine = context.evaluator(search=FILES, generics=generic(d, order, self.n), overrides=overrides,
                                         impls={"Jet": HEADER}, **options)

    def jet(self, name):
        return Struct("Jet", {"c": [Real(z3.Real(f"{name}{i}")) for i in range(self.n)]})

    def polynomial(self, jet):
        return {alpha: item.value for alpha, item in zip(self.wanted, jet.fields["c"])}

    def product(self, left, right):
        """The product of two polynomials without the terms above the order."""
        out = {alpha: z3.RealVal(0) for alpha in self.wanted}
        for (a, x), (b, y) in itertools.product(left.items(), right.items()):
            total = tuple(p + q for p, q in zip(a, b))
            if total in out:
                out[total] = out[total] + x * y
        return out


SMALL = ((1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (2, 4), (3, 2), (3, 3))


@claim(
    "jet-product", REALS,
    "Multiplying two Taylor jets gives exactly the product of the two polynomials without the terms above the order, "
    "for arbitrary coefficients; the variant that skips zero coefficients returns the same sums.",
    [Fault("one partner left out", ALGEBRA, "for j in 0..bound {\n                c[row[j] as usize] += ai * rhs.c[j];\n            }\n        }\n        Self { c }\n    }\n\n    /// [`Self::convolve_dense`]", "for j in 1..bound {\n                c[row[j] as usize] += ai * rhs.c[j];\n            }\n        }\n        Self { c }\n    }\n\n    /// [`Self::convolve_dense`]"),
     Fault("sparse loop stops early", ALGEBRA, "if j >= bound {", "if j + 1 >= bound {"),
     Fault("zero row ends the loop", ALGEBRA, "if ai == 0.0 {\n                continue;", "if ai == 0.0 {\n                break;")],
    limits="Real-number statement for up to 20 coefficients (dense) and 4 coefficients (sparse, every pattern of "
           "zeros). The source argues separately that skipped terms are signed zeros; the claim signed-zero-terms "
           "proves the binary64 fact behind that argument.",
)
def jet_product(context):
    for d, order in SMALL:
        algebra = Algebra(context, d, order)
        a, b = algebra.jet("a"), algebra.jet("b")
        found = algebra.machine.single(ALGEBRA, "convolve_dense", [a, b, usize(0)], HEADER).value
        wanted = algebra.product(algebra.polynomial(a), algebra.polynomial(b))
        for alpha, item in algebra.polynomial(found).items():
            context.prove(f"({d}, {order}): coefficient {alpha}", [], z3.simplify(item, som=True) == z3.simplify(wanted[alpha], som=True))
    for d, order in ((1, 1), (1, 2), (2, 1), (1, 3)):
        algebra = Algebra(context, d, order)
        a, b = algebra.jet("a"), algebra.jet("b")
        wanted = algebra.product(algebra.polynomial(a), algebra.polynomial(b))
        for number, item in enumerate(algebra.machine.paths(ALGEBRA, "convolve_sparse", [a, b, usize(0)], HEADER)):
            found = algebra.polynomial(item.value)
            context.prove(f"sparse ({d}, {order}): pattern {number}", item.condition, z3.And(*[found[k] == wanted[k] for k in wanted]))


@claim(
    "jet-composition", REALS,
    "Horner evaluation of a function of a jet gives the truncated Taylor composition: with f = f0 + delta the result "
    "is the sum of g_k/k! delta^k, for arbitrary derivative tables and coefficients.",
    [Fault("factorial left out", ELEMENTARY, "r = delta.convolve_from(&r, 1) + g[k] / FACT[k];", "r = delta.convolve_from(&r, 1) + g[k];"),
     Fault("value kept in the increment", ELEMENTARY, "delta.c[0] = 0.0;", "delta.c[0] = delta.c[0];", ("delta.convolve_from(&r, 1)", "delta.convolve_from(&r, 0)")),
     Fault("one order short", ELEMENTARY, "let mut k = ORDER;", "let mut k = ORDER - 1;")],
    limits="Real-number statement for the shapes (1, 1), (1, 2), (1, 4), (2, 2), (2, 3) and (3, 2).",
)
def jet_composition(context):
    for d, order in ((1, 1), (1, 2), (1, 4), (2, 2), (2, 3), (3, 2)):
        algebra = Algebra(context, d, order)
        f = algebra.jet("f")
        table = [Real(z3.Real(f"g{k}")) for k in range(5)]
        found = algebra.machine.single(ELEMENTARY, "compose", [f, table], HEADER).value
        delta = algebra.polynomial(f)
        origin = (0,) * d
        delta[origin] = z3.RealVal(0)
        power = {alpha: z3.RealVal(int(alpha == origin)) for alpha in algebra.wanted}
        wanted = {alpha: z3.RealVal(0) for alpha in algebra.wanted}
        for k in range(order + 1):
            for alpha in wanted:
                wanted[alpha] = wanted[alpha] + table[k].value * power[alpha] / math.factorial(k)
            power = {alpha: z3.simplify(term, som=True) for alpha, term in algebra.product(power, delta).items()}
        for alpha, item in algebra.polynomial(found).items():
            context.prove(f"({d}, {order}): coefficient {alpha}", [], z3.simplify(item, som=True) == z3.simplify(wanted[alpha], som=True))


FUNCTIONS = {
    "exp": "", "ln": "x", "ln_1p": "x", "sqrt": "x", "cbrt": "x", "recip": "x", "erf": "", "erfc": "", "tanh": "",
    "cosh": "", "sinh": "", "sin": "", "cos": "",
}


@claim(
    "jet-derivative-tables", REALS,
    "In the derivative table of every elementary function each entry is the derivative of the one before it, up to "
    "fourth order, and the first entry is the function itself.",
    [Fault("fourth derivative of tanh", ELEMENTARY, "8.0 * t * s * (2.0 - 3.0 * t2)", "8.0 * t * s * (1.0 - 3.0 * t2)"),
     Fault("third derivative of the square root", ELEMENTARY, "0.375 * s * inv2 * inv", "0.25 * s * inv2 * inv"),
     Fault("Hermite polynomial", ELEMENTARY, "-e * (8.0 * x2 * x - 12.0 * x)", "-e * (8.0 * x2 * x - 6.0 * x)"),
     Fault("exponent of powf", ELEMENTARY, "*slot = falling * x.powf(p - k as f64);", "*slot = falling * x.powf(p + 1.0 - k as f64);")],
    limits="Real-number statement on the domain of each function (positive argument for ln, sqrt, cbrt, the "
           "reciprocal and powf). powi is checked for the exponents -6 to 8, powf for every exponent that is not 0, 1, 2 or 3.",
)
def jet_elementary(context):
    x, p = z3.Reals("x p")

    def check(name, arguments, hypotheses, boxes, first):
        machine = context.evaluator(search=FILES, generics=generic(1, 4, 5), impls={"Jet": HEADER}, assumptions=hypotheses,
                                    overrides={"compose": lambda jet, table: table})
        jet = Struct("Jet", {"c": [Real(x)] + [Real(0)] * 4})
        table = [item.value for item in machine.single(ELEMENTARY, name, [jet, *arguments], HEADER).value]
        context.equal(f"{name}: value", table[0], first(machine), hypotheses, boxes)
        for k in range(4):
            context.is_term_derivative(f"{name}: derivative {k + 1}", table[k], table[k + 1], x, hypotheses, boxes)

    for name, domain in FUNCTIONS.items():
        def value(machine, name=name):
            return machine.real_method(Real(x), name, []).value
        check(name, [], [x > 0] if domain else [], dict(x=(0.3, 3.0) if domain else (-2.0, 2.0)), value)
    apart = [x > 0] + [p != k for k in range(4)]
    check("powf", [Real(p)], apart, dict(x=(0.3, 3.0), p=(-3.0, 3.0)), lambda machine: machine.real_method(Real(x), "powf", [Real(p)]).value)
    for n in range(-6, 9):
        check("powi", [Int(n, "i32")], [x > 0], dict(x=(0.3, 3.0)),
              lambda machine, n=n: machine.real_method(Real(x), "powi", [Int(n, "i32")]).value)
