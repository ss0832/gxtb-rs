# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Determinants stored as machine words, and binary64 facts the code relies on."""

import math

import z3

from .evaluate import Int, Real, Variant
from .harness import CASES, FLOATS, WORD, Fault, claim, usize

CURIE = "src/magnetic/mcd/molecular_curie.rs"
DEGENERATE = "src/spin/g_tensor/degenerate.rs"


class State:
    """Zero or a signed determinant."""

    def __init__(self, alive, word, odd):
        self.alive, self.word, self.odd = alive, word, odd


def same(left, right, negate=False):
    odd = z3.Xor(right.odd, z3.BoolVal(negate))
    return z3.And(left.alive == right.alive,
                  z3.Implies(left.alive, z3.And(left.word == right.word, left.odd == odd)))


def ladder(context, name, state, orbital):
    """`annihilate` or `create` of the source, applied to a signed determinant."""
    machine = context.evaluator(literal_kind="u16")
    alive, word, odd = z3.BoolVal(False), state.word, state.odd
    paths = machine.paths(CURIE, name, [Int(state.word, "u16"), Int(orbital, "usize")])
    for item in paths:
        context.safe(name, [z3.ULT(orbital, 16)], item.obligations)
        if item.value.name != "Some":
            continue
        new, sign = item.value.items[0]
        here = z3.And(*item.condition)
        negative = z3.simplify(sign.value < 0)
        alive = z3.Or(alive, here)
        word = z3.If(here, new.value, word)
        odd = z3.If(here, z3.Xor(state.odd, negative), odd)
    return State(z3.And(state.alive, alive), word, odd)


def start(name="det"):
    return State(z3.BoolVal(True), z3.BitVec(name, 16), z3.BoolVal(False))


@claim(
    "fermion-signs",
    WORD,
    "`annihilate` and `create` satisfy the canonical anticommutation relations on every 16-bit determinant and for "
    "every pair of orbitals: {a_p, a_q} = 0, {c_p, c_q} = 0 and {a_p, c_q} = delta_pq.",
    [Fault("occupation counted up to and including the orbital", CURIE, "(det & (bit - 1)).count_ones()", "(det & (bit | (bit - 1))).count_ones()"),
     Fault("no sign", CURIE, "(det & bit != 0).then(|| (det ^ bit, occupation_sign(det, bit)))", "(det & bit != 0).then(|| (det ^ bit, 1.0))"),
     Fault("creation leaves the word unchanged", CURIE, "(det & bit == 0).then(|| (det | bit, occupation_sign(det, bit)))", "(det & bit == 0).then(|| (det, occupation_sign(det, bit)))")],
)
def fermion_signs(context):
    state = start()
    p, q = z3.BitVecs("p q", 16)
    orbitals = [z3.ULT(p, 16), z3.ULT(q, 16)]
    for name in ("annihilate", "create"):
        one = ladder(context, name, ladder(context, name, state, q), p)
        two = ladder(context, name, ladder(context, name, state, p), q)
        context.prove(f"{name}: order changes the sign", [*orbitals, p != q], same(one, two, negate=True))
        context.prove(f"{name}: twice gives zero", [*orbitals, p == q], z3.Not(one.alive))
    mixed = ladder(context, "annihilate", ladder(context, "create", state, q), p)
    other = ladder(context, "create", ladder(context, "annihilate", state, p), q)
    context.prove("a_p c_q = -c_q a_p for different orbitals", [*orbitals, p != q], same(mixed, other, negate=True))
    unchanged = z3.And(z3.Xor(mixed.alive, other.alive),
                       z3.If(mixed.alive, z3.And(mixed.word == state.word, z3.Not(mixed.odd)),
                             z3.And(other.word == state.word, z3.Not(other.odd))))
    context.prove("a_p c_p + c_p a_p = 1", [*orbitals, p == q], unchanged)


def ones(word):
    total = z3.BitVecVal(0, 32)
    for i in range(word.size()):
        total = total + z3.ZeroExt(31, z3.Extract(i, i, word))
    return total


@claim(
    "time-reversal",
    WORD,
    "Time reversal of a determinant of n <= 7 spatial orbitals keeps the electron number, squares to (-1)^N, and "
    "turns c_p(alpha) into c_p(beta) and c_p(beta) into -c_p(alpha), with exactly the signs `time_reversal` returns.",
    [Fault("sign from the beta count alone", CURIE, "beta.count_ones() * (1 + alpha.count_ones())", "beta.count_ones() * alpha.count_ones()"),
     Fault("spin blocks not exchanged", CURIE, "let reverse = (alpha << orbitals) | beta;", "let reverse = (beta << orbitals) | alpha;")],
    limits="The search for the reversed determinant is assumed to succeed; the claim shows that its electron number is "
           "the one of the complete list.",
)
def time_reversal(context):
    for n in range(1, 8):
        limit = z3.BitVecVal(2 ** (2 * n), 17)

        def reverse(state, n=n):
            # The list holds one determinant and the search returns the word it is asked for.
            machine = context.evaluator(literal_kind="u16", overrides={
                "binary_search": lambda words, wanted: Variant("Ok", wanted)})
            alive, word, odd = z3.BoolVal(False), state.word, state.odd
            for item in machine.paths(CURIE, "time_reversal", [[Int(state.word, "u16")], usize(n)]):
                context.safe(f"n = {n}", [z3.ULT(z3.ZeroExt(1, state.word), limit)], item.obligations)
                new, sign = item.value[0]
                here = z3.And(*item.condition)
                alive = z3.Or(alive, here)
                word = z3.If(here, new.value, word)
                odd = z3.If(here, z3.Xor(state.odd, z3.simplify(sign.value < 0)), odd)
            return State(z3.And(state.alive, alive), word, odd)

        state = start()
        inside = [z3.ULT(z3.ZeroExt(1, state.word), limit)]
        once = reverse(state)
        context.prove(f"n = {n}: electron number", inside, z3.And(ones(once.word) == ones(state.word),
                                                               z3.ULT(z3.ZeroExt(1, once.word), limit)))
        twice = reverse(once)
        parity = z3.Extract(0, 0, ones(state.word)) == 1
        context.prove(f"n = {n}: twice", inside, z3.And(twice.word == state.word, twice.odd == parity))
        p = z3.BitVec("p", 16)
        for spin, source, target in (("alpha", p, p + n), ("beta", p + n, p)):
            left = reverse(ladder(context, "create", state, source))
            right = ladder(context, "create", once, target)
            context.prove(f"n = {n}: creation of {spin}", [*inside, z3.ULT(p, n)],
                          same(left, right, negate=spin == "beta"))


@claim(
    "one-body-lift",
    WORD,
    "The one-body operator of the g-tensor model carries the sign of c_p a_q on every 64-bit determinant: it equals "
    "the parity of the occupied orbitals strictly between p and q.",
    [Fault("creation counted in the original determinant", DEGENERATE, "let create = (removed & ((1 << p) - 1)).count_ones();", "let create = (det & ((1 << p) - 1)).count_ones();")],
)
def one_body_lift(context):
    det, p, q = z3.BitVecs("det p q", 64)
    machine = context.evaluator(literal_kind="u64")
    body = context.tree[DEGENERATE].function("lift").text
    given = [z3.ULT(p, 64), z3.ULT(q, 64), det & (z3.BitVecVal(1, 64) << q) != 0,
             (det ^ (z3.BitVecVal(1, 64) << q)) & (z3.BitVecVal(1, 64) << p) == 0]
    values = {"det": Int(det, "u64"), "q": Int(q, "usize"), "p": Int(p, "usize")}
    for name in ("removed", "annihilate", "create"):
        text = body.split(f"let {name} = ")[1].split(";")[0]
        item = machine.expression(DEGENERATE, "lift", text, values)[0]
        context.safe(name, given, item.obligations)
        values[name] = item.value
    sign = z3.Extract(0, 0, values["annihilate"].value + values["create"].value)
    one = z3.BitVecVal(1, 64)
    low, high = z3.If(z3.ULT(p, q), p, q), z3.If(z3.ULT(p, q), q, p)
    between = det & ((one << high) - 1) & ~((one << low) | ((one << low) - 1))
    parity = z3.BitVecVal(0, 1)
    for i in range(64):
        parity = parity ^ z3.Extract(i, i, between)
    context.prove("sign of c_p a_q", given, sign == parity)


DOUBLE = z3.Float64()
NEAREST = z3.RNE()


def bits_equal(a, b):
    return z3.fpToIEEEBV(a) == z3.fpToIEEEBV(b)


@claim(
    "signed-zero-terms",
    FLOATS,
    "Leaving out products with a zero factor does not change one bit of a sum of finite binary64 terms that starts "
    "at +0.0: the running sum is never -0.0, and adding a zero of either sign returns the same bits. The sparse "
    "Taylor convolution relies on this.",
    limits="Statement about IEEE 754 addition with round-to-nearest, as the comment in jet::algebra argues it. That the "
           "two loops add the same remaining terms in the same order is checked by the claim jet-product.",
)
def signed_zero(context):
    total, term = z3.FPs("total term", DOUBLE)
    plus, minus = z3.fpPlusZero(DOUBLE), z3.fpMinusZero(DOUBLE)
    source = context.tree["src/jet/algebra.rs"].function("convolve_sparse", "impl<const D: usize, const ORDER: usize, const N: usize> Jet<D, ORDER, N>").text
    context.check("the sum starts at +0.0", "let mut c = [0.0; N];" in source, "start value changed")
    not_minus = z3.Not(bits_equal(total, minus))
    number = [z3.Not(z3.fpIsNaN(total)), not_minus]
    for name, zero in (("+0.0", plus), ("-0.0", minus)):
        context.prove(f"adding {name}", number, bits_equal(z3.fpAdd(NEAREST, total, zero), total))
    context.prove("the running sum is never -0.0", [*number, z3.Not(z3.fpIsNaN(term))],
                  z3.Not(bits_equal(z3.fpAdd(NEAREST, total, term), minus)))
    a = z3.FP("a", DOUBLE)
    context.prove("zero times a finite number is a zero", [z3.Not(z3.fpIsInf(a)), z3.Not(z3.fpIsNaN(a))],
                  z3.And(z3.fpIsZero(z3.fpMul(NEAREST, plus, a)), z3.fpIsZero(z3.fpMul(NEAREST, minus, a))))


@claim(
    "hinge-rounding",
    FLOATS,
    "(x + |x|) * 0.5 is exactly max(x, 0) in binary64 for |x| < 2^1023, so the hinge of the COSMO-RS interaction "
    "adds no rounding error. `!(x > 0.0)` is true for every NaN, so such guards refuse NaN.",
)
def hinge(context):
    x = z3.FP("x", DOUBLE)
    source = context.tree["src/solvation/cosmors.rs"].function("softplus").text
    context.check("the hinge is in the source", "(x + magnitude) * 0.5" in source, "expression changed")
    bound = z3.fpToFP(NEAREST, z3.RealVal(2) ** 1023, DOUBLE) if False else z3.FPVal(2.0**1023, DOUBLE)
    size = z3.fpAbs(x)
    zero = z3.fpPlusZero(DOUBLE)
    result = z3.fpMul(NEAREST, z3.fpAdd(NEAREST, x, size), z3.FPVal(0.5, DOUBLE))
    context.prove("hinge", [z3.fpLT(size, bound)], z3.fpEQ(result, z3.If(z3.fpGT(x, zero), x, zero)))
    context.prove("NaN is refused", [z3.fpIsNaN(x)], z3.Not(z3.fpGT(x, zero)))


@claim(
    "grid-rounding",
    FLOATS,
    "Reading a grid index back from its fractional coordinate is exact: for 0 <= n < N <= 2^40 the binary64 value of "
    "2N (n/N), or of the Monkhorst-Pack coordinate times 2N, lies within 1/4 of the integer that `round` then returns.",
    [Fault("half the resolution", "src/periodic/kpoints.rs", "let divisions = 2.0 * grid[axis] as f64;", "let divisions = grid[axis] as f64;")],
    limits="Uses the standard error bound |fl(x op y) - x op y| <= 2^-53 |x op y| for results in the normal range.",
)
def grid_rounding(context):
    source = context.tree["src/periodic/kpoints.rs"]
    reduce = source.function("time_reversal_reduce").text
    build = source.function("kpoint_grid").text
    context.check("coordinates are read in units of 1/(2N)",
                  "let divisions = 2.0 * grid[axis] as f64;" in reduce
                  and "(k.fractional[axis] * divisions).round() as i64" in reduce
                  and "rem_euclid(2 * grid[axis] as i64)" in reduce,
                  "a Monkhorst-Pack point of an even grid lies halfway between two units: f N = 1/2 for n = 2, N = 2")
    context.check("coordinates are built as assumed",
                  "KGridKind::GammaCentered => n / divisions" in build
                  and "(2.0 * (n + 1.0) - divisions - 1.0) / (2.0 * divisions)" in build, "formula changed")
    n, size = z3.Reals("n size")
    d1, d2 = z3.Reals("d1 d2")
    unit = z3.RealVal(2) / z3.RealVal(2**54)
    given = [n >= 0, n <= size - 1, size >= 1, size <= 2**40, d1 >= -unit, d1 <= unit, d2 >= -unit, d2 <= unit]
    # Integers below 2^53 and their doubles are exact, so only the division and the last product round.
    for name, top, bottom in (("gamma-centred", n, size), ("Monkhorst-Pack", 2 * (n + 1) - size - 1, 2 * size)):
        numerator = z3.Real("numerator")
        integer = 2 * n if name == "gamma-centred" else top
        # fl(top / bottom) = (top / bottom)(1 + d1) and the product with 2 size gives integer (1 + d1)(1 + d2).
        context.prove(f"{name}: the unrounded product is an integer", [*given], top * 2 * size == integer * bottom)
        context.prove(f"{name}: error below 1/4",
                      [*given, numerator == integer, numerator <= 2 * size, numerator >= -2 * size],
                      z3.And(numerator * (1 + d1) * (1 + d2) - numerator < z3.Q(1, 4),
                             numerator * (1 + d1) * (1 + d2) - numerator > z3.Q(-1, 4)))
        context.prove(f"{name}: size of the integer", given, z3.And(integer <= 2 * size, integer >= -2 * size))


@claim(
    "exact-factorials",
    CASES,
    "`factorial` returns n! without rounding for n = 0..22 and not for n = 23; the double factorials and binomial "
    "coefficients of the Gaussian moments are exact up to n = 10, beyond every power the basis reaches.",
    [Fault("product starts at zero", "src/response/conventions.rs", "(1..=n).fold(1.0, |acc, i| acc * f64::from(i))", "(0..=n).fold(1.0, |acc, i| acc * f64::from(i))")],
)
def factorials(context):
    machine = context.evaluator(exact=False)

    def run(path, name, *arguments):
        return machine.paths(path, name, [Int(item, kind) for item, kind in arguments])[0].value.value

    for n in range(23):
        found = run("src/response/conventions.rs", "factorial", (n, "u32"))
        context.check(f"factorial({n})", found == math.factorial(n) and int(found) == math.factorial(n), repr(found))
    last = run("src/response/conventions.rs", "factorial", (23, "u32"))
    context.check("the stated range is sharp", int(last) != math.factorial(23), repr(last))
    # value *= (n - i) / (i + 1) rounds the quotient, so C(11, 5) is one unit in the last place low.
    context.check("the stated range of the binomials is sharp",
                  run("src/formula/overlap.rs", "binomial", (11, "usize"), (5, "usize")) != 462.0, "")
    for n in range(11):
        for k in range(n + 3):
            found = run("src/formula/overlap.rs", "binomial", (n, "usize"), (k, "usize"))
            context.check(f"binomial({n}, {k})", found == math.comb(n, k), repr(found))
        expected = math.prod(range(1, 2 * n, 2))
        found = run("src/multipole.rs", "double_factorial_odd", (2 * n, "usize"))
        context.check(f"({2 * n} - 1)!!", int(found) == expected, repr(found))
        found = run("src/formula/overlap.rs", "odd_double_factorial", (2 * n - 1, "i32"))
        context.check(f"odd_double_factorial({2 * n - 1})", int(found) == expected, repr(found))


del Real
