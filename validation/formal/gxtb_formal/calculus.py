# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Exact derivatives of real expressions and proofs that two of them agree.

`derivative` applies the textbook rules to a Z3 term. `prove_equal` clears the
denominators, names every transcendental subterm and hands Z3 the statement
that the two sides differ. The facts Z3 may use about the named subterms are
only these:

- exp(t) > 0, exp(p t)^q = exp(q t)^p for proved proportional arguments
- x^p > 0 for x > 0, x^(p+k) = x^p x^k for an integer k,
  (x y)^p = x^p y^p, exp(t)^p = exp(p t)
- sqrt(x)^2 = x and sqrt(x) >= 0 for x >= 0, cbrt(x)^3 = x
- d erf(t) = 2/sqrt(pi) exp(-t^2) dt and the other elementary derivatives

A failed proof is therefore no counterexample by itself: the caller looks for
one by evaluating both sides at sample points.
"""

import math
import random
from fractions import Fraction

import z3

from .evaluate import FUNCTIONS, PI, POWER, SQRT_PI

ONE, ZERO = z3.RealVal(1), z3.RealVal(0)


def is_zero(term):
    return z3.is_rational_value(term) and term.as_fraction() == 0


def is_one(term):
    return z3.is_rational_value(term) and term.as_fraction() == 1


def add(a, b):
    return b if is_zero(a) else a if is_zero(b) else a + b


def multiply(a, b):
    if is_zero(a) or is_zero(b):
        return ZERO
    return b if is_one(a) else a if is_one(b) else a * b


def derivative(term, variable, memo=None):
    memo = {} if memo is None else memo
    key = term.get_id()
    if key in memo:
        return memo[key][1]
    result = _derivative(term, variable, memo)
    memo[key] = (term, result)
    return result


def _derivative(term, variable, memo):
    if term.eq(variable):
        return ONE
    if z3.is_rational_value(term) or term.num_args() == 0:
        return ZERO
    kind, parts = term.decl().kind(), term.children()

    def d(part):
        return derivative(part, variable, memo)

    if kind == z3.Z3_OP_ADD:
        result = ZERO
        for part in parts:
            result = add(result, d(part))
        return result
    if kind == z3.Z3_OP_SUB:
        result = d(parts[0])
        for part in parts[1:]:
            result = add(result, multiply(z3.RealVal(-1), d(part)))
        return result
    if kind == z3.Z3_OP_UMINUS:
        return multiply(z3.RealVal(-1), d(parts[0]))
    if kind == z3.Z3_OP_MUL:
        result = ZERO
        for i, part in enumerate(parts):
            product = d(part)
            for j, other in enumerate(parts):
                if j != i:
                    product = multiply(product, other)
            result = add(result, product)
        return result
    if kind == z3.Z3_OP_DIV:
        a, b = parts
        da, db = d(a), d(b)
        result = ZERO if is_zero(da) else da / b
        return result if is_zero(db) else add(result, multiply(z3.RealVal(-1), multiply(a, db) / (b * b)))
    if kind == z3.Z3_OP_UNINTERPRETED:
        name = term.decl().name()
        if name == "powf":
            base, exponent = parts
            db, dp = d(base), d(exponent)
            result = ZERO
            if not is_zero(db):
                result = multiply(multiply(exponent, term / base), db)
            if not is_zero(dp):
                result = add(result, multiply(multiply(term, FUNCTIONS["ln"](base)), dp))
            return result
        argument = parts[0]
        inner = d(argument)
        if is_zero(inner):
            return ZERO
        outer = {
            "exp": lambda: term,
            "ln": lambda: ONE / argument,
            "erf": lambda: (2 / SQRT_PI) * FUNCTIONS["exp"](-(argument * argument)),
            "sin": lambda: FUNCTIONS["cos"](argument),
            "cos": lambda: -FUNCTIONS["sin"](argument),
            "sqrt": lambda: ONE / (2 * term),
            "cbrt": lambda: term / (3 * argument),
        }[name]()
        return multiply(outer, inner)
    raise NotImplementedError(f"derivative of {term.decl()}")


def number(term, values, memo=None):
    """The value of a term in double precision, or NaN."""
    memo = {} if memo is None else memo
    key = term.get_id()
    if key in memo:
        return memo[key][1]
    try:
        result = _number(term, values, memo)
    except (ValueError, OverflowError, ZeroDivisionError):
        result = math.nan
    memo[key] = (term, result)
    return result


def _number(term, values, memo):
    if z3.is_rational_value(term):
        return float(term.as_fraction())
    if z3.is_int_value(term):
        return term.as_long()
    if term.num_args() == 0:
        if term.eq(PI):
            return math.pi
        if term.eq(SQRT_PI):
            return math.sqrt(math.pi)
        if term.decl().name() not in values:
            raise KeyError(term.decl().name())
        return values[term.decl().name()]
    parts = [number(part, values, memo) for part in term.children()]
    kind = term.decl().kind()
    if kind == z3.Z3_OP_ADD:
        return math.fsum(parts)
    if kind == z3.Z3_OP_SUB:
        return parts[0] - math.fsum(parts[1:])
    if kind == z3.Z3_OP_UMINUS:
        return -parts[0]
    if kind == z3.Z3_OP_MUL:
        return math.prod(parts)
    if kind == z3.Z3_OP_DIV:
        return parts[0] / parts[1]
    if kind == z3.Z3_OP_TO_REAL:
        return float(parts[0])
    if kind == z3.Z3_OP_UNINTERPRETED:
        name = term.decl().name()
        if name == "powf":
            return math.pow(*parts)
        return {"exp": math.exp, "ln": math.log, "erf": math.erf, "sin": math.sin, "cos": math.cos,
                "sqrt": math.sqrt, "cbrt": math.cbrt}[name](parts[0])
    raise NotImplementedError(f"value of {term.decl()}")


def boolean(term, values):
    """The truth of a comparison at a sample point."""
    if z3.is_true(term):
        return True
    if z3.is_false(term):
        return False
    parts = term.children()
    kind = term.decl().kind()
    if kind == z3.Z3_OP_AND:
        return all(boolean(part, values) for part in parts)
    if kind == z3.Z3_OP_OR:
        return any(boolean(part, values) for part in parts)
    if kind == z3.Z3_OP_NOT:
        return not boolean(parts[0], values)
    a, b = (number(part, values) for part in parts)
    return {z3.Z3_OP_LE: a <= b, z3.Z3_OP_LT: a < b, z3.Z3_OP_GE: a >= b, z3.Z3_OP_GT: a > b,
            z3.Z3_OP_EQ: a == b, z3.Z3_OP_DISTINCT: a != b}[kind]


class Sampler:
    """Random points inside given boxes that satisfy the hypotheses."""

    def __init__(self, boxes, hypotheses, seed=20261226):
        self.boxes, self.hypotheses = boxes, list(hypotheses)
        self.random = random.Random(seed)

    def points(self, count, tries=4000):
        out = []
        for _ in range(tries):
            point = {name: self.random.uniform(*box) for name, box in self.boxes.items()}
            if all(boolean(item, point) for item in self.hypotheses):
                out.append(point)
                if len(out) == count:
                    break
        return out if len(out) >= count // 2 else self.around_model(count)

    def around_model(self, count):
        """Points of a region the boxes miss: a solver model and its surroundings."""
        solver = z3.Solver()
        solver.set("timeout", 20_000)
        solver.add(*self.hypotheses)
        if solver.check() != z3.sat:
            return []
        model, center = solver.model(), {}
        for name in self.boxes:
            value = model.eval(z3.Real(name), model_completion=True)
            if z3.is_algebraic_value(value):
                value = value.approx(20)
            center[name] = float(value.as_fraction())
        out = []
        for step in range(4000):
            width = 2.0 ** -(step % 80)
            point = {name: value + width * self.random.uniform(-1, 1) for name, value in center.items()}
            if all(boolean(item, point) for item in self.hypotheses):
                out.append(point)
                if len(out) == count:
                    break
        return out


class Rational:
    """A quotient of two division-free terms."""

    __slots__ = ("bottom", "top")

    def __init__(self, top, bottom=ONE):
        self.top, self.bottom = top, bottom

    def term(self):
        return self.top if is_one(self.bottom) else self.top / self.bottom


class Normalizer:
    """Rewrites a term as a quotient over named subterms and collects the facts."""

    def __init__(self, hypotheses, points, timeout=60_000):
        self.hypotheses = list(hypotheses)
        self.points = points
        self.timeout = timeout
        self.facts = [PI > 3, SQRT_PI > 1, SQRT_PI * SQRT_PI == PI]
        self.atoms = []
        self.conditions = []
        self.memo = {}

    # -- small proofs used while rewriting --------------------------------
    def holds(self, claim):
        solver = z3.Solver()
        solver.set("timeout", self.timeout)
        solver.add(*self.hypotheses, *self.facts, z3.Not(claim))
        return solver.check() == z3.unsat

    def same(self, a, b, factor=1):
        """Whether `a = factor * b` is proved; both are division-free quotients."""
        for point in self.points[:6]:
            x, y = number(a.term(), self.with_atoms(point)), number(b.term(), self.with_atoms(point))
            if not math.isfinite(x) or not math.isfinite(y):
                continue
            if abs(x - factor * y) > 1e-9 * max(1.0, abs(x), abs(factor * y)):
                return False
        fraction = Fraction(factor).limit_denominator(64)
        left = a.top * b.bottom * fraction.denominator
        right = b.top * a.bottom * fraction.numerator
        return self.holds(left == right)

    def with_atoms(self, point):
        values = dict(point)
        for symbol, _, _, original in self.atoms:
            values[symbol.decl().name()] = number(original, point)
        return values

    def ratio(self, a, b):
        """A small rational `a / b`, found numerically; the proof comes later."""
        found = None
        for point in self.points[:6]:
            values = self.with_atoms(point)
            x, y = number(a.term(), values), number(b.term(), values)
            if not math.isfinite(x) or not math.isfinite(y) or y == 0:
                continue
            guess = Fraction(x / y).limit_denominator(4)
            if abs(guess) > 6 or abs(float(guess) - x / y) > 1e-9 * max(1.0, abs(x / y)):
                return None
            if found is not None and guess != found:
                return None
            found = guess
        return found

    def name(self, kind, key, original):
        symbol = z3.Real(f"{kind}!{len(self.atoms)}")
        self.atoms.append((symbol, kind, key, original))
        return symbol

    def nonzero(self, bottom):
        if is_one(bottom) or z3.is_rational_value(bottom) and not is_zero(bottom):
            return
        if not any(z3.is_expr(item) and bottom.eq(item) for item in self.conditions):
            self.conditions.append(bottom)

    # -- rewriting -------------------------------------------------------
    def rewrite(self, term):
        key = term.get_id()
        if key not in self.memo:
            self.memo[key] = (term, self._rewrite(term))
        return self.memo[key][1]

    def _rewrite(self, term):
        if z3.is_rational_value(term) or term.num_args() == 0:
            return Rational(term)
        kind = term.decl().kind()
        if kind == z3.Z3_OP_UNINTERPRETED:
            return self.function(term)
        parts = [self.rewrite(part) for part in term.children()]
        if kind == z3.Z3_OP_UMINUS:
            return Rational(-parts[0].top, parts[0].bottom)
        if kind in (z3.Z3_OP_ADD, z3.Z3_OP_SUB):
            total = parts[0]
            for part in parts[1:]:
                sign = -1 if kind == z3.Z3_OP_SUB else 1
                if total.bottom.eq(part.bottom):
                    total = Rational(total.top + sign * part.top, total.bottom)
                elif is_one(part.bottom):
                    total = Rational(total.top + sign * part.top * total.bottom, total.bottom)
                elif is_one(total.bottom):
                    total = Rational(total.top * part.bottom + sign * part.top, part.bottom)
                else:
                    total = Rational(total.top * part.bottom + sign * part.top * total.bottom,
                                     total.bottom * part.bottom)
            return total
        if kind == z3.Z3_OP_MUL:
            total = parts[0]
            for part in parts[1:]:
                total = Rational(multiply(total.top, part.top), multiply(total.bottom, part.bottom))
            return total
        if kind == z3.Z3_OP_DIV:
            a, b = parts
            self.nonzero(b.top)
            return Rational(multiply(a.top, b.bottom), multiply(a.bottom, b.top))
        raise NotImplementedError(f"rewriting {term.decl()}")

    def function(self, term):
        name, parts = term.decl().name(), term.children()
        if name == "powf":
            return self.power(parts[0], parts[1])
        argument = self.rewrite(parts[0])
        if name == "exp":
            return self.exponential(argument, term)
        for symbol, kind, key, _ in self.atoms:
            if kind == name and self.same(argument, key):
                return Rational(symbol)
            if kind == name == "erf" and self.same(argument, key, -1):
                return Rational(-symbol)
        symbol = self.name(name, argument, term)
        if name == "sqrt":
            self.nonzero(argument.bottom)
            self.facts += [symbol * symbol * argument.bottom == argument.top, symbol >= 0]
            self.conditions.append(("nonnegative", argument))
        elif name == "cbrt":
            self.facts.append(symbol * symbol * symbol * argument.bottom == argument.top)
        elif name == "ln":
            self.conditions.append(("positive", argument))
        return Rational(symbol)

    def exponential(self, argument, original):
        if is_zero(z3.simplify(argument.top)):
            return Rational(ONE)
        for symbol, kind, key, _ in self.atoms:
            if kind != "exp":
                continue
            ratio = self.ratio(argument, key)
            if ratio is None or ratio == 0 or not self.same(argument, key, ratio):
                continue
            if ratio.denominator == 1:
                power = ONE
                for _ in range(abs(ratio.numerator)):
                    power = multiply(power, symbol)
                return Rational(power) if ratio > 0 else Rational(ONE, power)
            other = self.name("exp", argument, original)
            self.facts.append(other > 0)
            left, right = other, ONE
            for _ in range(ratio.denominator - 1):
                left = left * other
            for _ in range(abs(ratio.numerator)):
                right = multiply(right, symbol)
            self.facts.append(left == right if ratio > 0 else left * right == 1)
            return Rational(other)
        symbol = self.name("exp", argument, original)
        self.facts.append(symbol > 0)
        return Rational(symbol)

    def factors(self, term, sign, out):
        """Split a base into factors `(base, +1 or -1)`."""
        kind = term.decl().kind()
        if kind == z3.Z3_OP_MUL:
            for part in term.children():
                self.factors(part, sign, out)
        elif kind == z3.Z3_OP_DIV:
            self.factors(term.arg(0), sign, out)
            self.factors(term.arg(1), -sign, out)
        else:
            out.append((term, sign))

    def split_exponent(self, term):
        """Integer constant part and remainder of an exponent."""
        whole, rest = Fraction(0), []

        def walk(part, sign):
            nonlocal whole
            kind = part.decl().kind()
            if z3.is_rational_value(part):
                whole += sign * part.as_fraction()
            elif kind == z3.Z3_OP_ADD:
                for item in part.children():
                    walk(item, sign)
            elif kind == z3.Z3_OP_SUB:
                walk(part.arg(0), sign)
                for item in part.children()[1:]:
                    walk(item, -sign)
            elif kind == z3.Z3_OP_UMINUS:
                walk(part.arg(0), -sign)
            elif kind == z3.Z3_OP_MUL and z3.is_rational_value(part.arg(0)) and part.num_args() == 2 \
                    and part.arg(1).decl().kind() in (z3.Z3_OP_ADD, z3.Z3_OP_SUB):
                factor = part.arg(0).as_fraction()
                inner_whole, inner_rest = self.split_exponent(part.arg(1))
                whole += sign * factor * inner_whole
                if inner_rest is not None:
                    rest.append(sign * z3.RealVal(factor) * inner_rest)
            else:
                rest.append(part if sign > 0 else -part)

        walk(term, 1)
        integer = Fraction(math.floor(whole))
        if whole != integer:
            rest.append(z3.RealVal(whole - integer))
        total = None
        for item in rest:
            total = item if total is None else total + item
        return int(integer), total

    def power(self, base, exponent):
        pieces = []
        self.factors(base, 1, pieces)
        result = Rational(ONE)
        integer, rest = self.split_exponent(exponent)
        for piece, sign in pieces:
            if z3.is_app(piece) and piece.decl().name() == "exp":
                factor = self.rewrite(FUNCTIONS["exp"](exponent * piece.arg(0) * sign))
                result = Rational(multiply(result.top, factor.top), multiply(result.bottom, factor.bottom))
                continue
            value = self.rewrite(piece)
            self.conditions.append(("positive", value))
            whole = Rational(ONE)
            for _ in range(abs(integer)):
                whole = Rational(multiply(whole.top, value.top), multiply(whole.bottom, value.bottom))
            if integer < 0:
                self.nonzero(whole.top)
                whole = Rational(whole.bottom, whole.top)
            if rest is not None:
                atom = self.power_atom(piece, value, rest)
                whole = Rational(multiply(whole.top, atom.top), multiply(whole.bottom, atom.bottom))
            if sign < 0:
                self.nonzero(whole.top)
                whole = Rational(whole.bottom, whole.top)
            result = Rational(multiply(result.top, whole.top), multiply(result.bottom, whole.bottom))
        return result

    def power_atom(self, piece, value, rest):
        exponent = self.rewrite(rest)
        for symbol, kind, key, _ in self.atoms:
            if kind != "powf" or not self.same(value, key[0]):
                continue
            if self.same(exponent, key[1]):
                return Rational(symbol)
            if self.same(exponent, key[1], -1):
                return Rational(ONE, symbol)
        symbol = self.name("powf", (value, exponent), POWER(piece, rest))
        self.facts.append(symbol > 0)
        return Rational(symbol)

    def discharge(self):
        """Prove that every division, root and power used is defined."""
        failed = []
        for item in self.conditions:
            if isinstance(item, tuple):
                kind, value = item
                product = value.top * value.bottom
                claim = product > 0 if kind == "positive" else z3.And(value.bottom != 0, product >= 0)
            else:
                claim = item != 0
            if not self.holds(claim):
                failed.append(claim)
        return failed


class Verdict:
    def __init__(self, proved, detail="", counterexample=None):
        self.proved, self.detail, self.counterexample = proved, detail, counterexample


def prove_equal(left, right, hypotheses, boxes, facts=(), timeout=120_000):
    """Prove `left = right` for all reals that satisfy the hypotheses."""
    points = Sampler(boxes, hypotheses).points(12)
    if len(points) < 6:
        return Verdict(False, "no sample point satisfies the hypotheses")
    usable = 0
    for point in points:
        a, b = number(left, point), number(right, point)
        if not math.isfinite(a) or not math.isfinite(b):
            continue
        usable += 1
        if abs(a - b) > 1e-6 * max(1e-9, abs(a), abs(b)):
            return Verdict(False, f"left {a!r}, right {b!r}", point)
    if usable < 3:
        return Verdict(False, "the sides are not finite at the sample points")
    normal = Normalizer(hypotheses, points, timeout)
    normal.facts += list(facts)
    a, b = normal.rewrite(left), normal.rewrite(right)
    undefined = normal.discharge()
    if undefined:
        return Verdict(False, f"not shown to be defined: {undefined[0]}")
    solver = z3.Solver()
    solver.set("timeout", timeout)
    solver.add(*normal.hypotheses, *normal.facts, a.top * b.bottom != b.top * a.bottom)
    answer = solver.check()
    if answer != z3.unsat:
        return Verdict(False, f"Z3 answers {answer}")
    return Verdict(True, f"{len(normal.atoms)} named subterms")
