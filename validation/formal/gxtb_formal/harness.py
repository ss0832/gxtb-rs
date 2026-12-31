# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Claims, deliberate faults and the record of what a run established."""

import re
import time
import traceback

import z3

from .calculus import derivative, prove_equal
from .evaluate import BITS, Evaluator, Int, Real, contradictory, int_range

# What a claim is about. The report never mixes these.
EXACT = "integer"  # Rust integers, unbounded in the proof, with overflow excluded separately
WORD = "bit vector"  # fixed-width words, every bit pattern
REALS = "real"  # f64 expressions read as real-number formulas; rounding is not covered
FLOATS = "floating point"  # IEEE 754 binary64 with round-to-nearest
CASES = "finite cases"  # every case of a finite set, evaluated; no solver
LOGIC = "logic"  # propositional statements about option combinations


class Refuted(Exception):
    """The negation of a claim has a model."""


class Undecided(Exception):
    """Neither a proof nor a counterexample was found."""


class Fault:
    """A deliberate source change that must break the claim."""

    def __init__(self, note, path, old, new, *more):
        self.note, self.path = note, path
        self.edits = [(old, new), *more]


class Claim:
    def __init__(self, key, domain, statement, check, faults=(), limits=""):
        self.key, self.domain, self.statement = key, domain, statement
        self.check, self.faults, self.limits = check, list(faults), limits


REGISTRY = []


def claim(key, domain, statement, faults=(), limits=""):
    def add(function):
        if any(item.key == key for item in REGISTRY):
            raise ValueError(f"duplicate claim {key}")
        REGISTRY.append(Claim(key, domain, statement, function, faults, limits))
        return function

    return add


def usize(value):
    return Int(z3.Int(value) if isinstance(value, str) else value, "usize")


def typed(value, kind):
    return Int(z3.Int(value) if isinstance(value, str) else value, kind)


def in_type(term, kind="usize"):
    low, high = int_range(kind)
    return z3.And(term >= low, term <= high)


def real(value):
    return Real(z3.Real(value) if isinstance(value, str) else value)


class Context:
    """What one claim may use while it is checked."""

    def __init__(self, tree, timeout=120_000):
        self.tree, self.timeout = tree, timeout
        self.evaluators = []
        self.steps = []

    def evaluator(self, **options):
        made = Evaluator(self.tree, **options)
        self.evaluators.append(made)
        return made

    def binding(self, path, function, name, within=None, assigned=False):
        """The right-hand side of the only `let name = ...;`, or of the only later assignment."""
        text = self.tree[path].function(function, within).text
        start = r"(?m)^\s*" if assigned else r"\blet (?:mut )?"
        found = re.findall(start + re.escape(name) + r"(?:\s*:[^=;]*)?\s*=\s*([^;]*);", text)
        if len(found) != 1:
            raise Undecided(f"{path}: `let {name}` occurs {len(found)} times in `{function}`")
        return found[0]

    # -- proofs ----------------------------------------------------------
    def prove(self, label, hypotheses, goal, timeout=None, known_consistent=False):
        """Prove `goal` from the hypotheses, which must be satisfiable.

        `known_consistent` marks hypotheses whose special case was already
        shown to be satisfiable, for statements with quantifiers.
        """
        hypotheses = list(hypotheses)
        if any(z3.is_expr(goal) and item.eq(goal) for item in hypotheses if z3.is_expr(item)):
            raise Undecided(f"{label}: the goal is one of the hypotheses")
        if not known_consistent:
            self.consistent(label, hypotheses)
        solver = z3.Solver()
        solver.set("timeout", timeout or self.timeout)
        solver.add(*hypotheses, z3.Not(goal))
        answer = solver.check()
        if answer == z3.sat:
            model = solver.model()
            shown = ", ".join(f"{item} = {model[item]}" for item in sorted(model, key=str)
                              if item.arity() == 0 and "!" not in str(item))
            raise Refuted(f"{label}: {shown}")
        if answer != z3.unsat:
            raise Undecided(f"{label}: {solver.reason_unknown()}")
        self.steps.append(label)

    def consistent(self, label, hypotheses):
        solver = z3.Solver()
        solver.set("timeout", self.timeout)
        solver.add(*hypotheses)
        if solver.check() != z3.sat:
            raise Undecided(f"{label}: the hypotheses were not shown to be satisfiable")

    def safe(self, label, hypotheses, obligations, timeout=None):
        """No recorded step overflows, divides by zero or indexes out of range."""
        for number, (kind, condition, wanted, at) in enumerate(obligations):
            wanted = z3.BoolVal(wanted) if isinstance(wanted, bool) else wanted
            solver = z3.Solver()
            solver.set("timeout", timeout or self.timeout)
            solver.add(*hypotheses, *condition, z3.Not(wanted))
            answer = solver.check()
            if answer == z3.sat:
                raise Refuted(f"{label}: {kind} at offset {at}: {solver.model()}")
            if answer != z3.unsat:
                raise Undecided(f"{label}: {kind} at offset {at}: {solver.reason_unknown()}")
        self.steps.append(f"{label}: {len(obligations)} steps stay in range")

    def equal(self, label, left, right, hypotheses, boxes, facts=()):
        verdict = prove_equal(left, right, hypotheses, boxes, facts, self.timeout)
        if verdict.proved:
            self.steps.append(label)
        elif verdict.counterexample is not None:
            point = ", ".join(f"{name} = {value:.6g}" for name, value in verdict.counterexample.items())
            raise Refuted(f"{label}: {verdict.detail} at {point}")
        else:
            raise Undecided(f"{label}: {verdict.detail}")

    def check(self, label, condition, detail=""):
        """A finite case, already evaluated."""
        if not condition:
            raise Refuted(f"{label}: {detail}")
        self.steps.append(label)

    # -- derivatives -----------------------------------------------------
    def is_term_derivative(self, label, value, slope, variable, hypotheses, boxes):
        """`slope` is the derivative of the term `value`."""
        self.equal(label, derivative(value, variable), slope, hypotheses, boxes)

    def is_derivative(self, value, slope, variable, names, positive="", hypotheses=(), boxes=None,
                      search=(), view=None, slope_view=None, scale=None, value_names=None,
                      slope_names=None, evaluator_options=None, value_arguments=None, slope_arguments=None):
        """`slope` is the derivative of `value` on the interior of every branch.

        `value` and `slope` are `(path, function)`; `names` are the parameters
        in order. Branch conditions of both functions are combined, and a
        branch pair that only meets in a boundary point is left out. A `view`
        picks the number out of a returned tuple or struct and may return None
        for an outcome without one; `value_arguments` and `slope_arguments`
        build the argument list when it is not just the named reals.
        """
        symbols = {name: z3.Real(name) for name in names.split()}
        given = [symbols[name] > 0 for name in positive.split()]
        given += [item(symbols) if callable(item) else item for item in hypotheses]
        ranges = {name: (0.2, 2.5) if name in positive.split() else (-2.0, 2.0) for name in symbols}
        ranges.update(boxes or {})

        def outcomes(target, chosen, look, build):
            options = dict(search=search, assumptions=given)
            options.update(evaluator_options or {})
            made = self.evaluator(**options)
            path, function = target[:2]
            within = target[2] if len(target) > 2 else None
            arguments = build(symbols) if build else [Real(symbols[name]) for name in (chosen or names).split()]
            found = []
            for item in made.paths(path, function, arguments, within):
                if item.panicked:
                    continue
                result = look(item.value) if look else item.value
                if result is None:
                    continue
                found.append((interior(item.condition), result.value))
            known.extend(made.known)
            return found

        checked, known = 0, []
        lefts = outcomes(value, value_names, view, value_arguments)
        rights = outcomes(slope, slope_names, slope_view, slope_arguments)
        for left_condition, left in lefts:
            for right_condition, right in rights:
                together = given + left_condition + right_condition
                if contradictory(known + together):
                    continue
                solver = z3.Solver()
                solver.set("timeout", self.timeout)
                solver.add(*known, *[z3.simplify(item) for item in together])
                if solver.check() == z3.unsat:
                    continue
                expected = derivative(left, symbols[variable])
                if scale:
                    right = scale(symbols, right)
                self.equal(f"d {value[1]} / d {variable} = {slope[1]}", expected, right, together, ranges)
                checked += 1
        if not checked:
            raise Undecided(f"{value[1]}: no branch was compared")

    def sources(self):
        """Every function and constant the claim read, with its exact text."""
        found = {}
        for made in self.evaluators:
            for (path, name, within), function in made.used.items():
                found[(path, name, within or "")] = function.text
            for (path, name), text in made.used_constants.items():
                found[(path, "const " + name, "")] = text
        return found


def interior(conditions):
    """Replace every non-strict comparison by the strict one."""
    out = []
    for item in conditions:
        out.append(strict(item, False))
    return out


def strict(term, negated):
    kind = term.decl().kind()
    parts = term.children()
    if kind == z3.Z3_OP_NOT:
        return strict(parts[0], not negated)
    if kind in (z3.Z3_OP_AND, z3.Z3_OP_OR):
        combine = z3.And if (kind == z3.Z3_OP_AND) != negated else z3.Or
        return combine(*[strict(part, negated) for part in parts])
    if kind in (z3.Z3_OP_LE, z3.Z3_OP_LT):
        return parts[0] > parts[1] if negated else parts[0] < parts[1]
    if kind in (z3.Z3_OP_GE, z3.Z3_OP_GT):
        return parts[0] < parts[1] if negated else parts[0] > parts[1]
    return z3.Not(term) if negated else term


class Outcome:
    def __init__(self, key, note, status, detail, seconds, steps=(), sources=None):
        self.key, self.note, self.status = key, note, status
        self.detail, self.seconds = detail, seconds
        self.steps, self.sources = list(steps), sources or {}


def run_claim(key, tree, timeout):
    """Check one claim on the tree as it is."""
    item = next(entry for entry in REGISTRY if entry.key == key)
    context, start = Context(tree, timeout), time.time()
    try:
        item.check(context)
        status, detail = "proved", ""
    except Refuted as error:
        status, detail = "refuted", str(error)
    except Undecided as error:
        status, detail = "undecided", str(error)
    except Exception:
        status, detail = "error", traceback.format_exc(limit=-3)
    if status == "proved" and not context.steps:
        status, detail = "error", "the claim proved nothing"
    return Outcome(key, "", status, detail, time.time() - start, context.steps, context.sources())


def run_fault(key, index, tree, timeout):
    """Check that one deliberate fault yields a counterexample."""
    item = next(entry for entry in REGISTRY if entry.key == key)
    fault = item.faults[index]
    changed = tree.changed(fault.path, *fault.edits)
    outcome = run_claim(key, changed, timeout)
    outcome.note = fault.note
    outcome.status = {"refuted": "caught", "proved": "missed"}.get(outcome.status, outcome.status)
    return outcome


__all__ = [
    "BITS",
    "CASES",
    "EXACT",
    "FLOATS",
    "LOGIC",
    "REALS",
    "REGISTRY",
    "WORD",
    "Claim",
    "Context",
    "Fault",
    "Refuted",
    "Undecided",
    "claim",
    "in_type",
    "int_range",
    "real",
    "typed",
    "usize",
]
