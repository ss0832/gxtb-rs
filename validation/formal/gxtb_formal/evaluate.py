# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Execution of a parsed Rust function on symbolic or concrete values.

One evaluator serves both uses. With Z3 terms as inputs it returns, for every
path through the function, the path condition, the result and the conditions
under which no step panics or wraps. With plain numbers it runs the function,
which is how `differential.py` compares it with the code rustc produces.

Integers carry their Rust type. They are unbounded integers here, and every
operation records the obligation that its result fits the type, so a proof
covers both the debug build (which panics) and the release build (which wraps).
Bit operations use Z3 bit vectors of the declared width. `f64` values are real
numbers in symbolic runs; rounding is outside those proofs.
"""

import math
from fractions import Fraction

import z3

from .rustsrc import Parser, Unsupported, squeeze, tokenize

BITS = {"u8": 8, "u16": 16, "u32": 32, "u64": 64, "u128": 128, "usize": 64,
        "i8": 8, "i16": 16, "i32": 32, "i64": 64, "i128": 128, "isize": 64}


def int_range(kind):
    bits = BITS[kind]
    if kind[0] == "u":
        return 0, 2**bits - 1
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


class Int:
    """An integer value with its Rust type; `None` is an untyped literal."""

    __slots__ = ("kind", "value")

    def __init__(self, value, kind=None):
        self.value, self.kind = value, kind

    def __repr__(self):
        return f"{self.value}{self.kind or ''}"


class Real:
    """An `f64`: a Python float (concrete), or a Z3 real term."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return f"{self.value}"


class Struct:
    def __init__(self, name, fields):
        self.name, self.fields = name, dict(fields)

    def __repr__(self):
        return f"{self.name}{self.fields}"


class Variant:
    """`Some(x)`, `None`, `Ok(x)`, `Err(..)` and unit variants."""

    def __init__(self, name, *items):
        self.name, self.items = name, list(items)

    def __repr__(self):
        return f"{self.name}{self.items}"


NONE = Variant("None")


class Sequence:
    """A slice of symbolic length: `at(index)` gives an element."""

    def __init__(self, length, at):
        self.length = length
        if at is not None:
            self.at = at


class SymbolicFlags(Sequence):
    """A `Vec<bool>` of symbolic length, held as a Z3 array."""

    def __init__(self, length, state):
        super().__init__(length, None)
        self.state = state

    def at(self, position):
        return z3.Select(self.state, position)


class Cell:
    """A mutable reference to one element of an array."""

    def __init__(self, container, position):
        self.container, self.position = container, position


class Lambda:
    def __init__(self, run):
        self.run = run


class Opaque:
    """A value whose content plays no role, such as an error message."""

    def __repr__(self):
        return "opaque"


class ReturnSignal(Exception):
    def __init__(self, value):
        self.value = value


class BreakSignal(Exception):
    pass


class ContinueSignal(Exception):
    pass


class PanicSignal(Exception):
    pass


class Infeasible(Exception):
    pass


class Path:
    def __init__(self, condition, value, obligations, panicked):
        self.condition, self.value = condition, value
        self.obligations, self.panicked = obligations, panicked


def symbolic(value):
    return isinstance(value, z3.ExprRef)


def bitvector(value):
    return isinstance(value, z3.BitVecRef)


def real_sort(value):
    return symbolic(value) and value.sort() == z3.RealSort()


FUNCTION_NAMES = ("exp", "ln", "erf", "sin", "cos", "sqrt", "cbrt", "floor")
FUNCTIONS = {name: z3.Function(name, z3.RealSort(), z3.RealSort()) for name in FUNCTION_NAMES}
POWER = z3.Function("powf", z3.RealSort(), z3.RealSort(), z3.RealSort())
PI = z3.Real("pi")
SQRT_PI = z3.Real("sqrt_pi")


def as_real(value):
    if isinstance(value, z3.ArithRef):
        return z3.ToReal(value) if value.is_int() else value
    if isinstance(value, float):
        return z3.RealVal(Fraction(value))
    return z3.RealVal(value)


def contradictory(items, timeout=2000):
    """Whether the items exclude each other already when products and quotients are opaque.

    Every nonlinear subterm becomes a fresh unknown, which only weakens the
    statements, so a contradiction found here is one of the originals too.
    """
    names, memo = {}, {}

    def linear(term):
        key = term.get_id()
        if key not in memo:
            kind, parts = term.decl().kind(), term.children()
            opaque = kind in (z3.Z3_OP_DIV, z3.Z3_OP_POWER, z3.Z3_OP_UNINTERPRETED) and parts or \
                kind == z3.Z3_OP_MUL and sum(not z3.is_rational_value(part) for part in parts) > 1
            if opaque and term.is_real():
                factors = [part for part in parts if not z3.is_rational_value(part)]
                numbers = [part for part in parts if z3.is_rational_value(part)]
                label = tuple(sorted(part.get_id() for part in factors)) if kind == z3.Z3_OP_MUL else key
                name = names.setdefault((kind, label), z3.Real(f"opaque!{len(names)}"))
                result = name
                for number in numbers if kind == z3.Z3_OP_MUL else []:
                    result = number * result
            elif parts:
                result = term.decl()(*[linear(part) for part in parts])
            else:
                result = term
            memo[key] = (term, result)
        return memo[key][1]

    solver = z3.Solver()
    solver.set("timeout", timeout)
    solver.add(*[linear(z3.simplify(item, som=True)) for item in items if not isinstance(item, bool)])
    return solver.check() == z3.unsat


class Evaluator:
    """Runs functions of one source tree.

    `search` lists further files in which a called function or a constant may
    be defined. `exact` selects real arithmetic for float literals; without it
    literals are Python floats.
    """

    def __init__(self, tree, search=(), exact=True, assumptions=(), literal_kind=None,
                 opaque_calls=(), generics=None, overrides=None, impls=None, step_limit=20_000_000):
        self.tree, self.search = tree, tuple(search)
        self.exact = exact
        self.assumptions = list(assumptions)
        self.literal_kind = literal_kind
        self.opaque_calls = set(opaque_calls)
        self.generics = generics or {}
        # Replacements for calls whose result is established elsewhere or supplied by the claim.
        self.overrides = overrides or {}
        # Headers of implementations that are not simply `impl Name`.
        self.impls = impls or {}
        self.used = {}
        self.used_constants = {}
        self.constant_cache = {}
        # Defining facts of the roots and exponentials met so far; they only rule out branches.
        self.known = [SQRT_PI > 1]
        self.step_limit = step_limit

    # -- entry points ----------------------------------------------------
    def paths(self, path, name, arguments, within=None):
        """All feasible paths of a function for the given arguments."""
        return self.explore(lambda: self.call_function(path, name, arguments, within))

    def expression(self, path, name, text, environment, within=None):
        """All outcomes of one expression that occurs verbatim in a function.

        `text` must appear exactly in the body (white space aside), so a change
        of the source makes the claim fail instead of leaving it behind.
        """
        function = self.tree[path].function(name, within)
        if squeeze(text) not in squeeze(function.text):
            raise Unsupported(f"{path}: `{text}` does not occur in `{name}`")
        self.used[(path, name, within)] = function
        return self.explore(lambda: self.in_scope(path, within, environment, text))

    def in_scope(self, path, within, environment, text):
        parser = Parser(tokenize("{" + text + "}"))
        body = parser.block()
        self.path, self.within = path, within
        self.scope = [dict(self.generics), dict(environment)]
        try:
            return self.evaluate(body)
        except ReturnSignal as signal:
            return signal.value

    def explore(self, run):
        """Every feasible outcome of `run`, by depth-first replay of the branches."""
        found, prefix = [], []
        while True:
            self.decisions, self.position = prefix, 0
            self.condition, self.obligations = [], []
            self.steps = 0
            panicked = False
            try:
                value = run()
            except PanicSignal:
                value, panicked = None, True
            except Infeasible:
                value = Infeasible
            if value is not Infeasible:
                found.append(Path(list(self.condition), value, list(self.obligations), panicked))
            while prefix and (prefix[-1][0] is False or prefix[-1][1]):
                prefix.pop()
            if not prefix:
                return found
            prefix[-1] = (False, False)

    def single(self, path, name, arguments, within=None):
        """The result of a function that has one path for these arguments."""
        found = self.paths(path, name, arguments, within)
        if len(found) != 1 or found[0].panicked:
            raise Unsupported(f"{name}: {len(found)} paths where one was expected")
        return found[0]

    def merged(self, path, name, arguments, within=None, view=lambda v: v.value):
        """One term for all paths, as nested if-then-else, plus the obligations."""
        found = self.paths(path, name, arguments, within)
        obligations = []
        for item in found:
            guard = z3.And(*item.condition) if item.condition else z3.BoolVal(True)
            if item.panicked:
                obligations.append(("panic", [], z3.Not(guard), 0))
            obligations.extend(item.obligations)
        live = [item for item in found if not item.panicked]
        result = view(live[-1].value)
        for item in reversed(live[:-1]):
            result = z3.If(z3.And(*item.condition), view(item.value), result)
        return result, obligations

    # -- branching and obligations ---------------------------------------
    def truth(self, condition):
        if isinstance(condition, bool):
            return condition
        simplified = z3.simplify(condition)
        if z3.is_true(simplified):
            return True
        if z3.is_false(simplified):
            return False
        if self.position < len(self.decisions):
            choice, _ = self.decisions[self.position]
        else:
            yes = self.feasible(condition)
            no = self.feasible(z3.Not(condition))
            if not yes and not no:
                raise Infeasible
            choice = yes
            self.decisions.append((choice, not (yes and no)))
        self.position += 1
        self.condition.append(condition if choice else z3.Not(condition))
        return choice

    def feasible(self, extra):
        if self.exact and contradictory([*self.assumptions, *self.known, *self.condition, extra]):
            return False
        solver = z3.Solver()
        solver.set("timeout", 2000)
        solver.add(*self.assumptions, *self.known, *self.condition, extra)
        return solver.check() != z3.unsat

    def oblige(self, kind, claim, at):
        if isinstance(claim, bool):
            if claim:
                return
            if not self.condition:
                raise PanicSignal
            claim = z3.BoolVal(False)
        self.obligations.append((kind, list(self.condition), claim, at))

    # -- lookup ----------------------------------------------------------
    def locate(self, name, within=None):
        for path in (self.path,) + self.search:
            try:
                return self.tree[path].function(name, within)
            except KeyError as error:
                if "occurs 0 times" in str(error) or "no block" in str(error):
                    continue
                raise
        raise Unsupported(f"no source for `{name}`" + (f" in `{within}`" if within else ""))

    def call_function(self, path, name, arguments, within=None):
        function = self.tree[path].function(name, within)
        return self.invoke(function, arguments, within)

    def invoke(self, function, arguments, within=None):
        self.used[(function.source.path, function.name, within)] = function
        previous = getattr(self, "path", None), getattr(self, "within", None), getattr(self, "scope", None)
        self.path, self.within = function.source.path, within
        self.scope = [dict(self.generics)]
        self.result_type = function.result
        try:
            if len(arguments) != len(function.parameters):
                raise Unsupported(f"{function.name}: argument count")
            for (pattern, kind), value in zip(function.parameters, arguments):
                self.bind(pattern, self.typed(value, kind))
            try:
                value = self.evaluate(function.body)
            except ReturnSignal as signal:
                value = signal.value
            return self.typed(value, function.result)
        finally:
            self.path, self.within, self.scope = previous

    def constant(self, name):
        for path in (self.path,) + self.search:
            found = self.tree[path].constant(name)
            if found:
                kind, expression, text = found
                self.used_constants[(path, name)] = text
                if (path, name) in self.constant_cache:
                    return self.constant_cache[(path, name)]
                saved = self.path, self.scope
                self.path, self.scope = path, [dict(self.generics)]
                try:
                    value = self.typed(self.evaluate(expression), kind)
                    if not self.generics:
                        self.constant_cache[(path, name)] = value
                    return value
                finally:
                    self.path, self.scope = saved
        raise Unsupported(f"unknown name `{name}`")

    def constant_value(self, path, name):
        """A numeric constant of the source as a solver term."""
        self.path, self.within, self.scope = path, None, [{}]
        return as_real(self.constant(name).value)

    def lookup(self, name):
        for frame in reversed(self.scope):
            if name in frame:
                found = frame[name]
                return found.container[found.position] if isinstance(found, Cell) else found
        raise KeyError(name)

    # -- values ----------------------------------------------------------
    def typed(self, value, kind):
        """Give untyped integer literals the declared type."""
        if kind is None or value is None:
            return value
        if kind[0] == "ref":
            return self.typed(value, kind[1])
        if kind[0] == "path" and isinstance(value, Int) and value.kind is None and kind[1] in BITS:
            return Int(value.value, kind[1])
        if kind[0] == "array" and isinstance(value, list):
            return [self.typed(item, kind[1]) for item in value]
        if kind[0] == "tuple" and isinstance(value, tuple):
            return tuple(self.typed(item, part) for item, part in zip(value, kind[1]))
        if kind[0] == "path" and kind[1] in ("Vec", "Option", "Result") and kind[2]:
            if isinstance(value, list):
                return [self.typed(item, kind[2][0]) for item in value]
            if isinstance(value, Variant) and value.name in ("Some", "Ok") and value.items:
                return Variant(value.name, self.typed(value.items[0], kind[2][0]))
        return value

    def bind(self, pattern, value):
        if not self.match_pattern(pattern, value, irrefutable=True):
            raise Unsupported("refutable pattern in a binding")

    def match_pattern(self, pattern, value, irrefutable=False):
        kind = pattern[0]
        if kind == "p_any":
            return True
        if kind == "p_name":
            self.scope[-1][pattern[1]] = value
            return True
        if kind == "p_typed":
            return self.match_pattern(pattern[1], self.typed(value, pattern[2]), irrefutable)
        if kind == "p_tuple":
            if len(pattern[1]) != len(value):
                raise Unsupported("pattern length")
            return all(self.match_pattern(p, v, irrefutable) for p, v in zip(pattern[1], value))
        if kind == "p_literal":
            literal = self.evaluate(pattern[1])
            if isinstance(literal, bool):
                return self.truth(value if literal else self.negate(value))
            return self.truth(self.compare("==", value, literal))
        if kind == "p_or":
            return any(self.match_pattern(p, value) for p in pattern[1])
        if kind == "p_variant":
            name = pattern[1].split("::")[-1]
            if not isinstance(value, Variant):
                raise Unsupported(f"pattern {name} on {type(value).__name__}")
            if value.name != name:
                return False
            return all(self.match_pattern(p, v) for p, v in zip(pattern[2], value.items))
        raise Unsupported(kind)

    @staticmethod
    def negate(value):
        return (not value) if isinstance(value, bool) else z3.Not(value)

    # -- expressions -----------------------------------------------------
    def evaluate(self, node):
        self.steps = getattr(self, "steps", 0) + 1
        if self.steps > self.step_limit:
            raise Unsupported("step limit reached")
        return getattr(self, "on_" + node[0])(*node[1:])

    def on_float(self, text):
        return Real(z3.RealVal(text) if self.exact else float(text))

    def on_integer(self, value, suffix):
        return Int(value, suffix)

    def on_text(self, text):
        return Opaque()

    def on_bool_literal(self, value):
        return value

    def on_macro(self, name, at):
        if name in ("format", "debug_assert", "debug_assert_eq", "println", "eprintln"):
            return Opaque()
        if name in ("panic", "unreachable", "todo", "unimplemented"):
            raise PanicSignal
        raise Unsupported(f"macro {name}!")

    def on_tuple(self, parts):
        return tuple(self.evaluate(part) for part in parts)

    def on_array(self, parts):
        return [self.evaluate(part) for part in parts]

    def on_repeat(self, value, count):
        count = self.evaluate(count).value
        if symbolic(count):
            raise Unsupported("array of symbolic length")
        value = self.evaluate(value)
        return [self.copy(value) for _ in range(count)]

    @staticmethod
    def copy(value):
        if isinstance(value, Struct) and value.name == "Jet":
            return Struct("Jet", {name: Evaluator.copy(item) for name, item in value.fields.items()})
        return [Evaluator.copy(item) for item in value] if isinstance(value, list) else value

    def on_struct(self, name, fields, base):
        values = dict(self.evaluate(base).fields) if base else {}
        for field, expression in fields:
            values[field] = self.evaluate(expression)
        return Struct(name if name != "Self" else self.self_name(), values)

    def self_name(self):
        import re

        match = re.search(r"(?:for\s+|impl(?:<[^>]*>)?\s+)(\w+)", self.within or "")
        words = re.findall(r"\w+", self.within or "")
        return words[words.index("for") + 1] if "for" in words else (match.group(1) if match else "Self")

    def on_path(self, names, generics, at):
        if names[-1] in self.overrides:
            return self.overrides[names[-1]]
        if len(names) == 1:
            try:
                return self.lookup(names[0])
            except KeyError:
                pass
            if names[0] == "None":
                return NONE
            if names[0] == "SQRT_PI" and self.exact:
                self.constant("SQRT_PI")
                return Real(SQRT_PI)
            if names[0].isupper() or "_" in names[0] and names[0].upper() == names[0]:
                return self.constant(names[0])
            raise Unsupported(f"unknown name `{names[0]}`")
        owner, last = names[-2], names[-1]
        if owner in BITS:
            low, high = int_range(owner)
            if last == "MAX":
                return Int(high, owner)
            if last == "MIN":
                return Int(low, owner)
            if last == "BITS":
                return Int(BITS[owner], "u32")
        if owner == "consts":
            if self.exact:
                table = {"PI": PI, "FRAC_2_SQRT_PI": 2 / SQRT_PI, "TAU": 2 * PI}
            else:
                table = {"PI": math.pi, "FRAC_2_SQRT_PI": 2 / math.sqrt(math.pi), "TAU": math.tau}
            if last in table:
                return Real(table[last])
        if owner == "f64":
            table = {"NAN": math.nan, "INFINITY": math.inf, "EPSILON": 2.0**-52, "MAX": 1.7976931348623157e308}
            if last in table and not self.exact:
                return Real(table[last])
            if last == "EPSILON":
                return Real(z3.RealVal(Fraction(1, 2**52)))
            if last == "NAN":
                raise PanicSignal
        if last == "SQRT_PI" and self.exact:
            self.constant(last)
            return Real(SQRT_PI)
        if last.isupper() or last.upper() == last:
            return self.constant(last)
        return Variant("::".join(names[-2:]))

    def on_block(self, statements, tail):
        self.scope.append({})
        try:
            for statement in statements:
                if statement[0] == "let":
                    _, pattern, kind, expression, otherwise = statement
                    value = None
                    if expression is not None:
                        value = self.typed(self.copy(self.evaluate(expression)), kind)
                    if otherwise is not None:
                        if not self.match_pattern(pattern, value):
                            self.evaluate(otherwise)
                            raise Unsupported("let-else block that falls through")
                    else:
                        self.bind(pattern, value)
                else:
                    self.evaluate(statement[1])
            return self.evaluate(tail) if tail is not None else ()
        finally:
            self.scope.pop()

    def on_if(self, clauses, yes, no):
        self.scope.append({})
        try:
            holds = True
            for pattern, expression in clauses:
                value = self.evaluate(expression)
                holds = self.match_pattern(pattern, value) if pattern else self.truth(value)
                if not holds:
                    break
            if holds:
                return self.evaluate(yes)
        finally:
            self.scope.pop()
        return self.evaluate(no) if no is not None else ()

    def on_match(self, subject, arms):
        value = self.evaluate(subject)
        for pattern, guard, body in arms:
            self.scope.append({})
            try:
                if self.match_pattern(pattern, value) and (guard is None or self.truth(self.evaluate(guard))):
                    return self.evaluate(body)
            finally:
                self.scope.pop()
        raise Infeasible

    def on_while(self, condition, body):
        while self.truth(self.evaluate(condition)):
            try:
                self.evaluate(body)
            except BreakSignal:
                break
            except ContinueSignal:
                continue
        return ()

    def on_for(self, pattern, subject, body):
        for value in self.iterate(self.evaluate(subject)):
            self.scope.append({})
            try:
                self.bind(pattern, value)
                self.evaluate(body)
            except BreakSignal:
                break
            except ContinueSignal:
                continue
            finally:
                self.scope.pop()
        return ()

    def on_return(self, expression):
        raise ReturnSignal(self.evaluate(expression) if expression is not None else ())

    def on_break(self):
        raise BreakSignal

    def on_continue(self):
        raise ContinueSignal

    def on_try(self, expression):
        value = self.evaluate(expression)
        if isinstance(value, Variant):
            if value.name in ("Some", "Ok"):
                return value.items[0]
            raise ReturnSignal(value)
        raise Unsupported("`?` on a value that is no Option or Result")

    def on_range(self, low, high, inclusive):
        low = self.evaluate(low) if low else None
        high = self.evaluate(high) if high else None
        if isinstance(low, Real) or isinstance(high, Real):
            return Struct("Range", {"start": low, "end": high, "inclusive": inclusive})
        kind = (low and low.kind) or (high and high.kind)
        if low is not None and high is not None and not symbolic(low.value) and not symbolic(high.value):
            return [Int(i, kind) for i in range(low.value, high.value + bool(inclusive))]
        return Struct("Range", {"start": low, "end": high, "inclusive": inclusive})

    def on_closure(self, parameters, body):
        captured = list(self.scope)

        def run(*arguments):
            saved = self.scope
            self.scope = captured + [{}]
            try:
                if len(arguments) != len(parameters):
                    raise Unsupported("closure argument count")
                for pattern, value in zip(parameters, arguments):
                    self.bind(pattern, value)
                return self.evaluate(body)
            finally:
                self.scope = saved

        return Lambda(run)

    # -- assignment ------------------------------------------------------
    def on_assign(self, operator, target, expression, at):
        value = self.evaluate(expression)
        if operator != "=" and isinstance(self.evaluate(target), Struct):
            self.jet_operator(operator, self.evaluate(target), value)
            return ()
        if operator != "=":
            value = self.arithmetic(operator[:-1], self.evaluate(target), value, at)
        self.store(target, self.copy(value))
        return ()

    def store(self, target, value):
        if target[0] == "path" and len(target[1]) == 1:
            name = target[1][0]
            for frame in reversed(self.scope):
                if name in frame:
                    old = frame[name]
                    if isinstance(old, Cell):
                        old.container[old.position] = value
                        return
                    if isinstance(old, Int) and isinstance(value, Int) and value.kind is None:
                        value = Int(value.value, old.kind)
                    frame[name] = value
                    return
            raise Unsupported(f"assignment to unknown `{name}`")
        if target[0] == "index":
            container = self.evaluate(target[1])
            index = self.evaluate(target[2]).value
            if isinstance(container, SymbolicFlags):
                self.oblige("index", z3.And(index >= 0, index < container.length), 0)
                container.state = z3.Store(container.state, index, value)
                return
            if symbolic(index) or not isinstance(container, list):
                raise Unsupported("store at a symbolic index")
            if not 0 <= index < len(container):
                raise PanicSignal
            old = container[index]
            if isinstance(old, Int) and isinstance(value, Int) and value.kind is None:
                value = Int(value.value, old.kind)
            container[index] = value
            return
        if target[0] == "field":
            self.evaluate(target[1]).fields[target[2]] = value
            return
        raise Unsupported(f"assignment to {target[0]}")

    # -- operators -------------------------------------------------------
    def on_unary(self, operator, operand, at):
        value = self.evaluate(operand)
        if operator == "!":
            if isinstance(value, Int):
                if bitvector(value.value):
                    return Int(~value.value, value.kind)
                low, high = int_range(value.kind)
                return Int(high - value.value if low == 0 else -value.value - 1, value.kind)
            return self.negate(value)
        if isinstance(value, Real):
            return Real(-value.value)
        result = Int(-value.value, value.kind)
        self.check_range(result, "negation", at)
        return result

    def on_bool(self, operator, left, right, at):
        first = self.evaluate(left)
        if isinstance(first, bool):
            if first == (operator == "||"):
                return first
            return self.evaluate(right)
        # The right side may only be safe when the left side decides otherwise.
        if self.truth(first) == (operator == "||"):
            return operator == "||"
        return self.evaluate(right)

    def on_compare(self, operator, left, right, at):
        return self.compare(operator, self.evaluate(left), self.evaluate(right))

    def compare(self, operator, left, right):
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            if operator not in ("==", "!=") or len(left) != len(right):
                raise Unsupported("array comparison")
            parts = [self.compare("==", a, b) for a, b in zip(left, right)]
            if all(isinstance(part, bool) for part in parts):
                equal = all(parts)
            else:
                equal = z3.And(*[p if not isinstance(p, bool) else z3.BoolVal(p) for p in parts])
            return equal if operator == "==" else self.negate(equal)
        if isinstance(left, bool) or isinstance(right, bool) or isinstance(left, z3.BoolRef):
            equal = left == right
            return equal if operator == "==" else self.negate(equal)
        a, b = left.value, right.value
        if isinstance(left, Real):
            if symbolic(a) or symbolic(b):
                a, b = as_real(a), as_real(b)
        elif bitvector(a) or bitvector(b):
            unsigned = (left.kind or right.kind or "u")[0] == "u"
            if operator in ("<", "<=", ">", ">=") and unsigned:
                return {"<": z3.ULT, "<=": z3.ULE, ">": z3.UGT, ">=": z3.UGE}[operator](a, b)
        return {
            "==": lambda: a == b, "!=": lambda: a != b, "<": lambda: a < b,
            "<=": lambda: a <= b, ">": lambda: a > b, ">=": lambda: a >= b,
        }[operator]()

    def on_arith(self, operator, left, right, at):
        return self.arithmetic(operator, self.evaluate(left), self.evaluate(right), at)

    def check_range(self, result, kind, at):
        if result.kind is None or bitvector(result.value):
            return
        low, high = int_range(result.kind)
        if symbolic(result.value):
            self.oblige(kind, z3.And(result.value >= low, result.value <= high), at)
        else:
            self.oblige(kind, low <= result.value <= high, at)

    def jet_operator(self, operator, left, right):
        """The operator implementation of the source for `Jet` operands."""
        trait = {"+": "Add", "-": "Sub", "*": "Mul", "/": "Div"}[operator[0]]
        name = trait.lower() + ("_assign" if operator.endswith("=") else "")
        trait += "Assign" if operator.endswith("=") else ""
        if isinstance(left, Real):
            within = f"{trait}<Jet<D, ORDER, N>> for f64"
        else:
            within = f"{trait}<f64> for Jet" if isinstance(right, Real) else f"{trait} for Jet"
        values = [left if operator.endswith("=") else self.copy(left), self.copy(right)]
        return self.invoke(self.locate(name, within), values, within)

    def arithmetic(self, operator, left, right, at):
        if isinstance(left, Struct) or isinstance(right, Struct):
            return self.jet_operator(operator, left, right)
        if isinstance(left, Real) or isinstance(right, Real):
            return self.real_arithmetic(operator, left, right)
        if isinstance(left, bool) or isinstance(left, z3.BoolRef):
            return self.flag_arithmetic(operator, left, right)
        a, b, kind = left.value, right.value, left.kind or right.kind
        if operator in ("<<", ">>"):
            kind = left.kind or self.literal_kind
        if bitvector(a) or bitvector(b) or operator in ("&", "|", "^", "<<", ">>"):
            return self.bit_arithmetic(operator, a, b, kind, at)
        if left.kind and right.kind and left.kind != right.kind:
            raise Unsupported(f"{left.kind} {operator} {right.kind}")
        if operator in ("/", "%"):
            nonzero = b != 0
            self.oblige("division by zero", nonzero, at)
            if isinstance(nonzero, bool) and not nonzero:
                raise PanicSignal
            if not symbolic(a) and not symbolic(b):
                quotient = abs(a) // abs(b) * (1 if (a >= 0) == (b > 0) else -1)
                return Int(quotient if operator == "/" else a - b * quotient, kind)
            if kind and kind[0] == "u":
                value = z3.IntVal(a) / b if not symbolic(a) else a / b
                rest = z3.IntVal(a) % b if not symbolic(a) else a % b
            else:
                if symbolic(b):
                    # Truncation towards zero agrees with Z3 only for a positive divisor.
                    self.oblige("positive divisor (model limit)", b > 0, at)
                first = z3.IntVal(a) if not symbolic(a) else a
                value = z3.If(first >= 0, first / b, -((-first) / b))
                rest = z3.If(first >= 0, first % b, -((-first) % b))
            return Int(value if operator == "/" else rest, kind)
        value = {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b}[operator]()
        result = Int(value, kind)
        self.check_range(result, {"+": "addition", "-": "subtraction", "*": "multiplication"}[operator], at)
        return result

    def bit_arithmetic(self, operator, a, b, kind, at):
        width = a.size() if bitvector(a) else (BITS[kind] if kind else None)
        if operator in ("<<", ">>"):
            in_range = b < width if not bitvector(b) else z3.ULT(b, width)
            self.oblige("shift amount", in_range, at)
            if bitvector(a) or symbolic(b):
                shift = b
                if bitvector(b) and b.size() != width:
                    shift = z3.Extract(width - 1, 0, b) if b.size() > width else z3.ZeroExt(width - b.size(), b)
                elif symbolic(b) and not bitvector(b):
                    shift = z3.Int2BV(b, width)
                first = a if bitvector(a) else z3.BitVecVal(a, width)
                if operator == "<<":
                    return Int(first << shift, kind)
                return Int(z3.LShR(first, shift) if (kind or "u")[0] == "u" else first >> shift, kind)
            value = a << b if operator == "<<" else a >> b
            return Int(value & (2**width - 1) if operator == "<<" and kind and kind[0] == "u" else value, kind)
        if bitvector(a) or bitvector(b):
            width = a.size() if bitvector(a) else b.size()
            first = a if bitvector(a) else z3.BitVecVal(a, width)
            second = b if bitvector(b) else z3.BitVecVal(b, width)
            if operator in ("/", "%"):
                self.oblige("division by zero", second != 0, at)
                return Int(z3.URem(first, second) if operator == "%" else z3.UDiv(first, second), kind)
            if operator in ("+", "-", "*"):
                unsigned = (kind or "u")[0] == "u"
                safe = {
                    "+": lambda: z3.And(z3.BVAddNoOverflow(first, second, not unsigned),
                                        z3.BVAddNoUnderflow(first, second) if not unsigned else True),
                    "-": lambda: z3.And(z3.BVSubNoUnderflow(first, second, not unsigned),
                                        z3.BVSubNoOverflow(first, second) if not unsigned else True),
                    "*": lambda: z3.And(z3.BVMulNoOverflow(first, second, not unsigned),
                                        z3.BVMulNoUnderflow(first, second) if not unsigned else True),
                }[operator]()
                self.oblige("bit-vector " + operator, safe, at)
            return Int({
                "&": lambda: first & second, "|": lambda: first | second, "^": lambda: first ^ second,
                "+": lambda: first + second, "-": lambda: first - second, "*": lambda: first * second,
            }[operator](), kind)
        return Int({"&": lambda: a & b, "|": lambda: a | b, "^": lambda: a ^ b}[operator](), kind)

    def flag_arithmetic(self, operator, left, right):
        if isinstance(left, bool) and isinstance(right, bool):
            return {"&": left and right, "|": left or right, "^": left != right}[operator]
        return {"&": z3.And, "|": z3.Or, "^": z3.Xor}[operator](left, right)

    def real_arithmetic(self, operator, left, right):
        a, b = left.value, right.value
        if not self.exact:
            if operator == "/" and b == 0:
                return Real(math.nan if a == 0 or math.isnan(a) else
                            math.copysign(math.inf, a) * math.copysign(1.0, b))
            if operator == "%":
                return Real(math.fmod(a, b))
        else:
            a, b = as_real(a), as_real(b)
        return Real({"+": lambda: a + b, "-": lambda: a - b,
                     "*": lambda: a * b, "/": lambda: a / b}[operator]())

    def on_cast(self, expression, kind, at):
        return self.cast(self.evaluate(expression), kind[1], at)

    def cast(self, value, kind, at):
        if kind == "f64":
            if isinstance(value, Real):
                return value
            if self.exact:
                return Real(as_real(value.value))
            return Real(float(value.value))
        if isinstance(value, Real):
            if self.exact:
                raise Unsupported("float to integer in a symbolic run")
            low, high = int_range(kind)
            if math.isnan(value.value):
                return Int(0, kind)
            if math.isinf(value.value):
                return Int(high if value.value > 0 else low, kind)
            return Int(min(max(int(value.value), low), high), kind)
        if isinstance(value, bool):
            return Int(int(value), kind)
        if isinstance(value, z3.BoolRef):
            return Int(z3.If(value, z3.IntVal(1), z3.IntVal(0)), kind)
        if bitvector(value.value):
            old, new = value.value.size(), BITS[kind]
            if new <= old:
                return Int(z3.Extract(new - 1, 0, value.value), kind)
            extend = z3.ZeroExt if (value.kind or "u")[0] == "u" else z3.SignExt
            return Int(extend(new - old, value.value), kind)
        result = Int(value.value, kind)
        if symbolic(value.value):
            # `as` wraps silently. The proofs ask for a lossless conversion.
            self.check_range(result, "conversion", at)
            return result
        low, high = int_range(kind)
        return Int((value.value - low) % (high - low + 1) + low, kind)

    # -- access ----------------------------------------------------------
    def on_field(self, expression, name):
        value = self.evaluate(expression)
        if isinstance(value, tuple):
            return value[int(name)]
        if isinstance(value, Struct):
            return value.fields[name]
        raise Unsupported(f"field {name}")

    def on_index(self, expression, index, at):
        container = self.evaluate(expression)
        position = self.evaluate(index)
        if isinstance(position, tuple):
            return container.fields["at"].run(*position)
        if isinstance(position, list):
            return [container[item.value] for item in position]
        if isinstance(position, Struct):
            start, end = position.fields["start"], position.fields["end"]
            low = start.value if start else 0
            high = end.value + bool(position.fields["inclusive"]) if end else len(container)
            if symbolic(low) or symbolic(high):
                raise Unsupported("symbolic slice")
            self.oblige("slice", low <= high <= len(container), at)
            return container[low:high]
        position = position.value
        if isinstance(container, Sequence):
            self.oblige("index", z3.And(position >= 0, position < container.length), at)
            return container.at(position)
        if not symbolic(position):
            self.oblige("index", 0 <= position < len(container), at)
            return container[position]
        self.oblige("index", z3.And(position >= 0, position < len(container)), at)
        return self.select(container, position)

    def select(self, container, position):
        first = container[0]
        if isinstance(first, list):
            return [self.select([row[i] for row in container], position) for i in range(len(first))]
        if isinstance(first, tuple):
            return tuple(self.select([row[i] for row in container], position) for i in range(len(first)))
        is_real = isinstance(first, Real)
        lift = as_real if is_real else (lambda v: v if symbolic(v) else z3.IntVal(v))
        result = lift(container[-1].value)
        for i in reversed(range(len(container) - 1)):
            result = z3.If(position == i, lift(container[i].value), result)
        return Real(result) if is_real else Int(result, first.kind)

    # -- calls -----------------------------------------------------------
    def on_call(self, target, arguments, at):
        if target[0] != "path":
            callee = self.evaluate(target)
            return callee.run(*[self.evaluate(item) for item in arguments])
        names, generics = target[1], target[2]
        last = names[-1]
        if last in self.opaque_calls:
            return Opaque()
        if last in self.overrides:
            return self.overrides[last](*[self.evaluate(item) for item in arguments])
        if len(names) == 1:
            try:
                callee = self.lookup(last)
                return callee.run(*[self.evaluate(item) for item in arguments])
            except KeyError:
                pass
        if last in ("Some", "Ok", "Err") and len(names) == 1:
            return Variant(last, *[self.evaluate(item) for item in arguments])
        values = [self.evaluate(item) for item in arguments]
        if len(names) >= 2:
            owner = names[-2]
            if last == "from_f64":
                return values[0]
            if last == "from" and owner == "f64":
                return self.cast(values[0], "f64", at)
            if last == "from" and owner in BITS:
                return self.cast(values[0], owner, at)
            if owner == "Vec" and last in ("new", "with_capacity"):
                return []
            if owner == "f64" or owner in BITS:
                return self.method(values[0], last, values[1:], at)
            if owner == "array" and last == "from_fn":
                raise Unsupported("array::from_fn without a length")
            if owner == "Self":
                return self.invoke(self.locate(last, self.within), values, self.within)
            if owner[0].isupper() and owner not in ("GxtbError",):
                return self.invoke(self.locate(last, f"impl {owner}"), values, f"impl {owner}")
            if owner == "GxtbError":
                return Opaque()
        if last in ("erf", "erfc"):
            return self.function(last, values[0])
        if list(names[-2:]) == ["simd", "exp"]:
            # The network's inlined exponential, within 2 ulp of the library's
            # (`nn::simd`, `the_inlined_exponential_is_the_library_one_to_two_ulp`).
            return self.function("exp", values[0])
        saved = self.generics
        function = self.locate(last)
        if generics:
            names_of = function.constants
            numbers = [self.scope_constant(item) for item in generics]
            numbers = [item for item in numbers if item is not None]
            if names_of and len(numbers) == len(names_of):
                self.generics = dict(zip(names_of, numbers))
        try:
            return self.invoke(function, values)
        finally:
            self.generics = saved

    def scope_constant(self, node):
        if node[0] == "path" and len(node) == 3:
            try:
                return self.lookup(node[1])
            except KeyError:
                return None
        value = self.evaluate(node)
        return Int(value.value, "usize") if isinstance(value, Int) else None

    def on_method(self, receiver, name, arguments, at, turbofish):
        value = self.evaluate(receiver)
        if name in ("ok_or_else", "map_err", "ok_or", "expect", "unwrap"):
            if isinstance(value, Variant):
                if name in ("expect", "unwrap"):
                    if value.name in ("Some", "Ok"):
                        return value.items[0]
                    raise PanicSignal
                if value.name in ("Some", "Ok"):
                    return Variant("Ok", *value.items)
                return Variant("Err", Opaque())
        return self.method(value, name, [self.evaluate(item) for item in arguments], at)

    def method(self, value, name, arguments, at):
        if name in self.overrides:
            return self.overrides[name](value, *arguments)
        if isinstance(value, Opaque):
            return value
        if name == "then" and isinstance(value, (bool, z3.BoolRef)):
            return Variant("Some", arguments[0].run()) if self.truth(value) else NONE
        if isinstance(value, Real):
            return self.real_method(value, name, arguments)
        if isinstance(value, Int):
            return self.int_method(value, name, arguments, at)
        if isinstance(value, Variant):
            return self.option_method(value, name, arguments)
        if isinstance(value, Struct):
            if name == "clone":
                return value
            if name == "contains" and value.name == "Range":
                upper = "<=" if value.fields["inclusive"] else "<"
                return self.truth(self.compare(">=", arguments[0], value.fields["start"])) and \
                    self.truth(self.compare(upper, arguments[0], value.fields["end"]))
            within = self.impls.get(value.name, f"impl {value.name}")
            return self.invoke(self.locate(name, within), [value] + arguments, within)
        if isinstance(value, Sequence):
            if name == "len":
                return Int(value.length, "usize")
            raise Unsupported(f"{name} on a symbolic slice")
        return self.list_method(value, name, arguments, at)

    def option_method(self, value, name, arguments):
        some = value.name in ("Some", "Ok")
        if name == "map":
            return Variant(value.name, arguments[0].run(value.items[0])) if some else value
        if name == "and_then":
            return arguments[0].run(value.items[0]) if some else value
        if name == "is_some":
            return value.name == "Some"
        if name == "is_none":
            return value.name == "None"
        if name in ("unwrap_or",):
            return value.items[0] if some else arguments[0]
        if name in ("copied", "cloned", "as_ref"):
            return value
        if name == "filter":
            return value if some and self.truth(arguments[0].run(value.items[0])) else NONE
        if name == "ok":
            return Variant("Some", *value.items) if some else NONE
        raise Unsupported(f"Option::{name}")

    def int_method(self, value, name, arguments, at):
        a, kind = value.value, value.kind
        others = [item.value if isinstance(item, Int) else item for item in arguments]
        kind = kind or next((item.kind for item in arguments if isinstance(item, Int) and item.kind), None)
        if name in ("clone", "value"):
            return value
        if name in ("max", "min"):
            b = others[0]
            if not symbolic(a) and not symbolic(b):
                return Int(max(a, b) if name == "max" else min(a, b), kind)
            return Int(z3.If((a >= b) if name == "max" else (a <= b), a, b), kind)
        if name == "clamp":
            low, high = others
            if not any(symbolic(item) for item in (a, low, high)):
                return Int(min(max(a, low), high), kind)
            return Int(z3.If(a < low, low, z3.If(a > high, high, a)), kind)
        if name == "abs":
            result = Int(z3.If(a >= 0, a, -a) if symbolic(a) else abs(a), kind)
            self.check_range(result, "abs", at)
            return result
        if name == "count_ones":
            if bitvector(a):
                total = z3.BitVecVal(0, 32)
                for i in range(a.size()):
                    total = total + z3.ZeroExt(31, z3.Extract(i, i, a))
                return Int(total, "u32")
            return Int(bin(a).count("1"), "u32")
        if name == "is_multiple_of":
            b = others[0]
            if bitvector(a):
                return z3.URem(a, z3.BitVecVal(b, a.size())) == 0
            if not symbolic(a) and not symbolic(b):
                return a == 0 if b == 0 else a % b == 0
            return z3.If(b == 0, a == 0, a % b == 0) if symbolic(b) else a % b == 0
        if name == "rem_euclid":
            b = others[0]
            self.oblige("division by zero", b != 0, at)
            if not symbolic(a) and not symbolic(b):
                return Int(a % abs(b), kind)
            return Int((z3.IntVal(a) if not symbolic(a) else a) % b, kind)
        if name == "div_ceil":
            b = others[0]
            self.oblige("division by zero", b != 0, at)
            return Int(-((-a) // b) if not symbolic(a) and not symbolic(b) else (a + b - 1) / b, kind)
        if name == "pow":
            result = Int(a ** others[0], kind) if not symbolic(a) else Int(z3.Product([a] * others[0]), kind)
            self.check_range(result, "pow", at)
            return result
        if name in ("checked_mul", "checked_add", "checked_sub", "checked_pow"):
            exact = {"checked_mul": lambda: a * others[0], "checked_add": lambda: a + others[0],
                     "checked_sub": lambda: a - others[0],
                     "checked_pow": lambda: a ** others[0] if not symbolic(a) else z3.Product([a] * others[0])}[name]()
            low, high = int_range(kind)
            fits = z3.And(exact >= low, exact <= high) if symbolic(exact) else low <= exact <= high
            return Variant("Some", Int(exact, kind)) if self.truth(fits) else NONE
        if name in ("saturating_mul", "saturating_add", "saturating_sub"):
            exact = {"saturating_mul": lambda: a * others[0], "saturating_add": lambda: a + others[0],
                     "saturating_sub": lambda: a - others[0]}[name]()
            low, high = int_range(kind)
            if symbolic(exact):
                return Int(z3.If(exact < low, low, z3.If(exact > high, high, exact)), kind)
            return Int(min(max(exact, low), high), kind)
        raise Unsupported(f"integer method {name}")

    def real_method(self, value, name, arguments):
        a = value.value
        if name in ("value", "clone"):
            return value
        if name in ("is_finite",):
            return True if self.exact else math.isfinite(a)
        if name == "is_nan":
            return False if self.exact else math.isnan(a)
        if name == "to_bits":
            return value
        if name in ("max", "min", "max_f64", "min_f64"):
            b = arguments[0].value
            larger = name.startswith("max")
            if self.exact:
                a, b = as_real(a), as_real(b)
                return Real(a if self.truth(a >= b if larger else a <= b) else b)
            if math.isnan(a) or math.isnan(b):
                return Real(b if math.isnan(a) else a)
            return Real(max(a, b) if larger else min(a, b))
        if name == "powi":
            n = arguments[0].value
            if symbolic(n):
                raise Unsupported("symbolic integer power")
            if self.exact:
                power = z3.RealVal(1)
                for _ in range(abs(n)):
                    power = power * a
                return Real(power if n >= 0 else 1 / power)
            if a == 0 and n < 0:
                return Real(math.copysign(math.inf, a) if n % 2 else math.inf)
            return Real(self.guard(lambda: float(a) ** n))
        if name == "powf":
            p = arguments[0].value
            if self.exact:
                return Real(POWER(as_real(a), as_real(p)))
            if a == 0 and p < 0:
                odd = p == math.floor(p) and p % 2 == 1
                return Real(math.copysign(math.inf, a) if odd else math.inf)
            return Real(self.guard(lambda: math.pow(a, p)))
        if name == "recip":
            return self.real_arithmetic("/", Real(1.0 if not self.exact else z3.RealVal(1)), value)
        if name == "mul_add":
            product = self.real_arithmetic("*", value, arguments[0])
            return self.real_arithmetic("+", product, arguments[1])
        return self.function(name, value)

    @staticmethod
    def guard(run):
        try:
            return run()
        except OverflowError:
            return math.inf
        except (ValueError, ZeroDivisionError):
            return math.nan

    def function(self, name, value):
        a = value.value
        if not self.exact:
            table = {
                "exp": math.exp, "ln": lambda x: math.log(x) if x else -math.inf, "sqrt": math.sqrt, "erf": math.erf, "erfc": math.erfc,
                "tanh": math.tanh, "cosh": math.cosh, "sinh": math.sinh, "sin": math.sin, "cos": math.cos,
                "ln_1p": lambda x: math.log1p(x) if x != -1 else -math.inf, "cbrt": math.cbrt, "abs": abs, "floor": math.floor, "ceil": math.ceil,
                "round": lambda x: math.copysign(math.floor(abs(x) + 0.5), x),
                "exp_m1": math.expm1,
            }
            if name not in table:
                raise Unsupported(f"float method {name}")
            return Real(float(self.guard(lambda: table[name](a))))
        a = as_real(a)
        if name == "abs":
            return Real(a if self.truth(a >= 0) else -a)
        if name == "erfc":
            return Real(1 - FUNCTIONS["erf"](a))
        if name == "ln_1p":
            return Real(FUNCTIONS["ln"](1 + a))
        if name == "exp_m1":
            return Real(FUNCTIONS["exp"](a) - 1)
        if name in ("tanh", "cosh", "sinh"):
            up, down = FUNCTIONS["exp"](a), FUNCTIONS["exp"](-a)
            self.known += [up > 0, down > 0]
            return Real({"tanh": (up - down) / (up + down), "cosh": (up + down) / 2, "sinh": (up - down) / 2}[name])
        if name == "sqrt" and a.eq(PI):
            return Real(SQRT_PI)
        if name not in FUNCTIONS:
            raise Unsupported(f"real function {name}")
        result = FUNCTIONS[name](a)
        if name == "sqrt":
            self.known.append(z3.Implies(a >= 0, z3.And(result >= 0, result * result == a)))
        elif name == "exp":
            self.known += [result > 0, (result > 1) == (a > 0), (result < 1) == (a < 0)]
        return Real(result)

    # -- iteration -------------------------------------------------------
    def iterate(self, value):
        if isinstance(value, Struct) and value.name == "Range":
            start, end = value.fields["start"], value.fields["end"]
            if end is None or symbolic(end.value) or symbolic(start.value):
                raise Unsupported("loop over a symbolic range")
        if isinstance(value, Variant):
            return value.items if value.name == "Some" else []
        if isinstance(value, (list, tuple)):
            return value
        raise Unsupported(f"iteration over {type(value).__name__}")

    def list_method(self, value, name, arguments, at):
        if name in ("iter", "into_iter", "copied", "cloned", "to_vec", "collect", "as_slice", "clone", "by_ref"):
            return list(value)
        if name == "len":
            return Int(len(value), "usize")
        if name == "push":
            value.append(arguments[0])
            return ()
        if name == "iter_mut":
            return [Cell(value, i) for i in range(len(value))]
        if name == "rev":
            return list(reversed(value))
        if name == "enumerate":
            return [(Int(i, "usize"), item) for i, item in enumerate(value)]
        if name == "skip":
            return value[arguments[0].value :]
        if name == "take":
            return value[: arguments[0].value]
        if name == "zip":
            return list(zip(value, self.iterate(arguments[0])))
        if name == "map":
            return [arguments[0].run(item) for item in value]
        if name == "filter":
            return [item for item in value if self.truth(arguments[0].run(item))]
        if name == "count":
            return Int(len(value), "usize")
        if name == "flat_map":
            return [inner for item in value for inner in self.iterate(arguments[0].run(item))]
        if name == "fold":
            result = arguments[0]
            for item in value:
                result = arguments[1].run(result, item)
            return result
        if name == "try_fold":
            result = arguments[0]
            for item in value:
                step = arguments[1].run(result, item)
                if step.name in ("None", "Err"):
                    return step
                result = step.items[0]
            return Variant("Some", result)
        if name in ("sum", "product"):
            if not value:
                return Int(0 if name == "sum" else 1, "usize")
            result = value[0]
            for item in value[1:]:
                result = self.arithmetic("+" if name == "sum" else "*", result, item, at)
            return result
        if name == "position":
            for i, item in enumerate(value):
                if self.truth(arguments[0].run(item)):
                    return Variant("Some", Int(i, "usize"))
            return NONE
        if name == "contains":
            parts = [self.compare("==", item, arguments[0]) for item in value]
            if all(isinstance(part, bool) for part in parts):
                return any(parts)
            return z3.Or(*parts)
        if name in ("any", "all"):
            for item in value:
                if self.truth(arguments[0].run(item)) == (name == "any"):
                    return name == "any"
            return name == "all"
        if name == "is_empty":
            return not value
        if name == "chain":
            return list(value) + list(self.iterate(arguments[0]))
        if name == "max_by_key":
            # The last of several maximal elements, as in the standard library.
            best = None
            for item in value:
                key = arguments[0].run(item)
                if best is None or self.truth(self.compare(">=", key, best[1])):
                    best = (item, key)
            return NONE if best is None else Variant("Some", best[0])
        if name == "windows":
            size = arguments[0].value
            return [value[i : i + size] for i in range(len(value) - size + 1)]
        raise Unsupported(f"slice method {name}")
