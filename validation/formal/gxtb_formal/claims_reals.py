# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Values, ranges and smoothness of switching functions and partitions."""

import math

import z3

from .calculus import derivative
from .evaluate import Real
from .harness import CASES, REALS, Fault, claim

CPCM = "src/solvation/cpcm.rs"
RADIAL = "src/nn/radial.rs"
QUADRATURE = "src/magnetic/quadrature.rs"
MULTIPOLE = "src/formula/multipole.rs"
BOUND = "src/nn/bound.rs"
THERMAL = "src/scf/thermal.rs"
BOLTZMANN = "src/dfpt/boltzmann.rs"
MODEL = "src/solvation/model.rs"
SPECIAL = "src/formula/special.rs"

LIMITS = "Real-number statement: the values the machine returns may leave the range by rounding."


def branch(context, machine, path, name, arguments, hypotheses, within=None, view=lambda value: value.value):
    """The value on the only branch that the hypotheses leave open."""
    machine.assumptions = list(hypotheses)
    return view(machine.single(path, name, arguments, within).value)


def at(term, variable, value):
    return z3.simplify(z3.substitute(term, (variable, z3.RealVal(value))))


def flat(context, label, term, variable, ends, orders):
    """The derivatives up to `orders` vanish at every end."""
    for order in range(1, orders + 1):
        term = derivative(term, variable)
        for end in ends:
            context.prove(f"{label}: derivative {order} at {end}", [variable == end], term == 0)


@claim(
    "cavity-switch-shape", REALS,
    "The cavity switch runs monotonically from 0 to 1, joins its constant parts with two vanishing derivatives, and "
    "s(t) + s(1 - t) = 1.",
    [Fault("one coefficient", CPCM, "T::from_f64(1.0)\n    } else {\n        t * t * t * (10.0 + t * (-15.0 + 6.0 * t))", "T::from_f64(1.0)\n    } else {\n        t * t * t * (10.0 + t * (-15.0 + 5.0 * t))")],
    limits=LIMITS,
)
def cavity_switch(context):
    t = z3.Real("t")
    machine, inside = context.evaluator(), [t > 0, t < 1]
    value = branch(context, machine, CPCM, "smoothstep", [Real(t)], inside)
    mirrored = branch(context, machine, CPCM, "smoothstep", [Real(1 - t)], inside)
    context.prove("symmetry", inside, value + mirrored == 1)
    context.prove("lower end", [t == 0], value == 0)
    context.prove("upper end", [t == 1], value == 1)
    flat(context, "smooth ends", value, t, (0, 1), 2)
    context.prove("monotone", inside, derivative(value, t) > 0)
    context.prove("range", inside, z3.And(value > 0, value < 1))


@claim(
    "radial-envelope-shape", REALS,
    "The factored radial envelope equals 1 - 28 x^6 + 48 x^7 - 21 x^8, falls from 1 to 0 without leaving that range, "
    "is flat to fifth order at the centre and to second order at the cutoff.",
    [Fault("one coefficient of the factored form", RADIAL, "((((x * 21.0 + 15.0) * x + 10.0) * x + 6.0) * x + 3.0) * x + 1.0", "((((x * 21.0 + 15.0) * x + 10.0) * x + 6.0) * x + 2.0) * x + 1.0")],
    limits=LIMITS,
)
def radial_envelope(context):
    x = z3.Real("x")
    value = context.evaluator().single(RADIAL, "cutoff_polynomial", [Real(x)]).value.value
    power = {n: z3.Product([x] * n) for n in (6, 7, 8)}
    context.prove("expanded form", [], value == 1 - 28 * power[6] + 48 * power[7] - 21 * power[8])
    inside = [x > 0, x < 1]
    context.prove("range", inside, z3.And(value > 0, value < 1))
    context.prove("decreasing", inside, derivative(value, x) < 0)
    context.prove("end value", [x == 1], value == 0)
    flat(context, "at the cutoff", value, x, (1,), 2)
    flat(context, "at the centre", value, x, (0,), 5)


@claim(
    "multipole-switch-shape", REALS,
    "The short-range switch of the periodic multipole sum falls from 1 at its onset to 0 at the cutoff with four "
    "vanishing derivatives at both ends, and its derivative is the one the source returns.",
    [Fault("one coefficient of the polynomial", MULTIPOLE, "126.0 + x * (-420.0 + x * (540.0", "126.0 + x * (-420.0 + x * (530.0"),
     Fault("derivative prefactor", MULTIPOLE, "-630.0 * x2 * x2 * rest * rest", "-630.0 * x2 * rest * rest")],
    limits=LIMITS,
)
def multipole_switch(context):
    r, cutoff = z3.Reals("r cutoff")
    machine = context.evaluator(search=(MULTIPOLE,))
    width = machine.constant_value(MULTIPOLE, "AES_PERIODIC_SR_SWITCH_WIDTH")
    inside = [r > cutoff - width, r < cutoff]
    both = branch(context, machine, MULTIPOLE, "aes_sr_switch_with_derivative", [Real(r), Real(cutoff)], inside,
                  view=lambda value: value.items[0])
    value, slope = both[0].value, both[1].value
    context.prove("derivative", inside, derivative(value, r) == slope)
    context.prove("onset", [r == cutoff - width], value == 1)
    context.prove("cutoff", [r == cutoff], value == 0)
    # The switch is a function of x = (r - onset) / width, on which its ends are fixed numbers.
    x = z3.Real("x")
    reduced = z3.simplify(z3.substitute(value, (r, cutoff - width + width * x)), som=True)
    context.prove("depends on x alone", [], reduced == z3.substitute(reduced, (cutoff, z3.RealVal(0))))
    reduced = z3.simplify(z3.substitute(reduced, (cutoff, z3.RealVal(0))), som=True)
    flat(context, "smooth ends", reduced, x, (0, 1), 4)
    context.prove("decreasing", [x > 0, x < 1], derivative(reduced, x) < 0)


@claim(
    "becke-partition", REALS,
    "The two cell functions of an atom pair add up to one for every bond coordinate, and for |mu| <= 1 each lies in "
    "[0, 1] whatever the number of smoothing steps.",
    [Fault("one coefficient of the smoothing step", QUADRATURE, "value = 1.5 * value - 0.5 * value * value * value;", "value = 1.6 * value - 0.5 * value * value * value;"),
     Fault("even term", QUADRATURE, "value = 1.5 * value - 0.5 * value * value * value;", "value = 1.5 * value - 0.5 * value * value;")],
    limits=LIMITS + " The normalised weights of three or more atoms are quotients of these products and are not treated.",
)
def becke(context):
    mu, value = z3.Reals("mu value")
    machine = context.evaluator()
    # One smoothing step keeps [-1, 1], is odd and fixes the ends, so any number of steps does.
    step = machine.expression(QUADRATURE, "becke_step", context.binding(QUADRATURE, "becke_step", "value", assigned=True),
                              {"value": Real(value)})[0].value.value
    negative = z3.substitute(step, (value, -value))
    inside = [value >= -1, value <= 1]
    context.prove("the step is odd", [], negative == -step)
    context.prove("the step keeps the interval", inside, z3.And(step >= -1, step <= 1))
    context.prove("the step is monotone", inside, derivative(step, value) >= 0)
    for end in (-1, 1):
        context.prove(f"the step fixes {end} with slope zero", [value == end], z3.And(step == end, derivative(step, value) == 0))
    last = machine.expression(QUADRATURE, "becke_step", "0.5 * (1.0 - value)", {"value": Real(value)})[0].value.value
    context.prove("the last line maps to [0, 1]", inside, z3.And(last >= 0, last <= 1))
    context.prove("opposite arguments add up to one", [], last + z3.substitute(last, (value, -value)) == 1)
    whole = machine.single(QUADRATURE, "becke_step", [Real(mu)]).value.value
    context.prove("the function as called", [], z3.simplify(whole + z3.substitute(whole, (mu, -mu)), som=True) == 1)


@claim(
    "bounded-shift-range", REALS,
    "A bounded parameter shift stays strictly inside its bound, is odd and strictly increasing, and is zero for a "
    "bound that is not positive.",
    [Fault("bound applied inside only", BOUND, "bound * (INNER_SCALE * x / bound).tanh()", "(INNER_SCALE * x / bound).tanh()")],
    limits=LIMITS + " In binary64 tanh rounds to 1 for large arguments, so the bound itself can be reached.",
)
def bounded_shift(context):
    x, bound = z3.Reals("x bound")
    machine = context.evaluator()
    positive = [bound > 0]
    value = branch(context, machine, BOUND, "bounded_shift", [Real(x), Real(bound)], positive)
    slope = branch(context, machine, BOUND, "bounded_shift_derivative", [Real(x), Real(bound)], positive)
    context.prove("range", positive + machine.known, z3.And(value < bound, value > -bound))
    context.prove("increasing", positive + machine.known, slope > 0)
    context.equal("odd", z3.substitute(value, (x, -x)), -value, positive, dict(x=(-2, 2), bound=(0.2, 2)))
    zero = branch(context, machine, BOUND, "bounded_shift", [Real(x), Real(bound)], [bound <= 0])
    context.prove("no bound", [bound <= 0], zero == 0)


@claim(
    "fermi-functions", REALS,
    "Electron and hole occupations add up to one and stay in (0, 1) for every energy; the band-structure Fermi "
    "function agrees with them, and its window is f(1 - f), the negative derivative of f.",
    [Fault("occupations exchanged", THERMAL, "if x > 0.0 {\n        (minor, major)", "if x < 0.0 {\n        (minor, major)"),
     Fault("window denominator", BOLTZMANN, "tail / ((1.0 + tail) * (1.0 + tail))", "tail / (1.0 + tail)")],
    limits=LIMITS,
)
def fermi(context):
    x = z3.Real("x")
    box = dict(x=(-4, 4))
    for region in ([x > 0], [x < 0]):
        machine = context.evaluator()
        pair = branch(context, machine, THERMAL, "fermi_pair", [Real(x)], region, view=lambda value: value)
        electron, hole = pair[0].value, pair[1].value
        exact = 1 / (1 + z3.Function("exp", z3.RealSort(), z3.RealSort())(x))
        context.equal("electron occupation", electron, exact, region, box)
        context.prove("electron and hole", region + machine.known, electron + hole == 1)
        context.prove("range", region + machine.known, z3.And(electron > 0, electron < 1))
        band = branch(context, machine, BOLTZMANN, "fermi", [Real(x)], region)
        window = branch(context, machine, BOLTZMANN, "fermi_window", [Real(x)], region)
        context.equal("same function", band, electron, region, box)
        context.equal("window", window, band * (1 - band), region, box)
        context.equal("window as derivative", window, -derivative(band, x), region, box)


@claim(
    "p16-kernel-range", REALS,
    "The P16 interaction distance lies above the distance and at most the Born radius above it, equals the Born radius "
    "at zero distance, and its slope is at least 1 - zeta = -0.028. (So it is not monotone next to zero.)",
    [Fault("slope", MODEL, "let d_distance = 1.0 - ZETA_P16 * ratio * power;", "let d_distance = 1.0 - 2.0 * ZETA_P16 * ratio * power;"),
     Fault("value without the Born radius", MODEL, "power *= power; // ratio^16\n    let value = distance + ab * power;", "power *= power; // ratio^16\n    let value = distance + power;")],
    limits=LIMITS,
)
def p16(context):
    r, ab, ratio = z3.Reals("r ab ratio")
    given = [r >= 0, ab > 0]
    machine = context.evaluator(assumptions=given)
    value, slope, _ = [item.value for item in machine.single(MODEL, "p16_kernel", [Real(r), Real(ab)]).value]
    zeta = machine.constant_value(MODEL, "ZETA_P16")
    source = ab / (ab + machine.constant_value(MODEL, "ZETA_P16_OVER_16") * r)
    context.prove("ratio", given, z3.And(source > 0, source <= 1))
    context.prove("zero distance", [r == 0, ab > 0], source == 1)
    # Each square is given a name, so that only products of two numbers in (0, 1] occur.
    value, slope = (z3.substitute(item, (source, ratio)) for item in (value, slope))
    power, bounds = ratio, [ratio > 0, ratio <= 1]
    context.prove("square", bounds, z3.And(ratio * ratio > 0, ratio * ratio <= 1))
    for exponent in (2, 4, 8, 16):
        name = z3.Real(f"power{exponent}")
        value, slope = (z3.substitute(item, (power * power, name)) for item in (value, slope))
        power = name
    last = [power > 0, power <= 1]
    context.prove("range", given + last, z3.And(value > r, value <= r + ab))
    context.prove("Born radius at zero distance", [r == 0, ab > 0, power == 1], value == ab)
    context.prove("slope", bounds + last, slope >= 1 - zeta)


@claim(
    "sqrt-pi-constant", CASES,
    "The decimal SQRT_PI in the source is the binary64 square root of the binary64 PI. It is the neighbour of the "
    "number nearest to the exact root, a relative difference below 2^-52.",
    [Fault("last digits", SPECIAL, "1.772_453_850_905_515_9", "1.772_453_850_905_517_9")],
)
def sqrt_pi(context):
    from decimal import Decimal, getcontext

    getcontext().prec = 60
    root = Decimal("3.14159265358979323846264338327950288419716939937510582").sqrt()
    machine = context.evaluator()
    machine.path, machine.within, machine.scope = SPECIAL, None, [{}]
    value = float(machine.constant("SQRT_PI").value.as_fraction())
    context.check("square root of PI", value == math.sqrt(math.pi), f"{value!r} is not {math.sqrt(math.pi)!r}")
    context.check("distance to the exact root", abs(Decimal(value) - root) / root < Decimal(2) ** -52)
