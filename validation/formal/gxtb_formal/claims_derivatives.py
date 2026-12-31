# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Hand-written derivatives, compared with the exact derivative of the value code.

Each claim reads the value function and the derivative function from the
source, differentiates the first by the textbook rules and proves that the
second is the same real function on the interior of every branch.
"""

import z3

from .evaluate import FUNCTIONS, NONE, Real, Struct, Variant
from .harness import REALS, Fault, claim

CHARGE = "src/formula/charge.rs"
THIRD = "src/formula/thirdorder.rs"
COUNT = "src/coordination.rs"
H0 = "src/formula/h0.rs"
EEQBC = "src/formula/eeqbc.rs"
QVSZP = "src/formula/qvszp.rs"
OFX = "src/formula/fock/ofx_bocorr.rs"
FOCK = "src/formula/fock/mod.rs"
HUBBARD = "src/nn/kernel_hubbard.rs"
LAYERS = "src/nn/layers.rs"
TANGENT = "src/nn/model/tangent.rs"
BOUND = "src/nn/bound.rs"
TRAIN = "src/nn/train.rs"
RADIAL = "src/nn/radial.rs"
BORN = "src/solvation/born.rs"
CPCM = "src/solvation/cpcm.rs"
SMD = "src/solvation/smd.rs"
MODEL = "src/solvation/model.rs"
D4 = "src/formula/d4srev/model.rs"
DAMPING = "src/formula/d4srev/damping_energy.rs"
REPULSION = "src/formula/repulsion.rs"
STATE = "src/integrals/state_generation.rs"
PARAMETERS = "src/parameters.rs"
MULTIPOLE = "src/formula/multipole.rs"
SPECIAL = "src/formula/special.rs"
EOS = "src/elastic/eos.rs"

ROUNDING = "Real-number statement: rounding, overflow of intermediate values and the accuracy of exp, erf, tanh, sqrt " \
           "and powf are not covered."

ENVIRONMENT = {"env_parse_or": lambda name, default: default, "env_value": lambda name: NONE}


def field(name):
    return lambda value: value.fields[name]


def item(position):
    return lambda value: value[position]


def success(value):
    return value.items[0] if isinstance(value, Variant) and value.name == "Ok" else None


def chain(context, path, functions, variable, names, **options):
    """Each function is the derivative of the one before it."""
    for value, slope in zip(functions, functions[1:]):
        context.is_derivative((path, value), (path, slope), variable, names, **{"search": (path, SPECIAL), **options})


@claim(
    "coordination-derivatives", REALS,
    "First and second derivatives of the logistic, erf and cut coordination counts, by distance and by covalent "
    "radius, are the derivatives of the counts.",
    [Fault("factor of the logistic derivative", COUNT, "-steepness * value * (1.0 - value)", "-steepness * value * (1.0 + value)"),
     Fault("sign of the radius power term", COUNT, "+ denominator_exponent * (r - rcov_sum) * rcov_sum.powf(denominator_exponent - 1.0)", "- denominator_exponent * (r - rcov_sum) * rcov_sum.powf(denominator_exponent - 1.0)"),
     Fault("cut count derivative reflected", COUNT, "1.0 / (1.0 + (cn - cutoff).exp())", "1.0 / (1.0 + (cutoff - cn).exp())")],
    limits=ROUNDING + " The logistic count is replaced by its limit beyond |x| = 50; the step there is not covered.",
)
def coordination(context):
    boxes = dict(r=(1.0, 4.0), threshold=(1.0, 3.0), steepness=(0.5, 3.0))
    chain(context, COUNT, ["logistic_coordination", "logistic_coordination_radial_derivative",
                           "logistic_coordination_radial_second_derivative"], "r", "r threshold steepness", boxes=boxes)
    names = "r rcov steepness power"
    chain(context, COUNT, ["d4_erf_count", "d4_erf_count_radial_derivative", "d4_erf_count_radial_second_derivative"],
          "r", names, positive="rcov")
    context.is_derivative((COUNT, "d4_erf_count_with_radius"), (COUNT, "d4_erf_count_rcov_derivative"), "rcov", names,
                          positive="rcov", search=(SPECIAL,))
    chain(context, COUNT, ["cut_coordination_number", "dcut_coordination_number_dcn"], "cn", "cn cutoff")


@claim(
    "element-scaling-derivatives", REALS,
    "The coordination-number and charge derivatives of the scaled repulsion exponent, the effective nuclear charge, "
    "the Hubbard scaling and the square-root shifts of the parameters are correct to second order.",
    [Fault("factor of the square root", PARAMETERS, "let root = sqrt_one_plus_coordination(cn)?;\n    Ok(0.5 / root)", "let root = sqrt_one_plus_coordination(cn)?;\n    Ok(1.0 / root)"),
     Fault("second derivative of the hardness", CHARGE, "-0.25 * shell_hardness * hubbard_cn_scale / (arg * arg.sqrt())", "-0.25 * shell_hardness * hubbard_cn_scale / (arg.sqrt() * arg.sqrt())")],
    limits=ROUNDING,
)
def element_scaling(context):
    inside = [lambda s: s["cn"] > 0]
    options = dict(hypotheses=inside, boxes=dict(cn=(0.1, 5.0)), search=(CHARGE, SPECIAL))
    context.is_derivative((CHARGE, "scaled_rep_alpha"), (CHARGE, "d_scaled_rep_alpha_dcn"), "cn", "alpha kcn cn", **options)
    context.is_derivative((CHARGE, "scaled_zeff"), (CHARGE, "d_scaled_zeff_dq"), "q", "zeff scale q", slope_names="zeff scale")
    for value, slope in (("gxtb_effective_coulomb_eta", "gxtb_effective_coulomb_eta_deriv_cn"),
                         ("gxtb_effective_coulomb_eta_deriv_cn", "gxtb_effective_coulomb_eta_deriv2_cn")):
        context.is_derivative((CHARGE, value), (CHARGE, slope), "cn", "eta scale cn", **options)
    options["search"] = (PARAMETERS,)
    for chain_of in (("first_order_coordination_shift", "first_order_coordination_shift_derivative",
                      "first_order_coordination_shift_second_derivative"),
                     ("sqrt_coordination_shift", "sqrt_coordination_shift_derivative",
                      "sqrt_coordination_shift_second_derivative")):
        for value, slope in zip(chain_of, chain_of[1:]):
            context.is_derivative((PARAMETERS, value), (PARAMETERS, slope), "cn", "cn", view=success, slope_view=success, **options)


@claim(
    "charge-order-derivatives", REALS,
    "Energy, potential and Hessian of the third- and fourth-order onsite charge terms, and the onsite switch with its "
    "first three derivatives, are successive derivatives.",
    [Fault("fourth-order potential", CHARGE, "pub fn v_fourth<T: Scalar>(q: T, gamma4: f64) -> T\nwhere\n    f64: LhsOps<T>,\n{\n    gamma4 * q.powi(3) / 6.0", "pub fn v_fourth<T: Scalar>(q: T, gamma4: f64) -> T\nwhere\n    f64: LhsOps<T>,\n{\n    gamma4 * q.powi(3) / 4.0"),
     Fault("third derivative of the switch", CHARGE, "((1.0 - 2.0 * kx * kx * xm * xm) * (-minus * minus).exp()", "((1.0 - kx * kx * xm * xm) * (-minus * minus).exp()")],
    limits=ROUNDING,
)
def charge_orders(context):
    chain(context, CHARGE, ["e_fourth", "v_fourth", "h_fourth"], "q", "q gamma")
    chain(context, THIRD, ["third_order_onsite_energy", "third_order_onsite_potential",
                           "third_order_onsite_potential_deriv"], "q", "q gamma")
    chain(context, CHARGE, ["first_order_switch", "dswitch_first_order_dq", "d2switch_first_order_dq",
                            "d3switch_first_order_dq"], "q", "q kdis kx ks")


COULOMB = dict(r=(0.3, 4.0), a=(0.2, 2.0), b=(0.2, 2.0), g=(0.8, 3.0))


@claim(
    "coulomb-kernel-derivatives", REALS,
    "All first and second derivatives of the damped effective Coulomb kernel in the distance and both hardnesses, for "
    "every positive exponent, are derivatives of the kernel; so are those of the undamped kernel.",
    [Fault("mixed derivative of the average", CHARGE, "let a_ij = 4.0 * eta_i * eta_j / s3;", "let a_ij = 2.0 * eta_i * eta_j / s3;"),
     Fault("damping left out of the radial part", CHARGE, "let k_r = p * (r.powf(p - 1.0) - omega * big_s);", "let k_r = p * r.powf(p - 1.0);"),
     Fault("harmonic average differentiated by the other hardness", CHARGE, "2.0 * eta_j * eta_j / (den * den)", "2.0 * eta_i * eta_i / (den * den)")],
    limits=ROUNDING,
)
def coulomb_kernel(context):
    names, common = "r a b g", dict(positive="r a b g", boxes=COULOMB, search=(CHARGE, SPECIAL))
    context.is_derivative((CHARGE, "harmonic_hubbard_average"), (CHARGE, "harmonic_hubbard_average_deriv_eta_i"), "a",
                          "a b", positive="a b")
    pair = ("effective_charge_gamma", "gxtb_effective_coulomb_gamma")
    for name in pair:
        context.is_derivative((CHARGE, name), (CHARGE, name + "_deriv_r"), "r", names, **common)
        context.is_derivative((CHARGE, name), (CHARGE, name + "_deriv_eta_i"), "a", names, **common)
    radial, hardness = "gxtb_effective_coulomb_gamma_deriv_r", "gxtb_effective_coulomb_gamma_deriv_eta_i"
    context.is_derivative((CHARGE, radial), (CHARGE, "gxtb_effective_coulomb_gamma_deriv2_r"), "r", names, **common)
    second = (CHARGE, "gxtb_effective_coulomb_gamma_second_derivatives")
    for value, variable, component in ((radial, "r", "d2_dr2"), (radial, "a", "d2_dr_deta_i"), (radial, "b", "d2_dr_deta_j"),
                                       (hardness, "a", "d2_deta_i2"), (hardness, "b", "d2_deta_i_deta_j")):
        context.is_derivative((CHARGE, value), second, variable, names, slope_view=field(component), **common)
    # The kernel is symmetric, so the slope by the second hardness is the first one with the arguments exchanged.
    context.is_derivative((CHARGE, hardness), second, "b", names, slope_view=field("d2_deta_j2"),
                          value_names="r b a g", **common)


@claim(
    "third-order-kernel-derivatives", REALS,
    "The third-order pair kernel, its hardness derivative tau3 and every distance and hardness derivative of both are "
    "correct.",
    [Fault("hardness derivative without its inner factor", THIRD, "half(k3) * r * (-kx * h * r).exp() * (2.0 * h - kx * r * h * h)", "k3 * r * (-kx * h * r).exp() * (2.0 * h - kx * r * h * h)"),
     Fault("second derivative of the reduced function", THIRD, "(-3.0 * d + 3.0 * d * d * u - 0.5 * d * d * d * u * u)", "(-3.0 * d + 2.0 * d * d * u - 0.5 * d * d * d * u * u)"),
     Fault("mixed derivative without the second term", THIRD, "g2 * (1.0 / h) * (-u / h) + g1 * (-1.0 / (h * h))", "g2 * (1.0 / h) * (-u / h)")],
    limits=ROUNDING,
)
def third_order(context):
    names = "r ui uj k3 kx"
    chain(context, THIRD, ["gamma3_offsite", "gamma3_offsite_deriv_r", "gamma3_offsite_deriv2_r"], "r", names)
    context.is_derivative((THIRD, "gamma3_offsite"), (THIRD, "tau3_i_offsite"), "ui", names)
    context.is_derivative((THIRD, "gamma3_offsite"), (THIRD, "tau3_j_offsite"), "uj", names)
    context.is_derivative((THIRD, "gamma3_onsite"), (THIRD, "tau3_i_onsite"), "ui", "ui uj", positive="ui uj")
    context.is_derivative((THIRD, "gamma3_onsite"), (THIRD, "tau3_j_onsite"), "uj", "ui uj", positive="ui uj")
    common = dict(positive="r h", search=(THIRD,), boxes=dict(r=(0.3, 4.0), h=(0.3, 2.0)))
    value, slope = "tau3_offsite_value", "tau3_offsite_deriv_h"
    chain(context, THIRD, ["tau3_offsite_g", "tau3_offsite_g_deriv", "tau3_offsite_g_deriv2"], "u", "u")
    for before, after, variable in ((value, "tau3_offsite_deriv_r_h", "r"), ("tau3_offsite_deriv_r_h", "tau3_offsite_deriv2_r_h", "r"),
                                    (value, slope, "h"), (slope, "tau3_offsite_deriv2_h", "h"),
                                    (slope, "tau3_offsite_deriv_r_deriv_h", "r"),
                                    ("tau3_offsite_deriv_r_h", "tau3_offsite_deriv_r_deriv_h", "h")):
        context.is_derivative((THIRD, before), (THIRD, after), variable, "r h", **common)
    chain(context, THIRD, ["tau3_onsite_value", "tau3_onsite_deriv_h", "tau3_onsite_deriv2_h"], "h", "h")


@claim(
    "basis-and-hamiltonian-derivatives", REALS,
    "The effective charge of the adaptive basis, the shell levels, the shell polynomials and the anisotropy damping "
    "of the core Hamiltonian have the derivatives the source uses.",
    [Fault("quadratic charge term", QVSZP, "k0 * (1.0 - 2.0 * k1 * q) + k3 * cn", "k0 * (1.0 - k1 * q) + k3 * cn"),
     Fault("distance factor of the shell polynomial", H0, "+ 2.0 * shpoly4 * distance / covalent_radius_sum", "+ shpoly4 * distance / covalent_radius_sum")],
    limits=ROUNDING + " The diagnostic environment variables are taken as unset.",
)
def basis(context):
    names = "q cn k0 k1 k2 k3"
    options = dict(hypotheses=[lambda s: s["cn"] > 0], boxes=dict(cn=(0.1, 5.0)), search=(QVSZP, PARAMETERS),
                   evaluator_options=dict(overrides=ENVIRONMENT))
    value, by_q, by_cn = "qvszp_qeff_value", "qvszp_dqeff_dq", "qvszp_dqeff_dcn"
    context.is_derivative((QVSZP, value), (QVSZP, by_q), "q", names, slope_names="q cn k0 k1 k3", **options)
    context.is_derivative((QVSZP, value), (QVSZP, by_cn), "cn", names, slope_names="q cn k2 k3", **options)
    second = (QVSZP, "qvszp_qeff_second_derivatives")
    context.is_derivative((QVSZP, by_q), second, "q", names, value_names="q cn k0 k1 k3", slope_view=item(0), **options)
    context.is_derivative((QVSZP, by_q), second, "cn", names, value_names="q cn k0 k1 k3", slope_view=item(1), **options)
    context.is_derivative((QVSZP, by_cn), second, "cn", names, value_names="q cn k2 k3", slope_view=item(2), **options)
    context.is_derivative((H0, "h0_shell_level"), (H0, "h0_shell_level_deriv_cn"), "cn", "level shift cn", slope_names="shift")
    names, common = "element shell r radius", dict(positive="r radius", search=(H0, PARAMETERS))
    context.is_derivative((H0, "shell_polynomial"), (H0, "shell_polynomial_deriv_r"), "r", names, **common)
    context.is_derivative((H0, "shell_polynomial_deriv_r"), (H0, "shell_polynomial_deriv2_r"), "r", names,
                          slope_names="element shell radius", **common)
    damping = (H0, "h0_anisotropy_damping")
    context.is_derivative(damping, damping, "r", "r reference alpha", search=(SPECIAL,), view=field("value"),
                          slope_view=field("deriv_distance"))


@claim(
    "charge-model-derivatives", REALS,
    "The fractional counts, the capacitance switch and the multipole damping of the charge models have the first and "
    "second derivatives the source uses.",
    [Fault("second derivative of the count", EEQBC, "0.5 * EEQBC_TWO_OVER_SQRT_PI * (-2.0 * u * k * k) * (-u * u).exp()", "0.5 * EEQBC_TWO_OVER_SQRT_PI * (2.0 * u * k * k) * (-u * u).exp()"),
     Fault("damping derivative without the exponent", MULTIPOLE, "d_r[k] = self.amplitude[k] * self.beta[k] / SQRT_PI * (-y * y).exp();", "d_r[k] = self.amplitude[k] / SQRT_PI * (-y * y).exp();")],
    limits=ROUNDING + " The diagnostic environment variables are taken as unset.",
)
def charge_models(context):
    chain(context, EEQBC, ["erf_count", "erf_count_deriv", "erf_count_deriv2"], "r", "r rc", positive="rc")
    common = dict(positive="ci cj radius")
    chain(context, EEQBC, ["cpair", "cpair_deriv", "cpair_deriv2"], "r", "r radius ci cj", **common)
    chain(context, CHARGE, ["eeqbc_cpair", "eeqbc_dcpair_dr"], "r", "r radius scale ci cj", **common)
    chain(context, CHARGE, ["aes_damping", "aes_damping_deriv_r", "aes_damping_deriv2_r"], "r", "r r0 k s")
    chain(context, STATE, ["qvszp_mctc_erf_coordination_count", "qvszp_mctc_erf_coordination_radial_derivative"], "r",
          "r rc", positive="rc", search=("src/integrals/mod.rs", SPECIAL))
    names = "r r0 a0 a1 a2 a3 b0 b1 b2 b3"

    def damping(symbols):
        made = Struct("MultipoleDamping", {
            "amplitude": [Real(symbols[f"a{k}"]) for k in range(4)], "beta": [Real(symbols[f"b{k}"]) for k in range(4)]})
        return [made, Real(symbols["r"]), Real(symbols["r0"])]

    options = dict(search=(MULTIPOLE, SPECIAL), value_arguments=damping, slope_arguments=damping,
                   evaluator_options=dict(overrides=dict(ENVIRONMENT, diag_scaled_reference_radius=lambda r0: r0)))
    distance, both = (MULTIPOLE, "damping_distance_derivs"), (MULTIPOLE, "damping_derivs")
    for k in range(4):
        def part(name, k=k):
            return lambda value: value.fields[name][k]
        context.is_derivative((MULTIPOLE, "damping_at_distance"), distance, "r", names, view=item(k), slope_view=part("d_r"), **options)
        context.is_derivative(distance, distance, "r", names, view=part("value"), slope_view=part("d_r"), **options)
        context.is_derivative(both, both, "r", names, view=part("value"), slope_view=part("d_ri"), **options)
        context.is_derivative(both, both, "r0", names, view=part("value"), slope_view=part("d_rj"), **options)


@claim(
    "screened-coulomb-derivatives", REALS,
    "The five derivatives of erf(r sqrt(s))/r used by the charge model are correct in both branches; in the series "
    "branch the distance derivatives are those of the truncated series.",
    [Fault("recurrence of the series slope", EEQBC, "df = df * x + f;", "df = df * x + coefficient;"),
     Fault("closed-form curvature", EEQBC, "(-2.0 * s - 2.0 * inv_r2) + 2.0 * erf_w * inv_r3", "(-2.0 * s - inv_r2) + 2.0 * erf_w * inv_r3")],
    limits=ROUNDING + " The hardness derivatives use the closed form in both branches, so in the series branch they "
           "differ from the derivative of the truncated series by its remainder; that remainder is not bounded here.",
)
def screened_coulomb(context):
    common = dict(positive="r s", search=(EEQBC, SPECIAL))
    both = (EEQBC, "screened_coulomb_derivatives")
    near, far = dict(r=(0.05, 0.4), s=(0.05, 0.5)), dict(r=(0.8, 4.0), s=(0.6, 2.0))
    limit = context.evaluator().constant_value(SPECIAL, "GAUSSIAN_ERF_SERIES_LIMIT")
    outside = [lambda s: s["r"] * s["r"] * s["s"] > limit]
    inside = [lambda s: s["r"] * s["r"] * s["s"] < limit]
    for region, boxes in ((inside, near), (outside, far)):
        options = dict(common, hypotheses=region, boxes=boxes)
        context.is_derivative((EEQBC, "screened_coulomb_value"), both, "r", "r s", slope_view=field("g_r"), **options)
        context.is_derivative(both, both, "r", "r s", view=field("g_r"), slope_view=field("g_rr"), **options)
        context.is_derivative(both, both, "r", "r s", view=field("g_s"), slope_view=field("g_rs"), **options)
        context.is_derivative(both, both, "s", "r s", view=field("g_s"), slope_view=field("g_ss"), **options)
    context.is_derivative((EEQBC, "screened_coulomb_value"), both, "s", "r s", slope_view=field("g_s"),
                          hypotheses=outside, boxes=far, **common)


EXCHANGE = dict(r=(0.2, 3.0), w=(0.2, 3.0), r0=(0.2, 3.0), alpha=(0.2, 0.9), omega=(0.2, 1.0), k0=(0.2, 1.0), k1=(0.2, 1.0))


@claim(
    "exchange-kernel-derivatives", REALS,
    "The range-separated exchange kernel, its hardness average and the bond-order correction kernel have the "
    "derivatives the source uses.",
    [Fault("derivative of the denominator", FOCK, "let denp = 1.0 - a * exp / w;", "let denp = 1.0 + a * exp / w;"),
     Fault("hardness average", HUBBARD, "(0.5 * xi / u_a - (xi - 1.0) / (u_a + u_b))", "(0.5 * xi / u_a - xi / (u_a + u_b))")],
    limits=ROUNDING + " At r = 0 the distance derivatives return 0 by definition; the claim is for r > 0.",
)
def exchange(context):
    names, common = "r w r0 alpha omega k0 k1", dict(positive="r w", boxes=EXCHANGE, search=(FOCK, SPECIAL))
    context.is_derivative((FOCK, "mfx_offsite_gamma"), (FOCK, "mfx_offsite_gamma_deriv_r"), "r", names, **common)
    context.is_derivative((FOCK, "mfx_offsite_gamma_value"), (FOCK, "mfx_offsite_gamma_deriv_r"), "r", names, **common)
    context.is_derivative((FOCK, "mfx_offsite_gamma_deriv_r"), (FOCK, "mfx_offsite_gamma_deriv2_r"), "r", names, **common)
    context.is_derivative((FOCK, "mfx_offsite_gamma"), (HUBBARD, "mfx_offsite_gamma_deriv_w"), "w", names, **common)
    context.is_derivative((FOCK, "avg_mfx_hardness"), (HUBBARD, "avg_mfx_hardness_deriv_first"), "a", "a b xi",
                          positive="a b", search=(FOCK,), boxes=dict(xi=(1.05, 1.95)),
                          hypotheses=[lambda s: s["xi"] > 1.01, lambda s: s["xi"] < 1.99])
    chain(context, OFX, ["gbocorr_kernel", "gbocorr_kernel_deriv_r", "gbocorr_kernel_deriv2_r"], "r",
          "r r0 reference coeff scale", positive="reference")


@claim(
    "network-function-derivatives", REALS,
    "The activation, the bounded shifts, the saturation penalty and the radial envelope of the neural-network layer "
    "have the derivatives used in training.",
    [Fault("activation slope", LAYERS, "sigma * (1.0 + x * (1.0 - sigma))", "sigma * (1.0 + x * sigma)"),
     Fault("envelope slope", RADIAL, "-168.0 * x.powi(5)", "-168.0 * x.powi(6)"),
     Fault("penalty of the lower side", TRAIN, "- 2.0 * minus * softplus_derivative(-u - warn)", "+ 2.0 * minus * softplus_derivative(-u - warn)")],
    limits=ROUNDING + " The penalty is replaced by its asymptote beyond a scaled argument of 30; the claim is for "
           "arguments below it. The inlined exponential nn::simd::exp is taken as the exponential.",
)
def network(context):
    chain(context, LAYERS, ["silu", "silu_derivative"], "x", "x")
    context.is_derivative((LAYERS, "silu_derivative"), (TANGENT, "silu_second_derivative"), "x", "x")
    chain(context, BOUND, ["bounded_shift", "bounded_shift_derivative", "bounded_shift_second_derivative"], "x", "x bound",
          positive="bound")
    sharp = context.evaluator().constant_value(TRAIN, "SATURATION_SHARPNESS")
    below = [lambda s: sharp * s["z"] < 30]
    context.is_derivative((TRAIN, "softplus"), (TRAIN, "softplus_derivative"), "z", "z", hypotheses=below, search=(TRAIN,))
    inner = context.evaluator().constant_value(BOUND, "INNER_SCALE")
    both = (TRAIN, "saturation_penalty_and_gradient")
    small = [lambda s: sharp * (inner / s["bound"] * s["x"] - s["warn"]) < 30,
             lambda s: sharp * (-(inner / s["bound"] * s["x"]) - s["warn"]) < 30]
    context.is_derivative(both, both, "x", "x bound warn", positive="bound", hypotheses=small, search=(TRAIN, BOUND),
                          view=item(0), slope_view=item(1), boxes=dict(x=(-1.0, 1.0), warn=(0.5, 1.5)))

    def basis(symbols):
        return [Struct("RadialBasis", {"cutoff": Real(symbols["cutoff"])}), Real(symbols["r"])]

    context.is_derivative((RADIAL, "envelope"), (RADIAL, "envelope_derivative"), "r", "r cutoff", positive="r cutoff",
                          value_arguments=basis, slope_arguments=basis, search=(RADIAL,), boxes=dict(cutoff=(1.0, 5.0)))


@claim(
    "solvation-derivatives", REALS,
    "The Born descreening integrand, the Born radius, the P16 kernel, the cavity switch, the Gaussian surface charge "
    "and the surface-tension cutoff have the derivatives the source uses.",
    [Fault("partly buried sphere", BORN, "+ half * (inverse_distance * logarithm - inverse_plus);", "+ half * (inverse_distance * logarithm + inverse_plus);"),
     Fault("Born radius chain factor", BORN, "let argument_derivative = 2.0 * quadratic + OBC_ALPHA + OBC_GAMMA * x * x;", "let argument_derivative = quadratic + OBC_ALPHA + OBC_GAMMA * x * x;"),
     Fault("P16 distance derivative", MODEL, "1.0 - ZETA_P16 * ratio * power", "1.0 - ZETA_P16 * power"),
     Fault("cavity switch slope", CPCM, "\n        30.0 * t * t * (1.0 - t) * (1.0 - t)", "\n        30.0 * t * t * (1.0 - t)")],
    limits=ROUNDING + " The 16-term series used next to the inner tangency is not compared with the closed form.",
)
def solvation(context):
    def pair(symbols):
        distance = symbols["r"]
        return [Real(distance), Real(1 / distance), Real(symbols["s"]), Real(symbols["v"])]

    both = (BORN, "pair_integrand")
    options = dict(positive="r s v", search=(BORN,), value_arguments=pair, slope_arguments=pair,
                   scale=lambda symbols, slope: slope * symbols["r"], slope_view=item(1))
    regions = {
        "outside": ([lambda s: s["r"] > s["v"] + s["s"]], dict(r=(3.0, 6.0), s=(0.5, 1.4), v=(0.5, 1.4))),
        "partly buried": ([lambda s: s["r"] < s["v"] + s["s"], lambda s: 15 * (s["r"] + s["s"]) > 16 * s["v"]],
                          dict(r=(0.5, 2.0), s=(1.0, 2.0), v=(0.8, 2.0))),
        "buried": ([lambda s: s["r"] + s["s"] < s["v"]], dict(r=(0.2, 1.0), s=(0.2, 1.0), v=(2.1, 3.0))),
    }
    for hypotheses, boxes in regions.values():
        context.is_derivative(both, both, "r", "r s v", view=item(0), hypotheses=hypotheses, boxes=boxes, **options)
        context.is_derivative((BORN, "pair_integrand_value"), both, "r", "r s v", hypotheses=hypotheses, boxes=boxes, **options)
    born = (BORN, "born_radius_and_slope")
    context.is_derivative(born, born, "psi", "psi vdw offset factor", positive="psi vdw offset factor", search=(BORN,),
                          view=item(0), slope_view=item(1), hypotheses=[lambda s: s["vdw"] > s["offset"]],
                          boxes=dict(psi=(0.05, 0.6), vdw=(1.5, 3.0), offset=(0.05, 0.3)))
    p16 = (MODEL, "p16_kernel")
    for variable, place in (("r", 1), ("ab", 2)):
        for value, view in ((p16, item(0)), ((MODEL, "p16_kernel_value"), None)):
            context.is_derivative(value, p16, variable, "r ab", positive="r ab", search=(MODEL,), view=view, slope_view=item(place))
    chain(context, CPCM, ["smoothstep", "smoothstep_derivative"], "t", "t")
    context.is_derivative((CPCM, "element_switch"), (CPCM, "element_switch_derivative"), "d", "d radius", search=(CPCM,),
                          positive="d radius", boxes=dict(d=(0.2, 4.0), radius=(1.0, 3.0)))
    switching = (SMD, "cutoff_switching")
    context.is_derivative(switching, switching, "r", "r cutoff width", positive="r cutoff width", view=item(0), slope_view=item(1))


@claim(
    "gaussian-surface-derivatives", REALS,
    "The radial gradient of the Gaussian surface charge is the derivative of its potential in both branches.",
    [Fault("series weight", CPCM, "sum * x + power as f64 * coefficient", "sum * x + coefficient")],
    limits=ROUNDING + " In the series branch the gradient is compared with the derivative of the truncated series.",
)
def gaussian_surface(context):
    def gaussian(symbols):
        return [Real(symbols["zeta"]), Real(symbols["d"] * symbols["d"])]

    limit = context.evaluator().constant_value(SPECIAL, "GAUSSIAN_ERF_SERIES_LIMIT")
    slope = (CPCM, "gaussian_radial_gradient")

    # The pair is (coefficient, factor): the gradient by d is coefficient * d / factor.
    def by_distance(value):
        return Real(value[0].value / value[1].value)

    for inside, boxes, scale in ((True, dict(zeta=(0.1, 0.6), d=(0.05, 0.7)), True), (False, dict(zeta=(0.8, 2.0), d=(1.0, 4.0)), True)):
        region = [lambda s, inside=inside: s["zeta"] * s["zeta"] * s["d"] * s["d"] < limit if inside
                  else s["zeta"] * s["zeta"] * s["d"] * s["d"] > limit]
        context.is_derivative((CPCM, "gaussian_coulomb"), slope, "d", "zeta d", positive="zeta d", hypotheses=region,
                              boxes=boxes, search=(CPCM, SPECIAL), value_arguments=gaussian, slope_view=by_distance,
                              scale=lambda symbols, value: value * symbols["d"])


@claim(
    "dispersion-derivatives", REALS,
    "The coordination weights, the charge scaling and the three-body damping of the dispersion model have the "
    "derivatives the source uses, up to third order for the tanh scaling.",
    [Fault("curvature of the Gaussian weight", D4, "d4_weight_cn(cn, cnref, width) * (2.0 * width * delta * delta - 1.0)", "d4_weight_cn(cn, cnref, width) * (2.0 * width * delta * delta + 1.0)"),
     Fault("third derivative of the tanh scaling", D4, "(1.0 - 3.0 * t * t) / denom", "(1.0 - 2.0 * t * t) / denom")],
    limits=ROUNDING + " The charge scaling is compared where the direct formula is used; the logarithmic fallback for "
           "extreme arguments is not covered.",
)
def dispersion(context):
    chain(context, D4, ["d4_weight_cn", "d4_dweight_cn_dcn", "d4_d2weight_cn_dcn2"], "cn", "cn reference width")
    boxes = dict(a0=(1.2, 2.0), a1=(-0.8, 0.8))
    chain(context, D4, ["d4_zeta_tanh", "d4_dzeta_tanh_dx", "d4_d2zeta_tanh_dx2", "d4_d3zeta_tanh_dx3"], "x",
          "x reference a0 a1 x0 k", boxes=boxes, hypotheses=[lambda s: s["a0"] > s["a1"], lambda s: s["a0"] > -s["a1"]])
    chain(context, CHARGE, ["d4_zeta_tanh", "d4_dzeta_tanh_dx"], "x", "x reference a0 a1 x0 k", boxes=boxes,
          hypotheses=[lambda s: s["a0"] > s["a1"], lambda s: s["a0"] > -s["a1"]])
    both = (DAMPING, "d4_three_body_pair_damping")
    context.is_derivative(both, both, "r", "r radius a1 a2", positive="r radius a1 a2", view=item(0), slope_view=item(1))


@claim(
    "repulsion-derivatives", REALS,
    "The repulsion pair kernel has the first and second derivatives by distance and by both exponents that the "
    "gradient and Hessian use, and the coordination scaling of the exponents is differentiated correctly.",
    [Fault("mixed derivative", REPULSION, "let u1_r_aij = -p1 * base.powf(p1 - 1.0);", "let u1_r_aij = -base.powf(p1 - 1.0);"),
     Fault("cubic term of the polynomial", REPULSION, "3.0 * p.k3 * t2 + 4.0 * p.k4 * t3) * dt_dr", "2.0 * p.k3 * t2 + 4.0 * p.k4 * t3) * dt_dr")],
    limits=ROUNDING + " The guards that keep the distance above 1e-14 are inactive under the hypotheses.",
)
def repulsion(context):
    names = "r a t0 k1 k2 k3 k4 p1 p2 c2 f2 o"
    boxes = dict(r=(0.8, 3.0), a=(0.2, 1.0), t0=(0.5, 2.0), p1=(1.0, 2.0), p2=(1.0, 2.0), c2=(0.2, 1.0), f2=(0.2, 1.0), o=(0.1, 0.9))

    def arguments(symbols):
        # Both atoms carry the same constants, so every pair average is the constant itself.
        element = Struct("RepulsionElement", {"k1": Real(symbols["k1"]), "r_offset": Real(symbols["o"])})
        pair = Struct("RepulsionPair", {"k3": Real(symbols["k3"]), "k4": Real(symbols["k4"]), "power1": Real(symbols["p1"]),
                                        "power2": Real(symbols["p2"]), "scale2": Real(symbols["f2"]), "coeff2": Real(symbols["c2"])})
        pair.fields["__symbols"] = symbols
        return [Real(symbols["r"]), Real(symbols["a"]), element, element, pair]

    overrides = {"reference_radius": lambda pair, *_: Real(pair.fields["__symbols"]["t0"]),
                 "pair_k2": lambda pair, *_: Real(pair.fields["__symbols"]["k2"])}
    hypotheses = [lambda s: s["r"] > 1]
    options = dict(positive="r a t0 p1 p2 c2 f2 o", boxes=dict(boxes, r=(1.05, 3.0)), hypotheses=hypotheses,
                   search=(REPULSION,), value_arguments=arguments, slope_arguments=arguments,
                   evaluator_options=dict(overrides=overrides))
    first, second = (REPULSION, "terms"), (REPULSION, "terms_second")
    for value, before, after, variable in (
            (first, "poly", "dpoly", "r"), (first, "exp_sum", "dexp_sum_dr", "r"), (first, "exp_sum", "dexp_sum_daij", "a"),
            (second, "poly", "poly_r", "r"), (second, "poly_r", "poly_rr", "r"), (second, "exp_sum", "exp_sum_r", "r"),
            (second, "exp_sum", "exp_sum_aij", "a"), (second, "exp_sum_r", "exp_sum_rr", "r"),
            (second, "exp_sum_r", "exp_sum_r_aij", "a"), (second, "exp_sum_aij", "exp_sum_aij_aij", "a")):
        context.is_derivative(value, value, variable, names, view=field(before), slope_view=field(after), **options)
    guard = [lambda s: s["i"] + s["j"] > 1]
    for variable, slope in (("i", "dalpha_pair_dalpha_i"), ("j", "dalpha_pair_dalpha_j")):
        context.is_derivative((REPULSION, "alpha_pair"), (REPULSION, slope), variable, "i j", positive="i j", hypotheses=guard)

    def scaled(symbols):
        return [Struct("RepulsionElement", {"alpha0": Real(symbols["alpha0"]), "k_cn": Real(symbols["kcn"])}), Real(symbols["cn"])]

    value = (REPULSION, "repulsion_scaled_alpha")
    options = dict(positive="cn", search=(REPULSION, PARAMETERS), value_arguments=scaled, slope_arguments=scaled)
    context.is_derivative(value, value, "cn", "cn alpha0 kcn", view=field("alpha"), slope_view=field("dalpha_dcn"), **options)
    context.is_derivative(value, (REPULSION, "repulsion_scaled_alpha_second_derivative"), "cn", "cn alpha0 kcn",
                          view=field("dalpha_dcn"), **options)


@claim(
    "charge-scaling-derivatives", REALS,
    "In the ordinary range of charges the first and second charge derivatives of the dispersion charge scaling are "
    "those of the scaling function.",
    [Fault("sign of the first derivative", D4, "let first = -a * g * log_zeta.exp() * b / q;", "let first = a * g * log_zeta.exp() * b / q;"),
     Fault("second derivative", D4, "first * ((1.0 - a * g) * b - 2.0) / q", "first * ((1.0 - a * g) * b - 1.0) / q")],
    limits=ROUNDING + " The logarithmic fallback for extreme arguments is not covered.",
)
def charge_scaling(context):
    names = "a c reference q"
    box = dict(a=(-2.0, 3.0), c=(-2.0, 2.0), reference=(-3.0, 3.0), q=(1.0, 3.0))
    # The range tests of the direct formula, for either sign of a, c and the reference charge.

    def reduced(s):
        return s["c"] * (1 - s["reference"] / s["q"])

    def within(term, bound):
        return z3.And(term < bound, term > -bound)

    inside = [lambda s: z3.And(s["a"] != 0, s["c"] != 0, s["reference"] != 0), lambda s: s["q"] > z3.Q(1, 10**6),
              lambda s: s["q"] < 10**6, lambda s: within(s["a"], 100), lambda s: within(reduced(s), 40),
              lambda s: within(s["c"] * (s["reference"] / s["q"]), 10**6),
              lambda s: within(s["a"] * (1 - FUNCTIONS["exp"](reduced(s))), 40)]

    def order(second):
        return lambda symbols: [Real(symbols[name]) for name in names.split()] + [second]

    slope = (D4, "d4_charge_zeta_derivative")
    options = dict(positive="q", hypotheses=inside, boxes=box, search=(D4,))
    context.is_derivative((D4, "d4srev_charge_zeta"), slope, "q", names, slope_arguments=order(False), **options)
    context.is_derivative(slope, slope, "q", names, value_arguments=order(False), slope_arguments=order(True), **options)
