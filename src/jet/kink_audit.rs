// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The `abs` / `max_f64` / `min_f64` / value-guard **grep audit** required by
//! design §1.2 item 5.
//!
//! [`Scalar::abs`](super::Scalar::abs), [`Scalar::max_f64`](super::Scalar::max_f64)
//! and [`Scalar::min_f64`](super::Scalar::min_f64) select by the VALUE and
//! return a ONE-SIDED derivative at the kink; a branch on
//! [`Scalar::value`](super::Scalar::value) does the same, one level up. Both
//! are legitimate, but they are exactly the places where a Jet stops being the
//! derivative of the smooth function a reader assumes. design §1.2 therefore
//! requires every such call site inside a genericized body to be
//! **allow-listed with a reason**, and the reason must say WHICH of the three
//! kinds it is:
//!
//! * a **numerical guard** is a constant branch with zero derivative — a
//!   coincident-atom exclusion, a degenerate norm, a floor under a `powf`
//!   base. These are not kinks of the model at all;
//! * a **model kink** is a real non-smoothness of the energy expression. It is
//!   NOT automatically `C¹`: `cn.max(0)` in the repulsion α(CN) is only `C⁰`
//!   (α = α₀(1 + k_cn(√(CN+ε) − √ε)) has one-sided slope
//!   `0.5·α₀·k_cn/√ε` at `CN = 0⁺` against `0` below), which is exactly why
//!   design §1.2 lists it separately from the `C¹` pieces (the Born region edge,
//!   the SASA smoothing, the logistic tail). Gate fixtures must keep an edge
//!   margin from every model kink;
//! * **not a kink** — the two branches evaluate the same analytic function and
//!   differ only in rounding.
//!
//! This module `include_str!`s the source of every module genericized so far,
//! re-derives the call sites, and compares them against [`ALLOW_LIST`].
//! `SOURCES` is the authoritative list and covers the first Jet slice–the generic overlap value path plus the
//! later ones added since — the periodic Jet seed (`formula/multipole.rs`), the periodic and strain Jet seeds
//! (`periodic/lattice.rs`, `periodic/ewald.rs`, `periodic/ewald_q.rs`) and the
//! The generic solvation value paths solvation block; this sentence said "the first Jet slice–the generic overlap value path",
//! when it had fallen four stages behind `SOURCES`:
//!
//! * a call site with no allow-list entry fails the test and names its
//!   `file:line`;
//! * an allow-list entry whose site has disappeared (or whose count changed)
//!   fails too — the table cannot turn into a check that always passes;
//! * the table must be non-empty, and every listed file that currently has no
//!   site at all is named explicitly in [`CLEAN_FILES`], so "zero" is a claim
//!   the test checks rather than an accident of the scanner.
//!
//! # How the scan parses (generously, on purpose)
//! Line comments are stripped first. A line counts when the NEAREST PRECEDING
//! line that starts a function (`… fn name …`) has a signature — the `fn` line
//! through the line carrying its opening brace — containing `T: Scalar`,
//! `<T>`, `<T:` or `J: Scalar`, **or** when the nearest `impl` header above
//! that function carries a scalar type parameter. That over-counts (a plain
//! `f64` helper nested inside a generic body, or merely following a generic
//! `impl`, is attributed to the generic body, and `x.value().abs()` counts as
//! BOTH an `abs` site and a value guard) and never under-counts, which is the
//! right bias for an audit: the allow-list simply carries an entry for each.
//!
//! # The `impl` blind spot (fixed here)
//! Consulting only the `fn` line silently SKIPS every method of an
//! `impl<T: Scalar> Foo<T>` block, because such a method's own `fn` line
//! carries no generic marker. That failure mode is worse than a false
//! negative: a skipped site is absent from BOTH sides of the
//! `total == expected` assertion in
//! [`kink_call_sites_match_the_allow_list`], so the audit reports a clean bill
//! of health for the hole. [`scan`] therefore walks up to the enclosing
//! `impl` header as well, and
//! [`scanner_finds_generic_bodies_only`] pins that behaviour on a fixture
//! containing exactly this shape.

use std::collections::BTreeMap;

/// The genericized modules, as `(label, source)` pairs. The label is what the
/// allow-list and every failure message name.
const SOURCES: &[(&str, &str)] = &[
    (
        "formula/repulsion.rs",
        include_str!("../formula/repulsion.rs"),
    ),
    ("formula/charge.rs", include_str!("../formula/charge.rs")),
    (
        "formula/fock/mod.rs",
        include_str!("../formula/fock/mod.rs"),
    ),
    (
        "formula/thirdorder.rs",
        include_str!("../formula/thirdorder.rs"),
    ),
    ("formula/qvszp.rs", include_str!("../formula/qvszp.rs")),
    ("formula/eeqbc.rs", include_str!("../formula/eeqbc.rs")),
    ("formula/h0.rs", include_str!("../formula/h0.rs")),
    (
        "formula/d4srev/model.rs",
        include_str!("../formula/d4srev/model.rs"),
    ),
    (
        "formula/d4srev/damping_energy.rs",
        include_str!("../formula/d4srev/damping_energy.rs"),
    ),
    (
        "formula/fock/ofx_bocorr.rs",
        include_str!("../formula/fock/ofx_bocorr.rs"),
    ),
    ("coordination.rs", include_str!("../coordination.rs")),
    ("jet/seed.rs", include_str!("seed.rs")),
    // ----------------------------------------------------------------- The generic overlap value path
    ("formula/overlap.rs", include_str!("../formula/overlap.rs")),
    (
        "formula/diatomic_projectors.rs",
        include_str!("../formula/diatomic_projectors.rs"),
    ),
    (
        "hessian/scaled_overlap_analytic.rs",
        include_str!("../hessian/scaled_overlap_analytic.rs"),
    ),
    // ----------------------------------------------------------------- The Jet matrix builder
    ("jet/builder.rs", include_str!("builder.rs")),
    // --------------------------------------------------------------- The periodic Jet seed B
    (
        "formula/multipole.rs",
        include_str!("../formula/multipole.rs"),
    ),
    // ----------------------------------------------------------------- The periodic and strain Jet seeds
    (
        "periodic/lattice.rs",
        include_str!("../periodic/lattice.rs"),
    ),
    ("periodic/ewald.rs", include_str!("../periodic/ewald.rs")),
    (
        "periodic/ewald_q.rs",
        include_str!("../periodic/ewald_q.rs"),
    ),
    (
        "integrals/charge_kernels.rs",
        include_str!("../integrals/charge_kernels.rs"),
    ),
    // ---------------------------------------------------------------- The generic solvation value paths
    ("solvation/born.rs", include_str!("../solvation/born.rs")),
    ("solvation/sasa.rs", include_str!("../solvation/sasa.rs")),
    ("solvation/model.rs", include_str!("../solvation/model.rs")),
    ("solvation/gb.rs", include_str!("../solvation/gb.rs")),
    // ---------------------------------------------------------------- the Jet-valued CPCM-X charges
    ("solvation/cpcm.rs", include_str!("../solvation/cpcm.rs")),
    (
        "solvation/cosmors.rs",
        include_str!("../solvation/cosmors.rs"),
    ),
    (
        "solvation/sigma_profile.rs",
        include_str!("../solvation/sigma_profile.rs"),
    ),
    (
        "solvation/smd_complete.rs",
        include_str!("../solvation/smd_complete.rs"),
    ),
    (
        "solvation/restoring_charge.rs",
        include_str!("../solvation/restoring_charge.rs"),
    ),
];

/// The audited tokens.
const TOKENS: &[&str] = &[".abs()", ".max_f64(", ".min_f64(", ".value()"];

/// Modules that currently have NO audited call site inside any genericized
/// body. Listed explicitly so that a future site cannot slip in unnoticed just
/// because the file was silent before.
const CLEAN_FILES: &[&str] = &[
    // CPCM-X: the sigma-profile histogram and the restoring-charge solve are
    // arithmetic over a fixed grid — the binning is over f64 GRID EDGES, not
    // over a differentiated quantity, so no branch point rides on a Jet.
    "solvation/sigma_profile.rs",
    "solvation/restoring_charge.rs",
    // Every the first Jet slice/the generic charge value paths kernel here is a smooth closed form: the `γ2`/`γ4`/switch/
    // AES/EEQ-BC/D4-descriptor bodies branch on nothing at all.
    "formula/charge.rs",
    // `gbocorr_kernel` is a plain `erfc` form with no guard.
    "formula/fock/ofx_bocorr.rs",
    // The geometry seed does arithmetic only; the image/cutoff guards live in
    // the callers' pair loops.
    "jet/seed.rs",
    // The generic overlap value path: `channel_projectors_value` is a polynomial in `u = bond/r` with no
    // branch at all — `r = 0` is a genuine singularity the callers exclude,
    // not a guarded kink — and the `l > 2` / `m_entry == 0.0` branches are on
    // an integer and on a constant basis table, never on a `T`.
    "formula/diatomic_projectors.rs",
    // The generic overlap value path: the projector sandwich branches only on `l` and on the `f64` channel
    // scale `k_c - 1`, never on a `T`; `block_mul` deliberately does NOT carry
    // `Matrix::mul`'s `aik == 0.0` skip, precisely so that no Jet entry is
    // dropped for having a vanishing value.
    "hessian/scaled_overlap_analytic.rs",
    // The periodic and strain Jet seeds: the only genericized body in this file is
    // `softmin_pair_kernel_value`, which is pure accumulation — every value
    // decision of the softmin window (the integer wrap, `best`, the retention
    // filter) lives in `periodic/lattice.rs` and is allow-listed there.
    "integrals/charge_kernels.rs",
    // The generic solvation value paths: `build_state<T>`, `AlpbStateT<T>::{energy, charge_potential}` and the
    // generic `sum_scalar` fold are pure arithmetic on the outputs of the
    // `born`/`sasa`/`model` twins; every value decision of the solvation chain
    // lives in those three files and is allow-listed there. The Jet consumers
    // (`operator_geometry_derivative`, `fixed_charge_*_block`) are concrete
    // `Jet` functions, not generic bodies, and read `.value()`/`.gradient()`
    // as accessors only.
    "solvation/gb.rs",
];

/// One allow-listed call site: file, token, the normalized source line, how
/// many times that token occurs on it, and WHY the one-sided derivative is
/// correct there.
struct Allowed {
    file: &'static str,
    token: &'static str,
    code: &'static str,
    count: usize,
    reason: &'static str,
}

/// The audit table (design §1.2 item 5). Reasons use the two the design notes categories:
///
/// * **numerical guard, zero derivative** — a constant branch protecting a
///   singular expression (`r ≤ 1e-14`, a degenerate norm). The refused side
///   returns a CONSTANT, so every derivative order is zero there, which is the
///   same piecewise definition the existing finite-difference gates see.
/// * **model kink** — a genuine non-smoothness of the MODEL: the one-sided
///   derivative is the intended value and gate fixtures must keep an edge
///   margin from the switch point. The reason must state the SMOOTHNESS
///   CLASS, because it is not always `C¹`: the logistic tail and the Born /
///   SASA pieces are `C¹`, but the repulsion `cn.max(0)` and the 40-bohr
///   EEQ-BC image truncation are only `C⁰` — their first derivative jumps.
/// * **not a kink** — the two branches evaluate the SAME analytic function and
///   differ only in rounding.
const ALLOW_LIST: &[Allowed] = &[
    // ---------------------------------------------------- solvation/cosmors.rs (CPCM-X)
    Allowed {
        file: "solvation/cosmors.rs",
        token: ".value()",
        code: "let value = term.value();",
        count: 1,
        reason: "not a kink on the finite domain: the value selects the log-sum-exp shift, \
                 which cancels algebraically. A term at minus infinity has zero weight",
    },
    Allowed {
        file: "solvation/cosmors.rs",
        token: ".abs()",
        code: "let magnitude = x.abs();",
        count: 1,
        reason: "not a kink: the stable softplus is written `(x + |x|)/2 + ln(1+e^{−|x|})`, so \
                 the SAME `abs` tie-break feeds both halves and cannot split them. On the \
                 branch where `abs` returns `self` the expression is `x + ln(1+e^{−x})`, on \
                 the other it is `ln(1+e^{x})`; both equal `ln(1+e^x)` as a function of x, so \
                 every Taylor coefficient agrees at every order. The obvious-looking form \
                 `x.max_f64(0.0) + (−x.abs()).exp().ln_1p()` is NOT equivalent for a Jet: at \
                 exactly x = 0 `abs` returns `self` (slope +1) while `max_f64` returns the \
                 constant (slope 0), so the two half-kinks ADD and the first derivative comes \
                 back as −½ instead of +½",
    },
    Allowed {
        file: "solvation/cosmors.rs",
        token: ".abs()",
        code: "let threshold = parameters.shb.abs();",
        count: 1,
        reason: "not a kink: `shb` is an `f64` PARAMETER of the hydrogen-bond term, not a Jet. \
                 `|shb|` is a constant in every differentiation variable, so it contributes no \
                 branch to any derivative",
    },
    Allowed {
        file: "solvation/cosmors.rs",
        token: ".abs()",
        code: "let a = positive + b - p.shb.abs();",
        count: 1,
        reason: "not a kink: the same `f64` parameter `|shb|` as a constant offset; the \
                 variable part of `a` is the SMOOTHED hinge `positive = smooth_max_zero(gap)`",
    },
    Allowed {
        file: "solvation/cosmors.rs",
        token: ".abs()",
        code: "let d = x - positive + p.shb.abs();",
        count: 1,
        reason: "not a kink: the same `f64` parameter `|shb|` as a constant offset, on the \
                 donor side of the same smoothed hinge",
    },
    // ----------------------------------------------- solvation/smd_complete.rs (SMD)
    Allowed {
        file: "solvation/smd_complete.rs",
        token: ".value()",
        code: "if carbon.value() > 0.0 {",
        count: 1,
        reason: "numerical guard, zero derivative TO FIRST ORDER ONLY: the branch protects \
                 `carbon^1.3` evaluated as `exp(1.3 ln carbon)`, whose logarithm is −inf at 0. \
                 At 0⁺ the term and its FIRST derivative vanish (the exponent exceeds 1), so \
                 the refused side's constant 0 agrees with the taken side in value and slope. \
                 It does NOT agree at second order: `d²/dc²(c^1.3) = 0.39 c^{−0.7} → ∞` as \
                 `c → 0⁺`, so at ORDER ≥ 2 this is a genuine C¹-but-not-C² point. That is a \
                 property of the MODEL term, not of the guard — no finite second derivative \
                 exists there to return — and a second-order gate must keep an edge margin \
                 from `carbon = 0` (a review)",
    },
    Allowed {
        file: "solvation/smd_complete.rs",
        token: ".value()",
        code: "if width <= 0.0 && on_step(r.value(), end) {",
        count: 1,
        reason: "not a kink inside the evaluated domain: the zero-width O-P switch is a step, \
                 constant on either side, and a pair on the step is refused instead of \
                 differentiated",
    },
    Allowed {
        file: "solvation/smd_complete.rs",
        token: ".value()",
        code: "if r.value() >= end {",
        count: 1,
        reason: "numerical guard, zero derivative: numsa's switch is `exp(w/(r−end))` below \
                 `end` and 0 at or above it. Approached from below the exponent goes to −inf, \
                 so the function and EVERY derivative order tend to zero — the classic smooth \
                 bump. The branch also keeps `w/(r−end)` from dividing by zero",
    },
    // ------------------------------------------------ formula/repulsion.rs (the first Jet slice)
    Allowed {
        file: "formula/repulsion.rs",
        token: ".max_f64(",
        code: "let cn = cn.max_f64(0.0);",
        count: 1,
        reason: "model kink, C⁰ (NOT C¹): the repulsion α(CN) floor `cn.max(0)` that design §1.2 \
                 names separately from its C¹ list. With \
                 α = α₀(1 + k_cn(√(CN+ε) − √ε)) the one-sided slope at CN = 0⁺ is \
                 0.5·α₀·k_cn/√ε (ε = GXTB_REPULSION_CN_EPSILON) against 0 below, so the FIRST \
                 derivative jumps: gate fixtures must keep an edge margin, not merely avoid the \
                 point",
    },
    Allowed {
        file: "formula/repulsion.rs",
        token: ".max_f64(",
        code: "let r = r.max_f64(1.0e-14);",
        count: 1,
        reason: "numerical guard, zero derivative: floors the pair distance before `r0/r`",
    },
    Allowed {
        file: "formula/repulsion.rs",
        token: ".max_f64(",
        code: "let base = (r + pair_offset).max_f64(1.0e-14);",
        count: 1,
        reason: "numerical guard, zero derivative: floors the `powf` base of the exponential leg",
    },
    Allowed {
        file: "formula/repulsion.rs",
        token: ".abs()",
        code: "if denom.value().abs() < 1.0e-14 {",
        count: 1,
        reason: "numerical guard, zero derivative: `abs` on the f64 VALUE (not on a Jet), \
                 refusing a degenerate `α_i + α_j`",
    },
    Allowed {
        file: "formula/repulsion.rs",
        token: ".value()",
        code: "if denom.value().abs() < 1.0e-14 {",
        count: 1,
        reason: "numerical guard, zero derivative: the same degenerate-α branch, read off the value",
    },
    // ------------------------------------------------ formula/thirdorder.rs (the generic charge value paths)
    Allowed {
        file: "formula/thirdorder.rs",
        token: ".value()",
        code: "if r.value() <= 0.0 || h.value() <= 0.0 {",
        count: 2,
        reason: "numerical guard, zero derivative: `tau3_offsite_value` returns the constant 0 \
                 for a non-positive distance or hardness, matching the hand-written \
                 `tau3_offsite_deriv_*` guards",
    },
    // ------------------------------------------------ formula/fock/mod.rs (the AES-dipole-scale force adjoint)
    //
    // `avg_mfx_hardness` was `f64 -> f64` and this file was in `CLEAN_FILES`.
    // the AES-dipole-scale force adjoint made it generic over `Scalar` so a seeded `hubbard` exchange
    // hardness could flow through it, which brought its existing guards inside
    // a genericized body for the first time.
    Allowed {
        file: "formula/fock/mod.rs",
        token: ".value()",
        code: "if !u_a.value().is_finite()",
        count: 1,
        reason: "numerical guard, zero derivative: the MFX hardness domain guard, which returns \
                 NaN for a non-finite or non-positive hardness. Inside the domain the branch is \
                 never taken, so it contributes no derivative",
    },
    Allowed {
        file: "formula/fock/mod.rs",
        token: ".value()",
        code: "|| !u_b.value().is_finite()",
        count: 1,
        reason: "numerical guard, zero derivative: the same domain guard on the second hardness",
    },
    Allowed {
        file: "formula/fock/mod.rs",
        token: ".value()",
        code: "|| u_a.value() <= 0.0",
        count: 1,
        reason: "numerical guard, zero derivative: the positivity half of the same domain guard",
    },
    Allowed {
        file: "formula/fock/mod.rs",
        token: ".value()",
        code: "|| u_b.value() <= 0.0",
        count: 1,
        reason: "numerical guard, zero derivative: the positivity half on the second hardness",
    },
    Allowed {
        file: "formula/fock/mod.rs",
        token: ".abs()",
        code: "if to_harmonic.abs() < 1.0e-12 {",
        count: 1,
        reason: "not a kink: the test is on `xi - 2`, an f64 MODEL PARAMETER from the parameter \
                 file, never on a `T` — no Jet variable reaches it. The branches also agree \
                 analytically: at `xi = 2` the general form \
                 `2^(xi-1)(u_a u_b)^(xi/2)/(u_a+u_b)^(xi-1)` IS `2 u_a u_b/(u_a+u_b)`, so the \
                 harmonic arm is a closed-form shortcut for the same function",
    },
    Allowed {
        file: "formula/fock/mod.rs",
        token: ".abs()",
        code: "} else if to_geometric.abs() < 1.0e-12 {",
        count: 1,
        reason: "not a kink: the same f64-parameter test on `xi - 1`, and at `xi = 1` the general \
                 form reduces to `sqrt(u_a u_b)` exactly, so the geometric arm is a closed-form \
                 shortcut for the same function",
    },
    // ------------------------------------------------ formula/qvszp.rs (the generic q-vSZP value path)
    Allowed {
        file: "formula/qvszp.rs",
        token: ".value()",
        code: "if shifted.value() > 0.0 {",
        count: 1,
        reason: "numerical guard, zero derivative: floors the CN channel's square-root argument; \
                 written as a constant branch rather than `max_f64` so `Jet::sqrt` never sees a \
                 base point of exactly 0. KNOWN EXCEPTION (recorded in the `jet::qvszp_slice` \
                 module header): the value path switches at `shifted <= 0` while the hand-written \
                 derivatives switch at `shifted <= 1e-14`, so on the 1e-14-wide window \
                 `shifted ∈ (0, 1e-14]` the Jet reports the (enormous but finite) smooth \
                 derivative and the hand-written routine reports zero. That window is unreachable \
                 for any physical CN ≥ 0 and every gate fixture keeps a margin from it",
    },
    Allowed {
        file: "formula/qvszp.rs",
        token: ".value()",
        code: "if norm2.value() <= 1.0e-28 {",
        count: 2,
        reason: "numerical guard, typed refusal: a vanishing q-vSZP raw norm returns an error, \
                 never a number — once in `normalize_coefficients_with_metric_value` and once \
                 in its the parameter-direction Jet seed sibling `normalize_with_jet_metric` (a Jet-valued metric, the same \
                 guard on the value slot)",
    },
    // ------------------------------------------------ formula/eeqbc.rs (the generic EEQ-BC value path)
    Allowed {
        file: "formula/eeqbc.rs",
        token: ".value()",
        code: "if x.value() < GAUSSIAN_ERF_SERIES_LIMIT {",
        count: 1,
        reason: "numerical formula switch: the small-distance Taylor series evaluates the \
                 same screened Coulomb kernel and preserves its finite contact derivatives",
    },
    Allowed {
        file: "formula/eeqbc.rs",
        token: ".value()",
        code: "if r.value() < 1.0e-12 {",
        count: 3,
        reason: "numerical guard, zero derivative: coincident-atom exclusion in the CN, \
                 capacitance and Coulomb pair loops",
    },
    // The one source line carries TWO different kinds of branch and each is
    // allow-listed on its own terms: conflating them
    // hides the fact that the upper bound needs a fixture edge margin.
    Allowed {
        file: "formula/eeqbc.rs",
        token: ".value()",
        code: "if !(1.0e-12..=EEQBC_PERIODIC_CUTOFF).contains(&r.value()) {",
        count: 1,
        reason: "LOWER BOUND (1e-12) — numerical guard, zero derivative: the coincident-atom \
                 exclusion of the periodic walk, the same guard as the molecular pair loops",
    },
    Allowed {
        file: "formula/eeqbc.rs",
        token: ".value()",
        code: "if !(1.0e-12..=EEQBC_PERIODIC_CUTOFF).contains(&r.value()) {",
        count: 1,
        reason: "UPPER BOUND (EEQBC_PERIODIC_CUTOFF = 40 bohr) — model kink, C⁰: a PHYSICAL \
                 truncation of the image sum, not a numerical guard. The screened Coulomb term \
                 is small but non-zero at 40 bohr, so the truncated sum has a step there and \
                 design §1.2 requires gate fixtures to keep an edge margin (no pair may cross the \
                 cutoff inside a finite-difference stencil). Evaluating it on the VALUE is what \
                 keeps the image set loop-invariant under seeding (design §1.4(f)), so the Jet \
                 differentiates the same fixed sum the f64 path evaluates",
    },
    // ------------------------------------------------- formula/overlap.rs (the generic overlap value path)
    Allowed {
        file: "formula/overlap.rs",
        token: ".abs()",
        code: "std::ops::Add::<f64>::add(magnitude, coefficient.value().abs()),",
        count: 1,
        reason: "not a kink: the absolute coefficient contributes to the scalar cancellation \
                 estimate only. The overlap still uses the signed generic coefficients",
    },
    Allowed {
        file: "formula/overlap.rs",
        token: ".value()",
        code: "std::ops::Add::<f64>::add(magnitude, coefficient.value().abs()),",
        count: 1,
        reason: "not a kink: this scalar coefficient is used only to choose the numerically \
                 stable evaluation of the contracted overlap",
    },
    Allowed {
        file: "formula/overlap.rs",
        token: ".value()",
        code: "if !cancellation_dominated(sum_a.value(), magnitude_a)",
        count: 1,
        reason: "numerical formula switch: the bra cancellation estimate selects an \
                 algebraically rearranged s contraction",
    },
    Allowed {
        file: "formula/overlap.rs",
        token: ".value()",
        code: "&& !cancellation_dominated(sum_b.value(), magnitude_b)",
        count: 1,
        reason: "numerical formula switch: the ket cancellation estimate selects the same \
                 algebraically rearranged s contraction",
    },
    Allowed {
        file: "formula/overlap.rs",
        token: ".value()",
        code: "let exponent = exponent.value();",
        count: 1,
        reason: "numerical formula switch: the scalar exponent checks the domain and \
                 bounds the convergence region of the small-logarithm series",
    },
    Allowed {
        file: "formula/overlap.rs",
        token: ".value()",
        code: "if !near_identical_radial_shapes(distance_squared.value(), min_exponent, max_exponent) {",
        count: 1,
        reason: "numerical formula switch: the scalar separation tests the region in which \
                 expm1 of the primitive overlap logarithm is evaluated by a series",
    },
    Allowed {
        file: "formula/overlap.rs",
        token: ".value()",
        code: "let exponent = primitive.exponent.value();",
        count: 1,
        reason: "numerical guard, typed refusal: `validate_primitive` reads the BASE POINT of the \
                 Gaussian exponent to refuse a non-positive or non-finite primitive with an \
                 error, never with a number. A Jet therefore takes the same branch as its value, \
                 and nothing downstream differentiates the test. Gate fixtures keep every stencil \
                 point at `exponent >= 0.05` with reach <= 0.1. NOTE the odd-power early return \
                 in `gaussian_moment` is NOT a site: it branches on the integer `power`, \
                 selecting the identically-zero function rather than bending a smooth one",
    },
    // ------------------------------------------------ formula/h0.rs (the generic charge value paths)
    Allowed {
        file: "formula/h0.rs",
        token: ".abs()",
        code: "if covalent_radius_sum.abs() <= 1.0e-14 {",
        count: 1,
        reason: "numerical guard, zero derivative: `abs` on a plain `f64` PARAMETER (the covalent \
                 radius sum is never a Jet), refusing a degenerate shell polynomial",
    },
    // ------------------------------------------------ formula/d4srev/model.rs (the generic charge value paths)
    Allowed {
        file: "formula/d4srev/model.rs",
        token: ".abs()",
        code: "if sum_w.value().abs() <= 1.0e-30 {",
        count: 1,
        reason: "numerical guard, zero derivative: `abs` on the f64 VALUE; a vanishing weight sum \
                 returns the UNNORMALIZED weights, exactly as `d4_reference_weights` does",
    },
    Allowed {
        file: "formula/d4srev/model.rs",
        token: ".value()",
        code: "if sum_w.value().abs() <= 1.0e-30 {",
        count: 1,
        reason: "numerical guard, zero derivative: the same degenerate-norm branch",
    },
    Allowed {
        file: "formula/d4srev/model.rs",
        token: ".value()",
        code: "let shift = dominant_exponent(cn.value(), table, width_factor, pairwise_gaussian_count);",
        count: 1,
        reason: "not a kink: the VALUE feeds only the constant dominant-exponent shift `e_min` \
                 of the pairwise weights' Gaussian quotient `G = P/N` (the log-sum-exp form). \
                 The shift cancels identically in the quotient, so whichever reference attains \
                 the minimum the weights are the same analytic function and differ by rounding \
                 only; it makes `N >= 1` structurally, which retired the former `eps_norm` guard \
                 and its max-CN constant fallback (the periodic Raman CsCl chlorine: `N = 1.2e-105` \
                 passed that guard and overflowed the order-2 Jet reciprocal)",
    },
    // --------------------------------------- formula/d4srev/damping_energy.rs (the generic charge value paths)
    Allowed {
        file: "formula/d4srev/damping_energy.rs",
        token: ".abs()",
        code: "if reff.value().abs() <= 1.0e-30 {",
        count: 1,
        reason: "numerical guard, zero derivative: `abs` on the f64 VALUE, mirroring \
                 `d4_screened_damping`'s degenerate effective-radius branch",
    },
    Allowed {
        file: "formula/d4srev/damping_energy.rs",
        token: ".value()",
        code: "if reff.value().abs() <= 1.0e-30 {",
        count: 1,
        reason: "numerical guard, zero derivative: the same degenerate-radius branch",
    },
    // ------------------------------------------------ coordination.rs (the first Jet slice)
    Allowed {
        file: "coordination.rs",
        token: ".value()",
        code: "if x.value() > 50.0 {",
        count: 1,
        reason: "model kink, C¹: the logistic tail named in design §1.2; the exact tail is \
                 O(e^-50) and the branch returns the constant 0, so fixtures keep pairs a \
                 margin away from |x| = 50",
    },
    Allowed {
        file: "coordination.rs",
        token: ".value()",
        code: "} else if x.value() < -50.0 {",
        count: 1,
        reason: "model kink, C¹: the opposite logistic tail, constant 1",
    },
    Allowed {
        file: "coordination.rs",
        token: ".value()",
        code: "if x.value() > 0.0 {",
        count: 1,
        reason: "not a kink: `log1pexp`'s stability split — both branches are the SAME analytic \
                 function `ln(1 + e^x)`, written two ways to avoid overflow",
    },
    // ------------------------------------------------ periodic/lattice.rs (the periodic and strain Jet seeds)
    Allowed {
        file: "periodic/lattice.rs",
        token: ".value()",
        code: "if d2.value() < best {",
        count: 1,
        reason: "not a kink: `best = min d²` is an f64 CONSTANT by design §1.2 because it cancels \
                 identically in the softmin normalization (proved by \
                 `gate8_softmin_best_shift_cancels_in_the_normalization`); its only job is \
                 to keep the `exp` argument at most 0. Tracking the minimum on the base-point \
                 value therefore changes no derivative",
    },
    Allowed {
        file: "periodic/lattice.rs",
        token: ".value()",
        code: "best = d2.value();",
        count: 1,
        reason: "not a kink: the assignment half of the `best` minimum — see the comparison \
                 entry above",
    },
    Allowed {
        file: "periodic/lattice.rs",
        token: ".value()",
        code: "if on_boundary && d2.value() < boundary_best {",
        count: 1,
        reason: "not a kink: `boundary_best` feeds ONLY the window-edge acceptance test \
                 (`boundary_best − best >= 37 τ²`), which decides the SIZE of the candidate \
                 window and never enters an arithmetic result. It is a set-membership decision \
                 taken at the base point, like the Ewald image/G sets (design §1.4(e))",
    },
    Allowed {
        file: "periodic/lattice.rs",
        token: ".value()",
        code: "boundary_best = d2.value();",
        count: 1,
        reason: "not a kink: the assignment half of the window-edge minimum — see above",
    },
    Allowed {
        file: "periodic/lattice.rs",
        token: ".value()",
        code: "if normalized.value() >= 1.0e-16 {",
        count: 1,
        reason: "numerical guard, zero derivative: the retention filter of the softmin image \
                 set. This is a model TRUNCATION, not the `Matrix::mul` `aik == 0.0` sparsity \
                 skip that design §1.2 forbids carrying into a generic body: dropping the filter \
                 would ADD terms and change the f64 value, so it stays, and the retained set is \
                 fixed at the base point exactly like the Ewald image set. A dropped image \
                 carries weight < 1e-16, i.e. below f64 resolution of the blended value, and \
                 the window-edge criterion guarantees the DERIVATIVE it would have carried is \
                 bounded by the same factor",
    },
    // -------------------------------------------------- periodic/ewald.rs (the periodic and strain Jet seeds)
    Allowed {
        file: "periodic/ewald.rs",
        token: ".value()",
        code: "displacement.map(|value| value.value()),",
        count: 1,
        reason: "reference image selection: the scalar displacement labels a periodic \
                 representative, and the selected lattice translation carries Jet derivatives",
    },
    Allowed {
        file: "periodic/ewald.rs",
        token: ".abs()",
        code: "if value.abs() > 1.0 {",
        count: 1,
        reason: "reference image selection: the integer shift is locally constant. The \
                 periodic sum is representative-independent in the converged image limit",
    },
    Allowed {
        file: "periodic/ewald.rs",
        token: ".value()",
        code: "reference_reciprocal: reciprocal_rows.map(|row| row.map(|value| value.value())),",
        count: 1,
        reason: "reference image selection: only the representative lookup uses the reference \
                 reciprocal lattice. The Ewald vectors and coefficients retain their Jets",
    },
    Allowed {
        file: "periodic/ewald.rs",
        token: ".value()",
        code: "[v[0].value(), v[1].value(), v[2].value()]",
        count: 3,
        reason: "not a kink: the base-point reduction of `ReciprocalPhase::StrainInvariant`. \
                 Under a PURE-strain seed `G(ε)·r(ε) = G⁰·r⁰` identically \
                 (`G(ε) = (1+ε)^{−T}G⁰` against `r(ε) = (1+ε)r⁰`, design §1.4(e)), so every \
                 ε-direction component of the phase is EXACTLY zero and taking the value is an \
                 exact identity, not a branch. `gate7_reciprocal_phase_is_strain_invariant_\
                 but_not_mixed` pins both that the full algebra agrees to 1e-13 and that a \
                 MIXED (R, ε) seed keeps a non-zero `u` component (which is why the default is \
                 `General`, never this)",
    },
    Allowed {
        file: "periodic/ewald.rs",
        token: ".value()",
        code: "if r.value() <= 1.0e-14 || r.value() > self.real_cutoff {",
        count: 8,
        reason: "numerical guard, zero derivative (first half) + fixed-set decision (second \
                 half), on four kernels (`pair_potential`, `field_kernel`, \
                 `field_gradient_kernel`, `field_hessian_kernel`) × two tokens each. \
                 `r <= 1e-14` excludes a genuine `1/r` singularity — dropping it would produce \
                 inf/NaN, not merely restore a term, so it is NOT the `aik == 0.0` sparsity \
                 skip of design §1.2. `r > real_cutoff` is the FIXED IMAGE SET convention of \
                 design §1.4(e): the set is decided at the base point and held, exactly as α is, \
                 and `gate4_alpha_invariance_of_the_energy_and_its_derivatives` is what \
                 proves the set is large enough for the derivatives too",
    },
    // ------------------------------------------------ periodic/ewald_q.rs (the periodic and strain Jet seeds)
    Allowed {
        file: "periodic/ewald_q.rs",
        token: ".value()",
        code: "if distance.value() > self.real_cutoff || distance.value() <= 0.0 {",
        count: 2,
        reason: "fixed-set decision + numerical guard: the finite-q twin of the \
                 `periodic/ewald.rs` entry above. `distance <= 0.0` is the coincident-image \
                 exclusion (a `1/r` singularity), `distance > real_cutoff` the fixed image set",
    },
    // -------------------------- periodic/lattice.rs, the per-axis window (the Ewald structure-factor route)
    // `softmin_images_window_masked` IS the softmin window now: the bulk
    // `softmin_images_window` delegates to it with an all-periodic mask, so the
    // three per-axis wrap lines and the single boundary test the bulk form used
    // to carry became these closures and no longer exist separately.
    Allowed {
        file: "periodic/lattice.rs",
        token: ".value()",
        code: "f[axis] - f[axis].value().round()",
        count: 1,
        reason: "numerical guard, zero derivative (an INTEGER selection): `round(f)` picks the \
                 home cell of the softmin window, written once over `axis` rather than three \
                 times. It is piecewise CONSTANT, so its derivative is zero on every branch \
                 and the Jet is the exact derivative of the branch the base point sits in; the \
                 branch CHANGES only at a half-integer fractional coordinate, and \
                 `gate9_softmin_is_smooth_across_a_wrap_event` shows the softmin blend's \
                 value, gradient and Hessian are continuous ACROSS that change — which is the \
                 entire reason the softmin convention replaced the sharp minimum image \
                 (periodic/THEORY.md §7). A VACUUM axis skips the wrap altogether: there is no \
                 cell to fold into, so the true separation is kept",
    },
    Allowed {
        file: "periodic/lattice.rs",
        token: ".abs()",
        code: "let on_boundary = (axes[0] && n1.abs() == half_width)",
        count: 1,
        reason: "not a kink: `i64::abs` on an INTEGER scan index, deciding whether a candidate \
                 sits on the window boundary layer. No `Scalar` value is involved at all — the \
                 audit's token scan cannot tell the two `abs`es apart, which is the intended \
                 over-counting bias",
    },
    Allowed {
        file: "periodic/lattice.rs",
        token: ".abs()",
        code: "|| (axes[1] && n2.abs() == half_width)",
        count: 1,
        reason: "not a kink: the second axis of the same integer boundary test",
    },
    Allowed {
        file: "periodic/lattice.rs",
        token: ".abs()",
        code: "|| (axes[2] && n3.abs() == half_width);",
        count: 1,
        reason: "not a kink: the third axis of the same integer boundary test",
    },
    // ------------------------------------------------------- jet/builder.rs (the periodic Jet seed)
    Allowed {
        file: "jet/builder.rs",
        token: ".value()",
        code: ".map(|r| [r[0].value(), r[1].value(), r[2].value()])",
        count: 3,
        reason: "not a kink: `SeededGeometry::base_positions` extracts the BASE `f64` centers \
                 that the image and pair screens are decided on. Fixing a set at the base \
                 point is the Ewald image/G-set convention of design §1.4(e), not a branch on a \
                 derivative-carrying value: the set is constant in a neighbourhood of the base \
                 point, so every retained term keeps its exact Jet derivative and no term \
                 acquires a one-sided one. This file left CLEAN_FILES when the PERIODIC seed \
                 (the periodic Jet seed) introduced these three",
    },
    // ---------------------------------------------------- formula/multipole.rs (the periodic Jet seed B)
    // `AesAtomicMultipolePotentialT<T>::values()` — the base-point DOWNCAST of a
    // Jet-valued result to the plain `f64` struct. Six entries, one per line of
    // the conversion, because the scanner counts per line.
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: "energy: self.energy.value(),",
        count: 1,
        reason: "not a kink: `values()` exists to hand out the base-point potentials as plain \
                 `f64`. `.value()` is the accessor doing that conversion, not a branch — no \
                 decision is taken and no derivative is discarded that the Jet still owns",
    },
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: "charge_potential: self.charge_potential.iter().map(|v| v.value()).collect(),",
        count: 1,
        reason: "not a kink: see the `energy` entry (the charge leg of the same downcast)",
    },
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: ".map(|d| [d[0].value(), d[1].value(), d[2].value()])",
        count: 3,
        reason: "not a kink: see the `energy` entry (the three dipole components of the same \
                 downcast)",
    },
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: "[q[0][0].value(), q[0][1].value(), q[0][2].value()],",
        count: 3,
        reason: "not a kink: see the `energy` entry (the first quadrupole row of the same \
                 downcast)",
    },
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: "[q[1][0].value(), q[1][1].value(), q[1][2].value()],",
        count: 3,
        reason: "not a kink: the second quadrupole row of the same downcast",
    },
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: "[q[2][0].value(), q[2][1].value(), q[2][2].value()],",
        count: 3,
        reason: "not a kink: the third quadrupole row of the same downcast",
    },
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: "if r.value() <= 1.0e-12 || r.value() > sr_cutoff {",
        count: 2,
        reason: "fixed-set decision + numerical guard, the AES short-range image loop: \
                 `r <= 1e-12` excludes the coincident image (a `1/r` singularity, not a kink of \
                 the model) and `r > sr_cutoff` fixes the image SET at the base point, which is \
                 the Ewald image/G-set convention of design §1.4(e) — the set is constant in a \
                 neighbourhood of the base point, so every retained pair keeps its exact Jet \
                 derivative; a pair at the cutoff carries the C⁴ switch's zero \
                 of order 5, so the set boundary is not a kink either",
    },
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: "if r.value() <= r_on {",
        count: 1,
        reason: "not a kink: the C⁴ switch of the AES short-range sum (`aes_sr_switch`) \
                 returns `None` (s ≡ 1) below `r_on` and the nonic smoothstep above it; the \
                 two branches agree in value and first four derivatives at `r_on`, so a Jet \
                 of order ≤ 4 is exact on either side of the branch",
    },
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: ".map(|r| [r[0].value(), r[1].value(), r[2].value()])",
        count: 3,
        reason: "not a kink: `base_positions` for the periodic AES image screen, the same \
                 fixed-set-at-the-base-point convention as `jet/builder.rs`'s entry",
    },
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: "if r.value() <= 1.0e-14 {",
        count: 1,
        reason: "numerical guard, zero derivative: the coincident-pair exit of the AES pair \
                 kernel, which is `1/r`-singular there. Physical pairs never reach it",
    },
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: "r.value(),",
        count: 1,
        reason: "not a kink: an argument of the `DIAG_AES_DAMP` `eprintln!`. Diagnostic \
                 formatting takes no branch and enters no arithmetic result",
    },
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: "damping[0].value(),",
        count: 1,
        reason: "not a kink: the `DIAG_AES_DAMP` diagnostic — see the `r.value(),` entry",
    },
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: "damping[1].value(),",
        count: 1,
        reason: "not a kink: the `DIAG_AES_DAMP` diagnostic",
    },
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: "damping[2].value(),",
        count: 1,
        reason: "not a kink: the `DIAG_AES_DAMP` diagnostic",
    },
    Allowed {
        file: "formula/multipole.rs",
        token: ".value()",
        code: "damping[3].value()",
        count: 1,
        reason: "not a kink: the `DIAG_AES_DAMP` diagnostic",
    },
    // ------------------------------------------------- solvation/born.rs (the generic solvation value paths)
    Allowed {
        file: "solvation/born.rs",
        token: ".value()",
        code: "if exposed.value() <= (plus * 0.0625).value() {",
        count: 2,
        reason: "numerical formula switch inside the partially exposed branch: the \
                 inner-tangency expansion avoids cancellation in the same Born integral",
    },
    Allowed {
        file: "solvation/born.rs",
        token: ".value()",
        code: "if distance.value() >= sum_f64(vdw_self, descreening_other) {",
        count: 1,
        reason: "model kink, C¹: the Born REGION edge `r = R_i + ρ_j` of the GBOBC-II \
                 descreening integrand (non-overlapping ↔ overlapping branch). The two \
                 branches agree in value and first derivative there (algebraically, and \
                 measured: slopes −2.2148117e-3 vs −2.2148120e-3 across the edge for \
                 R = 3.0, ρ = 2.4) and their SECOND derivatives jump (2.8e-3 vs 2.2e-4), so \
                 `ψ` and the Born radii are C¹ and the frozen Hessian sees a jump. Gate \
                 fixtures keep every pair at least 5h from the edge (`jet::alpb_slice` \
                 measures `born_region`)",
    },
    Allowed {
        file: "solvation/born.rs",
        token: ".value()",
        code: "} else if plus.value() > vdw_self {",
        count: 1,
        reason: "model kink, C²: the ENGULF edge `r + ρ_j = R_i` (overlapping ↔ the \
                 neighbour's sphere fully inside `R_i`, contributing exactly zero). The \
                 overlapping integrand vanishes as `(r + ρ_j − R_i)³` there (measured: value \
                 7.4e-12 and derivative 2.5e-6 at 1e-5 inside the edge, both scaling \
                 cubically / quadratically), so value, first and second derivatives are \
                 continuous and the third jumps. Fixtures keep the same 5h margin \
                 (`born_engulf`)",
    },
    Allowed {
        file: "solvation/born.rs",
        token: ".value()",
        code: "if distance2.value() >= BORN_INTEGRAL_CUTOFF2 {",
        count: 1,
        reason: "fixed-set decision, C⁰ model truncation: the 35 Å descreening cutoff drops a \
                 pair whose integrand is O(ρ³/r⁴) ≈ 1e-6 there. The pair SET is fixed at the \
                 base point exactly as the Ewald image sets are (design §1.4(e)), so every \
                 retained pair keeps its exact Jet derivative; fixtures keep every pair well \
                 inside the cutoff (`born_cutoff`, tens of bohr on every molecular fixture)",
    },
    Allowed {
        file: "solvation/born.rs",
        token: ".value()",
        code: "if distance.value() < 1.0e-12 {",
        count: 1,
        reason: "numerical guard, zero derivative: the coincident-atom exclusion of the \
                 descreening pair loop (the production loop skips the pair rather than \
                 dividing by zero)",
    },
    // ------------------------------------------------- solvation/sasa.rs (the generic solvation value paths)
    Allowed {
        file: "solvation/sasa.rs",
        token: ".value()",
        code: "while factor.value() < ACCESSIBILITY_SHIFT_DOWN {",
        count: 1,
        reason: "not a kink: scaling the factor by an exact power of two is canceled when \
                 restoring the product, preserving representable values and derivatives",
    },
    Allowed {
        file: "solvation/sasa.rs",
        token: ".value()",
        code: "if self.mantissa.value() < ACCESSIBILITY_SHIFT_DOWN {",
        count: 1,
        reason: "not a kink: scaling the accumulated mantissa by an exact power of two \
                 is canceled when restoring the accessibility",
    },
    Allowed {
        file: "solvation/sasa.rs",
        token: ".value()",
        code: "distance2.value() < neighbour_cutoff2",
        count: 1,
        reason: "fixed-set decision, EXACT: the neighbour list of the smoothed Lebedev \
                 quadrature. A probe point on the owner's sphere interacts with a neighbour \
                 only inside `R_i + R_j + w`, and the cutoff `2(w + R_max) + 2 Å` exceeds \
                 that by the margin plus `w`, so no interacting pair is ever dropped and the \
                 set is constant in a neighbourhood of every base point",
    },
    Allowed {
        file: "solvation/sasa.rs",
        token: ".value()",
        code: "if distance2.value() >= outer_squared(other_radius) {",
        count: 1,
        reason: "model kink, C¹: the OUTER smoothing-shell edge `u_j = +w`, where the \
                 switching cubic reaches 1 with zero slope (`s(w) = 1`, `s'(w) = 0`) and its \
                 second derivative jumps from `s''(w) = −3/(2w²)` to 0. The area and the \
                 hydrogen-bond diagonal are C¹ there; gate fixtures keep every (owner, grid \
                 point, neighbour) triple at `|u_j − w| > 5h` (`jet::alpb_slice` measures \
                 `sasa_shell` and chooses `h` from it)",
    },
    Allowed {
        file: "solvation/sasa.rs",
        token: ".value()",
        code: "if distance2.value() <= inner_squared(other_radius) {",
        count: 1,
        reason: "model kink, C¹: the INNER shell edge `u_j = −w` (`s(−w) = 0`, `s'(−w) = 0`, \
                 `s''` jumps from `+3/(2w²)` to 0), where the point becomes fully occluded and \
                 the whole product is dropped. Same 5h fixture margin as the outer edge",
    },
    Allowed {
        file: "solvation/sasa.rs",
        token: ".min_f64(",
        code: "let smooth = (0.5 + (A1 + a3u2) * u).min_f64(1.0).max_f64(0.0);",
        count: 1,
        reason: "not a kink: the `[0, 1]` clamp of the switching cubic. Inside the shell the \
                 cubic is monotone from 0 to 1 (`s' = a1 + 3a3u² ≥ 0` on `|u| ≤ w`), and the \
                 two edges are handled by the branches above, so the clamp never selects its \
                 constant on a reachable point; it is kept for bit-identity with the \
                 production `f64::min(..).max(..)`",
    },
    Allowed {
        file: "solvation/sasa.rs",
        token: ".max_f64(",
        code: "let smooth = (0.5 + (A1 + a3u2) * u).min_f64(1.0).max_f64(0.0);",
        count: 1,
        reason: "not a kink: the lower half of the same clamp — see the `.min_f64(` entry",
    },
    Allowed {
        file: "solvation/sasa.rs",
        token: ".value()",
        code: "if smooth.value() < f64::MIN_POSITIVE {",
        count: 1,
        reason: "numerical guard, zero derivative: a switching factor below the smallest \
                 positive normal marks the point occluded, exactly as the production loop \
                 does before multiplying it into the product",
    },
    // ------------------------------------------------ solvation/model.rs (the generic solvation value paths)
    Allowed {
        file: "solvation/model.rs",
        token: ".value()",
        code: "if !(determinant.value() > 0.0) {",
        count: 1,
        reason: "numerical guard, typed refusal: `shape_descriptor` refuses a non-positive \
                 inertia determinant with an error, never with a number. `I` is positive \
                 definite by construction (every sphere adds `(2/5)R²` to the diagonal), so \
                 no physical geometry reaches the branch, and a Jet takes the same branch as \
                 its value",
    },
    Allowed {
        file: "solvation/model.rs",
        token: ".value()",
        code: "determinant.value()",
        count: 1,
        reason: "not a kink: the same refusal's error message formats the base-point \
                 determinant (diagnostic text takes no branch and enters no arithmetic \
                 result)",
    },
    // ------------------------------------------------- solvation/cpcm.rs
    Allowed {
        file: "solvation/cpcm.rs",
        token: ".value()",
        code: "if x.value() < GAUSSIAN_ERF_SERIES_LIMIT {",
        count: 1,
        reason: "numerical formula switch: the small-distance series uses squared distance \
                 and keeps the Gaussian Coulomb interaction and its Cartesian derivatives finite",
    },
    Allowed {
        file: "solvation/cpcm.rs",
        token: ".value()",
        code: "if t.value() <= 0.0 {",
        count: 1,
        reason: "model kink, C² (NOT C∞): the LOWER edge of the SWIG switching band, where \
                 the quintic smoothstep meets the constant 0. `s(0) = s′(0) = s″(0) = 0` but \
                 `s‴(0⁺) = 60` against 0 below, so the THIRD derivative jumps and gate \
                 fixtures must keep an edge margin, not merely avoid the point \
                 (`jet::cpcm_slice` measures the band margin over the whole Lebedev grid and \
                 CHOOSES its step from it)",
    },
    Allowed {
        file: "solvation/cpcm.rs",
        token: ".value()",
        code: "} else if t.value() >= 1.0 {",
        count: 1,
        reason: "model kink, C²: the UPPER edge of the same band (`s(1) = 1`, \
                 `s′(1) = s″(1) = 0`, `s‴(1⁻) = −60` against 0 above). Same 5h fixture \
                 margin as the lower edge",
    },
    Allowed {
        file: "solvation/cpcm.rs",
        token: ".value()",
        code: "if switch.value() <= MIN_SWITCH {",
        count: 2,
        reason: "model kink, C⁰ (a TRUNCATION, like the SASA `tolsesp` one): a cavity point \
                 whose switching product has fallen to 1e-10 is DROPPED, a step of ~1e-10 of \
                 one surface charge in the energy. Evaluated on the VALUE so the kept point \
                 set is fixed at the base point — which is exactly what lets `JetLinearSolve` \
                 run on a system of constant dimension. The two sites are the inner break \
                 and the outer skip of the same test. `jet::cpcm_slice` asserts a factor-1000 \
                 margin on the smallest KEPT switch and that the point COUNT is identical at \
                 every stencil point",
    },
    Allowed {
        file: "solvation/cpcm.rs",
        token: ".abs()",
        code: "let ax = x.abs();",
        count: 1,
        reason: "not a kink: `erf` is smooth and ODD, and `|x|` only selects which of Cody’s \
                 three rational regions to evaluate; the final `if x.value() < 0.0` flips the \
                 sign back, so the two branches are the same analytic function and the \
                 derivative through `Scalar::abs` is the correct one. The CPCM callers only \
                 ever pass `ζd > 0` anyway (the `d < 1e-12` guard above excludes 0)",
    },
    Allowed {
        file: "solvation/cpcm.rs",
        token: ".value()",
        code: "let result = if ax.value() < 0.5 {",
        count: 1,
        reason: "not a kink: Cody’s region split. Both sides approximate the SAME analytic \
                 `erf` to ~1e-15, so the branch changes the rounding and not the function; \
                 the derivative of the fit approximates `erf′` to the derivative of that fit \
                 error (~1e-15 per order), and both sides of every gate use the same fit",
    },
    Allowed {
        file: "solvation/cpcm.rs",
        token: ".value()",
        code: "} else if ax.value() < 4.0 {",
        count: 1,
        reason: "not a kink: the second of Cody’s three region splits — see the `ax.value() < \
                 0.5` entry",
    },
    Allowed {
        file: "solvation/cpcm.rs",
        token: ".value()",
        code: "if x.value() < 0.0 { -result } else { result }",
        count: 1,
        reason: "not a kink: the odd-symmetry sign flip that undoes `let ax = x.abs()`. At \
                 `x = 0` both branches give 0 and the `ax < 0.5` region has already returned \
                 the odd rational form directly in `x`, so the point is never reached from \
                 here",
    },
];

// ---------------------------------------------------------------------------
// The scanner
// ---------------------------------------------------------------------------

/// Drop a whole-line comment and truncate a trailing one.
fn strip_comment(line: &str) -> &str {
    if line.trim_start().starts_with("//") {
        return "";
    }
    match line.find("//") {
        Some(i) => &line[..i],
        None => line,
    }
}

/// Does this line start a function item (`… fn name …`)?
fn is_fn_start(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut from = 0;
    while let Some(offset) = line[from..].find("fn") {
        let i = from + offset;
        let before_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        let rest = &line[i + 2..];
        let after_ok = rest.starts_with(char::is_whitespace)
            && rest
                .trim_start()
                .starts_with(|c: char| c.is_alphanumeric() || c == '_');
        if before_ok && after_ok {
            return true;
        }
        from = i + 2;
    }
    false
}

/// The signature of the function starting at `start`: that line through the
/// one carrying its opening brace (at most twenty lines, which covers every
/// multi-line signature plus `where` clause in this crate).
fn signature(lines: &[&str], start: usize) -> String {
    let mut out = String::new();
    for line in lines.iter().skip(start).take(20) {
        out.push_str(line);
        out.push(' ');
        if line.contains('{') {
            break;
        }
    }
    out
}

fn is_generic_signature(signature: &str) -> bool {
    signature.contains("T: Scalar")
        || signature.contains("<T>")
        || signature.contains("<T:")
        || signature.contains("J: Scalar")
}

/// Does this line start an `impl` block header?
fn is_impl_start(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed.starts_with("impl ") || trimmed.starts_with("impl<")
}

/// Does the enclosing `impl` header carry a scalar type parameter?
///
/// A method inside `impl<T: Scalar> Foo<T>` has NO generic marker on its own
/// `fn` line, so consulting the function signature alone skips it — and a
/// skipped site is missing from BOTH sides of the `total == expected`
/// assertion, which would let the audit report clean for a blind spot
///. Matching a bare `<T` is deliberately loose:
/// attributing a plain `f64` helper that merely follows a generic `impl` to
/// that `impl` OVER-counts, which is the audit's intended bias.
fn is_generic_impl_header(header: &str) -> bool {
    is_generic_signature(header) || header.contains("<T")
}

/// Is the function starting at `fn_start` actually INSIDE the `impl` block
/// whose header starts at `impl_start`?
///
/// Without this the upward walk runs past the end of the block: in
/// `jet/seed.rs` the nearest `impl` above the `#[cfg(test)] mod tests`
/// assertions is `impl<J: Scalar> SeededPositions<J>`, which would attribute
/// seven test-only `.abs()` / `.value()` calls to a genericized body and evict
/// the file from [`CLEAN_FILES`] for no reason.
///
/// The crate is rustfmt-formatted, so a top-level item's closing brace is
/// exactly `}` in column 0; a method's own closing brace is indented. Stopping
/// the walk at the first column-0 `}` therefore separates a method of the
/// `impl` from anything that merely follows the block, without needing a brace
/// counter that string literals like `"{D} directions"` could unbalance.
fn inside_block(lines: &[&str], impl_start: usize, fn_start: usize) -> bool {
    lines[impl_start..fn_start]
        .iter()
        .all(|line| line.trim_end() != "}")
}

/// Whitespace-normalized source line.
fn normalize(line: &str) -> String {
    line.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// One detected call site.
#[derive(Clone, Debug)]
struct Site {
    line: usize,
    token: &'static str,
    code: String,
}

fn scan(source: &str) -> Vec<Site> {
    let lines: Vec<&str> = source.split('\n').collect();
    let fn_starts: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| is_fn_start(strip_comment(line)))
        .map(|(i, _)| i)
        .collect();
    let impl_starts: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| is_impl_start(strip_comment(line)))
        .map(|(i, _)| i)
        .collect();
    let mut sites = Vec::new();
    for (i, raw) in lines.iter().enumerate() {
        let stripped = strip_comment(raw);
        if stripped.is_empty() {
            continue;
        }
        if !TOKENS.iter().any(|token| stripped.contains(token)) {
            continue;
        }
        let Some(&start) = fn_starts.iter().rev().find(|&&k| k <= i) else {
            continue;
        };
        // The function's own signature, OR — for a method of an
        // `impl<T: Scalar> …` block, whose `fn` line carries no marker at all —
        // the enclosing `impl` header. See the module header: skipping such a
        // method would hide the site from both sides of the count assertion.
        let generic = is_generic_signature(&signature(&lines, start))
            || impl_starts
                .iter()
                .rev()
                .find(|&&k| k <= start)
                .is_some_and(|&k| {
                    inside_block(&lines, k, start) && is_generic_impl_header(&signature(&lines, k))
                });
        if !generic {
            continue;
        }
        let code = normalize(stripped);
        for token in TOKENS {
            for _ in 0..stripped.matches(token).count() {
                sites.push(Site {
                    line: i + 1,
                    token,
                    code: code.clone(),
                });
            }
        }
    }
    sites
}

// ---------------------------------------------------------------------------
// The audit
// ---------------------------------------------------------------------------

#[test]
fn kink_call_sites_match_the_allow_list() {
    assert!(
        !ALLOW_LIST.is_empty(),
        "the kink allow-list is empty: the audit would pass vacuously"
    );

    // (file, token, code) -> observed count, and the lines it was seen on.
    let mut observed: BTreeMap<(&str, &str, String), (usize, Vec<usize>)> = BTreeMap::new();
    let mut per_file: BTreeMap<&str, usize> = BTreeMap::new();
    for (file, source) in SOURCES {
        let sites = scan(source);
        per_file.insert(file, sites.len());
        for site in sites {
            let entry = observed
                .entry((file, site.token, site.code.clone()))
                .or_insert((0, Vec::new()));
            entry.0 += 1;
            if !entry.1.contains(&site.line) {
                entry.1.push(site.line);
            }
        }
    }

    // 1. Every observed site must be allow-listed.
    let mut unknown = Vec::new();
    for ((file, token, code), (count, lines)) in &observed {
        let allowed: usize = ALLOW_LIST
            .iter()
            .filter(|a| a.file == *file && a.token == *token && a.code == code.as_str())
            .map(|a| a.count)
            .sum();
        if allowed != *count {
            for line in lines {
                unknown.push(format!(
                    "{file}:{line}: `{token}` in `{code}` — allow-list says {allowed}, source has \
                     {count}"
                ));
            }
        }
    }
    assert!(
        unknown.is_empty(),
        "un-allow-listed (or miscounted) kink call sites inside genericized bodies.\n\
         Add an entry to `ALLOW_LIST` in src/jet/kink_audit.rs with the REASON \
         (\"numerical guard, zero derivative\" / \"model kink, C⁰ or C¹\" / \"not a kink\"), or remove \
         the call site:\n{}",
        unknown.join("\n")
    );

    // 2. Every allow-listed site must still exist (non-vacuity: the table
    //    cannot turn into a check that always passes).
    let mut stale = Vec::new();
    for entry in ALLOW_LIST {
        assert!(
            !entry.reason.trim().is_empty(),
            "allow-list entry {}/{} carries no reason",
            entry.file,
            entry.code
        );
        assert!(
            SOURCES.iter().any(|(file, _)| *file == entry.file),
            "allow-list entry names {}, which the audit does not scan",
            entry.file
        );
        let key = (entry.file, entry.token, entry.code.to_string());
        match observed.get(&key) {
            Some((count, _)) if *count >= entry.count => {}
            Some((count, _)) => stale.push(format!(
                "{}: `{}` in `{}` — allow-list expects {}, source has {count}",
                entry.file, entry.token, entry.code, entry.count
            )),
            None => stale.push(format!(
                "{}: `{}` in `{}` — allow-listed but NOT PRESENT any more",
                entry.file, entry.token, entry.code
            )),
        }
    }
    assert!(
        stale.is_empty(),
        "stale kink allow-list entries (the site moved, changed or was deleted):\n{}",
        stale.join("\n")
    );

    // 3. The files claimed clean must really be clean.
    for file in CLEAN_FILES {
        let count = per_file
            .get(file)
            .copied()
            .unwrap_or_else(|| panic!("{file} is listed clean but is not scanned"));
        assert_eq!(
            count, 0,
            "{file} is listed in CLEAN_FILES but the audit found {count} call site(s); \
             allow-list them (with a reason) and drop the file from CLEAN_FILES"
        );
    }

    // 4. Non-vacuity of the scan itself: the audited files must actually
    //    contain genericized bodies, or a broken scanner would report a clean
    //    bill of health for a crate full of kinks.
    let total: usize = per_file.values().sum();
    let expected: usize = ALLOW_LIST.iter().map(|a| a.count).sum();
    assert_eq!(
        total, expected,
        "the audit found {total} call sites but the allow-list documents {expected}"
    );
    assert!(
        total >= 20,
        "only {total} call sites were found across {} modules — the scanner is probably not \
         recognising the generic signatures any more",
        SOURCES.len()
    );

    for (file, count) in &per_file {
        println!("KINK[{file}] {count} audited call site(s)");
    }
    println!(
        "KINK total {total} call sites, {} allow-list entries, {} modules scanned \
         ({} of them clean)",
        ALLOW_LIST.len(),
        SOURCES.len(),
        CLEAN_FILES.len()
    );
}

/// Every non-test crate file that genericizes over [`Scalar`](super::Scalar)
/// must actually be scanned.
///
/// Nothing kept [`SOURCES`] in sync as the first Jet slice–the generic overlap value path genericized new modules (audit
/// batch 12): a stage could add a `T: Scalar` body carrying a fresh guard and
/// the audit would simply never look at it — silently, because an unscanned
/// file contributes to neither side of the `total == expected` assertion. This
/// walks `src/` and fails if such a file is missing from [`SOURCES`].
///
/// The `#[cfg(test)]` modules of `src/jet/` — the verification slices, the
/// nested-dual cross engine, this audit's own fixtures — are exempt: they are
/// test scaffolding, and their `.abs()` / `.value()` calls are assertions, not
/// model guards. The exemption is DERIVED from `src/jet/mod.rs` rather than
/// hard-coded, so promoting a slice to production automatically pulls it into
/// the audit instead of quietly leaving it out.
#[test]
fn every_genericized_module_is_scanned() {
    fn rust_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("read src/") {
            let path = entry.expect("directory entry").path();
            if path.is_dir() {
                rust_files(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push(path);
            }
        }
    }

    // `#[cfg(test)] mod NAME;` in src/jet/mod.rs => src/jet/NAME.rs is test-only.
    let jet_mod = std::fs::read_to_string("src/jet/mod.rs").expect("src/jet/mod.rs");
    let lines: Vec<&str> = jet_mod.lines().collect();
    let mut test_only: Vec<String> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if line.trim() != "#[cfg(test)]" {
            continue;
        }
        let Some(next) = lines.get(i + 1) else {
            continue;
        };
        if let Some(name) = next
            .trim()
            .strip_prefix("mod ")
            .and_then(|rest| rest.strip_suffix(';'))
        {
            test_only.push(format!("jet/{name}.rs"));
        }
    }
    assert!(
        !test_only.is_empty(),
        "no `#[cfg(test)] mod …;` found in src/jet/mod.rs — the exemption rule stopped working \
         and this test would demand that every verification slice be audited"
    );

    let mut files = Vec::new();
    rust_files(std::path::Path::new("src"), &mut files);
    assert!(
        files.len() > 50,
        "only {} source files found — is the test running from the crate root?",
        files.len()
    );

    let mut missing = Vec::new();
    let mut scanned = 0usize;
    for path in &files {
        let label = path
            .strip_prefix("src")
            .expect("under src/")
            .to_string_lossy()
            .replace('\\', "/");
        let source = std::fs::read_to_string(path).expect("read source");
        if !(source.contains("T: Scalar") || source.contains("J: Scalar")) {
            continue;
        }
        if test_only.contains(&label) {
            continue;
        }
        if SOURCES.iter().any(|(file, _)| *file == label) {
            scanned += 1;
            continue;
        }
        missing.push(label);
    }
    assert!(
        missing.is_empty(),
        "these files carry a `Scalar` bound outside `#[cfg(test)]` but are NOT in `SOURCES` of \
         src/jet/kink_audit.rs, so their guards are never audited — add them (and a \
         `CLEAN_FILES` entry if they legitimately have none):\n{}",
        missing.join("\n")
    );
    assert_eq!(
        scanned,
        SOURCES.len(),
        "`SOURCES` lists {} files but only {scanned} of them still carry a `Scalar` bound — \
         drop the stale entries",
        SOURCES.len()
    );
    println!(
        "KINK sync: {scanned} genericized modules scanned, {} test-only slices exempt",
        test_only.len()
    );
}

/// The scanner itself, on a fixture with a known answer: a generic body whose
/// guards must be found, a plain `f64` body whose identical guards must NOT be,
/// and a comment line that must be ignored.
#[test]
fn scanner_finds_generic_bodies_only() {
    let source = "\
fn plain(x: f64) -> f64 {
    if x.abs() < 1.0 { 0.0 } else { x.max_f64(1.0) }
}

/// Doc comment mentioning .abs() and .value() which must be ignored.
pub fn generic<T: Scalar>(x: T) -> T
where
    f64: LhsOps<T>,
{
    // A line comment mentioning .min_f64( too.
    if x.value() > 0.0 {
        x.abs()          // a trailing comment with .max_f64( in it
    } else {
        x.min_f64(1.0)
    }
}
";
    let sites = scan(source);
    let tokens: Vec<&str> = sites.iter().map(|s| s.token).collect();
    assert_eq!(
        tokens,
        vec![".value()", ".abs()", ".min_f64("],
        "scanner picked up {sites:?}"
    );
    assert!(
        sites.iter().all(|s| s.line >= 11),
        "the plain f64 body and the comments must not contribute: {sites:?}"
    );
}

/// The `impl` blind spot: a method of an
/// `impl<T: Scalar> …` block carries NO generic marker on its own `fn` line.
/// Before the fix the scanner skipped it — and because a skipped site is
/// absent from both sides of `assert_eq!(total, expected)`, the audit reported
/// clean. This fixture pins that such a method IS scanned, while an identical
/// method of a non-generic `impl` is still ignored.
#[test]
fn scanner_sees_methods_of_generic_impl_blocks() {
    let source = "\
struct Plain;

impl Plain {
    fn guarded(&self, x: f64) -> f64 {
        x.max_f64(2.0)
    }
}

impl<T: Scalar> Wrapper<T>
where
    f64: LhsOps<T>,
{
    fn guarded(&self, x: T) -> T {
        if x.value() > 0.0 { x.abs() } else { x }
    }
}

impl<T: Scalar> Other<T> {
    fn floored(&self, x: T) -> T {
        x.min_f64(1.0)
    }
}

fn after_the_block(x: f64) -> f64 {
    x.max_f64(3.0)
}
";
    let sites = scan(source);
    let tokens: Vec<&str> = sites.iter().map(|s| s.token).collect();
    // Both tokens of line 14 are emitted in `TOKENS` order (`.abs()` before
    // `.value()`), unlike the multi-line fixture above.
    assert_eq!(
        tokens,
        vec![".abs()", ".value()", ".min_f64("],
        "the generic-impl methods must be scanned and the plain one skipped: {sites:?}"
    );
    assert!(
        sites.iter().all(|s| s.line >= 14),
        "the non-generic `impl Plain` method must not contribute: {sites:?}"
    );
    assert!(
        sites.iter().all(|s| s.line <= 20),
        "a free function AFTER a generic impl block is outside it and must not \
         contribute: {sites:?}"
    );
}
