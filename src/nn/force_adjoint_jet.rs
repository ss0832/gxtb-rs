// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §11 (the analytic force-loss adjoint) for the BASIS-AFFECTING and INTEGRAL-OPERATOR classes: the
//! analytic `∂²E/∂Δp∂R` of `qvszp_exponent_scale`, `cn_covalent_radius`,
//! `eeqbc_chi` and `acp_projector_exponent`.
//!
//! # The form, and where each of its three terms comes from
//!
//! With `Δp` as the Hellmann–Feynman index (design §5, theory §1.1) the mixed
//! second derivative of the converged energy is
//!
//! ```text
//! ∂²E/∂x∂R_a = ∂²L/∂x∂R_a|_{P,W} + Tr(P^{(R_a)} F^{(x)}_frozen) − Tr(W^{(R_a)} S^{(x)})
//! ```
//!
//! over the frozen Lagrangian `L[P, W; λ] = E[P; λ] − Tr[W (S(λ) − 1)]`
//! ([`crate::response::strain_frozen`], whose `overlap.pulay` sector IS the
//! constraint leg). Unlike the mechanism-A route of
//! [`mod@super::force_adjoint`] the third term cannot be assumed away here, and
//! which of these classes actually needs it is MEASURED rather than inferred
//! from the mechanism tag:
//!
//! "basis-affecting" is the mechanism tag, but the object the Pulay leg needs
//! is `S^{(x)}` of the q-vSZP METRIC basis specifically, and MEASURED on water
//! (`which_classes_move_the_metric_is_measured_not_assumed`) exactly ONE of the
//! four moves it:
//!
//! ```text
//! qvszp_exponent_scale     |S^(Δp)|max = 0            (the H0-basis exponents)
//! cn_covalent_radius       |S^(Δp)|max = 0            (CN^{H0}; the basis CN reads qvszp_cov_radius)
//! eeqbc_chi                |S^(Δp)|max = 2.565e-2     (q_EEQ → q_eff → the contraction coefficients)
//! acp_projector_exponent   |S^(Δp)|max = 0            (the ACP projector exponents)
//! ```
//!
//! Those zeros are STRUCTURAL — the metric basis does not read those tables at
//! all — not small numbers. The leg is nevertheless assembled and contracted
//! for all four: a future row that started moving the metric would otherwise
//! get a silently missing term, and the measurement above is what would catch
//! the change.
//!
//! The first two terms arrive TOGETHER, from one evaluation of the frozen
//! functional on a MIXED Route-A seed (design §1.4(b); the seed admits a
//! `Direction::Param` leg next to a `Direction::Cartesian` one since an earlier change,
//! and the builder's own gate 4 measures its mixed `∂²q/∂R∂χ` and `S̃` blocks)
//! over a JET-VALUED density `P(s) = P + s₀ P^{(R_a)}` — the density-Jet
//! functional's documented identity `(1_a, 1_s) ↦ Tr(X F^{(a)}_frozen)`, with
//! the geometry direction and the density direction placed on the SAME Jet
//! variable so that the `(1, 1)` coefficient is
//! `∂²L/∂x∂R_a|_{P,W} + Tr(P^{(R_a)} F^{(x)}_frozen)` exactly. Nothing here
//! writes a per-class derivative: the parameter leg of the seed and the
//! sectors of the functional ARE the derivative.
//!
//! The third term is assembled here, because the functional holds `W` fixed
//! (its own doc: "the constraint leg `−Tr[W S(t)]` does not read the density").
//! `S^{(x)}` is the parameter derivative of the PRODUCTION metric, materialized
//! from the same Jet element builder the functional's own `overlap` sector
//! calls ([`MatrixKind::RawOverlap`]; the `overlap_diagonal_shift` the
//! production metric adds is a constant and differentiates to zero).
//! `W^{(R_a)}` is `weighted_density_geometry_derivatives`.
//!
//! # `U^{(R)}`, not `U^{(x)}` — and the interchange identity
//!
//! The response legs are the `3N` geometry CPHF solves
//! ([`crate::response::geometry_density`]), shared with the mechanism-A route
//! and paid for once per molecule regardless of how many parameter slots are
//! trained. The alternative index assignment would need a `Δp`
//! [`Perturbation`](crate::response::perturbation) — `PerturbationId::NnShift`
//! exists but its `first_order` is still the analytic NN parameter adjoints refusal — so design §15(c)'s
//! interchange identity has no second route to be asserted against here, as in
//! [`mod@super::force_adjoint`]. What stands in its place is measured rather than
//! assumed: the energy-weighted density identity `W = ½ P F P` is CERTIFIED at
//! the converged point before its derivative is taken
//! (`weighted_density_geometry_derivatives`), and the charge-conservation
//! residual of `P^{(R)}` is reported by the caller.
//!
//! # Cost
//!
//! One `Jet<2, 2, 6>` Route-A seed and one frozen-functional evaluation per
//! (slot, coordinate), plus one `Jet<1, 1, 2>` metric materialization per slot
//! and the `3N` CPHF solves the caller already owns. A slot the basis does not
//! carry is skipped as an exact zero (`adjoint_jet::slot_is_seeded`).

use std::collections::BTreeMap;

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::jet::builder::{JetDirections, MaterializeMask, MatrixKind, materialize};
use crate::jet::seed::Direction;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::strain_frozen::FrozenContext;

use super::adjoint_jet::slot_is_seeded;
use super::bound::bounded_shift_derivative;
use super::registry::class;
use super::shifts::NnParameterShifts;

/// The classes this module differentiates twice — exactly the set
/// [`super::adjoint_jet`] differentiates once, because `∂²E/∂x∂R` is the
/// geometry derivative of `∂E/∂x` and a class without the first cannot have
/// the second.
pub const JET_FORCE_ADJOINT_CLASSES: &[&str] = crate::jet::seed::SEEDED_PARAM_CLASSES;

/// The per-coordinate geometry-response legs this module builds on top of
/// `dP/dR`, with the certification residual of the identity they rest on.
pub(crate) struct GeometryResponseLegs {
    /// `W^{(R_a)} = dW/dR_a`, one per coordinate.
    pub weighted: Vec<Matrix>,
    /// The production explicit Fock geometry derivatives `F_R,a` at fixed `P`
    /// — built here for `W^{(R_a)}` and kept so
    /// [`certify_fock_geometry`] can measure them against the frozen
    /// functional's own first-order Fock.
    pub fock: Vec<Matrix>,
    /// `max_μν |½(PFP)_μν − W_μν|` at the converged point (open shell:
    /// `|Σ_σ(P_σF_σP_σ) − W|`, with no ½ — see
    /// [`weighted_density_geometry_derivatives`]).
    pub weighted_residual: f64,
    /// The per-spin `(F_R^α, F_R^β)` on an OPEN-SHELL reference; `None` on a
    /// closed shell. `fock` above is their sum, which is the right object for
    /// nothing in particular — every open-shell consumer wants the pair, so
    /// the pair is what is carried.
    pub spin_fock: Option<Vec<(Matrix, Matrix)>>,
}

/// `W^{(R_a)} = dW/dR_a` for every coordinate, plus the measured residual of
/// the identity the construction rests on.
///
/// # `W = ½ P F P`, certified rather than assumed
///
/// For a closed-shell reference with INTEGER occupations, `P = 2 C_o C_oᵀ` and
/// `W = 2 C_o ε C_oᵀ` with `C_oᵀ S C_o = 1` and `C_oᵀ F C_o = ε`, so
/// `P F P = 4 C_o ε C_oᵀ = 2 W`. Differentiating THAT (a product of three
/// matrices whose derivatives are all production objects) is what gives
/// `W^{(R_a)}`:
///
/// ```text
/// W^{(a)} = ½ [ P^{(a)} F P + P (F_R,a + K[P^{(a)}]) P + P F P^{(a)} ]
/// ```
///
/// with `P^{(a)}` the relaxed density response the caller solved, `F_R,a` the
/// production explicit Fock geometry derivative at fixed `P`
/// ([`crate::hessian::fock_geometry`], the same columns the CPHF right-hand
/// side is built from) and `K` the production analytic CPHF kernel `∂F/∂P`, so
/// `F_R,a + K[P^{(a)}]` is the TOTAL `dF/dR_a`.
///
/// The identity fails for a SMEARED reference (`f ε f ≠ 2 f ε` once the
/// occupations are fractional), which is exactly the configuration that would
/// otherwise produce a plausible wrong Pulay response with every shape intact.
/// It is therefore MEASURED against the production energy-weighted density
/// before use and refused by name when it does not hold — the same discipline
/// [`mod@super::force_adjoint`]'s Mulliken certification applies to `dq/dR`.
pub(crate) fn weighted_density_geometry_derivatives(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: &mut GeneratedScfState,
    density_response: &[Matrix],
    spin_response: Option<&[(Matrix, Matrix)]>,
) -> Result<GeometryResponseLegs> {
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!(
            "the NN force adjoint's Pulay response needs {what}"
        ))
    };
    if state.electronic_state.alpha_density.is_some() {
        let spin_response = spin_response.ok_or_else(|| {
            missing(
                "the PER-SPIN density response on an open-shell reference: the total dP/dR is \
                 dP_alpha/dR + dP_beta/dR, and the spin sector depends on the difference, which \
                 the sum does not carry",
            )
        })?;
        return unrestricted_weighted_density_geometry_derivatives(
            calculator,
            molecule,
            options,
            state,
            spin_response,
        );
    }
    let density = state
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| missing("the converged density"))?;
    let fock = state
        .electronic_state
        .fock
        .clone()
        .ok_or_else(|| missing("the converged Fock matrix"))?;
    let weighted = crate::hessian::hessian_energy_weighted_density(&state.electronic_state)?
        .ok_or_else(|| missing("the energy-weighted density"))?;

    // Certification: `½ P F P` must BE the production `W`.
    let half_pfp = density.mul(&fock)?.mul(&density)?.scaled(0.5);
    let scale = weighted.max_abs().max(1.0);
    let mut residual = 0.0f64;
    for i in 0..weighted.nrows() {
        for j in 0..weighted.ncols() {
            residual = residual.max((half_pfp[(i, j)] - weighted[(i, j)]).abs());
        }
    }
    if residual > 1.0e-8 * scale {
        return Err(GxtbError::InvalidInput(format!(
            "the NN force adjoint's Pulay response rests on W = ½ P F P, which this state \
             violates by {residual:.6e} (scale {scale:.3e}). That identity holds for a \
             closed-shell reference with INTEGER occupations only; a Fermi-smeared or \
             open-shell reference needs its own dW/dR, and taking this one would produce a \
             −Tr(W^(R) S^(Δp)) leg that is wrong with every shape intact"
        )));
    }

    let ndof = 3 * molecule.len();
    if density_response.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "NN force adjoint: dP/dR columns".to_string(),
            expected: format!("{ndof} coordinates"),
            actual: format!("{} density responses", density_response.len()),
        });
    }
    let fock_geometry = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all(
        calculator, molecule, options, state, &density,
    )?;
    if fock_geometry.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "NN force adjoint: F_R columns".to_string(),
            expected: format!("{ndof} coordinates"),
            actual: format!("{} Fock geometry derivatives", fock_geometry.len()),
        });
    }

    let electronic = &state.electronic_state;
    let potential = &mut state.scc_potential;
    let mut out = Vec::with_capacity(ndof);
    for (coordinate, response) in density_response.iter().enumerate() {
        let mut fock_total = fock_geometry[coordinate].clone();
        fock_total.add_assign(&crate::hessian::cpscf::cpscf_analytic_kernel_apply(
            electronic, potential, options, response,
        )?)?;
        let mut w = response.mul(&fock)?.mul(&density)?;
        w.add_assign(&density.mul(&fock_total)?.mul(&density)?)?;
        w.add_assign(&density.mul(&fock)?.mul(response)?)?;
        out.push(w.scaled(0.5));
    }
    Ok(GeometryResponseLegs {
        weighted: out,
        fock: fock_geometry,
        weighted_residual: residual,
        spin_fock: None,
    })
}

/// The OPEN-SHELL `W^{(R)}` legs (the open-shell frozen-kernel engine).
///
/// # The identity, and why it is a different one
///
/// The restricted route rests on `W = ½ P F P`, which holds because
/// `P = 2 C_o C_oᵀ` carries the factor 2 of a doubly occupied orbital. Per
/// spin the occupations are 1, so `P_σ S P_σ = P_σ` and the identity is
/// `W_σ = P_σ F_σ P_σ` with NO ½, and the production energy-weighted density
/// is `W = W_α + W_β` (`hessian_energy_weighted_density` already returns the
/// sum). Differentiating gives
///
/// ```text
/// W^{(R)} = Σ_σ [ P_σ^{(R)} F_σ P_σ + P_σ F_σ^{(R)} P_σ + P_σ F_σ P_σ^{(R)} ]
/// ```
///
/// with `F_σ^{(R)} = F_{R,σ} + K_σ[P_α^{(R)}, P_β^{(R)}]` the TOTAL per-spin
/// `dF_σ/dR` — the coupled kernel, because a change in either spin density
/// moves both spin Focks.
///
/// As in the restricted case the identity is MEASURED at the converged point
/// and refused rather than assumed, so a smeared open-shell reference (where
/// it fails for the same reason it fails restricted) cannot ship a plausible
/// wrong Pulay leg.
///
/// # Errors
/// A missing spin density, Fock or derivative buffer; a kernel failure; a
/// violated identity.
fn unrestricted_weighted_density_geometry_derivatives(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: &mut GeneratedScfState,
    spin_response: &[(Matrix, Matrix)],
) -> Result<GeometryResponseLegs> {
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!(
            "the open-shell NN force adjoint's Pulay response needs {what}"
        ))
    };
    let ndof = 3 * molecule.len();
    if spin_response.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "open-shell NN force adjoint: dP_sigma/dR columns".to_string(),
            expected: format!("{ndof} coordinates"),
            actual: format!("{} per-spin density responses", spin_response.len()),
        });
    }
    let (p_alpha, p_beta, f_alpha, f_beta) = {
        let e = &state.electronic_state;
        (
            e.alpha_density
                .clone()
                .ok_or_else(|| missing("the converged alpha density"))?,
            e.beta_density
                .clone()
                .ok_or_else(|| missing("the converged beta density"))?,
            e.alpha_fock
                .clone()
                .ok_or_else(|| missing("the converged alpha Fock"))?,
            e.beta_fock
                .clone()
                .ok_or_else(|| missing("the converged beta Fock"))?,
        )
    };
    let weighted = crate::hessian::hessian_energy_weighted_density(&state.electronic_state)?
        .ok_or_else(|| missing("the energy-weighted density"))?;

    // Certification: `Σ_σ P_σ F_σ P_σ` must BE the production `W`.
    let mut pfp = p_alpha.mul(&f_alpha)?.mul(&p_alpha)?;
    pfp.add_assign(&p_beta.mul(&f_beta)?.mul(&p_beta)?)?;
    let scale = weighted.max_abs().max(1.0);
    let mut residual = 0.0f64;
    for i in 0..weighted.nrows() {
        for j in 0..weighted.ncols() {
            residual = residual.max((pfp[(i, j)] - weighted[(i, j)]).abs());
        }
    }
    if residual > 1.0e-8 * scale {
        return Err(GxtbError::InvalidInput(format!(
            "the open-shell NN force adjoint's Pulay response rests on W = Σ_σ P_σ F_σ P_σ, \
             which this state violates by {residual:.6e} (scale {scale:.3e}). That identity \
             holds for INTEGER spin occupations only; a Fermi-smeared reference needs its own \
             dW/dR, and taking this one would produce a −Tr(W^(R) S^(Δp)) leg that is wrong \
             with every shape intact"
        )));
    }

    let spin_fock: Vec<(Matrix, Matrix)> = (0..ndof)
        .map(|coordinate| {
            crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives(
                calculator, molecule, options, state, &p_alpha, &p_beta, coordinate,
            )
        })
        .collect::<Result<_>>()?;

    let electronic = &state.electronic_state;
    let potential = &mut state.scc_potential;
    let mut weighted_out = Vec::with_capacity(ndof);
    let mut total_fock = Vec::with_capacity(ndof);
    for (coordinate, (dp_alpha, dp_beta)) in spin_response.iter().enumerate() {
        let (k_alpha, k_beta) = crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
            electronic, potential, options, &p_alpha, &p_beta, dp_alpha, dp_beta,
        )?;
        let mut fa = spin_fock[coordinate].0.clone();
        fa.add_assign(&k_alpha)?;
        let mut fb = spin_fock[coordinate].1.clone();
        fb.add_assign(&k_beta)?;
        let mut w = dp_alpha.mul(&f_alpha)?.mul(&p_alpha)?;
        w.add_assign(&p_alpha.mul(&fa)?.mul(&p_alpha)?)?;
        w.add_assign(&p_alpha.mul(&f_alpha)?.mul(dp_alpha)?)?;
        w.add_assign(&dp_beta.mul(&f_beta)?.mul(&p_beta)?)?;
        w.add_assign(&p_beta.mul(&fb)?.mul(&p_beta)?)?;
        w.add_assign(&p_beta.mul(&f_beta)?.mul(dp_beta)?)?;
        weighted_out.push(w);
        let mut sum = spin_fock[coordinate].0.clone();
        sum.add_assign(&spin_fock[coordinate].1)?;
        total_fock.push(sum);
    }
    Ok(GeometryResponseLegs {
        weighted: weighted_out,
        fock: total_fock,
        weighted_residual: residual,
        spin_fock: Some(spin_fock),
    })
}

/// `max_a |Tr(X_a F_R,a) − ∂²L/∂R_a∂P[X_a]| / |…|`: the production explicit
/// Fock geometry derivative measured against the frozen functional's OWN
/// first-order Fock, on the density response as the probe.
///
/// # Why this is certified and not assumed
///
/// Both objects are `∂F/∂R_a|_P` and the whole route rests on the agreement:
/// `P^{(R)}` is solved from a CPHF right-hand side built out of `F_R`, so a
/// `F_R` taken at a DIFFERENT parameter point than the density contaminates
/// every column of `∂²E/∂Δp∂R` — by a few parts in a thousand, with every
/// shape, sign and order of magnitude intact, which no gate on the assembled
/// table would separate from a missing leg.
///
/// The frozen functional's `(1_R, 1_dens)` coefficient is
/// `Tr(X F^{(R)}_frozen)` (its own documented identity, the one
/// `response::kernel_jet` reads for `F^{(a)}_P[X]`), and it is built from the
/// SHIFTED parameter view by construction, so the two agree to round-off
/// exactly when the production builder is shift-aware.
///
/// MEASURED on distorted water at `Δp ≠ 0`: `3e-16` relative with
/// no shifts, with mechanism-A shifts, with `qvszp_exponent_scale` shifts and
/// with `acp_projector_exponent` shifts; `6.9e-4` with `cn_covalent_radius`
/// shifts and `5.4e-6` with `eeqbc_chi` shifts — the unshifted parameter views
/// of `src/hessian/fock_geometry.rs` (lines 598, 1765, 2268, 2271, 2292, 2298,
/// 2547 use `parameters.gxtb()` / `gxtb_erf_coordination_numbers` /
/// `eeqbc2025_basis_charge_derivatives_analytic`, none of which takes a shift
/// view).
pub(crate) fn certify_fock_geometry(
    context: &FrozenContext<'_>,
    fock_geometry: &[Matrix],
    density_response: &[Matrix],
    nat: usize,
    spin: Option<(&[(Matrix, Matrix)], &[(Matrix, Matrix)])>,
) -> Result<f64> {
    let ndof = 3 * nat;
    let seed = context.seed();
    let mut worst = 0.0f64;
    // The first and last coordinates: the defect this catches is a PARAMETER
    // VIEW, not a coordinate, so it shows on any column; two are taken so a
    // per-atom mistake cannot hide in the one that was not looked at.
    for coordinate in [0usize, ndof.saturating_sub(1)] {
        let mut pattern = vec![[0.0f64; 3]; nat];
        pattern[coordinate / 3][coordinate % 3] = 1.0;
        let dirs = JetDirections::new(
            vec![
                Direction::Cartesian(pattern),
                Direction::Cartesian(vec![[0.0; 3]; nat]),
            ],
            2,
        )?;
        let geometry = seed.seed_route_a::<2, 2, 6>(&dirs)?;
        // On an OPEN shell the probe is the per-spin pair and the production
        // side is `Σ_σ Tr(F_R^σ X_σ)`. Contracting the spin-summed `F_R` with
        // the spin-summed density would compare a different pair of objects
        // and quietly pass.
        let (frozen, production) = match spin {
            Some((spin_fock, spin_response)) => {
                let (x_alpha, x_beta) = &spin_response[coordinate];
                let (alpha, beta) =
                    context.spin_density_jets::<2, 2, 6>(&[(1, x_alpha, x_beta)])?;
                let frozen = context.on_seed_with_spin_densities(&geometry, &alpha, &beta)?;
                let (fr_alpha, fr_beta) = &spin_fock[coordinate];
                let production =
                    fr_alpha.trace_product(x_alpha)? + fr_beta.trace_product(x_beta)?;
                (frozen, production)
            }
            None => {
                let probe = &density_response[coordinate];
                let density = context.density_jet::<2, 2, 6>(&[(1, probe)])?;
                let frozen = context.on_seed_with_density(&geometry, &density)?;
                let production = fock_geometry[coordinate].trace_product(probe)?;
                (frozen, production)
            }
        };
        let jet = frozen.total.derivative(&[1, 1]).ok_or_else(|| {
            GxtbError::InvalidInput(
                "the frozen functional returned no (R, density) coefficient".to_string(),
            )
        })?;
        worst = worst.max((jet - production).abs() / jet.abs().max(1.0e-300));
    }
    Ok(worst)
}

/// `∂²E/∂x_slot ∂R_c` for the requested mechanism-B/C classes.
///
/// `context` must be the frozen functional of the SAME converged state the
/// responses were solved around; the caller owns that pairing.
pub(crate) fn jet_force_adjoint_tables(
    context: &FrozenContext<'_>,
    shifts: &NnParameterShifts,
    density_response: &[Matrix],
    weighted_response: &[Matrix],
    spin_response: Option<&[(Matrix, Matrix)]>,
    classes: &[&'static str],
    nat: usize,
) -> Result<BTreeMap<&'static str, Vec<Vec<f64>>>> {
    let ndof = 3 * nat;
    if density_response.len() != ndof || weighted_response.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "NN Jet force adjoint: response columns".to_string(),
            expected: format!("{ndof} coordinates"),
            actual: format!(
                "{} density and {} energy-weighted responses",
                density_response.len(),
                weighted_response.len()
            ),
        });
    }
    if !context.is_molecular() {
        return Err(GxtbError::InvalidInput(
            "the Jet NN force adjoint gathered a periodic frozen context for a molecule"
                .to_string(),
        ));
    }
    let seed = context.seed();
    let shells = seed.shells();
    let mut tables = BTreeMap::new();
    for id in classes {
        let entry = class(id)?;
        // The question is SEEDABILITY, not mechanism: the analytic force-loss adjoint placed five
        // mechanism-A classes (the H0 level pair, the shell hardness and the
        // two repulsion scales) into the Route-A seed, and the mixed
        // `(R, Δp)` Jet differentiates them exactly like a basis-affecting
        // class. The list is the seed's own, so a class cannot be routed here
        // that the seed would refuse.
        if !crate::jet::seed::SEEDED_PARAM_CLASSES.contains(&entry.id) {
            return Err(GxtbError::InvalidInput(format!(
                "NN parameter class '{}' has no Route-A parameter seed, so the Jet force \
                 adjoint has no leg to differentiate (crate::jet::seed::SEEDED_PARAM_CLASSES)",
                entry.id
            )));
        }
        // A shift table without this class carries no slots, so the class's
        // table is empty rather than absent — the caller indexes by class and
        // an absent key would look like a routing failure.
        let values: &[f64] = shifts.raw(entry.id).unwrap_or(&[]);
        let mut table = vec![vec![0.0; ndof]; values.len()];
        for (slot, &x) in values.iter().enumerate() {
            if !slot_is_seeded(seed, shells, entry, slot, nat) {
                continue;
            }
            let param = Direction::Param {
                class: entry.id,
                index: slot,
            };
            // `S^{(x)}`: the parameter derivative of the production metric.
            // The `overlap_diagonal_shift` the production metric adds is a
            // constant, so the raw fold's derivative IS the metric's.
            let metric_dirs = JetDirections::new(vec![param.clone()], 1)?;
            let metric_seed = seed.seed_route_a::<1, 1, 2>(&metric_dirs)?;
            let metric_builder = seed.builder(&metric_seed, MatrixKind::RawOverlap)?;
            let metric_set =
                materialize(&metric_builder, &MaterializeMask::<1>::exactly(vec![[1]])?)?;
            let metric_derivative = metric_set.derivative(&[1]).ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the Jet metric builder returned no first-order S^(Δp)".to_string(),
                )
            })?;
            // `dp/dx`: the bounded parameterization's chain, identical to
            // Analytic NN parameter adjoints's, because the seed carries the log direction for a
            // multiplicative class and the parameter itself for an additive
            // one and neither depends on the geometry.
            let chain = bounded_shift_derivative(x, entry.bound);
            if chain == 0.0 {
                continue;
            }
            for coordinate in 0..ndof {
                let mut pattern = vec![[0.0f64; 3]; nat];
                pattern[coordinate / 3][coordinate % 3] = 1.0;
                let dirs =
                    JetDirections::new(vec![Direction::Cartesian(pattern), param.clone()], 2)?;
                let geometry = seed.seed_route_a::<2, 2, 6>(&dirs)?;
                // Open shell: the frozen functional is driven by the
                // per-spin density Jets, because the spin sector reads the
                // pair and a total-density direction does not say how it
                // splits between the spins.
                let frozen = match spin_response {
                    Some(spin) => {
                        let (x_alpha, x_beta) = &spin[coordinate];
                        let (alpha, beta) =
                            context.spin_density_jets::<2, 2, 6>(&[(0, x_alpha, x_beta)])?;
                        context.on_seed_with_spin_densities(&geometry, &alpha, &beta)?
                    }
                    None => {
                        let density = context
                            .density_jet::<2, 2, 6>(&[(0, &density_response[coordinate])])?;
                        context.on_seed_with_density(&geometry, &density)?
                    }
                };
                let mixed = frozen.total.derivative(&[1, 1]).ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "the frozen functional returned no mixed (R, Δp) coefficient".to_string(),
                    )
                })?;
                // `−Tr(W^{(R_c)} S^{(x)})`: the leg the functional cannot
                // carry, because it holds `W` fixed. Both matrices are
                // symmetric, so the element-wise contraction IS the trace.
                let pulay = -weighted_response[coordinate].trace_product(metric_derivative)?;
                table[slot][coordinate] = (mixed + pulay) * chain;
            }
        }
        tables.insert(entry.id, table);
    }
    Ok(tables)
}

#[cfg(test)]
mod tests;
