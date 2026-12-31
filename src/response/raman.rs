// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Fully-analytic Raman derivatives `dα_αβ/dR_κγ` — the 2n+1 assembly (design §5,
//! §13 row "Raman dα/dR"; theory §1.1), the B-class ledger item that
//! `vibrational.rs` used to fill by geometry differences of the analytic
//! polarizability.
//!
//! # The route: `R` is the Hellmann–Feynman index (9 solves, no `U^R`)
//!
//! `α_αβ = −∂²E/∂F_α∂F_β`, so `dα_αβ/dR = −E^{(F_αF_βR)}`. With the pair
//! `(a, b) = (F_α, F_β)` and `c = R_κγ` the Hellmann–Feynman index of theory
//! §1.1,
//!
//! ```text
//!   E^{(F_αF_βR)} = Tr(F^{(F_αR)}_frozen P^{F_β}) + Tr(F^{(F_βR)}_frozen P^{F_α})
//!                 + Tr(P^{F_α} F^{(R)}_P[P^{F_β}])
//!                 + Tr(F^{(R)}_frozen P^{(F_αF_β)}) − Tr(S^{(R)} W^{(F_αF_β)}),
//! ```
//!
//! every other term of the general form being a PROVEN zero for this tuple
//! (`E^{(FFR)}_frozen = 0`, `S^{(FR)} = S^{(FF)} = 0`, `F^{(FF)}_frozen = 0`,
//! `F^{(F)}_P = 0`: the field is linear at fixed `P` with a `P`-independent
//! operator and moves no metric — asserted through the perturbation
//! surface, [`ThirdOrderFrozenRef::validate`]). The response side is the second-order response
//! field machinery verbatim: three `U^F` and six `U^{(FF)}` on the unified response solver
//! solver, i.e. `3 + 6 = 9` solves for ANY atom count
//! ([`RAMAN_DALPHA_DR`]`.solve_count`). The `3N` nuclear coordinates enter
//! only through FROZEN contractions:
//!
//! - `F^{(R)}_frozen = F_R` (the analytic Hessian's `dF/dR|_P` columns) and
//!   `S^{(R)} = dS/dR`, contracted with the FULL second-order `P^{(FF)}` and
//!   `W^{(FF)}` ([`crate::response::assembly_2np1`]);
//! - `F^{(F_γR)}_frozen = ∂h^{F_γ}/∂R|_P` — the geometry derivative of the
//!   field coupling operator at fixed density
//!   (`field_geometry_frozen_fock`): the Mulliken map of the shell
//!   potential `−F·R_A` differentiated in BOTH its explicit `δ_{Aκ}` term
//!   and its `∂S/∂R` map, plus the AES atomic-dipole channel's moment-block
//!   derivatives. Both are the production `charge.efield` /
//!   `external_field` columns of the `F_R` builder evaluated at the unit
//!   field (the field enters them LINEARLY, so the unit-field column IS the
//!   mixed derivative; the density stays the zero-field one);
//! - `⟨P^{F_α}, F^{(R)}_P[P^{F_β}]⟩ = ½·B_R(P^{F_α}, P^{F_β})` from the
//!   native kernel-geometry bilinear
//!   (`response::kernel_geometry::coupling_geometry_bilinear`).
//!
//! The assignment is REPORTED, not implicit:
//! [`RamanDerivatives::observable`] carries the catalogue row and its
//! [`crate::response::HfIndexPolicy`], and `solve_count` is asserted against
//! `observable.solve_count(n_atoms)`.
//!
//! # The second assignment (design §15(c))
//!
//! `the_two_index_assignments_agree` builds `dα/dR` a second, independent
//! way — the SYMMETRIC `2n+1` form with all three legs solved (`3N` `U^R`
//! plus the three `U^F`, no `U^{(FF)}` anywhere) — and asserts it equals the
//! production tensor. The STRICT interchange (moving the Hellmann–Feynman
//! index to `F_β`, which needs the mixed pair `U^{(RF)}`) is reachable since
//! the frozen-kernel Jet (`crate::response::kernel_jet`) delivers
//! `F^{(R)}_P[P^F]`: `frozen_pair_objects` answers an `(R, F)` pair with the
//! mixed table, the proven `S^{(RF)} = None`, the Jet partner and the proven
//! `F^{(F)}_P[P^R] = 0`, and the test
//! `the_strict_interchange_with_the_hf_index_on_a_field_slot_agrees`
//! evaluates `E^{(RFF)}` with `F_β` unsolved against production
//! (`3 + 3N + 9N` solves on water). Production keeps the 9-solve HF-index-`R`
//! form; the strict form is a gate.
//!
//! # Scope (typed refusals, the FD route stays for the rest)
//!
//! Molecular, no NN shifts. ALPB, CPCM and self-consistent CPCM-X solvation
//! enter through the `F_R` column and the kernel-geometry channel of the
//! closed shell, and through the frozen-kernel engine of the open shell
//! ([`analytic_raman_tensor_unrestricted`]: the symmetric `2n+1` form on the
//! per-spin legs, `3N + 3` solves, [`RAMAN_DALPHA_DR_SYMMETRIC`]). Post-SCF
//! CPCM-X adds the geometry derivative of its restoring polarizability for
//! closed shells at integer occupation. `vibrational.rs` routes Raman here
//! when [`analytic_raman_applies`] agrees and prints why it falls back
//! otherwise, exactly as the analytic APT does for IR.
//!
//! # Convergence policy (design §2.2)
//!
//! Every solve's `WARNING [cpscf]` line is carried in
//! [`RamanDerivatives::warnings`] with `converged`. By default the `2n+1`
//! assembly REFUSES to build from an unconverged response;
//! [`RamanOptions::assembly`]`.allow_unconverged` continues and returns the
//! tensor flagged `converged = false`.
//! For molecular vibrational intensities from dipole and polarizability
//! derivatives, see Porezag and Pederson,
//! [Phys. Rev. B 54, 7830 (1996)](https://doi.org/10.1103/PhysRevB.54.7830).

mod thermal;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::fock_geometry::{
    analytic_fock_geometry_derivatives_for, analytic_fock_geometry_terms,
    build_fock_geometry_shared,
};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::assembly_2np1::{
    AssemblyOptions, FrozenFirstOrderRef, SecondOrderPairObjects, SolveStatus, ThirdOrderFrozen,
    ThirdOrderFrozenRef, UnrestrictedFieldParts, field_first_order_legs,
    field_first_order_legs_unrestricted, nuclear_first_order_legs_unrestricted, restricted_system,
    second_order_pair_objects, third_derivative_hf_view, third_derivative_unrestricted, trace_ab,
    unrestricted_system,
};
use crate::response::kernel_geometry::coupling_geometry_bilinear;
use crate::response::kernel_jet::FrozenKernelJet;
use crate::response::observables::{
    ObservableSpec, PerturbationKind, RAMAN_DALPHA_DR, RAMAN_DALPHA_DR_SYMMETRIC,
};
use crate::response::perturbation::Provenance;
use crate::response::polarizability::{
    field_coupling_operators, static_polarizability_and_response_with_config,
};
use crate::response::second_order::{frozen_pair_objects, second_order_field_responses_from_state};
use crate::response::solver::ResponseSystem;
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::third_derivative::{SpinDensities, unrestricted_g_bilinear};

/// Controls of [`analytic_raman_tensor_with_options`].
#[derive(Clone, Debug, Default)]
pub struct RamanOptions {
    /// Response-solver controls (first AND second order).
    pub solver: ResponseSolverConfig,
    /// The assembly's convergence policy.
    pub assembly: AssemblyOptions,
}

/// The six independent pairs of field axes.
pub(crate) const FIELD_PAIRS: [(usize, usize); 6] =
    [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// The analytic Raman derivatives.
#[derive(Clone, Debug)]
pub struct RamanDerivatives {
    /// `dalpha_dr[3·atom + γ][α][β] = dα_αβ/dR_{atom,γ}` (bohr²).
    pub dalpha_dr: Vec<[[f64; 3]; 3]>,
    /// Every solve converged (design §2.2).
    pub converged: bool,
    /// Largest relative residual over the solves.
    pub max_cg_residual: f64,
    /// Every `WARNING [cpscf]` line, verbatim (nothing swallowed).
    pub warnings: Vec<String>,
    /// The number of response solves spent: `9` on a closed shell (the
    /// Hellmann–Feynman form), `3N + 3` on an open shell (the symmetric
    /// form).
    pub solve_count: usize,
    /// The design §13 catalogue row this tensor was assembled from —
    /// [`RAMAN_DALPHA_DR`] on a closed shell, [`RAMAN_DALPHA_DR_SYMMETRIC`]
    /// on an open shell.
    ///
    /// Its [`crate::response::HfIndexPolicy`] NAMES the index assignment —
    /// `HellmannFeynman { index: 0 }` (`R` is the Hellmann–Feynman index and
    /// the solved pair is `(F, F)`) or `Symmetric2np1` (every slot solved) —
    /// so the choice is reported rather than implicit, and
    /// [`Self::solve_count`] can be read against
    /// `observable.solve_count(n_atoms)` by the caller (the tests do).
    /// design §15(c) asks the two assignments to agree; see
    /// `the_two_index_assignments_agree` for what is asserted today and what
    /// the full interchange still needs.
    pub observable: ObservableSpec,
    /// [`Provenance::Analytic`] — no finite differences anywhere on this
    /// route — unless a solve came back unconverged, in which case it is the
    /// [`Provenance::Unconverged`] of those solves (design §2.2, §15(h)). It is
    /// derived from the same [`SolveStatus`] the assembly refuses on, so it
    /// cannot disagree with `converged`.
    pub provenance: Provenance,
}

/// `dα/dR` for all `3N` coordinates with the default solver and the
/// default (refusing) convergence policy.
///
/// # Errors
/// A reference outside the supported electronic, solvation or periodic
/// model, an SCF or response failure, or an unconverged solve under the
/// default policy. Molecular references may carry a static electric bias and
/// use fixed-particle-number occupation response at positive temperature.
pub fn analytic_raman_tensor(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<RamanDerivatives> {
    analytic_raman_tensor_with_options(calculator, molecule, scf_options, &RamanOptions::default())
}

/// Whether the analytic route applies (the `vibrational.rs` routing
/// predicate); `Err` names the reason for the finite-difference fallback.
///
/// # Why these are `InvalidInput` and not [`crate::error::GxtbError::NotImplemented`]
///
/// Every branch below is an APPLICABILITY refusal, not a stage deferral:
/// `vibrational.rs` matches on it and, on `Err`, computes `dα/dR` by
/// displaced polarizabilities, printing this message as the ROUTING reason.
/// The observable is produced either way, so "… is not implemented yet
/// (roadmap stage …)" would be a false statement about the crate even where
/// a stage (the periodic electric-field response for PBC, the generic solvation value paths for solvation) will later widen the
/// analytic route. `NotImplemented` is reserved for a seam with no answer at
/// all — the perturbation/solver deferrals of design §2.1–2.2 (the response-solver hygiene work judgement,
/// a compliance review). Some branches nevertheless name the stage that
/// would remove them, which is what keeps the ledger readable.
pub fn analytic_raman_applies(
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<()> {
    if molecule.cell().is_some() {
        // periodic Raman (theory §30): a periodic cell takes the `d/dk` route on
        // its own Γ torus (`periodic_gamma_raman`). There is no
        // geometry-difference fallback for a cell (a displaced MOLECULAR
        // polarizability of a torus is not an observable), so everything the
        // periodic engine cannot carry is refused here by name.
        let class = scf_options.reference_class_for(molecule);
        if !class.is_restricted() && !class.is_unrestricted() {
            return Err(GxtbError::InvalidInput(format!(
                "periodic analytic Raman has no engine for the {} reference",
                class.label()
            )));
        }
        if scf_options.solvation.is_some() {
            return Err(GxtbError::InvalidInput(
                "periodic analytic Raman under implicit solvation: the solvation operators are \
                 cluster constructions, and the tin-foil three-place certificate of the PBC \
                 field response (theory §12) refuses them"
                    .to_string(),
            ));
        }
        if scf_options.electric_field.is_some() {
            return Err(GxtbError::InvalidInput(
                "periodic analytic Raman is implemented at zero applied field: under PBC the \
                 uniform field is the d/dk perturbation itself, and a finite-field periodic \
                 state has no Nunes-Vanderbilt expansion point here"
                    .to_string(),
            ));
        }
        if scf_options.nn_shifts.is_some() {
            return Err(GxtbError::InvalidInput(
                "periodic analytic Raman under --nn would omit the d(shift)/dR chain of the \
                 frozen-kernel Jet"
                    .to_string(),
            ));
        }
        return Ok(());
    }
    // An ALLOW-LIST of the reference CLASS the SCF will run, not the
    // multiplicity: a `force_unrestricted` singlet takes the open-shell engine
    // too, and a class with neither engine takes the geometry differences.
    let class = scf_options.reference_class_for(molecule);
    if !class.is_restricted() && !class.is_unrestricted() {
        return Err(GxtbError::InvalidInput(format!(
            "analytic Raman has no engine for the {} reference; the geometry-difference route \
             handles it",
            class.label()
        )));
    }
    if scf_options.iterate_qvszp_basis_charges {
        return Err(GxtbError::InvalidInput(
            "analytic Raman for the iterated q-vSZP basis needs its mixed basis-charge response; the geometry-difference route differentiates the coupled static polarizability"
                .into(),
        ));
    }
    // The external field contributes a density-linear energy. At a bias, its
    // geometry derivative enters F_R and its unit-field geometry derivative
    // enters F_{FR}. It adds no density-kernel or two-field frozen term.
    if scf_options.nn_shifts.is_some() {
        if scf_options.nn_path().is_none() {
            return Err(GxtbError::InvalidInput(
                "analytic Raman with NN parameter shifts needs shifts that follow the geometry"
                    .to_string(),
            ));
        }
        if scf_options.resolved_electronic_kt() > 0.0
            || crate::solvation::cpcmx_post::requested(scf_options)
        {
            return Err(GxtbError::InvalidInput(
                "analytic Raman with NN parameter shifts has neither smeared occupations nor \
                 post-SCF CPCM-X"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

/// [`analytic_raman_tensor`] with explicit solver and assembly controls.
///
/// # Errors
/// See [`analytic_raman_tensor`].
pub fn analytic_raman_tensor_with_options(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    raman: &RamanOptions,
) -> Result<RamanDerivatives> {
    analytic_raman_applies(molecule, scf_options)?;
    if scf_options.nn_path().is_some() {
        let mixed = crate::nn::path_hessian::following_raman_tensor(
            calculator,
            molecule,
            scf_options,
            raman,
        )?;
        let dalpha_dr = mixed
            .values
            .chunks_exact(FIELD_PAIRS.len())
            .map(|values| {
                let mut row = [[0.0; 3]; 3];
                for (&(a, b), value) in FIELD_PAIRS.iter().zip(values) {
                    row[a][b] = -value;
                    row[b][a] = -value;
                }
                row
            })
            .collect();
        return Ok(RamanDerivatives {
            dalpha_dr,
            converged: mixed.converged,
            max_cg_residual: mixed.max_residual,
            warnings: mixed.warnings,
            solve_count: mixed.leg_solves,
            observable: RAMAN_DALPHA_DR_SYMMETRIC,
            provenance: mixed.provenance,
        });
    }
    let mut options = crate::nn::path::fitted(scf_options, molecule)?;
    options.include_derivative_buffers = true;
    if crate::solvation::cpcmx_post::requested(&options) {
        let closed_shell = options.reference_class_for(molecule).is_restricted()
            && options.scf.electronic_kt.is_none_or(|kt| kt <= 0.0);
        return if closed_shell {
            post_scf_solvated_raman(calculator, molecule, &options, raman)
        } else {
            post_scf_solvated_raman_by_strength(calculator, molecule, &options, raman)
        };
    }
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    crate::response::degenerate_shell::warn_derivatives(&generated, "Raman tensor");
    if molecule.cell().is_some() {
        return periodic_gamma_raman(calculator, molecule, &options, generated, raman);
    }
    if generated
        .electronic_state
        .electronic_kt
        .is_some_and(|kt| kt > 0.0)
    {
        return thermal::analytic_tensor(calculator, molecule, &options, generated, raman);
    }
    if generated.electronic_state.alpha_density.is_some() {
        return analytic_raman_tensor_unrestricted(
            calculator, molecule, &options, generated, raman,
        );
    }
    let nat = molecule.len();
    let ndof = 3 * nat;
    let missing = |what: &str| GxtbError::InvalidInput(format!("analytic Raman requires {what}"));

    // --- The 9 solves (second-order response field machinery). ----------------------------------
    let finished =
        second_order_field_responses_from_state(&mut generated, &options, &raman.solver)?;
    let solve_count = 3 + finished.pairs.len();
    debug_assert_eq!(solve_count, RAMAN_DALPHA_DR.solve_count(nat));
    let legs_status = SolveStatus {
        converged: finished.polarizability.converged,
        max_residual: finished.polarizability.max_cg_residual,
        iterations: finished.polarizability.iterations,
    };
    let (propagator, system) = restricted_system(&generated)?;
    let legs = field_first_order_legs(&mut generated, &options, &propagator, &finished)?;
    let mut pairs: Vec<((usize, usize), SecondOrderPairObjects)> = Vec::with_capacity(6);
    for pair in &finished.pairs {
        let (alpha, beta) = pair.axes;
        let frozen = frozen_pair_objects(
            None,
            legs[alpha].id,
            legs[beta].id,
            &legs[alpha].density,
            &legs[beta].density,
        )?;
        let objects = second_order_pair_objects(
            &mut generated,
            &options,
            &propagator,
            &system,
            &legs[alpha],
            &legs[beta],
            &frozen,
            &pair.response,
        )?;
        pairs.push(((alpha, beta), objects));
    }

    // --- The 3N frozen objects. ------------------------------------------------
    let density = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| missing("the converged density"))?;
    let coordinates: Vec<usize> = (0..ndof).collect();
    let fock_geometry = analytic_fock_geometry_derivatives_for(
        calculator,
        molecule,
        &options,
        &generated,
        &density,
        &coordinates,
    )?;
    // `field_geometry_frozen_fock` is the LAST consumer that needs
    // `&mut generated` (it toggles `scc_potential.electric_field` and restores
    // it), so it is built BEFORE `∂S/∂R` is bound. That ordering is what lets
    // the overlap derivatives be BORROWED rather than cloned (design §12
    // Response caching and streaming(iv)): the buffer is `3N × nao²` — 65 MiB at 30 atoms / nao 300 and
    // 1.59 GiB at 255 atoms / nao 510 — and nothing here mutates it. Moving
    // the build earlier changes no value: it reads the same converged state,
    // and `∂S/∂R` is a stored buffer the field toggle never touches.
    let mut field_geometry: Vec<Vec<Matrix>> = Vec::with_capacity(3);
    for axis in 0..3 {
        field_geometry.push(field_geometry_frozen_fock(
            calculator,
            molecule,
            &options,
            &mut generated,
            axis,
        )?);
    }
    let overlap_derivatives: &[Matrix] = generated
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("the overlap derivatives"))?;
    if overlap_derivatives.len() != ndof {
        return Err(missing("a full 3N set of overlap derivatives"));
    }
    // ½·B_R(P^{F_α}, P^{F_β}) for α ≤ β: the kernel-geometry scalar of the R
    // slot against the two field densities.
    let mut kernel_geometry: Vec<((usize, usize), Vec<f64>)> = Vec::with_capacity(6);
    for alpha in 0..3 {
        for beta in alpha..3 {
            let bilinear = coupling_geometry_bilinear(
                calculator,
                molecule,
                &options,
                &generated,
                &legs[alpha].density,
                &legs[beta].density,
            )?;
            kernel_geometry.push(((alpha, beta), bilinear));
        }
    }
    // The two lookups are typed refusals rather than `expect`s: this is
    // `pub` library code, and "the six pairs were all built above" is an
    // invariant of the loops overhead, not of the type — if one ever goes
    // missing the caller must get an error naming the pair, not a panic.
    let lookup_pair = |a: usize, b: usize| -> Result<&SecondOrderPairObjects> {
        let key = if a <= b { (a, b) } else { (b, a) };
        pairs
            .iter()
            .find(|(axes, _)| *axes == key)
            .map(|(_, objects)| objects)
            .ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "analytic Raman: the second-order field pair {key:?} is missing from the \
                     six built above"
                ))
            })
    };
    let lookup_kernel = |a: usize, b: usize| -> Result<&Vec<f64>> {
        let key = if a <= b { (a, b) } else { (b, a) };
        kernel_geometry
            .iter()
            .find(|(axes, _)| *axes == key)
            .map(|(_, bilinear)| bilinear)
            .ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "analytic Raman: the kernel-geometry bilinear for the field pair {key:?} \
                     is missing from the six built above"
                ))
            })
    };

    // --- Assembly per coordinate (the HF form, all nine (α, β)). --------------
    let mut dalpha_dr = vec![[[0.0_f64; 3]; 3]; ndof];
    // design §12 (response caching and streaming (iv)): the frozen objects are BORROWED, not rebuilt by clone.
    // The owned tuple made this loop copy `3N × (9 × 2 + 2) = 20 · 3N` full
    // `nao²` matrices — 1.30 GB of memcpy at 30 atoms / nao 300 — every one of
    // which the loop already held in `fock_geometry`, `overlap_derivatives`
    // and `field_geometry`. `third_derivative_hf_view` is the same term list
    // in the same order (the owned entry point delegates to it), so the tensor
    // is bit-identical.
    for coordinate in 0..ndof {
        let hf = FrozenFirstOrderRef {
            kind: PerturbationKind::NuclearDisplacement,
            fock: Some(&fock_geometry[coordinate]),
            overlap: Some(&overlap_derivatives[coordinate]),
            provenance: Provenance::Analytic,
        };
        for alpha in 0..3 {
            for beta in 0..3 {
                let frozen = raman_frozen(
                    &field_geometry,
                    lookup_kernel(alpha, beta)?[coordinate],
                    coordinate,
                    alpha,
                    beta,
                );
                let e3 = third_derivative_hf_view(
                    &propagator,
                    &legs[alpha],
                    &legs[beta],
                    lookup_pair(alpha, beta)?,
                    hf,
                    frozen,
                    legs_status,
                    &raman.assembly,
                )?;
                // α = −∂²E/∂F², hence dα/dR = −E^{(FFR)}.
                dalpha_dr[coordinate][alpha][beta] = -e3;
            }
        }
    }
    for (coordinate, entry) in dalpha_dr.iter().enumerate() {
        for row in entry {
            for value in row {
                if !value.is_finite() {
                    return Err(GxtbError::InvalidInput(format!(
                        "non-finite analytic Raman derivative at coordinate {coordinate}"
                    )));
                }
            }
        }
    }
    // The provenance of the tensor is the provenance of the 9 solves behind
    // it — the SAME `SolveStatus` the assembly checked above, so a result
    // that only got out under `allow_unconverged` says so in its type
    // (design §2.2, §15(h)).
    let status = pairs
        .iter()
        .fold(legs_status, |acc, (_, objects)| acc.and(objects.status));
    debug_assert_eq!(status.converged, finished.converged);
    Ok(RamanDerivatives {
        dalpha_dr,
        converged: finished.converged,
        max_cg_residual: finished.max_cg_residual,
        warnings: finished.warnings.clone(),
        solve_count,
        observable: RAMAN_DALPHA_DR,
        provenance: status.provenance(),
    })
}

/// The post-SCF CPCM-X tensor: the conductor's own `dα/dR` plus the restoring
/// free energy's, both from the conductor density response.
fn post_scf_solvated_raman(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    raman: &RamanOptions,
) -> Result<RamanDerivatives> {
    let conductor = crate::solvation::cpcmx_post::electric::conductor_options(options);
    let mut result = analytic_raman_tensor_with_options(calculator, molecule, &conductor, raman)?;
    let mut generated = calculator.generate_scf_state(molecule, conductor)?;
    let correction = crate::solvation::cpcmx_post::raman::restoring_raman(
        calculator,
        molecule,
        options,
        &mut generated,
        &crate::response::taylor_response::TaylorResponseOptions {
            solver: raman.solver,
            assembly: raman.assembly,
        },
    )?;
    for (total, extra) in result
        .dalpha_dr
        .iter_mut()
        .flatten()
        .flatten()
        .zip(correction.dalpha_dr.iter().flatten().flatten())
    {
        *total += extra;
    }
    let status = SolveStatus::from_report(&correction.report);
    result.converged &= status.converged;
    result.max_cg_residual = result.max_cg_residual.max(status.max_residual);
    result.solve_count += correction.solve_count;
    result.warnings.extend(correction.report.warnings);
    if !status.converged {
        result.provenance = status.provenance();
    }
    Ok(result)
}

/// The post-SCF CPCM-X tensor of open shells and thermal ensembles: the
/// conductor's `dα/dR` plus the slope of the self-consistent model's in the
/// strength of the restoring free energy
/// (`crate::solvation::restoring_strength`).
fn post_scf_solvated_raman_by_strength(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    raman: &RamanOptions,
) -> Result<RamanDerivatives> {
    use crate::solvation::restoring_strength;
    let mut result = analytic_raman_tensor_with_options(
        calculator,
        molecule,
        &restoring_strength::conductor(options),
        raman,
    )?;
    let slope = restoring_strength::slope(options, |options| {
        let part = analytic_raman_tensor_with_options(calculator, molecule, options, raman)?;
        result.converged &= part.converged;
        result.max_cg_residual = result.max_cg_residual.max(part.max_cg_residual);
        result.solve_count += part.solve_count;
        for line in part.warnings {
            if !result.warnings.contains(&line) {
                result.warnings.push(line);
            }
        }
        Ok(part.dalpha_dr.into_iter().flatten().flatten().collect())
    })?;
    restoring_strength::add_to(
        result.dalpha_dr.iter_mut().flatten().flatten(),
        &slope.values,
    );
    result.warnings.push(restoring_strength::note("Raman tensor", &slope));
    result.provenance = Provenance::from_convergence_with(
        Provenance::FiniteDifference { step: restoring_strength::STEP },
        result.converged,
        result.max_cg_residual,
        0,
    );
    Ok(result)
}

/// The OPEN-SHELL route (the open-shell frozen-kernel engine, third increment): the symmetric `2n+1` form
/// on the per-spin first-order legs — the `3N` coupled UCPHF nuclear legs
/// plus the three field legs (`3N + 3` solves, [`RAMAN_DALPHA_DR_SYMMETRIC`])
/// — assembled by [`third_derivative_unrestricted`] per coordinate and field
/// pair, all nine `(α, β)` built independently (never symmetrized; the gate
/// asserts `dα_αβ = dα_βα`).
///
/// The frozen `(R, F_α, F_β)` tuple of one coordinate: `F^{(R F_β)}` and
/// `F^{(R F_α)}` are the spin-free mixed field–geometry columns of
/// `field_geometry_frozen_fock` (the assembly contracts them with the
/// per-spin field densities); the R slot's density-partner scalar
/// `Σ_σ ⟨P^{F_α,σ}, F^{(R)}_P[P^{F_β}]^σ⟩` is read off the open-shell
/// frozen-kernel engine ([`FrozenKernelJet::fock_p_directions_unrestricted`]
/// — the pair engine carries TWO geometry directions, so one evaluation per
/// coordinate pair and field density serves its `[1,0]` and `[0,1]` slots);
/// every other object is a proven zero of the two field slots.
/// `g_σ[P^{F_α}, P^{F_β}]` comes from `unrestricted_g_bilinear`, hoisted
/// over the coordinates (nine ordered pairs, each built on its own).
///
/// Why the symmetric form and not the closed-shell Hellmann–Feynman form:
/// the HF form needs the open-shell FIELD pairs `U^{(FF)}_σ` and an
/// unrestricted `third_derivative_hf`; the open-shell second-order machinery
/// landed for nuclear pairs and the HF form is the recorded next
/// step (it would cut `3N + 3` solves to `9`). The symmetric form needs
/// nothing beyond the per-spin legs and the engine's open-shell mode, and is
/// exact (theory §4).
///
/// Cost (design §12 (response caching and streaming) ledger): `3N` UCPHF solves, `3 · ⌈3N/2⌉` open-shell
/// pair-engine evaluations, `3 · 3N` production `F_R` columns for the mixed
/// field columns, and one owned frozen tuple (two `nao²` clones) per
/// `(coordinate, α, β)`.
///
/// # Errors
/// Everything [`analytic_raman_applies`] refuses (a cell, a solvated open
/// shell, a finite field, NN shifts), asked HERE of both the molecule and the
/// state's own molecule; a state without both spin densities or the
/// derivative buffers; a solver or kernel failure; an unconverged solve under
/// the default policy.
pub fn analytic_raman_tensor_unrestricted(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    mut generated: GeneratedScfState,
    raman: &RamanOptions,
) -> Result<RamanDerivatives> {
    // This entry is public and takes a converged state, so it cannot lean on
    // the screen its sibling runs before the SCF. Until it leaned
    // on the open-shell frozen-kernel engine instead, whose per-spin entry
    // refused a cell; the periodic open-shell response lifted that refusal for the open-shell
    // cubic/quartic constants, and a periodic open-shell state then went
    // through here with the molecular position-operator field coupling on the
    // torus, labelled analytic. periodic Raman routes a periodic
    // state — the caller's molecule OR the state's own — to the `d/dk`
    // engine of theory §30 on the state's Γ torus instead.
    analytic_raman_applies(molecule, options)?;
    analytic_raman_applies(&generated.scc_potential.molecule, options)?;
    crate::response::degenerate_shell::warn_derivatives(&generated, "Raman tensor");
    if generated.scc_potential.electric_field != options.electric_field {
        return Err(GxtbError::InvalidInput(
            "analytic Raman requires the electric field of the supplied SCF reference".into(),
        ));
    }
    if molecule.cell().is_some() || generated.scc_potential.molecule.cell().is_some() {
        if molecule.cell().is_none() || generated.scc_potential.molecule.cell().is_none() {
            return Err(GxtbError::InvalidInput(
                "open-shell analytic Raman: the molecule and the converged state disagree about \
                 the cell (one periodic, one not); the periodic d/dk route needs both"
                    .to_string(),
            ));
        }
        return periodic_gamma_raman(calculator, molecule, options, generated, raman);
    }
    if generated
        .electronic_state
        .electronic_kt
        .is_some_and(|kt| kt > 0.0)
    {
        return thermal::analytic_tensor(calculator, molecule, options, generated, raman);
    }
    const CALLER: &str = "open-shell analytic Raman";
    let nat = molecule.len();
    let ndof = 3 * nat;
    let missing = |what: &str| GxtbError::InvalidInput(format!("{CALLER} requires {what}"));
    let system = unrestricted_system(&generated)?;
    let response_system = ResponseSystem::molecular_unrestricted(&system)?;

    // --- The three field legs per spin (the UCPHF field solves). -------------
    let (polarizability, first_order) =
        static_polarizability_and_response_with_config(&mut generated, options, &raman.solver)?;
    let field_status = SolveStatus {
        converged: polarizability.converged,
        max_residual: polarizability.max_cg_residual,
        iterations: polarizability.iterations,
    };
    let density_total = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| missing("the converged total density"))?;
    let field_operators = field_coupling_operators(&mut generated.scc_potential, &density_total)?;
    let dp_alpha = first_order.dp_alpha.ok_or_else(|| missing("dP^α/dF"))?;
    let dp_beta = first_order.dp_beta.ok_or_else(|| missing("dP^β/dF"))?;
    let u_alpha = first_order
        .u_alpha
        .ok_or_else(|| missing("the α first-order field amplitudes"))?;
    let u_beta = first_order
        .u_beta
        .ok_or_else(|| missing("the β first-order field amplitudes"))?;
    let field_legs = field_first_order_legs_unrestricted(
        &mut generated,
        options,
        &system,
        &UnrestrictedFieldParts {
            field_operators: &field_operators,
            dp_alpha: &dp_alpha,
            dp_beta: &dp_beta,
            u_alpha: &u_alpha,
            u_beta: &u_beta,
        },
    )?;

    // --- The 3N nuclear legs per spin (the coupled UCPHF geometry solves). ---
    let (nuclear_legs, nuclear_status) = nuclear_first_order_legs_unrestricted(
        calculator,
        molecule,
        options,
        &mut generated,
        &system,
        &response_system,
        &raman.solver,
    )?;
    let status = field_status.and(nuclear_status);
    status.check(CALLER, &raman.assembly)?;
    let solve_count = 3 + ndof;
    debug_assert_eq!(solve_count, RAMAN_DALPHA_DR_SYMMETRIC.solve_count(nat));

    // --- The spin-free mixed frozen columns F^{(F_γ R)} (last `&mut` user). -
    let mut field_geometry: Vec<Vec<Matrix>> = Vec::with_capacity(3);
    for axis in 0..3 {
        field_geometry.push(field_geometry_frozen_fock(
            calculator,
            molecule,
            options,
            &mut generated,
            axis,
        )?);
    }

    let fp = spin_kernel_geometry_bilinear(
        calculator,
        molecule,
        options,
        &generated,
        &density_total,
        [
            &field_legs[0][0].density,
            &field_legs[0][1].density,
            &field_legs[0][2].density,
        ],
        [
            &field_legs[1][0].density,
            &field_legs[1][1].density,
            &field_legs[1][2].density,
        ],
    )?;

    // --- g_σ[P^{F_α}, P^{F_β}] for the nine ordered field pairs. --------------
    let state = &generated.electronic_state;
    let p_alpha = state
        .alpha_density
        .as_ref()
        .ok_or_else(|| missing("the converged α density"))?;
    let p_beta = state
        .beta_density
        .as_ref()
        .ok_or_else(|| missing("the converged β density"))?;
    let base = SpinDensities {
        alpha: p_alpha,
        beta: p_beta,
    };
    let mut g_blocks: Vec<(Matrix, Matrix)> = Vec::with_capacity(9);
    for alpha in 0..3 {
        for beta in 0..3 {
            g_blocks.push(unrestricted_g_bilinear(
                state,
                &generated.scc_potential,
                options,
                base,
                SpinDensities {
                    alpha: &field_legs[0][alpha].density,
                    beta: &field_legs[1][alpha].density,
                },
                SpinDensities {
                    alpha: &field_legs[0][beta].density,
                    beta: &field_legs[1][beta].density,
                },
            )?);
        }
    }

    // --- Assembly per coordinate (the symmetric form, all nine (α, β)). ------
    let mut dalpha_dr = vec![[[0.0_f64; 3]; 3]; ndof];
    for coordinate in 0..ndof {
        for alpha in 0..3 {
            for beta in 0..3 {
                // Slots (R, F_α, F_β): f_ab[1] = F^{(R F_β)}, f_ab[2] = F^{(R F_α)},
                // fp[0] = the R-slot partner; the rest proven zeros (validated).
                let frozen = ThirdOrderFrozen {
                    kinds: [
                        PerturbationKind::NuclearDisplacement,
                        PerturbationKind::ElectricField,
                        PerturbationKind::ElectricField,
                    ],
                    e_abc: None,
                    f_ab: [
                        None,
                        Some(field_geometry[beta][coordinate].clone()),
                        Some(field_geometry[alpha][coordinate].clone()),
                    ],
                    s_ab: [None, None, None],
                    s_abc: None,
                    fp: [Some(fp[coordinate][alpha][beta]), None, None],
                    f_ab_trace: [None, None, None],
                    w_s_abc: None,
                    provenance: Provenance::Analytic,
                };
                let (g_alpha, g_beta) = &g_blocks[3 * alpha + beta];
                let e3 = third_derivative_unrestricted(
                    [&system.alpha, &system.beta],
                    [
                        [
                            &nuclear_legs[0][coordinate],
                            &field_legs[0][alpha],
                            &field_legs[0][beta],
                        ],
                        [
                            &nuclear_legs[1][coordinate],
                            &field_legs[1][alpha],
                            &field_legs[1][beta],
                        ],
                    ],
                    &frozen,
                    [g_alpha, g_beta],
                    status,
                    &raman.assembly,
                )?;
                // α = −∂²E/∂F², hence dα/dR = −E^{(RFF)}.
                dalpha_dr[coordinate][alpha][beta] = -e3;
            }
        }
    }
    for (coordinate, entry) in dalpha_dr.iter().enumerate() {
        for row in entry {
            for value in row {
                if !value.is_finite() {
                    return Err(GxtbError::InvalidInput(format!(
                        "non-finite open-shell analytic Raman derivative at coordinate {coordinate}"
                    )));
                }
            }
        }
    }
    let mut warnings = polarizability.warnings.clone();
    if !nuclear_status.converged {
        warnings.push(format!(
            "WARNING [cpscf] {CALLER}: the unrestricted nuclear legs did not all converge (max \
             residual {:.3e})",
            nuclear_status.max_residual
        ));
    }
    Ok(RamanDerivatives {
        dalpha_dr,
        converged: status.converged,
        max_cg_residual: status.max_residual,
        warnings,
        solve_count,
        observable: RAMAN_DALPHA_DR_SYMMETRIC,
        provenance: status.provenance(),
    })
}

/// Contract all first-order field densities against the analytic nuclear
/// derivative of the spin-resolved Fock kernel at the supplied reference.
fn spin_kernel_geometry_bilinear(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density_total: &Matrix,
    field_alpha: [&Matrix; 3],
    field_beta: [&Matrix; 3],
) -> Result<Vec<[[f64; 3]; 3]>> {
    const CALLER: &str = "open-shell Raman kernel geometry";
    let nat = molecule.len();
    let ndof = 3 * nat;
    let missing = |what| GxtbError::InvalidInput(format!("{CALLER} requires {what}"));
    let mut fp = vec![[[0.0_f64; 3]; 3]; ndof];
    {
        let engine = FrozenKernelJet::new(calculator, molecule, options, generated, density_total);
        let unit = |coordinate: usize| -> Vec<[f64; 3]> {
            let mut direction = vec![[0.0_f64; 3]; nat];
            direction[coordinate / 3][coordinate % 3] = 1.0;
            direction
        };
        let zero = vec![[0.0_f64; 3]; nat];
        let mut coordinate = 0;
        while coordinate < ndof {
            let partner = coordinate + 1;
            let dir_a = unit(coordinate);
            let dir_b = if partner < ndof {
                unit(partner)
            } else {
                zero.clone()
            };
            for beta in 0..3 {
                let (out_alpha, out_beta) = engine.fock_p_directions_unrestricted(
                    &dir_a,
                    &dir_b,
                    field_alpha[beta],
                    field_beta[beta],
                )?;
                // The engine's density-derivative slots are analytic by
                // construction; the provenance is still READ, never assumed
                // (the open-shell frozen pair does the same).
                out_alpha.provenance.require_analytic(CALLER)?;
                out_beta.provenance.require_analytic(CALLER)?;
                for (slot, target) in [([1u8, 0u8], coordinate), ([0u8, 1u8], partner)] {
                    if target >= ndof {
                        continue;
                    }
                    let partner_alpha = out_alpha
                        .derivative(slot)
                        .ok_or_else(|| missing("the [1,0] / [0,1] slot of the α pair object"))?;
                    let partner_beta = out_beta
                        .derivative(slot)
                        .ok_or_else(|| missing("the [1,0] / [0,1] slot of the β pair object"))?;
                    for alpha in 0..3 {
                        fp[target][alpha][beta] =
                            trace_ab(field_alpha[alpha], partner_alpha, CALLER)?
                                + trace_ab(field_beta[alpha], partner_beta, CALLER)?;
                    }
                }
            }
            coordinate += 2;
        }
    }

    Ok(fp)
}

/// The periodic route of periodic Raman: a converged periodic state (closed or
/// collinear open shell, routed on the reference) is its own BvK torus
/// `[1, 1, 1]`, and `dα/dR` of a cell coordinate is `∂α^cell/∂u` of theory
/// §30 — the Γ-sampled tensor, consistent with the Γ Hessian of the same
/// cell. A converged crystal value needs a `k` grid:
/// [`crate::dfpt::field_raman::periodic_raman_tensor`] with a replication,
/// or the report driver `dfpt::field_raman::periodic_raman_report`.
///
/// The solve count is the Hellmann–Feynman one ([`RAMAN_DALPHA_DR`], 9) for
/// BOTH references: the periodic open shell solves its field pairs on the
/// two-spin `k` stack. The assembly policy is the molecular one: an
/// unconverged solve is refused unless `allow_unconverged`.
fn periodic_gamma_raman(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    mut generated: GeneratedScfState,
    raman: &RamanOptions,
) -> Result<RamanDerivatives> {
    let mut options = options.clone();
    options.include_derivative_buffers = true;
    if generated.electronic_state.overlap_derivatives.is_none() {
        return Err(GxtbError::InvalidInput(
            "periodic analytic Raman: the converged state carries no derivative buffers; \
             generate it with `include_derivative_buffers = true`"
                .to_string(),
        ));
    }
    let tensor = crate::dfpt::field_raman::periodic_raman_tensor(
        calculator,
        &mut generated,
        molecule,
        [1, 1, 1],
        &options,
        &raman.solver,
        None,
    )?;
    let status = SolveStatus {
        converged: tensor.converged,
        max_residual: tensor.residual,
        iterations: tensor.iterations,
    };
    status.check("periodic analytic Raman", &raman.assembly)?;
    debug_assert_eq!(
        tensor.solve_count,
        RAMAN_DALPHA_DR.solve_count(molecule.len())
    );
    Ok(RamanDerivatives {
        converged: tensor.converged,
        max_cg_residual: tensor.residual,
        warnings: tensor.warnings,
        solve_count: tensor.solve_count,
        observable: RAMAN_DALPHA_DR,
        provenance: tensor.provenance,
        dalpha_dr: tensor.dalpha_du,
    })
}

/// The `(F_α, F_β, R_coordinate)` frozen tuple of the module docs:
/// `f_ab[0] = F^{(F_βR)}`, `f_ab[1] = F^{(F_αR)}`, `fp[2] = ½·B_R(P^{F_α}, P^{F_β})`,
/// everything else a proven zero (validated by the assembly).
fn raman_frozen(
    field_geometry: &[Vec<Matrix>],
    kernel_bilinear: f64,
    coordinate: usize,
    alpha: usize,
    beta: usize,
) -> ThirdOrderFrozenRef<'_> {
    ThirdOrderFrozenRef {
        kinds: [
            PerturbationKind::ElectricField,
            PerturbationKind::ElectricField,
            PerturbationKind::NuclearDisplacement,
        ],
        e_abc: None,
        f_ab: [
            Some(&field_geometry[beta][coordinate]),
            Some(&field_geometry[alpha][coordinate]),
            None,
        ],
        s_ab: [None, None, None],
        s_abc: None,
        fp: [None, None, Some(0.5 * kernel_bilinear)],
        f_ab_trace: [None, None, None],
        w_s_abc: None,
        provenance: Provenance::Analytic,
    }
}

/// `F^{(F_γR)}_frozen = ∂h^{F_γ}/∂R|_P` for every Cartesian coordinate (AO):
/// the `charge.efield` and `external_field` columns of the production `F_R`
/// builder at the UNIT field along `axis` — both channels are linear in the
/// field, so their unit-field columns are exactly the mixed derivatives —
/// with the state's field tag restored afterwards. The reference density
/// stays fixed at its base field, and the selected Fock terms depend
/// linearly on the temporarily substituted field.
///
/// `charge.efield` = `map(dv; S) + map(v; ∂S/∂R)` with `v_sh = −R_{A(sh),γ}`,
/// `dv_sh = −δ_{A(sh)κ}δ_{γβ}`; `external_field` = the AES dipole-channel
/// map differentiated at the constant potential `−e_γ` (absent when the AES
/// machinery is off, exactly as in `field_coupling_fock`).
///
/// # Errors
/// A missing `charge.efield` column (the builder did not see the field), or
/// any `F_R` failure.
pub(crate) fn field_geometry_frozen_fock(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    axis: usize,
) -> Result<Vec<Matrix>> {
    use rayon::prelude::*;
    let ndof = 3 * molecule.len();
    let density = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| GxtbError::InvalidInput("F^(FR): missing density".to_string()))?;
    let saved = generated.scc_potential.electric_field;
    let mut unit = [0.0; 3];
    unit[axis] = 1.0;
    if options.nn_path().is_some() {
        // Along the path of the shifts the whole Fock moves. It is linear in
        // the field, so a unit field less none is the derivative.
        let mut columns = |field| -> Result<Vec<Matrix>> {
            generated.scc_potential.electric_field = field;
            let state: &GeneratedScfState = generated;
            let coordinates: Vec<usize> = (0..ndof).collect();
            if state.electronic_state.alpha_density.is_some() {
                let columns = crate::nn::path::spin_fock_columns(
                    calculator,
                    molecule,
                    options,
                    state,
                    &density,
                    &coordinates,
                )?;
                // The field does not see the spin: both channels hold it.
                return Ok(columns.into_iter().map(|(alpha, _)| alpha).collect());
            }
            crate::nn::path::fock_columns(
                calculator,
                molecule,
                options,
                state,
                &density,
                &coordinates,
            )
        };
        let result = columns(Some(unit)).and_then(|with| {
            let without = columns(None)?;
            with.iter().zip(&without).map(|(a, b)| a.sub(b)).collect()
        });
        generated.scc_potential.electric_field = saved;
        return result;
    }
    generated.scc_potential.electric_field = Some(unit);
    let result = {
        let state: &GeneratedScfState = generated;
        build_fock_geometry_shared(calculator, molecule, options, state).and_then(|shared| {
            (0..ndof)
                .into_par_iter()
                .map(|coordinate| -> Result<Matrix> {
                    let terms = analytic_fock_geometry_terms(
                        calculator,
                        molecule,
                        options,
                        state,
                        &density,
                        coordinate,
                        shared.as_ref(),
                    )?;
                    let nao = density.nrows();
                    let mut column = Matrix::zeros(nao, nao);
                    let mut saw_charge = false;
                    for (name, term) in &terms {
                        match *name {
                            "charge.efield" => {
                                saw_charge = true;
                                column.add_assign(term)?;
                            }
                            "external_field" => column.add_assign(term)?,
                            _ => {}
                        }
                    }
                    if !saw_charge {
                        return Err(GxtbError::InvalidInput(format!(
                            "F^(F{axis} R): the F_R builder produced no charge.efield column at \
                             coordinate {coordinate} — the unit field did not reach it"
                        )));
                    }
                    Ok(column)
                })
                .collect::<Result<Vec<Matrix>>>()
        })
    };
    generated.scc_potential.electric_field = saved;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hessian::cpscf::OccVirtResponsePropagator;
    use crate::jet::richardson_arbitrated;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::response::assembly_2np1::third_derivative;
    use crate::response::observables::HfIndexPolicy;
    use crate::response::polarizability::{
        field_coupling_operators, static_polarizability_and_response_with_config,
        static_polarizability_from_state,
    };
    use crate::response::second_order::{FirstOrderLeg, field_first_order_legs_from_parts};
    use crate::response::third_derivative::restricted_g_bilinear;
    use crate::vibrational::dalpha_from_displaced_polarizabilities;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.489554, 1.136548],
                },
            ],
            0,
        )
        .expect("water molecule")
    }

    fn distorted_water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.031, -0.017, -0.121],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.214, 1.611, 1.052],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.148, -1.372, 1.219],
                },
            ],
            0,
        )
        .expect("distorted water")
    }

    fn hydrogen_sulfide() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 16,
                    position: [0.02, 0.0, -0.19],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.83, 1.62],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.05, -1.80, 1.66],
                },
            ],
            0,
        )
        .expect("H2S")
    }

    /// Tight SCF: the FD reference differences polarizabilities of displaced
    /// SCFs, whose convergence noise must sit far below the signal.
    fn tight_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-12);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-10);
        options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-10);
        options
    }

    fn displaced(molecule: &Molecule, direction: &[f64], t: f64) -> Molecule {
        let mut atoms = molecule.atoms().to_vec();
        for (coordinate, d) in direction.iter().enumerate() {
            atoms[coordinate / 3].position[coordinate % 3] += t * d;
        }
        Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
        .expect("displaced molecule")
    }

    fn tensor_scale(t: &[[[f64; 3]; 3]]) -> f64 {
        let mut worst = 0.0_f64;
        for entry in t {
            for row in entry {
                for v in row {
                    worst = worst.max(v.abs());
                }
            }
        }
        worst
    }

    // -- gate (d): analytic vs the geometry-difference route ----------------

    /// `dα/dR` analytic vs `vibrational::dalpha_from_displaced_polarizabilities`
    /// at steps 5e-3 and 2.5e-3 (the sweep must converge TOWARD the analytic
    /// tensor), 1e-4 relative element-wise on `|dα/dR| > 1e-3`; the
    /// translational sum rule at 1e-8; a Richardson-arbitrated random
    /// contraction; and `dα_αβ = dα_βα` (built for all nine (α, β), asserted).
    #[test]
    fn analytic_raman_matches_the_geometry_difference_route() {
        for (label, molecule) in [
            ("water", water()),
            ("distorted water", distorted_water()),
            ("H2S", hydrogen_sulfide()),
        ] {
            let options = tight_options();
            let calc = calculator();
            let analytic =
                analytic_raman_tensor(&calc, &molecule, &options).expect("analytic Raman");
            assert!(analytic.converged, "{label}: solves");
            assert_eq!(analytic.solve_count, 9);
            let ndof = 3 * molecule.len();
            let scale = tensor_scale(&analytic.dalpha_dr);
            assert!(
                scale > 1.0e-2,
                "{label}: max|dα/dR| = {scale:.3e} (vacuous)"
            );

            // Symmetry α ↔ β (built non-symmetrically).
            let mut asym = 0.0_f64;
            for entry in &analytic.dalpha_dr {
                for a in 0..3 {
                    for b in 0..3 {
                        asym = asym.max((entry[a][b] - entry[b][a]).abs());
                    }
                }
            }
            // Translational sum rule.
            let mut sum_rule = 0.0_f64;
            for gamma in 0..3 {
                for a in 0..3 {
                    for b in 0..3 {
                        let mut sum = 0.0;
                        for atom in 0..molecule.len() {
                            sum += analytic.dalpha_dr[3 * atom + gamma][a][b];
                        }
                        sum_rule = sum_rule.max(sum.abs());
                    }
                }
            }

            // Step sweep of the FD route: the raw central differences at
            // h = 5e-3 and h/2 (their deviation from the analytic tensor must
            // fall as h², i.e. the FD route converges TOWARD the analytic one),
            // and their element-wise Richardson extrapolation
            // `(4·D_{h/2} − D_h)/3` (O(h⁴)) as the element-wise reference.
            let worst_over = |fd: &[[[f64; 3]; 3]]| -> (f64, f64, (usize, usize, usize)) {
                let mut worst_rel = 0.0_f64;
                let mut worst_abs = 0.0_f64;
                let mut worst_at = (0usize, 0usize, 0usize);
                for coordinate in 0..ndof {
                    for a in 0..3 {
                        for b in 0..3 {
                            let reference = analytic.dalpha_dr[coordinate][a][b];
                            let delta = (reference - fd[coordinate][a][b]).abs();
                            worst_abs = worst_abs.max(delta);
                            if reference.abs() > 1.0e-3 {
                                let rel = delta / reference.abs();
                                if rel > worst_rel {
                                    worst_rel = rel;
                                    worst_at = (coordinate, a, b);
                                }
                            }
                        }
                    }
                }
                (worst_rel, worst_abs, worst_at)
            };
            let fd_h = dalpha_from_displaced_polarizabilities(&calc, &molecule, &options, 5.0e-3)
                .expect("FD dα/dR at h");
            let fd_h2 = dalpha_from_displaced_polarizabilities(&calc, &molecule, &options, 2.5e-3)
                .expect("FD dα/dR at h/2");
            let mut richardson = vec![[[0.0_f64; 3]; 3]; ndof];
            for coordinate in 0..ndof {
                for a in 0..3 {
                    for b in 0..3 {
                        richardson[coordinate][a][b] =
                            (4.0 * fd_h2[coordinate][a][b] - fd_h[coordinate][a][b]) / 3.0;
                    }
                }
            }
            let sweep = [
                (5.0e-3, worst_over(&fd_h)),
                (2.5e-3, worst_over(&fd_h2)),
                (0.0, worst_over(&richardson)),
            ];
            eprintln!(
                "the 2n+1 assembly gate(d) {label}: max|dα/dR| = {scale:.4e}, α↔β asymmetry {asym:.3e}, \
                 sum rule {sum_rule:.3e}"
            );
            for (step, (rel, abs, at)) in &sweep {
                let (c, a, b) = *at;
                let what = if *step > 0.0 {
                    format!("FD step {step:.1e}")
                } else {
                    "Richardson (4D_h/2 − D_h)/3".to_string()
                };
                eprintln!(
                    "  {what}: worst rel {rel:.3e} at (coord {c}, {a}{b}) [analytic {:+.6e}], \
                     worst abs {abs:.3e} (abs/scale {:.3e})",
                    analytic.dalpha_dr[c][a][b],
                    abs / scale
                );
            }
            for coordinate in [0usize, 4, ndof - 1] {
                eprintln!(
                    "  coord {coordinate}: analytic diag {:+.6e} {:+.6e} {:+.6e}",
                    analytic.dalpha_dr[coordinate][0][0],
                    analytic.dalpha_dr[coordinate][1][1],
                    analytic.dalpha_dr[coordinate][2][2]
                );
            }
            assert!(asym / scale <= 1.0e-9, "{label}: α↔β asymmetry {asym:.3e}");
            assert!(sum_rule <= 1.0e-8, "{label}: sum rule {sum_rule:.3e}");
            // Element-wise, 1e-4 relative on |dα/dR| > 1e-3, against the
            // O(h⁴) Richardson sweep.
            let (richardson_rel, _, _) = sweep[2].1;
            assert!(
                richardson_rel <= 1.0e-4,
                "{label}: element-wise rel {richardson_rel:.3e} vs the Richardson sweep"
            );
            // The raw steps: within 1e-4 of the tensor SCALE each, and the
            // h/2 deviation at most half the h one (h² convergence toward the
            // analytic tensor; measured ratio ≈ 4).
            let (_, abs_h, _) = sweep[0].1;
            let (_, abs_h2, _) = sweep[1].1;
            assert!(
                abs_h / scale <= 1.0e-4,
                "{label}: FD h deviates {:.3e}",
                abs_h / scale
            );
            assert!(
                abs_h2 <= 0.5 * abs_h,
                "{label}: the step sweep does not converge toward the analytic tensor \
                 ({abs_h:.3e} → {abs_h2:.3e})"
            );

            // Richardson arbitration on a random direction / random weights.
            let mut seed = 0x05ee_d2c5_u64;
            let mut next = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed as f64 / u64::MAX as f64) - 0.5
            };
            let direction: Vec<f64> = (0..ndof).map(|_| next()).collect();
            let mut weights = [[0.0; 3]; 3];
            for a in 0..3 {
                for b in a..3 {
                    let w = next();
                    weights[a][b] = w;
                    weights[b][a] = w;
                }
            }
            let contraction = |t: f64| -> f64 {
                let shifted = displaced(&molecule, &direction, t);
                let mut opts = options.clone();
                opts.include_derivative_buffers = false;
                let mut generated = calc
                    .generate_scf_state(&shifted, opts.clone())
                    .expect("displaced SCF");
                let alpha = static_polarizability_from_state(&mut generated, &opts)
                    .expect("displaced α")
                    .tensor;
                let mut acc = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        acc += weights[a][b] * alpha[a][b];
                    }
                }
                acc
            };
            let estimate = richardson_arbitrated(contraction, 5.0e-3)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            let mut analytic_contraction = 0.0;
            for coordinate in 0..ndof {
                for a in 0..3 {
                    for b in 0..3 {
                        analytic_contraction += direction[coordinate]
                            * weights[a][b]
                            * analytic.dalpha_dr[coordinate][a][b];
                    }
                }
            }
            let probe_error = (analytic_contraction - estimate.richardson).abs();
            eprintln!(
                "  Richardson probe: ratio {:.4}, analytic {analytic_contraction:+.9e}, \
                 richardson {:+.9e}, |Δ| = {probe_error:.3e}",
                estimate.ratio, estimate.richardson
            );
            assert!(
                analytic_contraction.abs() > 1.0e-3,
                "{label}: vacuous probe contraction"
            );
            assert!(
                probe_error <= 1.0e-6 * analytic_contraction.abs().max(scale),
                "{label}: Richardson probe error {probe_error:.3e}"
            );
        }
    }

    // -- gate (e): the mixed frozen object on its own ------------------------

    /// `F^{(F_γR)}_frozen` vs the Richardson-extrapolated central geometry
    /// difference of the field operator `h^{F_γ}` (element-wise, 1e-8).
    #[test]
    fn mixed_field_geometry_frozen_fock_matches_the_operator_difference() {
        let calc = calculator();
        let molecule = distorted_water();
        let mut options = tight_options();
        options.include_derivative_buffers = true;
        let mut generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let ndof = 3 * molecule.len();
        let field_tag = generated.scc_potential.electric_field;
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        let h = 2.0e-3;
        for axis in 0..3 {
            let analytic =
                field_geometry_frozen_fock(&calc, &molecule, &options, &mut generated, axis)
                    .expect("F^(FR)");
            assert_eq!(
                generated.scc_potential.electric_field, field_tag,
                "tag restored"
            );
            let mut unit = [0.0; 3];
            unit[axis] = 1.0;
            let operator_at = |coordinate: usize, t: f64| -> Matrix {
                let mut direction = vec![0.0; ndof];
                direction[coordinate] = 1.0;
                let shifted = displaced(&molecule, &direction, t);
                let mut opts = options.clone();
                opts.include_derivative_buffers = false;
                let mut state = calc
                    .generate_scf_state(&shifted, opts)
                    .expect("displaced state");
                state
                    .scc_potential
                    .field_coupling_fock(unit)
                    .expect("h^F at the displaced geometry")
            };
            for coordinate in 0..ndof {
                let central = |step: f64| -> Matrix {
                    let mut d = operator_at(coordinate, step);
                    d.add_scaled_assign(&operator_at(coordinate, -step), -1.0)
                        .expect("difference");
                    d.scaled(1.0 / (2.0 * step))
                };
                let d_h = central(h);
                let d_h2 = central(0.5 * h);
                let mut richardson = d_h2.scaled(4.0);
                richardson
                    .add_scaled_assign(&d_h, -1.0)
                    .expect("richardson");
                let richardson = richardson.scaled(1.0 / 3.0);
                scale = scale.max(richardson.max_abs());
                let mut difference = analytic[coordinate].clone();
                difference
                    .add_scaled_assign(&richardson, -1.0)
                    .expect("difference");
                worst = worst.max(difference.max_abs());
            }
        }
        eprintln!(
            "the 2n+1 assembly gate(e) F^(FR) vs Richardson FD of h^F: worst {worst:.3e} (scale {scale:.3e})"
        );
        assert!(scale > 1.0e-2, "vacuous");
        assert!(worst <= 1.0e-8, "F^(FR) mismatch {worst:.3e}");
    }

    // -- gate (g): convergence policy end to end -----------------------------

    /// A capped solve (one iteration): the default policy REFUSES with a
    /// message naming `allow_unconverged`; with it set the tensor comes back
    /// flagged `converged = false` with the solver warnings propagated.
    #[test]
    fn an_unconverged_solve_is_refused_by_default_and_flagged_when_allowed() {
        let calc = calculator();
        let molecule = water();
        let options = tight_options();
        let mut capped = RamanOptions::default();
        capped.solver.max_iterations = 1;
        let error = analytic_raman_tensor_with_options(&calc, &molecule, &options, &capped)
            .expect_err("refused by default");
        let message = error.to_string();
        eprintln!("the 2n+1 assembly gate(g) Raman refusal: {message}");
        assert!(message.contains("UNCONVERGED"), "{message}");
        assert!(message.contains("allow_unconverged"), "{message}");

        capped.assembly.allow_unconverged = true;
        let (result, sink) = crate::diagnostics::warning_sink::capture(|| {
            analytic_raman_tensor_with_options(&calc, &molecule, &options, &capped)
        });
        let flagged = result.expect("returned when allowed");
        assert!(!flagged.converged);
        // design §15(h): the unconverged state is visible in the TYPE, not only
        // in the boolean and the warning prose.
        let Provenance::Unconverged {
            residual,
            iterations,
        } = flagged.provenance
        else {
            panic!("provenance is {:?}, not Unconverged", flagged.provenance);
        };
        assert_eq!(residual, flagged.max_cg_residual);
        assert!(iterations > 0, "no iteration count carried");
        assert!(!flagged.warnings.is_empty(), "no warning propagated");
        assert!(flagged.max_cg_residual > capped.solver.accept_residual);
        for line in &flagged.warnings {
            assert!(
                line.starts_with(crate::response::solver::WARNING_PREFIX),
                "{line}"
            );
            assert!(sink.contains(line), "sink is missing {line}");
        }
        assert!(
            flagged
                .warnings
                .iter()
                .any(|line| line.contains("second-order (")),
            "no second-order warning: {:?}",
            flagged.warnings
        );
        assert_eq!(flagged.dalpha_dr.len(), 9);
    }

    /// Closed and open shells route in the gas phase and in a solvent. The
    /// remaining refusal, iterated basis charges, is in
    /// `tests/solvation_edge_cases.rs`.
    #[test]
    fn both_shell_types_route_with_and_without_a_solvent() {
        let radical = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.02, -0.01, 0.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [2.05, 0.11, -0.04],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.00, 1.76, 0.02],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.06, -1.73, -0.01],
                },
            ],
            0,
            2,
        )
        .expect("CH3");
        assert!(analytic_raman_applies(&radical, &tight_options()).is_ok());
        let mut solvated = tight_options();
        solvated.solvation = Some(
            crate::solvation::SolvationRequest::from_solvent_name("data/parameters", "water")
                .expect("solvent"),
        );
        assert!(analytic_raman_applies(&radical, &solvated).is_ok());
        assert!(analytic_raman_applies(&water(), &solvated).is_ok());
        assert!(analytic_raman_applies(&water(), &tight_options()).is_ok());
    }

    /// The public open-shell entry takes a CONVERGED state, so it must screen
    /// that state itself. Until its only cell refusal was the
    /// open-shell frozen-kernel engine's, which an earlier change (the periodic open-shell response) lifted for the
    /// periodic open-shell cubic/quartic constants — after which a periodic
    /// doublet went through here and came back as a Raman tensor built from
    /// the molecular position-operator field coupling on the torus (audit
    /// ). The audit made it a refusal; periodic Raman makes it a VALUE gate:
    /// the periodic doublet is routed to the `d/dk` engine of theory §30 on
    /// its own Γ torus, the entry returns exactly the engine's tensor, and
    /// that tensor is the displacement difference of the Γ-grid `α^cell`
    /// corrected by the grid residue (30.13) — at Γ alone `∂_a Im G(Γ) ≠ 0`,
    /// so the residue is generically nonzero and the identity is sharp.
    #[test]
    fn the_unrestricted_entry_on_a_periodic_state_returns_the_gamma_torus_tensor() {
        let cell = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 7,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.50, 0.05, 1.20],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.46, 0.10, 1.25],
                },
            ],
            0,
            2,
        )
        .expect("NH2 radical")
        .with_cell(
            crate::periodic::Lattice::new([[7.5, 0.0, 0.0], [0.3, 7.6, 0.0], [-0.2, 0.25, 7.4]])
                .expect("compact cell"),
        );
        let mut options = tight_options();
        options.include_derivative_buffers = true;
        // AES off: the fixture of the audit (the AES periodic path of the
        // open-shell engine is value-gated by the closed-shell limit and the
        // NH₂ big box in `dfpt::field_raman_unrestricted`).
        options.include_aes = false;
        let calc = calculator();
        let generated = calc
            .generate_scf_state(&cell, options.clone())
            .expect("periodic UHF SCF");
        assert!(
            generated.electronic_state.alpha_density.is_some(),
            "not open shell"
        );
        let raman = RamanOptions {
            solver: crate::response::ResponseSolverConfig {
                tolerance: 1.0e-12,
                ..crate::response::ResponseSolverConfig::default()
            },
            ..RamanOptions::default()
        };
        let result = analytic_raman_tensor_unrestricted(&calc, &cell, &options, generated, &raman)
            .expect("the periodic open-shell state takes the d/dk route");
        assert_eq!(result.dalpha_dr.len(), 9, "one tensor per cell coordinate");
        assert_eq!(
            result.solve_count, 9,
            "the Hellmann–Feynman count on the k stack"
        );
        assert_eq!(result.observable, RAMAN_DALPHA_DR);
        assert_eq!(
            result.provenance,
            Provenance::Analytic,
            "{:?}",
            result.warnings
        );
        // The entry returns the engine's tensor on the state's own torus.
        let mut direct_state = calc
            .generate_scf_state(&cell, options.clone())
            .expect("periodic UHF SCF (direct)");
        let direct = crate::dfpt::field_raman::periodic_raman_tensor(
            &calc,
            &mut direct_state,
            &cell,
            [1, 1, 1],
            &options,
            &raman.solver,
            None,
        )
        .expect("the engine on the Γ torus");
        let scale = direct.max_abs();
        let mut routed_gap = 0.0f64;
        for (routed, engine) in result.dalpha_dr.iter().zip(direct.dalpha_du.iter()) {
            for a in 0..3 {
                for b in 0..3 {
                    routed_gap = routed_gap.max((routed[a][b] - engine[a][b]).abs());
                }
            }
        }
        // The value: FD of the Γ-grid α^cell against tensor − Δ (theory §30.6).
        let record =
            crate::dfpt::field_raman_unrestricted::test_support::open_shell_discretization_gate(
                &cell,
                [1, 1, 1],
                &options,
                &result.dalpha_dr,
                &[(0, 0), (1, 2)],
                "periodic Raman open-shell value gate NH2 Γ",
            );
        eprintln!(
            "periodic Raman open-shell value gate (NH2 doublet, compact cell, Γ torus): |dα/du| {scale:.6e}; routed \
             vs engine {routed_gap:.3e}; |FD − tensor| {:.3e}; |Δ| {:.3e}; |FD − (tensor − Δ)| \
             {:.3e} on {:.3e}; grid residue (30.6*) {:.3e}",
            record.gap, record.residue, record.residual, record.scale, direct.metric_grid_residue
        );
        assert!(scale > 1.0e-2, "vacuous: {scale:.3e}");
        assert!(
            routed_gap <= 1.0e-12 * scale,
            "the entry is not the engine: {routed_gap:.3e}"
        );
        assert!(
            record.residual <= 1.0e-5 * record.scale,
            "the Γ-torus tensor is not the grid derivative of α^cell corrected by Δ: {:.3e}",
            record.residual
        );
    }

    // -- gate (the open-shell frozen-kernel engine): the open-shell route vs the geometry-difference route --

    /// A distorted NH₂ doublet (no symmetry; the fixture of the open-shell
    /// engine and pair gates).
    fn distorted_nh2() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 7,
                    position: [0.021, -0.013, -0.071],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.842, 0.117, 0.352],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.612, 1.734, -0.208],
                },
            ],
            0,
            2,
        )
        .expect("NH2")
    }

    /// The open-shell `dα/dR` (symmetric `2n+1` on the per-spin legs, `3N + 3`
    /// solves) vs the geometry differences of the UCPHF polarizability at
    /// steps 5e-3 and 2.5e-3 (the sweep must converge TOWARD the analytic
    /// tensor), 1e-4 relative element-wise on `|dα/dR| > 1e-3` against the
    /// Richardson sweep; the translational sum rule; a Richardson-arbitrated
    /// random contraction; `dα_αβ = dα_βα` (built for all nine, asserted).
    #[test]
    fn open_shell_analytic_raman_matches_the_geometry_difference_route() {
        let label = "NH2 doublet";
        let molecule = distorted_nh2();
        let options = tight_options();
        let calc = calculator();
        let analytic = analytic_raman_tensor(&calc, &molecule, &options).expect("open-shell Raman");
        assert!(analytic.converged, "{label}: solves");
        let ndof = 3 * molecule.len();
        assert_eq!(analytic.solve_count, 3 + ndof);
        assert_eq!(analytic.observable.id, RAMAN_DALPHA_DR_SYMMETRIC.id);
        assert_eq!(
            analytic.solve_count,
            analytic.observable.solve_count(molecule.len())
        );
        assert!(matches!(analytic.provenance, Provenance::Analytic));
        let scale = tensor_scale(&analytic.dalpha_dr);
        assert!(
            scale > 1.0e-2,
            "{label}: max|dα/dR| = {scale:.3e} (vacuous)"
        );

        let mut asym = 0.0_f64;
        for entry in &analytic.dalpha_dr {
            for a in 0..3 {
                for b in 0..3 {
                    asym = asym.max((entry[a][b] - entry[b][a]).abs());
                }
            }
        }
        let mut sum_rule = 0.0_f64;
        for gamma in 0..3 {
            for a in 0..3 {
                for b in 0..3 {
                    let mut sum = 0.0;
                    for atom in 0..molecule.len() {
                        sum += analytic.dalpha_dr[3 * atom + gamma][a][b];
                    }
                    sum_rule = sum_rule.max(sum.abs());
                }
            }
        }
        let worst_over = |fd: &[[[f64; 3]; 3]]| -> (f64, f64, (usize, usize, usize)) {
            let mut worst_rel = 0.0_f64;
            let mut worst_abs = 0.0_f64;
            let mut worst_at = (0usize, 0usize, 0usize);
            for coordinate in 0..ndof {
                for a in 0..3 {
                    for b in 0..3 {
                        let reference = analytic.dalpha_dr[coordinate][a][b];
                        let delta = (reference - fd[coordinate][a][b]).abs();
                        worst_abs = worst_abs.max(delta);
                        if reference.abs() > 1.0e-3 {
                            let rel = delta / reference.abs();
                            if rel > worst_rel {
                                worst_rel = rel;
                                worst_at = (coordinate, a, b);
                            }
                        }
                    }
                }
            }
            (worst_rel, worst_abs, worst_at)
        };
        let fd_h = dalpha_from_displaced_polarizabilities(&calc, &molecule, &options, 5.0e-3)
            .expect("FD dα/dR at h");
        let fd_h2 = dalpha_from_displaced_polarizabilities(&calc, &molecule, &options, 2.5e-3)
            .expect("FD dα/dR at h/2");
        let mut richardson = vec![[[0.0_f64; 3]; 3]; ndof];
        for coordinate in 0..ndof {
            for a in 0..3 {
                for b in 0..3 {
                    richardson[coordinate][a][b] =
                        (4.0 * fd_h2[coordinate][a][b] - fd_h[coordinate][a][b]) / 3.0;
                }
            }
        }
        let sweep = [
            (5.0e-3, worst_over(&fd_h)),
            (2.5e-3, worst_over(&fd_h2)),
            (0.0, worst_over(&richardson)),
        ];
        eprintln!(
            "the open-shell frozen-kernel engine Raman {label}: max|dα/dR| = {scale:.4e}, α↔β asymmetry {asym:.3e}, sum rule \
             {sum_rule:.3e}, solves {}",
            analytic.solve_count
        );
        for (step, (rel, abs, at)) in &sweep {
            let (c, a, b) = *at;
            let what = if *step > 0.0 {
                format!("FD step {step:.1e}")
            } else {
                "Richardson (4D_h/2 − D_h)/3".to_string()
            };
            eprintln!(
                "  {what}: worst rel {rel:.3e} at (coord {c}, {a}{b}) [analytic {:+.6e}], worst \
                 abs {abs:.3e} (abs/scale {:.3e})",
                analytic.dalpha_dr[c][a][b],
                abs / scale
            );
        }
        assert!(asym / scale <= 1.0e-9, "{label}: α↔β asymmetry {asym:.3e}");
        assert!(sum_rule <= 1.0e-8, "{label}: sum rule {sum_rule:.3e}");
        let (richardson_rel, _, _) = sweep[2].1;
        assert!(
            richardson_rel <= 1.0e-4,
            "{label}: element-wise rel {richardson_rel:.3e} vs the Richardson sweep"
        );
        let (_, abs_h, _) = sweep[0].1;
        let (_, abs_h2, _) = sweep[1].1;
        assert!(
            abs_h / scale <= 1.0e-4,
            "{label}: FD h deviates {:.3e}",
            abs_h / scale
        );
        assert!(
            abs_h2 <= 0.5 * abs_h,
            "{label}: the step sweep does not converge toward the analytic tensor \
             ({abs_h:.3e} → {abs_h2:.3e})"
        );

        // Richardson arbitration on a random direction / random weights of the
        // UCPHF polarizability (the doublet has no symmetry, so no branch
        // switching of the kind the β gate met on NO).
        let mut seed = 0x0c6f_ee1d_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as f64 / u64::MAX as f64) - 0.5
        };
        let direction: Vec<f64> = (0..ndof).map(|_| next()).collect();
        let mut weights = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in a..3 {
                let w = next();
                weights[a][b] = w;
                weights[b][a] = w;
            }
        }
        let contraction = |t: f64| -> f64 {
            let shifted = displaced(&molecule, &direction, t);
            let mut opts = options.clone();
            opts.include_derivative_buffers = false;
            let mut generated = calc
                .generate_scf_state(&shifted, opts.clone())
                .expect("displaced SCF");
            let alpha = static_polarizability_from_state(&mut generated, &opts)
                .expect("displaced α")
                .tensor;
            let mut acc = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    acc += weights[a][b] * alpha[a][b];
                }
            }
            acc
        };
        let estimate = richardson_arbitrated(contraction, 5.0e-3)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        let mut analytic_contraction = 0.0;
        for coordinate in 0..ndof {
            for a in 0..3 {
                for b in 0..3 {
                    analytic_contraction += direction[coordinate]
                        * weights[a][b]
                        * analytic.dalpha_dr[coordinate][a][b];
                }
            }
        }
        let probe_error = (analytic_contraction - estimate.richardson).abs();
        eprintln!(
            "  Richardson probe: ratio {:.4}, analytic {analytic_contraction:+.9e}, richardson \
             {:+.9e}, |Δ| = {probe_error:.3e}",
            estimate.ratio, estimate.richardson
        );
        assert!(
            analytic_contraction.abs() > 1.0e-3,
            "{label}: vacuous probe contraction"
        );
        assert!(
            probe_error <= 1.0e-6 * analytic_contraction.abs().max(scale),
            "{label}: Richardson probe error {probe_error:.3e}"
        );
    }

    // -- gate: the SECOND index assignment (design §15(c), §5 the Hellmann-Feynman index rule) --------

    /// The `3N` first-order NUCLEAR legs `U^R`, for the cross assignment only.
    ///
    /// The production route never builds these — leaving `U^R` unsolved is
    /// the entire content of the Hellmann–Feynman index choice (9 solves for
    /// any atom count instead of `3N + 3`). The solve is the analytic
    /// Hessian's own CPHF geometry step through the unified response solver, i.e. the same
    /// three lines `response::geometry_density` runs, with the leg objects
    /// (`𝔉^R`, `𝔰^R`, `U^R_oo = −½𝔰^R_oo`, `ε^R_o`) completed on top.
    fn nuclear_first_order_legs(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        generated: &mut GeneratedScfState,
        propagator: &OccVirtResponsePropagator,
        system: &ResponseSystem<f64>,
    ) -> (Vec<FirstOrderLeg>, SolveStatus) {
        crate::response::assembly_2np1::nuclear_first_order_legs(
            calculator,
            molecule,
            options,
            generated,
            propagator,
            system,
            &ResponseSolverConfig::default(),
        )
        .expect("nuclear legs")
    }

    /// design §15(c): the two `2n+1` index assignments for `dα/dR` must agree.
    ///
    /// # The full interchange, and where it lives
    ///
    /// The strict design §15(c) interchange for `(R, F, F)` is to move the
    /// Hellmann–Feynman index from `R` to `F`: solve `U^R` for the `3N`
    /// coordinates and the MIXED second-order pair `U^{(R F)}` for the `9N`
    /// direction pairs, then evaluate `E^{(RFF)}` with `F_γ` as the unsolved
    /// index. An `(R, F)` pair needs `frozen_pair_objects` to answer with
    /// `F^{(RF)}_frozen`, `S^{(RF)}` and the density partners
    /// `F^{(R)}_P[P^F]`, `F^{(F)}_P[P^R]`; the first is the mixed table, the
    /// second and fourth are proven zeros, and the third is the frozen-kernel
    /// Jet (`crate::response::kernel_jet`) — so that assignment is now built
    /// and gated in
    /// [`the_strict_interchange_with_the_hf_index_on_a_field_slot_agrees`],
    /// at `9N` extra solves on top of `3N`. It was unreachable while
    /// `fock_p([R],[X])` refused (typed, second-order frozen Jet Fock); nothing was ever
    /// stubbed with zeros in the meantime.
    ///
    /// # What this test asserts (design §5, the weaker independent form)
    ///
    /// The SYMMETRIC `2n+1` form on THREE solved legs — `U^R` for all `3N`
    /// coordinates plus the three `U^F` — against the production
    /// Hellmann–Feynman form. The two share only the frozen objects
    /// (`F^{(F_γR)}`, `½B_R`, `F_R`, `dS/dR`); everything else is different
    /// arithmetic: the production form contracts the SOLVED second-order pair
    /// `P^{(FF)}`/`W^{(FF)}` against `F_R` and `dS/dR`, while this one never
    /// forms `U^{(FF)}` at all and instead pays `3N` `U^R` solves and the
    /// `⟨P^R, g[P^{F_α}, P^{F_β}]⟩` trilinear. An error in the `U^{(FF)}`
    /// pair, in `W^{(FF)}`, or in the Hellmann–Feynman term list cannot
    /// survive both.
    ///
    /// # Cost
    ///
    /// Water (`N = 3`): production `3 + 6 = 9` solves; the cross assembly
    /// `3 + 3N = 12` solves, i.e. 21 in total plus two SCFs. The refused full
    /// interchange (HF index on an `F` slot) would have been
    /// `3N (U^R) + 3 (U^F) + 9N (U^{(RF)}) = 39` solves for the same
    /// molecule — `RAMAN_DALPHA_DR` with
    /// `HfIndexPolicy::HellmannFeynman { index: 1 }` and
    /// `second_order_pairs = [(0, 2)]` counts exactly that.
    #[test]
    fn the_two_index_assignments_agree() {
        let calc = calculator();
        let molecule = water();
        let nat = molecule.len();
        let ndof = 3 * nat;

        // (1) The production assignment: HF index = R, 9 solves, no U^R.
        let production =
            analytic_raman_tensor(&calc, &molecule, &tight_options()).expect("production dα/dR");
        assert!(production.converged, "production solves");
        assert_eq!(production.observable.id, RAMAN_DALPHA_DR.id);
        assert!(
            matches!(
                production.observable.hf_index_policy,
                HfIndexPolicy::HellmannFeynman { index: 0 }
            ),
            "the reported assignment is {:?}, not the R slot",
            production.observable.hf_index_policy
        );
        // The reported count must be the one the catalogue row implies — not
        // a literal that happens to match on a 3-atom molecule.
        assert_eq!(
            production.solve_count,
            production.observable.solve_count(nat)
        );
        assert_eq!(production.solve_count, 9);
        assert_ne!(production.solve_count, ndof + 3);

        // (2) The cross assignment: the symmetric 2n+1 form, all three legs
        // solved (3 U^F + 3N U^R).
        let mut options = tight_options();
        options.include_derivative_buffers = true;
        let mut generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let (propagator, system) = restricted_system(&generated).expect("response system");
        let (polarizability, first_order) = static_polarizability_and_response_with_config(
            &mut generated,
            &options,
            &ResponseSolverConfig::default(),
        )
        .expect("U^F");
        let density_total = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        let field_operators =
            field_coupling_operators(&mut generated.scc_potential, &density_total).expect("h^F");
        let amplitudes = first_order
            .u_restricted
            .clone()
            .expect("restricted field amplitudes");
        let field_legs = field_first_order_legs_from_parts(
            &mut generated,
            &options,
            &propagator,
            &field_operators,
            &first_order.dp_dfield,
            &amplitudes,
        )
        .expect("field legs");
        let (nuclear_legs, nuclear_status) = nuclear_first_order_legs(
            &calc,
            &molecule,
            &options,
            &mut generated,
            &propagator,
            &system,
        );
        let cross_solve_count = 3 + ndof;
        let status = SolveStatus {
            converged: polarizability.converged,
            max_residual: polarizability.max_cg_residual,
            iterations: polarizability.iterations,
        }
        .and(nuclear_status);
        assert!(status.converged, "cross-assignment solves");

        let mut field_geometry: Vec<Vec<Matrix>> = Vec::with_capacity(3);
        for axis in 0..3 {
            field_geometry.push(
                field_geometry_frozen_fock(&calc, &molecule, &options, &mut generated, axis)
                    .expect("F^(FR)"),
            );
        }
        // `g[P^{F_α}, P^{F_β}]` depends only on the two kernel slots — hoisted
        // out of the coordinate loop (9 builds, not 9·3N).
        let mut g_pairs: Vec<Matrix> = Vec::with_capacity(9);
        for alpha in 0..3 {
            for beta in 0..3 {
                g_pairs.push(
                    restricted_g_bilinear(
                        &generated.electronic_state,
                        &generated.scc_potential,
                        &options,
                        &field_legs[alpha].density,
                        &field_legs[beta].density,
                    )
                    .expect("g[P^F, P^F]"),
                );
            }
        }
        let mut kernel_geometry: Vec<((usize, usize), Vec<f64>)> = Vec::with_capacity(6);
        for alpha in 0..3 {
            for beta in alpha..3 {
                kernel_geometry.push((
                    (alpha, beta),
                    coupling_geometry_bilinear(
                        &calc,
                        &molecule,
                        &options,
                        &generated,
                        &field_legs[alpha].density,
                        &field_legs[beta].density,
                    )
                    .expect("B_R"),
                ));
            }
        }

        let mut cross = vec![[[0.0_f64; 3]; 3]; ndof];
        for coordinate in 0..ndof {
            for alpha in 0..3 {
                for beta in 0..3 {
                    let key = if alpha <= beta {
                        (alpha, beta)
                    } else {
                        (beta, alpha)
                    };
                    let bilinear = &kernel_geometry
                        .iter()
                        .find(|(axes, _)| *axes == key)
                        .expect("kernel-geometry pair")
                        .1;
                    // Slot order (R, F_α, F_β); slot `i` of a pair array
                    // carries the pair COMPLEMENTARY to `i`, so
                    //   f_ab[0] = F^{(F_αF_β)} = 0  (both fields, proven)
                    //   f_ab[1] = F^{(R F_β)}
                    //   f_ab[2] = F^{(R F_α)}
                    //   fp[0]   = ⟨P^{F_α}, F^{(R)}_P[P^{F_β}]⟩ = ½·B_R
                    // — the SAME frozen objects the production HF form uses,
                    // in different slots.
                    let frozen = ThirdOrderFrozen {
                        kinds: [
                            PerturbationKind::NuclearDisplacement,
                            PerturbationKind::ElectricField,
                            PerturbationKind::ElectricField,
                        ],
                        e_abc: None,
                        f_ab: [
                            None,
                            Some(field_geometry[beta][coordinate].clone()),
                            Some(field_geometry[alpha][coordinate].clone()),
                        ],
                        s_ab: [None, None, None],
                        s_abc: None,
                        fp: [Some(0.5 * bilinear[coordinate]), None, None],
                        f_ab_trace: [None, None, None],
                        w_s_abc: None,
                        provenance: Provenance::Analytic,
                    };
                    let g_ab = &g_pairs[3 * alpha + beta];
                    let mut g = |x: &Matrix, y: &Matrix| -> Result<Matrix> {
                        debug_assert!(
                            std::ptr::eq(x, &field_legs[alpha].density)
                                && std::ptr::eq(y, &field_legs[beta].density),
                            "the symmetric assembly changed which densities it contracts \
                             through g[·,·]"
                        );
                        Ok(g_ab.clone())
                    };
                    let e3 = third_derivative(
                        &propagator,
                        [
                            &nuclear_legs[coordinate],
                            &field_legs[alpha],
                            &field_legs[beta],
                        ],
                        &frozen,
                        &mut g,
                        status,
                        &AssemblyOptions::default(),
                    )
                    .expect("symmetric E^(RFF)");
                    // α = −∂²E/∂F², hence dα/dR = −E^{(RFF)}.
                    cross[coordinate][alpha][beta] = -e3;
                }
            }
        }

        let scale = tensor_scale(&production.dalpha_dr);
        let mut worst = 0.0_f64;
        let mut worst_at = (0usize, 0usize, 0usize);
        for coordinate in 0..ndof {
            for alpha in 0..3 {
                for beta in 0..3 {
                    let delta = (production.dalpha_dr[coordinate][alpha][beta]
                        - cross[coordinate][alpha][beta])
                        .abs();
                    if delta > worst {
                        worst = delta;
                        worst_at = (coordinate, alpha, beta);
                    }
                }
            }
        }
        let (c, a, b) = worst_at;
        eprintln!(
            "analytic production β interchange gate water: HF-index-R (production, {} solves) vs symmetric 2n+1 \
             ({cross_solve_count} solves): max|Δ| = {worst:.3e}, relative {:.3e} \
             (max|dα/dR| = {scale:.4e}); worst at (coord {c}, {a}{b}) \
             production {:+.9e} vs cross {:+.9e}; worst CG residual \
             {:.3e}",
            production.solve_count,
            worst / scale,
            production.dalpha_dr[c][a][b],
            cross[c][a][b],
            status.max_residual,
        );
        assert!(scale > 1.0e-2, "vacuous max|dα/dR| = {scale:.3e}");
        assert!(
            worst / scale <= 1.0e-8,
            "the two 2n+1 index assignments disagree by {:.3e} (relative)",
            worst / scale
        );
    }

    /// design §15(c), the STRICT interchange for `(R, F, F)` — the assignment
    /// [`the_two_index_assignments_agree`] documents as unreachable while
    /// `fock_p([R],[X])` refused: the Hellmann–Feynman index moves from `R`
    /// to `F_β`. Solve `U^{R_c}` (`3N`) and the MIXED pair `U^{(R_c F_α)}`
    /// (`9N`, through [`frozen_pair_objects`] on a
    /// [`JetFrozenAdapter`](crate::response::perturbation::JetFrozenAdapter)
    /// carrying the mixed table: `F^{(RF)}` from it, `S^{(RF)} = None`,
    /// `F^{(R)}_P[P^{F_α}]` from the frozen-kernel Jet, `F^{(F)}_P[P^R] = 0`),
    /// then evaluate `E^{(R_c F_α F_β)}` in the HF form with `F_β` never
    /// solved and compare with the production HF-index-`R` tensor. The two
    /// routes share only the frozen objects; `U^{(RF)}`, `W^{(RF)}`, the
    /// second-order multiplier and the HF term list on a field index are all
    /// exercised here for the first time.
    ///
    /// Cost on water: `3 + 3N + 9N = 39` solves, as the interchange docs predicted.
    #[test]
    fn the_strict_interchange_with_the_hf_index_on_a_field_slot_agrees() {
        use crate::response::assembly_2np1::{FrozenFirstOrder, third_derivative_hf};
        use crate::response::perturbation::{
            JetFrozenAdapter, MixedFieldGeometry, ResponseContext,
        };
        use crate::response::second_order::second_order_pair_response;
        let calc = calculator();
        let molecule = water();
        let nat = molecule.len();
        let ndof = 3 * nat;
        let production =
            analytic_raman_tensor(&calc, &molecule, &tight_options()).expect("production dα/dR");
        assert!(production.converged, "production solves");

        let mut options = tight_options();
        options.include_derivative_buffers = true;
        let config = ResponseSolverConfig::default();
        let mut generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let (propagator, system) = restricted_system(&generated).expect("response system");
        let finished = second_order_field_responses_from_state(&mut generated, &options, &config)
            .expect("U^F");
        let field_legs = field_first_order_legs(&mut generated, &options, &propagator, &finished)
            .expect("field legs");
        let (nuclear_legs, nuclear_status) = nuclear_first_order_legs(
            &calc,
            &molecule,
            &options,
            &mut generated,
            &propagator,
            &system,
        );
        let legs_status = SolveStatus {
            converged: finished.polarizability.converged,
            max_residual: finished.polarizability.max_cg_residual,
            iterations: finished.polarizability.iterations,
        }
        .and(nuclear_status);
        assert!(legs_status.converged, "first-order solves");
        let mixed = MixedFieldGeometry::build(&calc, &molecule, &options, &mut generated)
            .expect("F^(FR) table");
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");

        let mut interchange = vec![[[0.0_f64; 3]; 3]; ndof];
        let mut solves = 3 + ndof;
        let mut worst_pair_residual = 0.0_f64;
        for coordinate in 0..ndof {
            let r_id = nuclear_legs[coordinate].id;
            for alpha in 0..3 {
                let f_alpha = field_legs[alpha].id;
                // The frozen objects of the pair and the kernel traces of the
                // three tuples `(R_c, F_α, F_β)`, all from the Jet.
                let (frozen_pair, traces) = {
                    let context = ResponseContext {
                        calculator: &calc,
                        molecule: &molecule,
                        options: &options,
                        state: &generated,
                        density: &density,
                    };
                    let jet = JetFrozenAdapter::new(&context).with_mixed_field_geometry(&mixed);
                    let frozen_pair = frozen_pair_objects(
                        Some(&jet),
                        r_id,
                        f_alpha,
                        &nuclear_legs[coordinate].density,
                        &field_legs[alpha].density,
                    )
                    .expect("(R, F) frozen objects");
                    let traces: Vec<[Option<f64>; 3]> = (0..3)
                        .map(|beta| {
                            ThirdOrderFrozen::kernel_traces_from_jet(
                                &jet,
                                [r_id, f_alpha, field_legs[beta].id],
                                [
                                    &nuclear_legs[coordinate].density,
                                    &field_legs[alpha].density,
                                    &field_legs[beta].density,
                                ],
                            )
                            .expect("kernel traces")
                        })
                        .collect();
                    (frozen_pair, traces)
                };
                let response = second_order_pair_response(
                    &mut generated,
                    &options,
                    &config,
                    &propagator,
                    &system,
                    &nuclear_legs[coordinate],
                    &field_legs[alpha],
                    &frozen_pair,
                )
                .expect("U^(RF)");
                solves += 1;
                worst_pair_residual = worst_pair_residual.max(response.report.max_residual);
                let pair = second_order_pair_objects(
                    &mut generated,
                    &options,
                    &propagator,
                    &system,
                    &nuclear_legs[coordinate],
                    &field_legs[alpha],
                    &frozen_pair,
                    &response,
                )
                .expect("pair objects");
                for beta in 0..3 {
                    let hf = FrozenFirstOrder {
                        kind: PerturbationKind::ElectricField,
                        fock: Some(finished.field_operators[beta].clone()),
                        overlap: None,
                        provenance: Provenance::Analytic,
                    };
                    // Slot order (R_c, F_α, F_β): f_ab[0] = F^{(F_αF_β)} = 0,
                    // f_ab[1] = F^{(R F_β)}, f_ab[2] = F^{(R F_α)}; fp from the Jet.
                    let frozen = ThirdOrderFrozen {
                        kinds: [
                            PerturbationKind::NuclearDisplacement,
                            PerturbationKind::ElectricField,
                            PerturbationKind::ElectricField,
                        ],
                        e_abc: None,
                        f_ab: [
                            None,
                            Some(mixed.column(beta, coordinate).expect("F^(RF_β)").clone()),
                            Some(mixed.column(alpha, coordinate).expect("F^(RF_α)").clone()),
                        ],
                        s_ab: [None, None, None],
                        s_abc: None,
                        fp: traces[beta],
                        f_ab_trace: [None, None, None],
                        w_s_abc: None,
                        provenance: Provenance::Analytic,
                    };
                    let e3 = third_derivative_hf(
                        &propagator,
                        &nuclear_legs[coordinate],
                        &field_legs[alpha],
                        &pair,
                        &hf,
                        &frozen,
                        legs_status,
                        &AssemblyOptions::default(),
                    )
                    .expect("HF-form E^(R F_α F_β) with the HF index on F_β");
                    // α = −∂²E/∂F², hence dα/dR = −E^{(RFF)}.
                    interchange[coordinate][alpha][beta] = -e3;
                }
            }
        }
        assert_eq!(solves, 3 + 3 * nat + 9 * nat);

        let scale = tensor_scale(&production.dalpha_dr);
        let mut worst = 0.0_f64;
        let mut worst_at = (0usize, 0usize, 0usize);
        for coordinate in 0..ndof {
            for alpha in 0..3 {
                for beta in 0..3 {
                    let delta = (production.dalpha_dr[coordinate][alpha][beta]
                        - interchange[coordinate][alpha][beta])
                        .abs();
                    if delta > worst {
                        worst = delta;
                        worst_at = (coordinate, alpha, beta);
                    }
                }
            }
        }
        let (c, a, b) = worst_at;
        eprintln!(
            "analytic production β interchange gate (strict) water: HF-index-R (production, {} solves) vs HF-index-F_β \
             ({solves} solves, U^(RF) pairs): max|Δ| = {worst:.3e}, relative {:.3e} \
             (max|dα/dR| = {scale:.4e}); worst at (coord {c}, {a}{b}) production {:+.9e} vs \
             interchange {:+.9e}; worst pair CG residual {worst_pair_residual:.3e}",
            production.solve_count,
            worst / scale,
            production.dalpha_dr[c][a][b],
            interchange[c][a][b],
        );
        assert!(scale > 1.0e-2, "vacuous max|dα/dR| = {scale:.3e}");
        assert!(
            worst / scale <= 1.0e-8,
            "the strict interchange disagrees with production by {:.3e} (relative)",
            worst / scale
        );
    }
}
