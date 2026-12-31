// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Frozen-density Hessian for implicit solvation: ANALYTIC for ALPB (stage
//! The generic solvation value paths), SEMI-ANALYTIC (an FD row) for CPCM-X.
//!
//! The frozen-density Hessian is `∂²G_solv/∂R²` at FIXED `P`, i.e. the outer
//! geometry derivative of the frozen-`P` gradient row. That row is not simply
//! the fixed-CHARGE gradient: at fixed density the Mulliken charges still move
//! with the geometry, through the overlap.
//!
//! ```text
//!   G_solv(R) = G( q(P₀, S(R)), R )
//!   dG/dR|_P  = ∂G/∂R|_q  +  (∂G/∂q)·(dq/dR|_P)
//! ```
//!
//! # The analytic ALPB block (design §1.3 (the generic solvation value paths), development record §4 class B)
//!
//! Differentiating the row once more at fixed `P`, with `v = ∂G/∂q = Aq`,
//! `q_a = dq/dR_a|_P` and `q_ab = d²q/dR_a dR_b|_P`:
//!
//! ```text
//!   d²G/dR_a dR_b |_P = ∂²G/∂R_a∂R_b|_q                  (i)   fixed-charge Hessian
//!                     + (∂v/∂R_a|_q)·q_b + (∂v/∂R_b|_q)·q_a  (ii)  operator × charge cross
//!                     + q_aᵀ A q_b                        (iii) charge × charge
//!                     + v·q_ab                            (iv)  charge second derivative
//! ```
//!
//! (i) and the `∂v/∂R|_q` of (ii) are read off second-order Jets through the
//! whole solvation chain — Born radii, smoothed surface quadrature,
//! hydrogen-bond diagonal, shape descriptor, P16 pairs, CDS — with no chain
//! rule written by hand ([`crate::solvation::gb::fixed_charge_atom_block`],
//! [`crate::solvation::gb::fixed_charge_pair_block`]); (iii) is a contraction
//! of the production operator with the stored fixed-P Mulliken response, and
//! (iv) is the single adjoint contraction of the raw-overlap Hessian with the
//! row-weighted density that every other charge-family term already uses
//! ([`crate::hessian::overlap::atomic_charge_adjoint_overlap_hessian`]). Every
//! piece is symmetric by construction, and the block is returned WITHOUT a
//! symmetrization (its measured antisymmetry is a gate, not a thing to hide).
//!
//! Cost: `N` three-direction and `N(N−1)/2` six-direction second-order Jets
//! through the model (rayon over atoms and pairs) plus one overlap-Hessian
//! contraction — against the `6N` displaced SCF-state generations of the FD
//! row it replaces.
//!
//! # The FD route, kept as a cross gate (design §15(a))
//!
//! `alpb_frozen_density_hessian_fd` is the historical semi-analytic block —
//! the outer central difference of the analytic row, with the SASA `C¹` floor
//! that a stencil straddling a smoothing-shell edge carries. It has no
//! production caller any more: ALPB dispatches to the analytic block since
//! the generic solvation value paths, and CPCM (both the plain core and CPCM-X) since the apparent
//! surface charge became a Jet (design §11b, review item the Jet-valued CPCM-X charges). It is compiled
//! for tests only, where it remains the cross gate of the analytic block
//! (`jet::alpb_slice` gate 7, ≤ 1e-5 Eh/bohr² on an end-margin orientation).

use rayon::prelude::*;

// The FD oracle chain (`frozen_charges` → `alpb_frozen_gradient_row` →
// `alpb_frozen_density_hessian_fd`) is test-only since every production
// solvation block became analytic; its inputs are imported with it.
#[cfg(test)]
use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
#[cfg(test)]
use crate::hessian::frozen_row::{frozen_row_fd_hessian, symmetrize};
use crate::hessian::overlap::{RawOverlapHessianContext, atomic_charge_adjoint_overlap_hessian};
#[cfg(test)]
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::solvation::{SolvationMethod, SolvationRequest};

/// The frozen-P Mulliken charges of a reference density at a geometry, with
/// their fixed-P geometry response `dq[target][moved][axis]`.
struct FrozenCharges {
    charges: Vec<f64>,
    /// `dq[target][moved][axis] = dq_target/dR_{moved,axis}|_P`.
    derivatives: Vec<Vec<[f64; 3]>>,
}

/// Rebuild the Mulliken charges from the reference density `P₀` and THIS
/// geometry's overlap, plus their fixed-`P` response through the stored
/// full-chain overlap derivatives.
#[cfg(test)]
fn frozen_charges(
    molecule: &Molecule,
    generated: &GeneratedScfState,
    density: &Matrix,
) -> Result<FrozenCharges> {
    let state = &generated.electronic_state;
    let missing = |what: &str| GxtbError::InvalidInput(format!("ALPB frozen row: missing {what}"));
    let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let overlap_derivatives = state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivatives"))?;
    let potential = &generated.scc_potential;
    let ao_shell = &potential.ao_shell;
    let shells = &potential.shells;
    let nat = molecule.len();

    let reference_populations: Vec<f64> = shells
        .iter()
        .map(|shell| shell.reference_occupation)
        .collect();
    let shell_atoms: Vec<usize> = shells.iter().map(|shell| shell.atom_index).collect();
    let shell_charges =
        crate::mulliken_shell_charges(&reference_populations, density, overlap, ao_shell)?;
    let charges = crate::mulliken_atomic_charges(&shell_charges, &shell_atoms, nat)?;
    // TWO LAYOUTS exist for the same quantity in this codebase, and they are
    // transposes of one another:
    //   `build_mulliken_atomic_charge_derivatives` → `[3·nat component][atom]`
    //   `add_atom_charge_response_gradient`        → `[target atom][moved atom][axis]`
    // The transpose is written out rather than fused into the loop so the
    // direction is visible: getting it backwards gives a gradient that is
    // smooth, the right magnitude, and wrong, because the matrix is nearly
    // symmetric for a small molecule.
    let flat = crate::integrals::build_mulliken_atomic_charge_derivatives(
        density,
        overlap_derivatives,
        ao_shell,
        &shell_atoms,
        nat,
    )?;
    let mut derivatives = vec![vec![[0.0f64; 3]; nat]; nat];
    for (component, row) in flat.iter().enumerate() {
        let (moved, axis) = (component / 3, component % 3);
        for (target, value) in row.iter().enumerate() {
            derivatives[target][moved][axis] = *value;
        }
    }
    Ok(FrozenCharges {
        charges,
        derivatives,
    })
}

fn geometry(molecule: &Molecule) -> (Vec<[f64; 3]>, Vec<u8>) {
    (
        molecule.atoms().iter().map(|atom| atom.position).collect(),
        molecule
            .atoms()
            .iter()
            .map(|atom| atom.atomic_number)
            .collect(),
    )
}

/// The analytic frozen-`P` solvation gradient row at one geometry (both
/// models).
///
/// `density` is the REFERENCE density `P₀`; the charges are rebuilt from it and
/// the displaced geometry's overlap, which is what makes this a frozen-`P` row
/// rather than a frozen-CHARGE one.
#[cfg(test)]
pub(crate) fn alpb_frozen_gradient_row(
    molecule: &Molecule,
    generated: &GeneratedScfState,
    density: &Matrix,
    request: &SolvationRequest,
) -> Result<Vec<f64>> {
    let frozen = frozen_charges(molecule, generated, density)?;
    let (positions, atomic_numbers) = geometry(molecule);
    let solvation_state =
        crate::solvation::build_solvation_state(request, &positions, &atomic_numbers)?;

    let mut gradient = crate::solvation::solvation_gradient(
        request,
        &positions,
        &atomic_numbers,
        &frozen.charges,
    )?;
    // The `(∂G/∂q)·(dq/dR|_P)` leg. Omitting it would leave the row equal to
    // the fixed-CHARGE gradient, which is a different derivative — smooth,
    // plausible, and not the one the frozen Hessian needs.
    crate::calculator::add_atom_charge_response_gradient(
        &mut gradient,
        &solvation_state.charge_potential(&frozen.charges),
        &frozen.derivatives,
    )?;
    Ok(gradient.iter().flat_map(|g| g.iter().copied()).collect())
}

/// SEMI-ANALYTIC frozen-density solvation Hessian: the outer central
/// difference of [`alpb_frozen_gradient_row`] (both models). The production
/// block for CPCM-X and the cross-gate reference for the analytic ALPB block.
#[cfg(test)]
pub(crate) fn alpb_frozen_density_hessian_fd(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
    fd_step: f64,
) -> Result<Matrix> {
    let Some(request) = options.solvation.clone() else {
        return Ok(Matrix::zeros(3 * molecule.len(), 3 * molecule.len()));
    };
    let raw = frozen_row_fd_hessian(
        calculator,
        molecule,
        options,
        fd_step,
        &|mol: &Molecule, generated: &GeneratedScfState| {
            alpb_frozen_gradient_row(mol, generated, density, &request)
        },
    )?;
    symmetrize(&raw)
}

/// ANALYTIC frozen-density ALPB Hessian (the generic solvation value paths): the four-term assembly
/// of the module header on the reference state, with the Jet pieces from
/// `solvation::gb` and the `v·q_ab` adjoint from the raw-overlap Hessian
/// `context`. Unsymmetrized (see the module header).
///
/// # Errors
/// A CPCM-X request is refused: its apparent surface charge is not a Jet
/// (design §11b, review item the Jet-valued CPCM-X charges), and the dispatch
/// [`alpb_frozen_density_hessian`] routes CPCM-X to the FD block instead.
/// That makes this an APPLICABILITY refusal in the sense of design §15(h2) —
/// the observable is still produced by the other route — so it is
/// `InvalidInput` naming the stage, not a `NotImplemented` (which would be
/// false about the crate). A state without derivative buffers is refused as
/// the FD row refuses it.
/// Test-only convenience: regenerates a derivative-buffered state and a
/// context for [`alpb_frozen_density_hessian_analytic_from_charges`]. The
/// production dispatch (`hessian::frozen_total`) calls the `_from_charges`
/// core directly with the state it already holds.
#[cfg(test)]
pub(crate) fn alpb_frozen_density_hessian_analytic(
    molecule: &Molecule,
    generated: &GeneratedScfState,
    context: &RawOverlapHessianContext,
    density: &Matrix,
    request: &SolvationRequest,
) -> Result<Matrix> {
    let frozen = frozen_charges(molecule, generated, density)?;
    alpb_frozen_density_hessian_analytic_from_charges(
        molecule,
        context,
        density,
        request,
        &frozen.charges,
        &frozen.derivatives,
    )
}

/// [`alpb_frozen_density_hessian_analytic`] with the frozen-`P` Mulliken
/// charges and their fixed-`P` response handed in (`charge_derivatives`
/// laid out `[target][moved][axis]`, the layout of
/// `ElectronicState::charge_atom_derivatives`) — the entry a caller that
/// already holds the converged state's own charge buffers uses, so the
/// `frozen_total` hook needs no `GeneratedScfState` at all. Same refusal
/// for CPCM-X.
pub(crate) fn alpb_frozen_density_hessian_analytic_from_charges(
    molecule: &Molecule,
    context: &RawOverlapHessianContext,
    density: &Matrix,
    request: &SolvationRequest,
    charges: &[f64],
    charge_derivatives: &[Vec<[f64; 3]>],
) -> Result<Matrix> {
    let nat = molecule.len();
    let ndof = 3 * nat;
    if charges.len() != nat || charge_derivatives.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "analytic frozen ALPB block: frozen charges".to_string(),
            expected: format!("{nat} charges and {nat} charge-response rows"),
            actual: format!(
                "{} charges and {} rows",
                charges.len(),
                charge_derivatives.len()
            ),
        });
    }
    let frozen = FrozenCharges {
        charges: charges.to_vec(),
        derivatives: charge_derivatives.to_vec(),
    };
    let (positions, atomic_numbers) = geometry(molecule);
    let model: &crate::solvation::AlpbModel = &request.model;
    let grid = request.grid_size;
    let state = crate::solvation::build_solvation_state(request, &positions, &atomic_numbers)?;

    if request
        .cpcmx
        .as_ref()
        .is_some_and(|x| x.mode == crate::solvation::cpcmx::CpcmxMode::SelfConsistent)
    {
        let mut hessian = crate::solvation::cpcmx::frozen_hessian(
            request,
            &positions,
            &atomic_numbers,
            charges,
            charge_derivatives,
        )?;
        let adjoint = atomic_charge_adjoint_overlap_hessian(
            context,
            density,
            &state.charge_potential(charges),
        )?;
        hessian.add_assign(&adjoint)?;
        return Ok(hessian);
    }

    // (i) + the ∂v/∂R of (ii): one three-direction Jet per atom, one
    // six-direction Jet per pair (independent → rayon).
    let atom_block = |atom| {
        let evaluate = match request.method {
            SolvationMethod::Alpb => crate::solvation::gb::fixed_charge_atom_block,
            SolvationMethod::Cpcm => crate::solvation::cpcm::fixed_charge_atom_block,
        };
        evaluate(
            model,
            &positions,
            &atomic_numbers,
            &frozen.charges,
            atom,
            grid,
        )
    };
    // A CPCM cavity carries dense matrices of Jets; bound peak memory by
    // evaluating its blocks serially. ALPB retains its inexpensive parallel loop.
    let atom_blocks: Vec<([[f64; 3]; 3], Vec<[f64; 3]>)> = match request.method {
        SolvationMethod::Alpb => (0..nat)
            .into_par_iter()
            .map(atom_block)
            .collect::<Result<_>>()?,
        SolvationMethod::Cpcm => (0..nat).map(atom_block).collect::<Result<_>>()?,
    };
    let pairs: Vec<(usize, usize)> = (0..nat).flat_map(|a| (0..a).map(move |b| (a, b))).collect();
    let pair_block = |&(a, b): &(usize, usize)| {
        let evaluate = match request.method {
            SolvationMethod::Alpb => crate::solvation::gb::fixed_charge_pair_block,
            SolvationMethod::Cpcm => crate::solvation::cpcm::fixed_charge_pair_block,
        };
        evaluate(
            model,
            &positions,
            &atomic_numbers,
            &frozen.charges,
            a,
            b,
            grid,
        )
    };
    let pair_blocks: Vec<[[f64; 3]; 3]> = match request.method {
        SolvationMethod::Alpb => pairs.par_iter().map(pair_block).collect::<Result<_>>()?,
        SolvationMethod::Cpcm => pairs.iter().map(pair_block).collect::<Result<_>>()?,
    };

    let mut hessian = Matrix::zeros(ndof, ndof);
    for (atom, (block, _)) in atom_blocks.iter().enumerate() {
        for alpha in 0..3 {
            for beta in 0..3 {
                hessian[(3 * atom + alpha, 3 * atom + beta)] += block[alpha][beta];
            }
        }
    }
    for (&(a, b), block) in pairs.iter().zip(pair_blocks.iter()) {
        for alpha in 0..3 {
            for beta in 0..3 {
                hessian[(3 * a + alpha, 3 * b + beta)] += block[alpha][beta];
                hessian[(3 * b + beta, 3 * a + alpha)] += block[alpha][beta];
            }
        }
    }

    // `dv[a][A] = ∂v_A/∂R_a|_q` and `dq[a][A] = dq_A/dR_a|_P`, both `[3N][atom]`.
    let mut dv = vec![vec![0.0f64; nat]; ndof];
    for (atom, (_, potential_gradient)) in atom_blocks.iter().enumerate() {
        for (target, gradient) in potential_gradient.iter().enumerate() {
            for alpha in 0..3 {
                dv[3 * atom + alpha][target] = gradient[alpha];
            }
        }
    }
    let mut dq = vec![vec![0.0f64; nat]; ndof];
    for (target, per_moved) in frozen.derivatives.iter().enumerate() {
        for (moved, component) in per_moved.iter().enumerate() {
            for axis in 0..3 {
                dq[3 * moved + axis][target] = component[axis];
            }
        }
    }
    // (iii): `A q_b` for every b, then the contraction with `q_a`.
    let a_dq: Vec<Vec<f64>> = dq
        .iter()
        .map(|column| state.charge_potential(column))
        .collect();
    for a in 0..ndof {
        for b in 0..ndof {
            let mut cross = 0.0;
            let mut quadratic = 0.0;
            for atom in 0..nat {
                cross += dv[a][atom] * dq[b][atom] + dv[b][atom] * dq[a][atom];
                quadratic += dq[a][atom] * a_dq[b][atom];
            }
            hessian[(a, b)] += cross + quadratic;
        }
    }

    // (iv): `Σ_A v_A d²q_A` as ONE adjoint contraction.
    let potential = state.charge_potential(&frozen.charges);
    let adjoint = atomic_charge_adjoint_overlap_hessian(context, density, &potential)?;
    hessian.add_assign(&adjoint)?;
    Ok(hessian)
}

/// The frozen-density solvation Hessian block the total assembles — analytic
/// for ALPB (the generic solvation value paths) and, since the Jet-valued CPCM-X charges follow-up, for CPCM and both
/// CPCM-X modes; the FD row is reached only through the test-only oracle.
///
/// The signature is the historical one (a reference density and the FD
/// step). For ALPB the analytic block needs the reference state's derivative
/// buffers and a raw-overlap Hessian context, which the caller
/// (`frozen_total`) already holds but does not pass through this signature,
/// so they are rebuilt here from `options` — one SCF state at the reference
/// geometry (deterministic, the same `S` and `dS` the caller has) and one
/// context — against the `6N` displaced states of the FD row. The
/// `frozen_total` hook that passes them in, and relabels the row's
/// `Provenance` as analytic, is a documented follow-up outside this file.
/// Test-only dispatch by solvation method (ALPB analytic / CPCM-X FD row);
/// production dispatches in `hessian::frozen_total` without a second SCF.
#[cfg(test)]
pub(crate) fn alpb_frozen_density_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
    fd_step: f64,
) -> Result<Matrix> {
    let Some(request) = options.solvation.clone() else {
        return Ok(Matrix::zeros(3 * molecule.len(), 3 * molecule.len()));
    };
    match request.method {
        SolvationMethod::Alpb => {
            let mut scf = options.clone();
            scf.include_derivative_buffers = true;
            let generated = calculator.generate_scf_state(molecule, scf)?;
            let context = RawOverlapHessianContext::build(
                calculator.parameters(),
                molecule,
                options,
                fd_step,
            )?;
            alpb_frozen_density_hessian_analytic(molecule, &generated, &context, density, &request)
        }
        SolvationMethod::Cpcm => {
            alpb_frozen_density_hessian_fd(calculator, molecule, options, density, fd_step)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hessian::numerical::numerical_hessian;
    use crate::hessian::{HessianOptions, relaxed_total};
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    const PARAMETERS: &str = "data/parameters";

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).expect("parameters"))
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
        .expect("water")
    }

    fn solvated_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.solvation =
            Some(SolvationRequest::from_solvent_name(PARAMETERS, "water").expect("solvent"));
        options
    }

    /// ATTRIBUTION probe: frozen-only against relaxed, gas phase against
    /// solvated.
    ///
    /// The total did not show the error twice here — wiring the frozen block made it
    /// WORSE (9.6e-3 → 3.4e-2), and adding the `F_R` row barely moved it — which
    /// is the same pattern the periodic D4 work hit. A total cannot say which
    /// SIDE is wrong. These four numbers can:
    ///
    ///   - `frozen` far off with `relaxed` close is the NORMAL shape: the
    ///     response is doing its job.
    ///   - `relaxed` no better than `frozen` means the response never saw the
    ///     solvation channel, which is a CPSCF-kernel or `F_R` fault and not a
    ///     frozen one, because a correct response can only IMPROVE on the
    ///     frozen Hessian.
    ///
    /// Since the generic solvation value paths the solvated case runs through the ANALYTIC frozen block and
    /// the analytic `charge.alpb` `F_R` row; the numerical reference (a
    /// central difference of the full gradient at `5e-3`) carries the SASA
    /// `C¹` floor, which is what the solvated bound below measures.
    #[test]
    fn alpb_hessian_attribution_probe() {
        let calc = calculator();
        let molecule = water();
        for (label, options) in [
            ("gas phase", GeneratedScfOptions::default()),
            ("water", solvated_options()),
        ] {
            let mut scf = options.clone();
            scf.include_derivative_buffers = true;
            let mut generated = calc
                .generate_scf_state(&molecule, scf.clone())
                .expect("scf state");
            let relaxed = relaxed_total::relaxed_density_hessian_fd_fr(
                &calc,
                &molecule,
                &scf,
                &mut generated,
                1.0e-3,
                1.0e-3,
                &crate::response::ResponseSolverConfig::default(),
            )
            .expect("relaxed");
            let reference = numerical_hessian(
                &calc,
                &molecule,
                &options,
                &HessianOptions {
                    step_bohr: 5.0e-3,
                    ..Default::default()
                },
            )
            .expect("numerical");
            let n = 3 * molecule.len();
            let mut relaxed_dev = 0.0f64;
            let mut frozen_dev = 0.0f64;
            for a in 0..n {
                for b in 0..n {
                    relaxed_dev =
                        relaxed_dev.max((relaxed.matrix[(a, b)] - reference[(a, b)]).abs());
                    frozen_dev = frozen_dev.max((relaxed.frozen[(a, b)] - reference[(a, b)]).abs());
                }
            }
            eprintln!(
                "ALPB_ATTRIBUTION {label}: relaxed = {relaxed_dev:.3e}, frozen-only = \
                 {frozen_dev:.3e}"
            );
            // A correct response can only IMPROVE on the frozen Hessian, and it
            // must improve by orders of magnitude. That RATIO is the assertion
            // that failed while the kernel channel was missing: the response
            // removed the same ABSOLUTE error in solution as in the gas phase,
            // which is the signature of a channel it never saw, and which an
            // absolute bound alone would not have named.
            assert!(
                frozen_dev > 100.0 * relaxed_dev,
                "{label}: the relaxation is not doing its job (frozen {frozen_dev:.3e} vs \
                 relaxed {relaxed_dev:.3e})"
            );
            assert!(
                relaxed_dev < 2.0e-5,
                "{label}: relaxed analytic Hessian vs numerical: {relaxed_dev:.3e} Eh/bohr^2"
            );
        }
    }

    /// The frozen-P solvation ENERGY at one geometry: charges rebuilt from P0
    /// and THIS geometry's overlap, then the model evaluated there.
    fn frozen_energy(
        generated: &GeneratedScfState,
        molecule: &Molecule,
        density: &Matrix,
        request: &SolvationRequest,
    ) -> f64 {
        let state = &generated.electronic_state;
        let overlap = state.overlap.as_ref().expect("overlap");
        let potential = &generated.scc_potential;
        let shells = &potential.shells;
        let reference_populations: Vec<f64> = shells
            .iter()
            .map(|shell| shell.reference_occupation)
            .collect();
        let shell_atoms: Vec<usize> = shells.iter().map(|shell| shell.atom_index).collect();
        let shell_charges = crate::mulliken_shell_charges(
            &reference_populations,
            density,
            overlap,
            &potential.ao_shell,
        )
        .expect("shell charges");
        let charges = crate::mulliken_atomic_charges(&shell_charges, &shell_atoms, molecule.len())
            .expect("charges");
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        let atomic_numbers: Vec<u8> = molecule
            .atoms()
            .iter()
            .map(|atom| atom.atomic_number)
            .collect();
        crate::solvation::build_state(
            &request.model,
            &positions,
            &atomic_numbers,
            request.grid_size,
        )
        .expect("state")
        .energy(&charges)
    }

    /// PER-TERM GATE for the frozen row: the analytic frozen-P row must match
    /// a central difference of the frozen-P solvation ENERGY.
    ///
    /// This is the check that the total could not give. If the row is right,
    /// the remaining Hessian error is on the response side; if it is wrong, the
    /// row is where to look, and no amount of response work would have helped.
    #[test]
    fn the_frozen_row_matches_a_frozen_energy_finite_difference() {
        let calc = calculator();
        let molecule = water();
        let options = solvated_options();
        let request = options.solvation.clone().expect("request");
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();

        let row = alpb_frozen_gradient_row(&molecule, &generated, &density, &request).expect("row");
        let base = frozen_energy(&generated, &molecule, &density, &request);
        assert!(
            base.abs() > 1.0e-6,
            "frozen solvation energy is vacuous: {base:.3e}"
        );

        let step = 1.0e-4;
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for component in 0..3 * molecule.len() {
            let plus =
                crate::hessian::frozen_row::displaced_preserving_cell(&molecule, component, step)
                    .expect("plus");
            let minus =
                crate::hessian::frozen_row::displaced_preserving_cell(&molecule, component, -step)
                    .expect("minus");
            let gen_plus = calc
                .generate_scf_state(&plus, options.clone())
                .expect("plus scf");
            let gen_minus = calc
                .generate_scf_state(&minus, options.clone())
                .expect("minus scf");
            let reference = (frozen_energy(&gen_plus, &plus, &density, &request)
                - frozen_energy(&gen_minus, &minus, &density, &request))
                / (2.0 * step);
            eprintln!(
                "ALPB_FROZEN_ROW[{component}]: analytic {:.9e} vs FD {reference:.9e}",
                row[component]
            );
            worst = worst.max((row[component] - reference).abs());
            scale = scale.max(reference.abs());
        }
        assert!(
            scale > 1.0e-5,
            "the frozen row is vacuously small: {scale:.3e}"
        );
        assert!(
            worst < 1.0e-7,
            "ALPB frozen row vs frozen-energy FD: max dev {worst:.3e} (max |row| = {scale:.3e})"
        );
    }

    /// Is the ALPB `charge.alpb` FD column (the cross-gate reference of the
    /// analytic row) actually non-zero?
    ///
    /// `fallback_channel_fock_geometry_term` returns a ZERO matrix when the
    /// channel name is not found in the production breakdown — silently. So
    /// "the row is registered" and "the row carries anything" are different
    /// claims, and only the second one matters.
    #[test]
    fn the_alpb_fock_geometry_column_is_not_silently_zero() {
        let calc = calculator();
        let molecule = water();
        let mut options = solvated_options();
        options.include_derivative_buffers = true;
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();

        let alpb_column = crate::hessian::fock_geometry::fallback_channel_fock_geometry_term(
            &calc,
            &molecule,
            &options,
            &density,
            2,
            1.0e-4,
            "charge.alpb",
        )
        .expect("alpb column");
        let mut norm = 0.0f64;
        for row in 0..alpb_column.nrows() {
            for col in 0..alpb_column.ncols() {
                norm += alpb_column[(row, col)] * alpb_column[(row, col)];
            }
        }
        let norm = norm.sqrt();
        eprintln!("ALPB_FR_COLUMN norm = {norm:.6e}");
        assert!(
            norm > 1.0e-8,
            "the ALPB F_R column is {norm:.3e} — the channel name is not reaching the \
             production breakdown, so the row is registered but empty"
        );
    }

    /// The analytic frozen-P CPCM block (the Jet blocks of
    /// `solvation::cpcm`, dispatched by method) matches the FD row it
    /// replaced — the CPCM twin of `jet::alpb_slice` gate 7 (design §15(a): the
    /// retired FD route is kept as the cross gate).
    ///
    /// The FD row is an outer central difference of the analytic frozen-P
    /// gradient row at `h = 1e-3` bohr; on the CPCM cavity, whose switch is
    /// `C²`, its truncation is the only floor, so the two agree far below the
    /// SASA-limited ALPB tolerance.
    #[test]
    fn the_analytic_cpcm_block_matches_the_fd_row() {
        let calc = calculator();
        let molecule = water();
        let mut options = GeneratedScfOptions::default();
        options.solvation = Some(
            SolvationRequest::cpcm_from_solvent_name(PARAMETERS, "water").expect("cpcm request"),
        );
        options.include_derivative_buffers = true;
        let request = options.solvation.clone().expect("request");
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &options, 1.0e-3)
                .expect("context");
        let analytic = alpb_frozen_density_hessian_analytic(
            &molecule, &generated, &context, &density, &request,
        )
        .expect("the analytic block serves CPCM since the Jet-valued CPCM-X charges follow-up");
        let fd = alpb_frozen_density_hessian(&calc, &molecule, &options, &density, 1.0e-3)
            .expect("the FD oracle row");
        assert_eq!(analytic.nrows(), 9);
        assert_eq!(fd.nrows(), 9);
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for a in 0..9 {
            for b in 0..9 {
                worst = worst.max((analytic[(a, b)] - fd[(a, b)]).abs());
                scale = scale.max(analytic[(a, b)].abs());
            }
        }
        println!("CPCM frozen-P block: analytic vs FD row max dev {worst:.3e} on {scale:.3e}");
        assert!(
            scale > 1.0e-6,
            "the block is numerically zero ({scale:.3e})"
        );
        assert!(
            worst <= 1.0e-6,
            "the analytic CPCM block disagrees with the FD row by {worst:.3e} Eh/bohr² \
             (scale {scale:.3e})"
        );
    }
}
