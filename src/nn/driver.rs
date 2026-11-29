// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Running a calculation with an NN-xTB model.
//!
//! [`with_model`] predicts the per-atom shifts for a geometry and installs them
//! on the SCF options. Everything downstream is unchanged: the shifts reach the
//! parameter lookups through [`crate::parameters::GxtbParameterView`], and the
//! SCF, the assembly and the gradient never learn that a network was involved.
//!
//! # The shifts are GEOMETRY-SPECIFIC
//!
//! They are recomputed for every geometry rather than cached on the calculator,
//! because that is what they are: a function of the atomic environment. An
//! optimizer or a dynamics run therefore re-predicts at each step, which is
//! correct. `with_model` returns the fixed-shift gradient;
//! `consistent_calculate` adds the geometry chain described below.
//!
//! # Forces: fixed-shift versus CONSISTENT
//!
//! The assembly's gradient under a model is `∂E/∂R` at FIXED shifts. The full
//! derivative adds `(∂E/∂Δp)(dΔp/dR)`, because the shifts move with the atoms.
//! [`consistent_calculate`] assembles it: `∂E/∂Δp` from
//! [`super::adjoint_analytic::energy_gradient_hybrid_from_state`] — closed form
//! for the classes design §11 (analytic NN parameter adjoints) has retired, read off the state that was just
//! converged, with the four mechanism-B/C classes supplied by the analytic
//! density-Jet adjoint — and `dΔp/dR` from the network's position VJP.
//! The molecular route covers all seventeen classes from one SCF; it does not
//! run a parameter-slot finite difference. This returns the gradient of the
//! deployed NN energy, including the descriptor geometry dependence. Training
//! its full weight derivative is a separate chain (docs/nn-xtb.md §5.3).
//!
//! # Periodic input (design §11 (periodic NN-xTB)), and where the line now sits
//!
//! The NETWORK is periodic. [`super::model::NnModel::predict`],
//! [`super::model::NnModel::forward`] and
//! [`super::model::NnModel::backward_positions`] all accept a cell: Periodic NN-xTB
//! enumerates every lattice image within `rc` with no minimum-image
//! convention and carries the image translations through the reverse pass, so
//! `Δp` and `dΔp/dR` are both periodic per-atom quantities, gated in
//! `tests/nn_periodic.rs` against the large-box limit, supercell replication
//! and a Richardson-arbitrated difference.
//!
//! Since the periodic NN-xTB FOLLOW-UP the ENERGY path is periodic too.
//! [`super::adjoint_analytic`] now assembles `∂E/∂Δp` from the PERIODIC
//! production siblings — the H0 band fold's shell-level adjoint, the repulsion
//! image-sum matrix, the periodic AES multipole dipole-scale adjoint, and the
//! Ewald / softmin kernels of [`super::kernel_hubbard`] — for all eleven
//! mechanism-A classes, so [`install_shifts`] accepts a cell.
//!
//! What remains refused, and where:
//!
//!  * a **k-point stack** and an **open-shell periodic state**, refused by
//!    name inside [`super::adjoint_analytic`] rather than by a blanket "no
//!    cell" here: every leg contracts a REAL Γ density against a real-space
//!    image sum;
//!  * [`consistent_calculate`]'s **periodic force**, refused here: the two
//!    factors of the chain rule are each gated under a cell, their PRODUCT is
//!    not (see the refusal's own text).
//!
//! **Wiring note.** `python/gxtb_rs/gxtb_ase.py` carries its OWN periodic
//! `--nn` refusal string rather than routing through this driver, so the ASE
//! surface stays molecular until design §11c updates it; the Rust library entry
//! point is open now.
//!
//! # The Hessian, and the refused combinations
//!
//! * `--hessian` (analytic, MOLECULAR): the full `3N × 3N` Hessian of the
//!   deployed energy, network chain included — [`super::hessian`]
//!   (`consistent_analytic_hessian`). Refused under a cell.
//! * `--dc`: the interaction between per-atom shifts and subsystem partitioning
//!   is not validated.
//! * `--anharm`: it needs the third and fourth nuclear derivatives of the
//!   NN-xTB energy, which are not implemented (the second derivative is).

use std::sync::Arc;

use crate::calculator::{CalculationResult, GxtbCalculator};
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::molecule::Molecule;

use super::model::NnModel;
use super::shifts::NnParameterShifts;

/// Predict shifts for `molecule` and install them on `options`.
///
/// Returns the shifts as well, so a caller that wants to report them (how far
/// the model moved each parameter, which atoms fell back to baseline) does not
/// have to run the network twice.
pub fn install_shifts(
    model: &NnModel,
    molecule: &Molecule,
    options: &mut GeneratedScfOptions,
) -> Result<Arc<NnParameterShifts>> {
    // LIFTED (design §11 (periodic NN-xTB) follow-up): the ENERGY path accepts a cell. The
    // network's graph was already periodic, and the periodic legs of
    // `nn::adjoint_analytic` now exist for every mechanism-A class, so the
    // shifts installed here are consumed by assemblies that match them. The
    // configurations that are still refused are refused AT THE ADJOINT, by
    // name (a k-point stack, an open-shell periodic state), not by a blanket
    // "no cell" at this entry point.
    //
    // A periodic single point never reaches the adjoint at all: it installs
    // `Δp` and runs the SCF, which has been periodic since periodic NN-xTB.
    let shifts = Arc::new(model.predict(molecule)?);
    options.nn_shifts = Some(shifts.clone());
    Ok(shifts)
}

/// Run a single point with a model installed.
pub fn with_model(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: GeneratedScfOptions,
) -> Result<(CalculationResult, GeneratedScfState, Arc<NnParameterShifts>)> {
    let mut options = scf_options;
    let shifts = install_shifts(model, molecule, &mut options)?;
    let (result, state) = calculator.calculate_with_generated_state(molecule, options)?;
    Ok((result, state, shifts))
}

/// The gradient CONSISTENT with the NN energy surface:
/// `dE/dR = ∂E/∂R|_Δp + Σ_slots (∂E/∂Δp)·(dΔp/dR)`.
///
/// Returns the calculation result with its gradient REPLACED by the consistent
/// one, plus the correction's largest component so callers can report how much
/// the chain mattered for this geometry.
///
/// # Route (design §12 (NN-xTB performance) step 2)
///
/// A request the streamed gradient takes by default
/// (`crate::calculator::streams_by_default`) and the contracted slopes serve
/// (`super::adjoint_contracted::contracted_route_refusal`) runs the STREAMED
/// g-xTB gradient, and reads the four mechanism-B/C slopes off the adjoints it
/// traced ([`super::adjoint_contracted`]) instead of one frozen-functional
/// evaluation per slot. Its state then carries no `3N` derivative family —
/// the same state the plain g-xTB gradient returns. Every
/// other request, and a caller that reads those families afterwards
/// ([`consistent_calculate_materialized`]), takes the materialized state and
/// the Jet slopes.
pub fn consistent_calculate(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: GeneratedScfOptions,
) -> Result<(
    CalculationResult,
    GeneratedScfState,
    Arc<NnParameterShifts>,
    f64,
)> {
    consistent_calculate_routed(calculator, model, molecule, scf_options, true, None)
}

/// One network forward pass WITH its reverse-pass cache, kept for
/// [`consistent_calculate_prepared`]: a caller that needs the shifts before
/// the calculation (to report them, to install them for other runs) and the
/// consistent gradient after it pays for ONE forward pass, not two.
pub struct PreparedForward {
    molecule: Molecule,
    // Store the model that produced the tape. Its public parameter vector
    // can be edited in place, so model address equality would miss a change.
    model: NnModel,
    shifts: Arc<NnParameterShifts>,
    cache: super::model::ForwardCache,
}

impl PreparedForward {
    /// The predicted shifts.
    pub fn shifts(&self) -> &Arc<NnParameterShifts> {
        &self.shifts
    }
}

/// Run the network on `molecule`, keeping what the consistent gradient needs.
pub fn prepare_forward(model: &NnModel, molecule: &Molecule) -> Result<PreparedForward> {
    let (shifts, cache) = model.forward(molecule, true)?;
    Ok(PreparedForward {
        molecule: molecule.clone(),
        model: model.clone(),
        shifts: Arc::new(shifts),
        cache,
    })
}

/// [`consistent_calculate`] reusing a [`PreparedForward`] — used only when it
/// was run on the same molecule and model. A change to either makes the
/// driver recompute both the shifts and the reverse-pass tape.
pub fn consistent_calculate_prepared(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: GeneratedScfOptions,
    prepared: Option<PreparedForward>,
) -> Result<(
    CalculationResult,
    GeneratedScfState,
    Arc<NnParameterShifts>,
    f64,
)> {
    let prepared =
        prepared.filter(|prepared| prepared.molecule == *molecule && prepared.model == *model);
    consistent_calculate_routed(calculator, model, molecule, scf_options, true, prepared)
}

/// [`consistent_calculate`] on the MATERIALIZED state (every `3N` derivative
/// family parked on it) with the Jet mechanism-B/C slopes, for a caller that
/// reads those families from the returned state.
pub fn consistent_calculate_materialized(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: GeneratedScfOptions,
) -> Result<(
    CalculationResult,
    GeneratedScfState,
    Arc<NnParameterShifts>,
    f64,
)> {
    consistent_calculate_routed(calculator, model, molecule, scf_options, false, None)
}

/// Whether [`consistent_calculate`] takes the streamed route for this request:
/// the streamed gradient's default screens, the contracted slopes' screens,
/// and every implemented class served by the analytic or the contracted half
/// (so no column would be left to a difference).
fn streams_consistently(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> bool {
    crate::calculator::streams_by_default(molecule, options)
        && super::adjoint_contracted::contracted_route_refusal(calculator, molecule, options)
            .is_none()
        && super::registry::implemented_classes().all(|entry| {
            super::adjoint_analytic::ANALYTIC_CLASSES.contains(&entry.id)
                || super::adjoint_contracted::CONTRACTED_CLASSES.contains(&entry.id)
        })
}

fn consistent_calculate_routed(
    calculator: &GxtbCalculator,
    model: &NnModel,
    molecule: &Molecule,
    scf_options: GeneratedScfOptions,
    allow_streaming: bool,
    prepared: Option<PreparedForward>,
) -> Result<(
    CalculationResult,
    GeneratedScfState,
    Arc<NnParameterShifts>,
    f64,
)> {
    if molecule.cell().is_some() {
        // The FORCE path stays refused, and the reason has moved AGAIN — it is
        // now the only factor left ungated.
        //
        // What IS available under a cell: `Δp` and the position VJP `dΔp/dR`
        // (design §11 (periodic NN-xTB), gated by
        // `tests/nn_periodic.rs::the_periodic_position_vjp_matches_an_arbitrated_central_difference`);
        // `∂E/∂R|_Δp`, the ordinary periodic gradient with the shifts
        // installed; and — since the periodic NN-xTB follow-up — the periodic
        // `∂E/∂Δp` of `nn::adjoint_analytic`, gated per class against the
        // re-converged periodic SCF in `tests/nn_periodic_adjoint.rs`.
        //
        // What is NOT gated is their PRODUCT: nothing yet compares the
        // assembled periodic `dE/dR = ∂E/∂R|_Δp + Σ(∂E/∂Δp)(dΔp/dR)` against a
        // difference of the NN-CONSISTENT periodic energy, and a chain rule
        // whose two factors are each right can still be summed over the wrong
        // atom index under a cell (the VJP's per-atom rows are primitive-cell
        // rows; the gradient's are supercell rows) with every shape matching.
        // A force that integrates nothing is exactly what this driver exists to
        // prevent, so this is a statement about the input with a working
        // alternative (fixed shifts through `install_shifts` / `with_model`,
        // whose gradient is the ordinary periodic one) — design §15(h2).
        return Err(GxtbError::InvalidInput(
            "the NN-CONSISTENT periodic gradient is not gated yet. Under a cell the network's \
             dΔp/dR is available and gated (design §11 (periodic NN-xTB)), and ∂E/∂Δp is now the PERIODIC \
             adjoint of nn::adjoint_analytic (the periodic NN-xTB follow-up) — but their contraction \
             dE/dR = ∂E/∂R|_Δp + Σ (∂E/∂Δp)(dΔp/dR) has no periodic cross gate against a \
             difference of the NN-consistent energy, so a per-atom index mismatch between the \
             primitive-cell VJP rows and the supercell gradient rows would pass every shape \
             check. A periodic single point and a periodic FIXED-shift gradient both work \
             (nn::install_shifts / nn::with_model); gating this product is the analytic force-loss adjoint periodic \
             step"
                .to_string(),
        ));
    }
    let (shifts, cache) = match prepared {
        Some(prepared) => (prepared.shifts, prepared.cache),
        None => {
            let (shifts, cache) = model.forward(molecule, true)?;
            (Arc::new(shifts), cache)
        }
    };
    let mut scf_options = scf_options;
    scf_options.include_derivative_buffers = true;
    let mut options = scf_options.clone();
    options.nn_shifts = Some(shifts.clone());
    let (mut result, state, energy_slopes) =
        if allow_streaming && streams_consistently(calculator, molecule, &options) {
            let (result, state, _, captured) =
                crate::calculator::streamed_gradient_captured(calculator, molecule, options)?;
            let mut slopes = super::adjoint_analytic::analytic_energy_gradient_from_state_traced(
                calculator,
                molecule,
                &state,
                &shifts,
                Some(&captured),
            )?;
            let contracted = super::adjoint_contracted::contracted_energy_gradient_from_state(
                calculator, molecule, &state, &captured, &shifts,
            )?;
            for id in super::adjoint_contracted::CONTRACTED_CLASSES {
                if let Some(values) = contracted.raw(id) {
                    slopes.set(id, values.to_vec())?;
                }
            }
            (result, state, slopes)
        } else {
            let (result, state) = calculator.calculate_with_generated_state(molecule, options)?;
            // All molecular parameter classes use analytic energy slopes from
            // this converged state. The historical hybrid API name is
            // retained; its analytic refusal set is empty for the supported
            // classes.
            let slopes = super::adjoint_analytic::energy_gradient_hybrid_from_state(
                calculator,
                molecule,
                &scf_options,
                &state,
                &shifts,
                super::adjoint::DEFAULT_RAW_STEP,
            )?;
            (result, state, slopes)
        };
    let mut correction = vec![[0.0f64; 3]; molecule.len()];
    model.backward_positions(molecule, &cache, &energy_slopes, &mut correction)?;

    let mut largest = 0.0f64;
    for (target, step) in result.gradient.iter_mut().zip(correction.iter()) {
        for axis in 0..3 {
            target[axis] += step[axis];
            largest = largest.max(step[axis].abs());
        }
    }
    Ok((result, state, shifts, largest))
}

/// Atoms whose element the model was never trained on.
///
/// These fall back to baseline g-xTB. Reporting them matters: a run in which
/// most of the molecule is outside the model's coverage is a run whose "NN-xTB"
/// label is mostly untrue, and nothing in the energy would say so.
pub fn uncovered_atoms(model: &NnModel, molecule: &Molecule) -> Vec<usize> {
    (0..molecule.len())
        .filter(|&atom| {
            !model
                .covered_elements
                .contains(&molecule.atoms()[atom].atomic_number)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};

    use crate::nn::model::Architecture;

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

    fn calculator() -> GxtbCalculator {
        let store =
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
        GxtbCalculator::new(store)
    }

    /// Where the periodic line sits after the periodic NN-xTB follow-up: the ENERGY path
    /// takes a cell, the CONSISTENT FORCE does not, and the force's refusal
    /// names the one thing that is still ungated.
    ///
    /// Three claims, each a separate way the lift could have gone wrong:
    ///
    ///  * [`install_shifts`] ACCEPTS a cell and really installs the shifts —
    ///    the periodic adjoint legs exist, so a blanket refusal here would
    ///    now be withholding a working feature;
    ///  * [`consistent_calculate`] still refuses, and its message names the
    ///    UNGATED PRODUCT rather than the molecular `∂E/∂Δp` it used to name —
    ///    a refusal whose stated reason has become false is worse than no
    ///    refusal, because the next reader believes it;
    ///  * `NnModel::predict` handles the same cell, which is what the message
    ///    points a caller at.
    #[test]
    fn the_periodic_energy_path_is_open_and_the_consistent_force_is_not() {
        let model = NnModel::new(Architecture::lite(), 1).expect("model");
        let mut molecule = water();
        molecule.set_cell(Some(
            crate::periodic::Lattice::new([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]])
                .expect("cell"),
        ));
        let mut options = GeneratedScfOptions::default();
        let installed = install_shifts(&model, &molecule, &mut options)
            .expect("design §11 (periodic NN-xTB) follow-up: the periodic ENERGY path is open");
        assert!(
            options.nn_shifts.is_some(),
            "install_shifts must leave the table on the options it was handed"
        );
        assert_eq!(installed.atom_count(), molecule.len());

        // The periodic NN-xTB deliverable: the network itself handles the cell.
        let shifts = model
            .predict(&molecule)
            .expect("design §11 (periodic NN-xTB): the network's graph is periodic");
        assert!(
            shifts.max_abs().is_finite(),
            "the periodic prediction is not finite"
        );

        let calc = calculator();
        let error = consistent_calculate(&calc, &model, &molecule, GeneratedScfOptions::default())
            .expect_err("the consistent periodic force is not gated yet")
            .to_string();
        assert!(
            error.contains("not gated") && error.contains("dΔp/dR"),
            "the consistent-force refusal must name the UNGATED PRODUCT, not the molecular \
             ∂E/∂Δp it used to name: {error}"
        );
        assert!(
            !error.contains("MOLECULAR H0"),
            "the old reason is false now that the periodic legs exist: {error}"
        );
    }

    /// An untrained model leaves the energy EXACTLY unchanged.
    ///
    /// This is the safety property: loading a model that has learned nothing
    /// must be indistinguishable from not loading one. It is checked on the
    /// full energy through the real SCF, not on the shift table, because the
    /// question is whether the injection is inert — and the injection touches
    /// eleven parameter arrays across the basis, the SCC kernels and the
    /// classical terms.
    #[test]
    fn an_untrained_model_leaves_the_energy_exactly_unchanged() {
        let calc = calculator();
        let molecule = water();
        let model = NnModel::new(Architecture::lite(), 2024).expect("model");

        // with_model returns the materialized state; compare the same route.
        // calculate_with_generated_scf may select streaming, whose reduction
        // order has its own tolerance-based parity gate.
        let (baseline, _) = calc
            .calculate_with_generated_state(&molecule, GeneratedScfOptions::default())
            .expect("baseline");
        let (with_nn, _, shifts) =
            with_model(&calc, &model, &molecule, GeneratedScfOptions::default()).expect("nn run");

        assert_eq!(
            shifts.max_abs(),
            0.0,
            "an untrained model must predict zero"
        );
        assert_eq!(
            with_nn.energy.total().to_bits(),
            baseline.energy.total().to_bits(),
            "a zero-shift model changed the total energy from {:.17e} to {:.17e}; the \
             injection is not inert",
            baseline.energy.total(),
            with_nn.energy.total()
        );
        for atom in 0..molecule.len() {
            for axis in 0..3 {
                assert_eq!(
                    with_nn.gradient[atom][axis].to_bits(),
                    baseline.gradient[atom][axis].to_bits(),
                    "a zero-shift model changed the gradient at atom {atom} axis {axis}"
                );
            }
        }
    }

    /// A TRAINED model actually moves the energy — and moves it through every
    /// injected class.
    ///
    /// Without this the injection could be entirely decorative: the shifts get
    /// computed, stored, threaded through a view, and never read. Each class is
    /// exercised ALONE so a class whose lookup was never converted shows up as
    /// its own failure rather than being masked by the ten that work.
    #[test]
    fn every_injected_class_moves_the_energy() {
        let calc = calculator();
        let molecule = water();
        let baseline = calc
            .calculate_with_generated_scf(&molecule, GeneratedScfOptions::default())
            .expect("baseline")
            .energy
            .total();

        for entry in crate::nn::implemented_classes() {
            let mut shifts = NnParameterShifts::zeros(molecule.len(), 4);
            // Large raw outputs so the bounded shift saturates near ±s: the
            // question is whether the parameter is READ, not how sensitive the
            // energy is to it. ALTERNATING signs, not uniform: a uniform
            // electronegativity shift is an exact GAUGE mode of the EEQ solve
            // (the charge-conservation constraint absorbs any constant added
            // to every χ), and the first version of this gate reported
            // `eeqbc_chi` as unwired (ΔE = 1.4e-14 Eh) when it was in fact
            // probing an invariance. Any class could in principle carry such a
            // symmetric direction; alternation breaks them all.
            let width = entry.layout.width(molecule.len(), 4);
            let values: Vec<f64> = (0..width)
                .map(|slot| if slot % 2 == 0 { 5.0e4 } else { -5.0e4 })
                .collect();
            shifts.set(entry.id, values).expect("set");

            let mut options = GeneratedScfOptions::default();
            options.nn_shifts = Some(Arc::new(shifts));
            let shifted = calc
                .calculate_with_generated_scf(&molecule, options)
                .unwrap_or_else(|e| panic!("class '{}': {e}", entry.id))
                .energy
                .total();

            let change = (shifted - baseline).abs();
            // `spin_scale` is a closed-shell no-op by construction: the spin
            // potential is proportional to the magnetization, which is zero
            // here. Saying so explicitly is better than a fixture that hides
            // it, and better than an open-shell fixture for every class.
            if entry.id == "spin_scale" {
                assert_eq!(
                    change, 0.0,
                    "spin_scale must be exactly inert on a closed-shell system; a non-zero \
                     change means it is being applied somewhere it should not be"
                );
                continue;
            }
            assert!(
                change > 1.0e-9,
                "class '{}' (array '{}') moved the total energy by only {change:.3e} Eh with \
                 a saturated shift. Its parameter lookup was not converted to the per-atom \
                 form, so the model computes a shift that nothing reads",
                entry.id,
                entry.array
            );
        }
    }

    /// THE force gate: the consistent gradient integrates the NN energy.
    ///
    /// The finite difference on the right-hand side re-runs the NETWORK at
    /// every displaced geometry, so it carries the full `dΔp/dR` dependence;
    /// the left-hand side assembles it analytically (position VJP) on top of
    /// the fixed-shift assembly gradient. Nothing short of both halves being
    /// right — the adjoint's `∂E/∂Δp` AND the network's `dΔp/dR` — makes these
    /// two agree, and the fixed-shift gradient alone fails this gate by
    /// exactly the size of the correction term.
    ///
    /// H₂ with a unit-scale randomized model: small enough that the
    /// the force and finite-difference checks stay test-sized, coupled enough that the
    /// correction is a real number and not round-off.
    #[test]
    fn the_consistent_gradient_matches_the_fd_of_the_nn_energy() {
        let calc = calculator();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.3, 0.2, 1.4],
                },
            ],
            0,
        )
        .expect("H2");
        let mut model = NnModel::new(
            crate::nn::model::Architecture {
                layers: 1,
                lmax: 1,
                hidden_lmax: 1,
                correlation: 2,
                channels: 4,
                radial_basis: 4,
                cutoff: 8.0,
                radial_hidden: 5,
                radial_depth: 1,
                readout_hidden: 6,
                readout_mode: crate::nn::model::ReadoutMode::FinalIndependent,
                avg_neighbors: 4.0,
                global_heads: true,
            },
            5,
        )
        .expect("model");
        let mut rng = crate::nn::layers::SplitMix64::new(77);
        for slot in model.parameters.iter_mut() {
            *slot = rng.next_symmetric();
        }

        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1.0e-12;
        scf.scf.density_tolerance = 1.0e-10;
        let (result, _, shifts, largest_correction) =
            consistent_calculate(&calc, &model, &molecule, scf.clone()).expect("consistent");
        assert!(
            shifts.max_abs() > 1.0e-2,
            "the randomized model barely shifts anything ({:.3e}); the gate would not \
             exercise the chain",
            shifts.max_abs()
        );
        assert!(
            largest_correction > 1.0e-7,
            "the dΔp/dR correction is {largest_correction:.3e} Eh/bohr — too small for \
             this gate to distinguish consistent from fixed-shift forces"
        );

        let energy_at = |positions: [[f64; 3]; 2]| -> f64 {
            let atoms = vec![
                Atom {
                    atomic_number: 1,
                    position: positions[0],
                },
                Atom {
                    atomic_number: 1,
                    position: positions[1],
                },
            ];
            let displaced = Molecule::new(atoms, 0).expect("displaced");
            let (result, _, _) =
                with_model(&calc, &model, &displaced, scf.clone()).expect("displaced energy");
            result.energy.total()
        };

        let base = [molecule.atoms()[0].position, molecule.atoms()[1].position];
        let step = 1.0e-4;
        let mut worst = 0.0f64;
        for atom in 0..2 {
            for axis in 0..3 {
                let mut plus = base;
                plus[atom][axis] += step;
                let mut minus = base;
                minus[atom][axis] -= step;
                let numerical = (energy_at(plus) - energy_at(minus)) / (2.0 * step);
                worst = worst.max((result.gradient[atom][axis] - numerical).abs());
            }
        }
        assert!(
            worst <= 1.0e-7,
            "consistent NN gradient vs FD of the NN energy: worst {worst:.3e} Eh/bohr \
             (the plan's gate is 1e-7)"
        );
    }

    /// A `lite` model whose weights are one random direction scaled so the
    /// largest bounded shift on `molecule` is `target` of its bound
    /// (bisection on the scale): an untrained network's shifts are ~1e-15 of
    /// their bounds, which would make any force gate vacuous.
    fn calibrated_lite(molecule: &Molecule, species: &[u8], target: f64) -> NnModel {
        let base = NnModel::with_species(Architecture::lite(), species, 5).expect("model");
        let mut rng = crate::nn::layers::SplitMix64::new(4242);
        let direction: Vec<f64> = base
            .parameters
            .iter()
            .map(|_| rng.next_symmetric())
            .collect();
        let at = |scale: f64| {
            let mut model = base.clone();
            for (p, d) in model.parameters.iter_mut().zip(&direction) {
                *p = scale * d;
            }
            let shifts = model.predict(molecule).expect("predict");
            let mut largest = 0.0f64;
            for id in shifts.class_ids() {
                let bound = crate::nn::registry::class(id).expect("class").bound;
                for &x in shifts.raw(id).expect("class") {
                    largest = largest.max((crate::nn::bound::INNER_SCALE * x / bound).abs());
                }
            }
            (model, largest)
        };
        let (mut low, mut high) = (1.0e-3f64, 1.0e3f64);
        for _ in 0..60 {
            let middle = (low * high).sqrt();
            if at(middle).1 < target {
                low = middle;
            } else {
                high = middle;
            }
        }
        at((low * high).sqrt()).0
    }

    /// design §12 (NN-xTB performance) step 2: the streamed consistent gradient (contracted
    /// mechanism-B/C slopes) is the materialized one (Jet slopes), on
    /// distorted water and caffeine with a randomized `lite` model — two
    /// analytic routes, differing only through their SCF solves. Bars, set
    /// before the run: energies within 1e-10 Eh, gradients within 1e-8 of the
    /// largest component; the network correction must be a real number
    /// (> 1e-7 Eh/bohr) or the gate would not see the slopes at all. The model
    /// is calibrated on caffeine to a largest shift of 0.3 of its bound (the
    /// first run used raw weights of 0.05 and was vacuous: correction 2e-19).
    #[test]
    fn the_streamed_consistent_gradient_is_the_materialized_one() {
        let calc = calculator();
        let distorted = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.031, -0.017, -0.121],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.214, 1.711, 1.152],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.203, 1.902, -0.935],
                },
            ],
            0,
        )
        .expect("distorted water");
        let caffeine = Molecule::from_xyz_file(
            "validation/oracle/parity_cases/caffeine.xyz",
            crate::molecule::CoordinateUnit::Angstrom,
        )
        .expect("caffeine");
        let model = calibrated_lite(&caffeine, &[1, 6, 7, 8], 0.3);
        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1.0e-12;
        scf.scf.density_tolerance = 1.0e-10;
        for (name, molecule) in [("water", distorted), ("caffeine", caffeine)] {
            assert!(
                super::streams_consistently(&calc, &molecule, &scf),
                "[{name}] the gate must exercise the streamed route"
            );
            let started = std::time::Instant::now();
            let (streamed, _, shifts, correction) =
                consistent_calculate(&calc, &model, &molecule, scf.clone()).expect("streamed");
            let streamed_time = started.elapsed().as_secs_f64();
            let started = std::time::Instant::now();
            let (materialized, _, _, _) =
                consistent_calculate_materialized(&calc, &model, &molecule, scf.clone())
                    .expect("materialized");
            let materialized_time = started.elapsed().as_secs_f64();
            let scale = materialized
                .gradient
                .iter()
                .flat_map(|row| row.iter())
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            let worst = streamed
                .gradient
                .iter()
                .zip(materialized.gradient.iter())
                .flat_map(|(a, b)| (0..3).map(move |axis| (a[axis] - b[axis]).abs()))
                .fold(0.0_f64, f64::max);
            let de = (streamed.energy.total() - materialized.energy.total()).abs();
            eprintln!(
                "[{name}] streamed {streamed_time:.3} s vs materialized {materialized_time:.3} s; \
                 max|Δp| {:.3e}, correction {correction:.3e} Eh/bohr, |ΔE| {de:.3e}, \
                 max|Δg| {worst:.3e} of {scale:.3e}",
                shifts.max_abs()
            );
            assert!(
                correction > 1.0e-7,
                "[{name}] vacuous: correction {correction:.3e}"
            );
            assert!(de <= 1.0e-10, "[{name}] energies differ by {de:.3e} Eh");
            assert!(
                worst <= 1.0e-8 * scale,
                "[{name}] streamed vs materialized consistent gradient: {worst:.3e} of {scale:.3e}"
            );
        }
    }

    /// An open-shell system is where `spin_scale` must bite.
    ///
    /// The closed-shell gate above proves it is inert there; this proves it is
    /// not inert everywhere, which is the other half of the claim.
    #[test]
    fn the_spin_class_moves_an_open_shell_energy() {
        let calc = calculator();
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 1.834],
                },
            ],
            0,
            2,
        )
        .expect("hydroxyl radical");

        let baseline = calc
            .calculate_with_generated_scf(&molecule, GeneratedScfOptions::default())
            .expect("baseline")
            .energy
            .total();

        let mut shifts = NnParameterShifts::zeros(molecule.len(), 4);
        shifts.set("spin_scale", vec![5.0e4, 5.0e4]).expect("set");
        let mut options = GeneratedScfOptions::default();
        options.nn_shifts = Some(Arc::new(shifts));
        let shifted = calc
            .calculate_with_generated_scf(&molecule, options)
            .expect("shifted")
            .energy
            .total();

        assert!(
            (shifted - baseline).abs() > 1.0e-9,
            "spin_scale moved an OPEN-SHELL energy by only {:.3e} Eh; its lookup is not \
             reaching the spin coupling",
            (shifted - baseline).abs()
        );
    }
}
