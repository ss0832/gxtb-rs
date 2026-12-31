// This file is part of gxtb-rs.
//! The CPCM-X restoring free energy as a function of the ATOMIC CHARGES, at a
//! fixed geometry — the object the SCF needs if the term is to be variational.
//!
//! # Why this exists next to the geometry chain
//!
//! [`crate::solvation::cosmors`] differentiates the restoring term with
//! respect to the NUCLEI, seeding positions into a Jet and letting the whole
//! chain — cavity, conductor solve, sigma-averaging, pair sum — carry the
//! derivative. That is the right shape for a gradient and a Hessian at fixed
//! charges. It is the wrong shape for the SCF, for two separate reasons:
//!
//! 1. The cavity, the operator `A` and its factorization belong to the
//!    GEOMETRY. Rebuilding and refactorizing them once per SCF cycle would pay
//!    for something that did not move.
//! 2. Seeding the charges one at a time into a forward Jet costs one full
//!    restoring-energy evaluation per atom per cycle. The pair sum over
//!    (solute segment x solvent segment) is the dominant cost of that
//!    evaluation, so the per-cycle cost would scale with the atom count on top
//!    of a term that is already the expensive part of the model.
//!
//! # The structure that makes it cheap
//!
//! At a fixed geometry the conductor-limit surface charge is LINEAR in the
//! atomic charges, `sigma = M q` (see
//! [`crate::solvation::cpcm::ConductorResponse`]), and the sigma-averaging is
//! linear too — its weights are built from segment areas and positions alone.
//! Composing them gives geometry-only matrices
//!
//! ```text
//!   sigma-bar      = W  q          (W  = L  M, averaged densities)
//!   sigma-bar-perp = Wp q          (Wp = Lp M, orthogonalized densities)
//!   potential      = B  q
//! ```
//!
//! so the ONLY non-linear dependence left is a function of two scalars per
//! solute segment,
//!
//! ```text
//!   G_res = dG_cc(q) + sum_k A_k * g(sigma-bar_k, sigma-bar-perp_k)
//!   g(x, y) = -ln( (1/A_solv) sum_l A_l exp(mu_l) exp(-E(x, y, sigma_l, sigma_l-perp)/beta) )
//! ```
//!
//! Differentiating `g` — two variables, any order — with the crate's own Jet
//! and chaining back through the transposes of the LINEAR maps is reverse-mode
//! accumulation, and it costs the same pair sum once regardless of how many
//! atoms there are. Nothing here hand-writes an adjoint: `g` is evaluated by
//! the same generic body the energy uses, so the derivative belongs to the
//! energy by construction rather than by review.
//!
//! `dG_cc` is exactly QUADRATIC in `q` (a product of two linear forms), so its
//! charge Hessian is a constant matrix.
//!
//! # What the second derivative is for
//!
//! Adding `dG_res/dq_A` to the SCF charge potential makes the density respond
//! to the restoring term, which is what "variational" means here. It is NOT
//! enough for the analytic Hessian. The CPSCF kernel needs
//! `K_AB = d2 G_res / dq_A dq_B`, and the existing solvation kernel path
//! obtains its `K delta-q` by calling `charge_potential(delta_q)` — a
//! substitution that is exact only because the electrostatic core is a
//! quadratic form with a CONSTANT operator. The restoring term is not
//! quadratic in `q`, so that substitution would be wrong for it and
//! [`RestoringCoupling::charge_kernel`] exists to supply the real thing.
//!
//! The kernel is needed at ONE charge vector — the converged one — so it is
//! built as a dense `nat x nat` matrix after the SCF, not inside the cycle.
//!
//! # Provenance
//!
//! Every constant consumed here is the transcription recorded in
//! `docs/development.md`; this module introduces no new fitted number.

use std::sync::{Arc, Mutex};

#[path = "restoring_charge_higher.rs"]
mod higher;

use crate::error::{GxtbError, Result};
use crate::jet::Jet;
use crate::jet::scalar::{LhsOps, Scalar};
use crate::solvation::cosmors::{
    CosmoRsParameters, HARTREE_TO_KCAL, RestoringInputs, interaction_energy_smooth, lambda_leg,
    solvent_log_weights,
};
use crate::solvation::cpcm::ConductorResponse;
use crate::solvation::sigma_profile::{
    BOHR_TO_ANGSTROM, Segment, SurfaceSegments, averaged_densities,
};

/// The `0.5 * 0.8` prefactor of the sigma-averaging correction, evaluated
/// OUTSIDE any generic scope (design §1.2: inside `where f64: LhsOps<T>` an
/// `f64 * f64` product resolves against `f64: Mul<T>` and does not compile).
#[inline]
fn averaging_correction_scale() -> f64 {
    0.5 * 0.8
}

/// `(bohr to Angstrom)^2`, likewise hoisted out of every generic scope.
#[inline]
fn angstrom2_per_bohr2() -> f64 {
    BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM
}

/// The geometry-only linear maps from atomic charges to the segment quantities
/// the restoring functional reads.
///
/// Built once per geometry. Each is `[segment][atom]`.
#[derive(Clone, Debug)]
pub struct RestoringChargeMap {
    /// Atom each segment rides on (diagnostic; the functional is not
    /// atom-resolved, but the owner is what ties a segment to a nucleus).
    pub owners: Vec<usize>,
    /// Segment areas (Angstrom squared) — geometry-only.
    pub areas: Vec<f64>,
    /// Raw screening charge density per unit atomic charge (e/A^2 per e).
    pub density_from_charge: Vec<Vec<f64>>,
    /// Short sigma-average of the above — `W`.
    pub averaged_from_charge: Vec<Vec<f64>>,
    /// Orthogonalized sigma-average — `Wp`.
    pub ortho_from_charge: Vec<Vec<f64>>,
    /// Solute potential on each segment per unit atomic charge (Eh/e per e,
    /// on the bohr length scale the electrostatic core uses).
    pub potential_from_charge: Vec<Vec<f64>>,
}

/// The segment quantities at one charge vector — four matrix-vector products.
struct SegmentState {
    density: Vec<f64>,
    averaged: Vec<f64>,
    ortho: Vec<f64>,
    potential: Vec<f64>,
}

#[inline]
fn matrix_vector(rows: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    rows.iter()
        .map(|row| {
            row.iter()
                .zip(vector.iter())
                .map(|(element, value)| element * value)
                .sum()
        })
        .collect()
}

/// The restoring free energy coupled to the atomic charges at a fixed geometry.
///
/// Holds the geometry-only maps and the solvent side, both of which are
/// independent of the charges, so an SCF cycle pays only the matrix-vector
/// products and one pair sum.
#[derive(Clone, Debug)]
pub struct RestoringCoupling {
    map: RestoringChargeMap,
    /// Shared with the request that built the coupling: the solvent surface
    /// and its converged potential are the same for every geometry, so a
    /// per-geometry state must not copy them.
    inputs: Arc<RestoringInputs>,
    temperature: f64,
    /// `beta` of the parameter set at this temperature (kcal/mol per e/A^2).
    beta: f64,
    /// Total solvent surface area (Angstrom squared).
    solvent_area: f64,
    /// Logarithm of the area-weighted activity per solvent segment.
    solvent_log_weight: Vec<f64>,
    /// The `-lambda R T ln A_solv` leg (kcal/mol), charge-independent.
    lambda: f64,
    /// Factor on the free energy and on every one of its derivatives.
    strength: f64,
    /// Retain the high-order segment partials for the current reference charges.
    higher_charge_responses: Arc<Mutex<higher::HigherChargeCache>>,
}

impl RestoringCoupling {
    /// Compose the geometry-only maps and hoist the solvent legs.
    ///
    /// Everything that can fail is checked HERE, so that the per-cycle energy
    /// and its charge derivatives are TOTAL functions: a non-physical segment
    /// area or a non-positive averaging radius is reported at construction
    /// rather than discovered inside an SCF iteration where there would be
    /// nothing sensible to return.
    pub fn new(
        response: &ConductorResponse,
        inputs: Arc<RestoringInputs>,
        temperature: f64,
    ) -> Result<Self> {
        if !(temperature > 0.0) || !temperature.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "CPCM-X: the restoring free energy needs a finite positive temperature, got \
                 {temperature} K"
            )));
        }
        let n = response.owners.len();
        let Some(first_row) = response.sigma_from_charge.first() else {
            return Err(GxtbError::InvalidInput(
                "CPCM-X: the cavity carries no segments, so the restoring free energy is \
                 undefined"
                    .to_string(),
            ));
        };
        let nat = first_row.len();
        if response.areas.len() != n
            || response.positions.len() != n
            || response.sigma_from_charge.len() != n
            || response.potential_from_charge.len() != n
            || response
                .potential_from_charge
                .iter()
                .any(|row| row.len() != nat)
        {
            return Err(GxtbError::InvalidInput(
                "CPCM-X: the conductor response carries maps of inconsistent shape".to_string(),
            ));
        }

        let scale = angstrom2_per_bohr2();
        let mut areas = Vec::with_capacity(n);
        for (index, area_bohr2) in response.areas.iter().enumerate() {
            let area = area_bohr2 * scale;
            if !(area > 0.0) || !area.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "CPCM-X: cavity segment {index} has a non-physical area {area} A^2"
                )));
            }
            areas.push(area);
        }
        let positions: Vec<[f64; 3]> = response
            .positions
            .iter()
            .map(|position| {
                [
                    position[0] * BOHR_TO_ANGSTROM,
                    position[1] * BOHR_TO_ANGSTROM,
                    position[2] * BOHR_TO_ANGSTROM,
                ]
            })
            .collect();

        let mut density_from_charge = vec![vec![0.0f64; nat]; n];
        for (segment, row) in density_from_charge.iter_mut().enumerate() {
            for (atom, element) in row.iter_mut().enumerate() {
                *element = response.sigma_from_charge[segment][atom] / areas[segment];
            }
        }

        // W and Wp, one column at a time. The averaging is linear in the
        // densities and its weights depend only on areas and positions, so
        // averaging the column for atom A IS the column of `L M` for atom A —
        // and it goes through the SAME body the energy uses, so the two cannot
        // drift apart.
        let mut averaged_from_charge = vec![vec![0.0f64; nat]; n];
        let mut ortho_from_charge = vec![vec![0.0f64; nat]; n];
        for atom in 0..nat {
            let segments: Vec<Segment<f64>> = (0..n)
                .map(|segment| Segment {
                    owner: response.owners[segment],
                    position: positions[segment],
                    area: areas[segment],
                    charge_density: density_from_charge[segment][atom],
                })
                .collect();
            let (short, orthogonalized) = averaged_densities(&segments, inputs.parameters.rav)?;
            for segment in 0..n {
                averaged_from_charge[segment][atom] = short[segment];
                ortho_from_charge[segment][atom] = orthogonalized[segment];
            }
        }

        let (solvent_area, solvent_log_weight) =
            solvent_log_weights(&inputs.solvent, &inputs.solvent_potential);
        if !(solvent_area > 0.0) || !solvent_area.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "CPCM-X: the solvent surface has a non-physical total area {solvent_area} A^2"
            )));
        }
        let beta = inputs.parameters.beta(temperature);
        if !(beta > 0.0) || !beta.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "CPCM-X: the parameter set gives a non-physical beta {beta} at {temperature} K"
            )));
        }
        let lambda = lambda_leg(&inputs.parameters, temperature, solvent_area);

        Ok(Self {
            map: RestoringChargeMap {
                owners: response.owners.clone(),
                areas,
                density_from_charge,
                averaged_from_charge,
                ortho_from_charge,
                potential_from_charge: response.potential_from_charge.clone(),
            },
            inputs,
            temperature,
            beta,
            solvent_area,
            solvent_log_weight,
            lambda,
            strength: 1.0,
            higher_charge_responses: Default::default(),
        })
    }

    /// The coupling of `s` times the free energy.
    pub(super) fn with_strength(self, strength: f64) -> Self {
        Self { strength, ..self }
    }

    /// The geometry-only maps, for gates that want to check them directly.
    #[must_use]
    pub fn map(&self) -> &RestoringChargeMap {
        &self.map
    }

    /// The temperature the solvent potential was converged at.
    #[must_use]
    pub fn temperature(&self) -> f64 {
        self.temperature
    }

    /// The solvent-side inputs, including the SAC convergence report.
    #[must_use]
    pub fn inputs(&self) -> &RestoringInputs {
        &self.inputs
    }

    fn segment_state(&self, charges: &[f64]) -> SegmentState {
        SegmentState {
            density: matrix_vector(&self.map.density_from_charge, charges),
            averaged: matrix_vector(&self.map.averaged_from_charge, charges),
            ortho: matrix_vector(&self.map.ortho_from_charge, charges),
            potential: matrix_vector(&self.map.potential_from_charge, charges),
        }
    }

    /// `-ln S_k` at one solute segment, generic over the scalar.
    ///
    /// This is the ONLY non-linear step of the functional, and it is a
    /// function of two numbers. Everything the derivatives need comes from
    /// evaluating it in Jet arithmetic — the body is shared, so the gradient
    /// and the kernel are derivatives OF THIS energy rather than of a
    /// hand-written copy of it.
    fn log_term<T: Scalar>(&self, averaged: T, orthogonalized: T) -> T
    where
        f64: LhsOps<T>,
    {
        let log_sum = super::cosmors::segment_log_partition(&self.solvent_log_weight, self.beta, |other| {
            interaction_energy_smooth(&self.inputs.parameters, averaged, orthogonalized,
                self.inputs.solvent.averaged[other], self.inputs.solvent.orthogonalized[other])
        });
        -log_sum + self.solvent_area.ln()
    }

    /// `G_res(q)` in Hartree at this geometry.
    ///
    /// Term for term the same assembly as
    /// [`crate::solvation::cosmors::geometry_dependent_energy`]; the gate
    /// `the_charge_map_reproduces_the_jet_energy` holds the two together.
    #[must_use]
    pub fn energy(&self, charges: &[f64]) -> f64 {
        let state = self.segment_state(charges);
        let length = BOHR_TO_ANGSTROM;
        let mut correction = 0.0;
        let mut accumulator = 0.0;
        for segment in 0..self.map.areas.len() {
            let area = self.map.areas[segment];
            let potential = state.potential[segment] * length;
            correction += area * potential * (state.averaged[segment] - state.density[segment]);
            accumulator +=
                area * self.log_term::<f64>(state.averaged[segment], state.ortho[segment]);
        }
        // ΔG_cc is ALREADY in Hartree (the reference stores `avcorr` as
        // `dE_cc` and adds it to the Hartree total, `crs.f90:46`,
        // `cpxcalc.f90:104`); only the chemical potential is kcal/mol. The two
        // are converted separately here and in every derivative below.
        let averaging_correction_hartree = correction * averaging_correction_scale();
        let chemical_potential = accumulator * self.beta - self.lambda;
        self.strength * (averaging_correction_hartree + chemical_potential / HARTREE_TO_KCAL)
    }

    /// `dG_res/dq_A` (Eh/e), the potential that makes the term variational.
    ///
    /// One `Jet<2, 1, 3>` evaluation per solute segment supplies
    /// `(dg/dx, dg/dy)`; the chain back to the atoms is the transpose of the
    /// geometry-only linear maps. The cost does NOT grow with the atom count.
    ///
    /// Total: the derivatives are read through [`Jet::gradient`], which exists
    /// for every first-order Jet, so nothing on this path can fail once the
    /// coupling has been built.
    #[must_use]
    pub fn charge_potential(&self, charges: &[f64]) -> Vec<f64> {
        let state = self.segment_state(charges);
        let nat = charges.len();
        let length = BOHR_TO_ANGSTROM;
        let correction_scale = averaging_correction_scale();
        // Two accumulators, because the two legs carry different units: the
        // ΔG_cc leg is Hartree, the chemical-potential leg kcal/mol.
        let mut gradient_hartree = vec![0.0f64; nat];
        let mut gradient_kcal = vec![0.0f64; nat];
        for segment in 0..self.map.areas.len() {
            let area = self.map.areas[segment];
            let potential = state.potential[segment] * length;
            let difference = state.averaged[segment] - state.density[segment];
            let jet = self.log_term::<Jet<2, 1, 3>>(
                Jet::<2, 1, 3>::variable(state.averaged[segment], 0),
                Jet::<2, 1, 3>::variable(state.ortho[segment], 1),
            );
            let [g_x, g_y] = jet.gradient();
            let d_averaged = g_x * self.beta * area;
            let d_ortho = g_y * self.beta * area;
            let averaging_row = &self.map.averaged_from_charge[segment];
            let ortho_row = &self.map.ortho_from_charge[segment];
            let density_row = &self.map.density_from_charge[segment];
            let potential_row = &self.map.potential_from_charge[segment];
            for atom in 0..nat {
                let d_difference = averaging_row[atom] - density_row[atom];
                let d_potential = potential_row[atom] * length;
                gradient_hartree[atom] +=
                    correction_scale * area * (d_potential * difference + potential * d_difference);
                gradient_kcal[atom] += d_averaged * averaging_row[atom] + d_ortho * ortho_row[atom];
            }
        }
        gradient_hartree
            .into_iter()
            .zip(gradient_kcal)
            .map(|(hartree, kcal)| self.strength * (hartree + kcal / HARTREE_TO_KCAL))
            .collect()
    }

    /// `d2 G_res / dq_A dq_B` (Eh/e^2) — the charge kernel the CPSCF response
    /// equations need.
    ///
    /// Built as a dense matrix because it is wanted at ONE charge vector, the
    /// converged one, and never inside an SCF cycle. The sigma-averaging
    /// correction contributes a constant symmetric block (it is exactly
    /// quadratic in the charges); the chemical potential contributes the
    /// second derivatives of the same two-variable function used above,
    /// sandwiched between the transposed linear maps.
    ///
    /// Symmetry is a consequence of the assembly, not something imposed on it:
    /// the matrix is written without symmetrization so that a transposed block
    /// shows up as a gate failure.
    ///
    /// Total for the same reason as [`Self::charge_potential`]: the second
    /// derivatives come from [`Jet::hessian`], a derivative read-out (its
    /// diagonal is `2 c_{2e}`, the mixed entry is `c_{e_x+e_y}`).
    #[must_use]
    pub fn charge_kernel(&self, charges: &[f64]) -> Vec<Vec<f64>> {
        let state = self.segment_state(charges);
        let nat = charges.len();
        let length = BOHR_TO_ANGSTROM;
        let correction_scale = averaging_correction_scale();
        let mut kernel = vec![vec![0.0f64; nat]; nat];
        for segment in 0..self.map.areas.len() {
            let area = self.map.areas[segment];
            let jet = self.log_term::<Jet<2, 2, 6>>(
                Jet::<2, 2, 6>::variable(state.averaged[segment], 0),
                Jet::<2, 2, 6>::variable(state.ortho[segment], 1),
            );
            let weight = self.beta * area;
            let second = jet.hessian();
            let g_xx = second[0][0] * weight;
            let g_xy = second[0][1] * weight;
            let g_yy = second[1][1] * weight;
            let averaging_row = &self.map.averaged_from_charge[segment];
            let ortho_row = &self.map.ortho_from_charge[segment];
            let density_row = &self.map.density_from_charge[segment];
            let potential_row = &self.map.potential_from_charge[segment];
            // The ΔG_cc block is Hartree, the chemical-potential block
            // kcal/mol; the latter is converted here, per segment.
            let block = correction_scale * area;
            for a in 0..nat {
                let wa = averaging_row[a];
                let oa = ortho_row[a];
                let pa = potential_row[a] * length;
                let da = averaging_row[a] - density_row[a];
                for b in 0..nat {
                    let wb = averaging_row[b];
                    let ob = ortho_row[b];
                    let pb = potential_row[b] * length;
                    let db = averaging_row[b] - density_row[b];
                    kernel[a][b] += self.strength
                        * (block * (pa * db + pb * da)
                            + (g_xx * wa * wb + g_xy * (wa * ob + oa * wb) + g_yy * oa * ob)
                                / HARTREE_TO_KCAL);
                }
            }
        }
        kernel
    }

    /// `sum_B K_AB delta-q_B` at the given reference charges.
    ///
    /// The linear-response product the CPSCF kernel wants: the response of the
    /// restoring potential to a charge response `delta`, evaluated at the
    /// charges `q` the kernel is linearized around. `delta` must have one
    /// entry per atom, like `charges`; a shorter vector contributes zero for
    /// the missing atoms.
    #[must_use]
    pub fn charge_kernel_apply(&self, charges: &[f64], delta: &[f64]) -> Vec<f64> {
        debug_assert_eq!(delta.len(), charges.len());
        matrix_vector(&self.charge_kernel(charges), delta)
    }
}

/// The solvent surface the coupling was built against, for reporting.
#[must_use]
pub fn solvent_surface(coupling: &RestoringCoupling) -> &SurfaceSegments {
    &coupling.inputs.solvent
}

/// The fitted constants the coupling consumes, for reporting.
#[must_use]
pub fn parameters(coupling: &RestoringCoupling) -> &CosmoRsParameters {
    &coupling.inputs.parameters
}
