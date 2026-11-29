// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Route 3 of finite-temperature conceptual-DFT descriptors: the FROZEN-ORBITAL (Koopmans) conceptual-DFT
//! descriptors — the cheapest route, and an APPROXIMATION to route 2 rather
//! than the same number.
//!
//! # What it computes
//!
//! Koopmans' theorem identifies the vertical ionisation potential with minus
//! the HOMO energy and the vertical electron affinity with minus the LUMO
//! energy, i.e. it neglects the relaxation of the remaining electrons in the
//! ion entirely. With that:
//!
//! ```text
//!     IP ≈ −ε_HOMO,  EA ≈ −ε_LUMO
//!     μ  = −(IP + EA)/2 = (ε_HOMO + ε_LUMO)/2            (51)
//!     η  =   IP − EA    =  ε_LUMO − ε_HOMO               (53) — the frontier gap
//!     f⁺_A = q_A^{(LUMO)},   f⁻_A = q_A^{(HOMO)}         (56)
//! ```
//!
//! Here `q_A^{(n)}` is the Mulliken population of band `n` on atom `A`.
//! A single band is not invariant under rotation of a degenerate frontier
//! subspace, this route uses the normalized equal-weight block projector
//! there. This specifies an ensemble convention rather than a particular
//! pure frontier state. Nondegenerate frontiers retain their single-band form.
//! Since `Σ_A q_A^{(n)} = [CᵀSC]_nn = 1` in the SCF's own metric, `Σ_A f_A = 1` is
//! exact here — the sum rule measures the CONSISTENCY OF THE METRIC (the design notes
//! §16.2b) and the atom map, not the physics. That consistency is not luck:
//! [`crate::calculator::ElectronicState::orbital_analysis`] re-diagonalises
//! against `ElectronicState::overlap`, and
//! `AtomPartition::from_state` condenses against the same matrix, so
//! `C` and the population weights are one metric by construction. Measured
//! sum-rule deviation on water: `4.441e-16`.
//!
//! # It is an approximation, and the result type says so
//!
//! [`super::ConceptualRoute::approximates_finite_difference`] returns `true`
//! for this route alone. The neglected relaxation is not small. Measured on
//! water (tightened SCF), Koopmans against the `N±1` finite
//! difference:
//!
//! | quantity | frozen orbital | finite difference | difference |
//! |---|---|---|---|
//! | `IP` | `4.321652e-1 Eh` | `4.825251e-1 Eh` | `5.04e-2` (10.4 %) |
//! | `EA` | `−3.584737e-1 Eh` | `−5.278271e-1 Eh` | `−1.69e-1` |
//! | `η`  | `7.906390e-1 Eh` | `1.010352 Eh`     | `2.20e-1` (21.7 %) |
//! | `μ`  | `−3.684576e-2 Eh` | `2.265100e-2 Eh` | sign flip |
//!
//! and `max_A |f⁺_A(Koopmans) − f⁺_A(FD)| = 1.356e-1` on a vector summing to
//! one. The relaxation does NOT cancel in `η`; it grows there, and `μ` even
//! changes sign. Reporting either number without its route is the failure
//! this module exists to prevent.
//!
//! # Relation to route 1
//!
//! This is the `kT → 0` limit of the grand-canonical route on a gapped state:
//! there `Θ_n ∝ e^{−|ε_n−μ|/kT}/kT` concentrates on the LUMO above `μ` and on
//! the HOMO below it, so `f⁺ → q^{(LUMO)}` and `f⁻ → q^{(HOMO)}`. The
//! `kT → 0` gate measures that approach; the two are NOT equal at finite
//! `kT`, and `μ` in particular is the HOMO/LUMO MIDPOINT here and the SCF's
//! actual Fermi level there.

use crate::calculator::OrbitalSet;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::response::orbital_response::ORBITAL_DEGENERACY_TOLERANCE;
use crate::response::perturbation::Provenance;

use super::{
    AtomPartition, ConceptualDftReport, ConceptualRoute, RouteOutput, finish, refuse_periodic,
    scf_convergence, weighted_band_density,
};

/// Normalized equal-weight density over an energy-degenerate frontier block.
/// Occupied and virtual states are kept separate, including at a crossing.
pub(super) fn frontier_ensemble_weights(set: &OrbitalSet, index: usize) -> (Vec<f64>, Vec<usize>) {
    let block: Vec<usize> = set
        .energies
        .iter()
        .enumerate()
        .filter_map(|(i, &energy)| {
            ((energy - set.energies[index]).abs() < ORBITAL_DEGENERACY_TOLERANCE
                && (set.occupations[i] > 0.0) == (set.occupations[index] > 0.0))
                .then_some(i)
        })
        .collect();
    let mut weights = vec![0.0; set.energies.len()];
    for &i in &block {
        weights[i] = 1.0 / block.len() as f64;
    }
    (weights, block)
}

/// Route 3: the frozen-orbital conceptual-DFT descriptors of a converged,
/// closed-shell state.
///
/// # Errors
/// * [`GxtbError::NotImplemented`] with finite-temperature conceptual-DFT descriptors for an unrestricted
///   state (two spin channels have two frontier pairs and two Koopmans
///   `μ`s; collapsing them into one is the spin-descriptor problem, which is
///   [`super::spin_conceptual_descriptors`]'s deferral) and for a periodic
///   one.
/// * [`GxtbError::InvalidInput`] when the state has no HOMO (no electrons) or
///   no LUMO (a complete basis-space filling), or carries no orbital
///   analysis.
pub fn frozen_orbital_descriptors(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<ConceptualDftReport> {
    refuse_periodic(&generated.scc_potential.molecule, "frozen-orbital")?;
    let analysis = generated.electronic_state.orbital_analysis()?;
    let set: OrbitalSet = match analysis.restricted {
        Some(set) => set,
        None => {
            // The stage this used to name — "finite-temperature conceptual-DFT descriptors, the spin-resolved
            // descriptors 65-67" — is LANDED: `conceptual::spin::
            // spin_frozen_orbital_descriptors` is the per-spin frontier
            // algebra, it handles exactly this (Some(alpha), Some(beta))
            // case, and it is gated on an open-shell state. Telling a user
            // that something is "not implemented yet (roadmap finite-temperature conceptual-DFT descriptors)"
            // when finite-temperature conceptual-DFT descriptors shipped is how they stop looking. What is genuinely
            // absent is only the CHARGE-channel `ConceptualDftReport` for an
            // open shell; the numbers live in `SpinConceptualReport`. The
            // grand-canonical sibling already said so — this one did not
            // (a review).
            return Err(GxtbError::NotImplemented {
                feature: "the CHARGE-channel frozen-orbital conceptual-DFT report for an \
                          UNRESTRICTED state: the α and β channels have separate frontier \
                          pairs, hence separate Koopmans `μ`s and separate HOMO/LUMO densities, \
                          and the single-channel formulas cannot say which one `μ`, `η` and the \
                          Fukui functions belong to. The spin-resolved descriptors themselves \
                          ARE implemented: use `conceptual::spin::spin_frozen_orbital_descriptors` \
                          (or `spin_conceptual_report` with the frozen-orbital route), which \
                          returns them per channel as their own result type"
                    .to_string(),
                stage: "finite-temperature conceptual-DFT descriptors (design §16.2) — the CHARGE-channel report only; descriptors 65-67 \
                        themselves landed in `conceptual::spin`"
                    .to_string(),
            });
        }
    };

    let homo = set.homo.ok_or_else(|| {
        GxtbError::InvalidInput(
            "frozen-orbital conceptual descriptors: the state has no occupied orbital, so there \
             is no ionisation potential to report"
                .to_string(),
        )
    })?;
    let lumo = set.lumo.ok_or_else(|| {
        GxtbError::InvalidInput(
            "frozen-orbital conceptual descriptors: every orbital of the basis is occupied, so \
             there is no LUMO and no electron affinity to report"
                .to_string(),
        )
    })?;

    let eps_homo = set.energies[homo];
    let eps_lumo = set.energies[lumo];
    let gap = eps_lumo - eps_homo;

    let mut warnings = Vec::new();
    let (donor_weights, donor_block) = frontier_ensemble_weights(&set, homo);
    let (acceptor_weights, acceptor_block) = frontier_ensemble_weights(&set, lumo);
    for (label, block) in [("HOMO", &donor_block), ("LUMO", &acceptor_block)] {
        if block.len() > 1 {
            warnings.push(format!("MODEL [conceptual] degenerate {label} block {block:?} at {ORBITAL_DEGENERACY_TOLERANCE:.0e} Eh: normalized equal-weight block projector used; the Fukui density is invariant to rotations within this block. This is an ensemble convention, not a selected pure state."));
        }
    }
    if eps_lumo > 0.0 {
        warnings.push(format!(
            "the LUMO lies at {eps_lumo:.6e} Eh > 0, so the Koopmans electron affinity \
             {:.6e} Eh is NEGATIVE: the N+1 state is unbound at this level. χ = −μ and ω \
             inherit that sign, and a negative electronegativity here is the model's answer, \
             not an arithmetic error",
            -eps_lumo
        ));
    }
    let kt = options.resolved_electronic_kt();
    if kt > 0.0 {
        warnings.push(format!(
            "this state was converged at kT = {kt:.4e} Eh, but the frozen-orbital route reports \
             μ as the HOMO/LUMO MIDPOINT, which is not the SCF's Fermi level; the \
             grand-canonical route is the one that reports the Fermi level"
        ));
    }

    let partition = AtomPartition::from_state(generated)?;
    let coefficients = &set.coefficients;
    let acceptor = weighted_band_density(coefficients, &acceptor_weights)?;
    let donor = weighted_band_density(coefficients, &donor_weights)?;
    // `f⁰` and `Δf` are condensed from their OWN density matrices — the
    // average and the difference of the two frontier projectors — so the
    // identity residuals the report measures test the condensation and the
    // atom map rather than restating an arithmetic that just happened.
    let mut radical = acceptor.clone();
    radical.add_assign(&donor)?;
    let radical = radical.scaled(0.5);
    let difference: Matrix = acceptor.sub(&donor)?;

    let f_plus = partition.condense(&acceptor)?;
    let f_minus = partition.condense(&donor)?;
    let f_zero = partition.condense(&radical)?;
    let dual = partition.condense(&difference)?;

    let (converged, residual, iterations) = scf_convergence(generated);
    if !converged {
        warnings.push(format!(
            "the SCF behind the frozen-orbital descriptors did not converge (residual \
             {residual:.3e} after {iterations} cycles); the frontier energies are those of the \
             LAST iterate"
        ));
    }

    let electrons = generated
        .electronic_state
        .electron_count
        .map(|count| count as f64)
        .unwrap_or(f64::NAN);

    finish(RouteOutput {
        route: ConceptualRoute::FrozenOrbital {
            homo,
            lumo,
            frontier_gap: gap,
        },
        chemical_potential: 0.5 * (eps_homo + eps_lumo),
        hardness: gap,
        ionisation_potential: Some(-eps_homo),
        electron_affinity: Some(-eps_lumo),
        f_plus,
        f_minus,
        f_zero,
        dual,
        // `∂ρ/∂N` has no meaning on a frozen-orbital route: the derivative is
        // two-sided and discontinuous at integer N, which is exactly why f⁺
        // and f⁻ are two different objects here.
        total: None,
        electron_count: electrons,
        converged,
        provenance: Provenance::from_convergence(converged, residual, iterations),
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;

    #[test]
    fn degenerate_frontier_projector_is_invariant_under_internal_rotation() {
        let set = OrbitalSet {
            energies: vec![-1.0, 0.0, 0.0],
            coefficients: Matrix::identity(3),
            occupations: vec![2.0, 0.0, 0.0],
            homo: Some(0),
            lumo: Some(1),
        };
        let (weights, block) = frontier_ensemble_weights(&set, 1);
        assert_eq!(block, vec![1, 2]);
        assert_eq!(weights, vec![0.0, 0.5, 0.5]);
        let density = weighted_band_density(&set.coefficients, &weights).unwrap();
        let mut rotated = set.clone();
        let angle: f64 = 0.731;
        rotated.coefficients[(1, 1)] = angle.cos();
        rotated.coefficients[(2, 1)] = angle.sin();
        rotated.coefficients[(1, 2)] = -angle.sin();
        rotated.coefficients[(2, 2)] = angle.cos();
        let other = weighted_band_density(&rotated.coefficients, &weights).unwrap();
        assert!(
            density
                .data()
                .iter()
                .zip(other.data())
                .all(|(a, b)| (a - b).abs() < 1.0e-15)
        );
        let mut crossing = set;
        crossing.energies = vec![0.0; 3];
        let (_, occupied_block) = frontier_ensemble_weights(&crossing, 0);
        let (_, virtual_block) = frontier_ensemble_weights(&crossing, 1);
        assert_eq!(occupied_block, vec![0]);
        assert_eq!(virtual_block, vec![1, 2]);
    }

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn water() -> Molecule {
        Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water")
    }

    fn options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options
    }

    /// The frontier read-out is the SPECTRUM's, and the descriptors are its
    /// algebra — measured on water so the numbers in the module docs are the
    /// ones the code produces.
    ///
    /// What would still pass if the implementation returned nothing: nothing.
    /// The gate asserts a resolvable gap, a resolvable dual descriptor and a
    /// non-uniform Fukui vector, so a route returning zeros fails on all
    /// three.
    #[test]
    fn the_frozen_orbital_descriptors_are_the_frontier_algebra() {
        let calculator = calculator();
        let generated = calculator
            .generate_scf_state(&water(), options())
            .expect("SCF");
        let report =
            frozen_orbital_descriptors(&generated, &options()).expect("frozen-orbital descriptors");
        let ConceptualRoute::FrozenOrbital {
            homo,
            lumo,
            frontier_gap,
        } = report.route
        else {
            panic!(
                "the report must carry the frozen-orbital route, got {:?}",
                report.route
            );
        };
        eprintln!(
            "finite-temperature conceptual-DFT descriptors route 3 (water): HOMO {homo}, LUMO {lumo}, gap {frontier_gap:.6e} Eh, \
             mu {:.6e}, eta {:.6e}, IP {:?}, EA {:?}, sum rules {:?}",
            report.global.chemical_potential,
            report.global.hardness,
            report.global.ionisation_potential,
            report.global.electron_affinity,
            report.condensed.sum_rules
        );
        assert_eq!(lumo, homo + 1, "the frontier pair must be adjacent");
        assert!(report.converged, "{:?}", report.warnings);
        assert!(
            report.route.approximates_finite_difference(),
            "the frozen-orbital route must declare itself an approximation"
        );

        // η IS the gap on this route, and IP/EA ARE the frontier energies.
        assert_eq!(report.global.hardness, frontier_gap);
        let ip = report.global.ionisation_potential.expect("Koopmans IP");
        let ea = report.global.electron_affinity.expect("Koopmans EA");
        assert!(
            (report.global.hardness - (ip - ea)).abs() < 1.0e-14,
            "η must be IP − EA: {} vs {}",
            report.global.hardness,
            ip - ea
        );
        assert!(
            (report.global.chemical_potential + 0.5 * (ip + ea)).abs() < 1.0e-14,
            "μ must be −(IP + EA)/2"
        );

        // NON-VACUITY: a zero gap and a flat Fukui vector would satisfy every
        // identity above, so the scales are asserted.
        assert!(
            frontier_gap > 1.0e-1,
            "water's frontier gap is {frontier_gap:.3e} Eh — too small for the descriptors to \
             be resolvable"
        );
        assert!(
            report.condensed.dual_scale() > 1.0e-2,
            "the dual descriptor is flat ({:.3e}); Δf = 0 satisfies every identity in the \
             report",
            report.condensed.dual_scale()
        );
        assert!(
            report.condensed.acceptor_spread() > 1.0e-2 && report.condensed.donor_spread() > 1.0e-2,
            "the Fukui vectors do not distinguish atoms (spreads {:.3e} / {:.3e}); Σ f = 1 is \
             satisfied by a uniform vector",
            report.condensed.acceptor_spread(),
            report.condensed.donor_spread()
        );
    }

    /// `total` is `None` here: a frozen-orbital route has no `∂ρ/∂N`, and
    /// filling the field with `f⁰` would be a different object under the same
    /// name.
    #[test]
    fn the_frozen_orbital_route_reports_no_grand_canonical_total() {
        let calculator = calculator();
        let generated = calculator
            .generate_scf_state(&water(), options())
            .expect("SCF");
        let report = frozen_orbital_descriptors(&generated, &options()).expect("descriptors");
        assert!(report.condensed.total.is_none());
        assert!(report.condensed.sum_rules.total.is_none());
    }
}
