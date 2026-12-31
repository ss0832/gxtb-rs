// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The OPEN-SHELL engine of the mixed analytic third derivatives
//! (`cubic_force::analytic_third_derivatives_along`) for displacement-pattern
//! and STRAIN slots (v0.6.0 plan A2).
//!
//! It is the unrestricted pattern engine
//! (`cubic_force::analytic_cubic_force_constants_along_unrestricted`) with
//! the slot map of the closed-shell mixed engine: a pattern slot reads the
//! per-spin nuclear legs combined into the pattern, a strain slot the per-spin
//! strain legs of `strain_response_uhf` (CONV-VOIGT), and every slot seeds the
//! frozen functional on `quartic_force::slot_direction` — the same
//! density-Jet functional over per-spin density directions the pattern engine
//! reads, and the same unrestricted `2n+1` assembly. A FIELD slot on an open
//! shell keeps its refusal (the mixed field arm of the open-shell engine is
//! not built).

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::molecule::Molecule;
use crate::response::assembly_2np1::{
    SolveStatus, nuclear_first_order_legs_unrestricted, third_derivative_unrestricted_view,
    unrestricted_system,
};
use crate::response::cubic_force::{
    AnalyticCubicOptions, MixedThirdDerivatives, TripleDensities, frozen_tuple_with_kinds,
    periodic_aes_fd_rows, periodic_aes_warning, triple_frozen_directions,
};
use crate::response::perturbation::{PerturbationId, Provenance, unit_pattern_coordinate};
use crate::response::quartic_force::{Slot, pattern_legs_from_cartesian, slot_direction};
use crate::response::second_order::FirstOrderLeg;
use crate::response::solver::ResponseSystem;
use crate::response::strain_frozen::FrozenContext;
use crate::response::third_derivative::{SpinDensities, unrestricted_g_bilinear};

/// `Φ` per requested triple of pattern / strain slots on an UNRESTRICTED
/// reference. `generated` is the converged state with derivative buffers on;
/// `patterns` and `triples` were validated by the dispatching entry.
///
/// # Errors
/// A field slot (refused by name); a strain slot without a cell; every
/// solver, kernel and frozen-functional error.
pub(crate) fn analytic_third_derivatives_along_unrestricted(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    mut generated: GeneratedScfState,
    options: &AnalyticCubicOptions,
    patterns: &[Vec<[f64; 3]>],
    triples: &[[Slot; 3]],
) -> Result<MixedThirdDerivatives> {
    let uses = |f: &dyn Fn(&Slot) -> bool| triples.iter().flatten().any(f);
    if uses(&|slot| matches!(slot, Slot::Field(_))) {
        return Err(GxtbError::NotImplemented {
            feature: "a FIELD slot of the MIXED analytic third derivatives on an unrestricted \
                      reference (the open-shell mixed engine carries pattern and strain slots; \
                      the open-shell hyperpolarizabilities are the dynamic_open_shell route)"
                .to_string(),
            stage: "the open-shell frozen-kernel engine (design §5)".to_string(),
        });
    }
    let uses_patterns = uses(&|slot| matches!(slot, Slot::Pattern(_)));
    let uses_strain = uses(&|slot| matches!(slot, Slot::Strain(_)));
    if uses_strain && molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "analytic third derivatives: a STRAIN slot requires a periodic input (a cell)"
                .to_string(),
        ));
    }
    let system = unrestricted_system(&generated)?;
    let response_system = ResponseSystem::molecular_unrestricted(&system)?;
    let mut status = SolveStatus::clean();
    let mut leg_solves = 0usize;
    let mut warnings = Vec::new();

    let mut pattern_legs: [Vec<FirstOrderLeg>; 2] = [Vec::new(), Vec::new()];
    if uses_patterns {
        let (legs, leg_status) = nuclear_first_order_legs_unrestricted(
            calculator,
            molecule,
            scf,
            &mut generated,
            &system,
            &response_system,
            &options.solver,
        )?;
        leg_status.check(
            "analytic third derivatives (nuclear legs, unrestricted)",
            &options.assembly,
        )?;
        leg_solves += 3 * molecule.len();
        status = status.and(leg_status);
        let ids: Vec<PerturbationId> = patterns
            .iter()
            .enumerate()
            .map(|(index, pattern)| match unit_pattern_coordinate(pattern) {
                Some(coordinate) => PerturbationId::NuclearDisplacement {
                    atom: coordinate / 3,
                    axis: coordinate % 3,
                    q: [0.0; 3],
                },
                None => PerturbationId::NuclearPattern { index },
            })
            .collect();
        let [alpha, beta] = legs;
        pattern_legs = [
            pattern_legs_from_cartesian(alpha, patterns, &ids)?,
            pattern_legs_from_cartesian(beta, patterns, &ids)?,
        ];
    }
    let mut strain_legs: [Vec<FirstOrderLeg>; 2] = [Vec::new(), Vec::new()];
    if uses_strain {
        let (legs, _overlaps, strain_status) =
            super::strain_response_uhf::strain_first_order_legs_unrestricted(
                calculator,
                molecule,
                scf,
                &mut generated,
                &system,
                &response_system,
                &options.solver,
            )?;
        strain_status.check(
            "analytic third derivatives (strain legs, unrestricted)",
            &options.assembly,
        )?;
        leg_solves += 6;
        status = status.and(strain_status);
        strain_legs = legs;
    }
    let leg = |slot: Slot, spin: usize| -> Result<&FirstOrderLeg> {
        match slot {
            Slot::Pattern(index) => pattern_legs[spin].get(index),
            Slot::Strain(voigt) => strain_legs[spin].get(voigt),
            Slot::Field(_) => None,
        }
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!("analytic third derivatives: no leg for {slot:?}"))
        })
    };
    let missing = |what: &str| GxtbError::InvalidInput(format!("the {what} density is missing"));
    let state = &generated.electronic_state;
    let p_alpha = state.alpha_density.clone().ok_or_else(|| missing("α"))?;
    let p_beta = state.beta_density.clone().ok_or_else(|| missing("β"))?;
    let mut total = p_alpha.clone();
    total.add_assign(&p_beta)?;
    let context = FrozenContext::gather(calculator, molecule, scf, &generated, &total)?;
    let assemble = |triple: [Slot; 3]| -> Result<f64> {
        let alpha_refs = [leg(triple[0], 0)?, leg(triple[1], 0)?, leg(triple[2], 0)?];
        let beta_refs = [leg(triple[0], 1)?, leg(triple[1], 1)?, leg(triple[2], 1)?];
        let parts = triple_frozen_directions(
            &context,
            triple.map(|slot| slot_direction(patterns, slot)),
            TripleDensities::Unrestricted([
                (&alpha_refs[0].density, &beta_refs[0].density),
                (&alpha_refs[1].density, &beta_refs[1].density),
                (&alpha_refs[2].density, &beta_refs[2].density),
            ]),
            None,
        )?;
        let frozen = frozen_tuple_with_kinds(&parts, triple.map(Slot::kind));
        let (g_alpha, g_beta) = unrestricted_g_bilinear(
            &generated.electronic_state,
            &generated.scc_potential,
            scf,
            SpinDensities {
                alpha: &p_alpha,
                beta: &p_beta,
            },
            SpinDensities {
                alpha: &alpha_refs[1].density,
                beta: &beta_refs[1].density,
            },
            SpinDensities {
                alpha: &alpha_refs[2].density,
                beta: &beta_refs[2].density,
            },
        )?;
        third_derivative_unrestricted_view(
            [&system.alpha, &system.beta],
            [alpha_refs, beta_refs],
            frozen,
            [&g_alpha, &g_beta],
            status,
            &options.assembly,
        )
    };
    use rayon::prelude::*;
    let values: Vec<f64> = triples
        .par_iter()
        .map(|triple| assemble(*triple))
        .collect::<Result<Vec<_>>>()?;
    for (triple, value) in triples.iter().zip(values.iter()) {
        if !value.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "non-finite analytic third derivative at slot triple {triple:?}"
            )));
        }
    }
    if !status.converged {
        warnings.push(format!(
            "WARNING [cpscf] analytic third derivatives (unrestricted): a leg solve did not \
             converge (max relative residual {:.3e})",
            status.max_residual
        ));
    }
    let inherited = if uses_patterns {
        periodic_aes_fd_rows(molecule, &generated)
    } else {
        None
    };
    if let Some(step) = inherited {
        warnings.push(periodic_aes_warning(step));
    }
    Ok(MixedThirdDerivatives {
        triples: triples.to_vec(),
        values,
        leg_solves,
        converged: status.converged,
        max_residual: status.max_residual,
        provenance: match (status.provenance(), inherited) {
            (Provenance::Analytic, Some(step)) => Provenance::FiniteDifference { step },
            (other, _) => other,
        },
        warnings,
    })
}
