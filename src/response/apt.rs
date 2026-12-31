// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Fully-analytic atomic polar tensor `dμ/dR` (the IR intensity input) —
//! the first target of the "no finite differences on production
//! paths" directive.
//!
//! # What the production dipole is, and therefore what its derivative is
//!
//! The g-xTB molecular dipole (assembly.rs) is
//!
//! ```text
//!   μ_γ = Σ_A q_A^Mulliken · R_{A,γ} + Σ_A μ^AES_{A,γ}(P; R)
//! ```
//!
//! so the exact geometry derivative has four closed-form pieces:
//!
//! 1. STATIC: the displaced atom carries its charge, `q_i δ_{γα}`.
//! 2. MULLIKEN CHARGE FLOW: `Σ_A (dq_A/dR_{iα}) R_{A,γ}` with
//!    `dq_A = −[pop(dP, S) + pop(P, dS)]` — the same bilinear
//!    production-contraction trick the model-Born-charge builder
//!    ([`crate::phonon::nac`]) gates against an FD dipole identity.
//! 3. FROZEN AES RESPONSE: the geometry derivative of the cumulative atomic
//!    dipoles at fixed density — already built by the SCF state generation
//!    into `aes_atomic_multipole_derivatives` (with the q-vSZP basis-charge
//!    and CN chains the production gradient consumes; nothing is re-derived
//!    here).
//! 4. DENSITY-RESPONSE AES: the atomic dipoles are LINEAR in the density
//!    (a pure moment-block contraction), so the response term is the same
//!    builder evaluated at `dP/dR` (`crate::hessian::frozen_aes_row`'s
//!    `aes_frozen_multipoles`, `include_derivatives = false`).
//!
//! `dP/dR` comes from the analytic-Hessian CPHF machinery
//! ([`super::geometry_density`]); nothing in this module differentiates
//! numerically. The retired 6-SCF field-difference route
//! ([`crate::vibrational::apt_from_field_gradients`]) stays as the
//! cross-gate and fallback where required by the Hamiltonian.
//!
//! For a collinear unrestricted reference the two coupled spin-density
//! responses enter through their sum. With a static electric bias, the
//! geometry derivative of its Fock coupling is included in the right-hand
//! side. At finite electronic temperature the geometry response includes
//! occupation changes at fixed particle counts. The dipole functional at
//! fixed geometry is linear in total density.
//!
//! See Gerratt and Mills,
//! [J. Chem. Phys. 49, 1719–1729 (1968)](https://doi.org/10.1063/1.1670299)
//! for dipole geometry derivatives, and de Gironcoli,
//! [Phys. Rev. B 51, 6773–6776 (1995)](https://doi.org/10.1103/PhysRevB.51.6773)
//! for the occupation response in density-functional perturbation theory.
//!
//! SAME solves: [`analytic_apt_with_cache`] takes the
//! [`GeometryResponseCache`](super::geometry_density::GeometryResponseCache)
//! the Hessian filled and does none of its own, so an `--ir` run solves each
//! `U^{(R)}` column once instead of twice. [`analytic_apt`] without a cache
//! still solves all `3N`.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::molecule::Molecule;

/// The analytic atomic polar tensor: `apt[3·atom + axis][γ] = dμ_γ/dR_{atom,axis}`
/// (a.u.). Molecular restricted and collinear unrestricted references may
/// include a static electric bias. NN parameter shifts have to follow the
/// geometry (`NnParameterShifts::following`).
pub fn analytic_apt(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<Vec<[f64; 3]>> {
    analytic_apt_with_cache(calculator, molecule, scf_options, None)
}

/// [`analytic_apt`] reading its `dP/dR` columns from a shared
/// [`GeometryResponseCache`](super::geometry_density::GeometryResponseCache)
/// instead of solving them (design §12 (response caching and streaming (ii))).
///
/// An `--ir` run computes the analytic Hessian first, and that Hessian's CPHF
/// loop solves exactly the `3N` `U^{(R)}` columns this function needs, around
/// exactly this state. With the cache passed in, the APT performs ZERO
/// response solves; without it, `3N`. The numbers are the same either way —
/// the cache refuses a state or a solver configuration that is not the one it
/// was filled at, so a reused column is always the column this function would
/// have produced (the cache type's docs spell out why it is bit-identical).
///
/// A cache that is missing some columns solves only those.
pub fn analytic_apt_with_cache(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    cache: Option<&mut super::geometry_density::GeometryResponseCache>,
) -> Result<Vec<[f64; 3]>> {
    let solver = cache
        .as_deref()
        .map(|entry| *entry.solver_config())
        .unwrap_or_default();
    let uncached = cache.is_none();
    let (apt, report) = analytic_apt_report(calculator, molecule, scf_options, cache, &solver)?;
    if uncached {
        report.emit();
    }
    Ok(apt)
}

/// The first-order electric properties of a molecule at a stationary density,
/// from its first-order total densities. For any reference whose energy
/// depends on a uniform field through the g-xTB dipole of the total density:
/// ROKS, noncollinear GKS, at zero or finite electronic temperature.
#[derive(Clone, Debug, PartialEq)]
pub struct ElectricResponse {
    /// `μ = −dA/dF` (e·bohr), about the coordinate origin.
    pub dipole: [f64; 3],
    /// `α_ab = −d²A/dF_a dF_b` (bohr³).
    pub polarizability: [[f64; 3]; 3],
    /// `dμ_γ/dR_i` in `[3·atom + axis][γ]` (e).
    pub polar_tensor: Vec<[f64; 3]>,
}

impl ElectricResponse {
    /// Every number, dipole first.
    pub(crate) fn values(&self) -> impl Iterator<Item = &f64> {
        let Self { dipole, polarizability, polar_tensor } = self;
        dipole.iter().chain(polarizability.iter().flatten()).chain(polar_tensor.iter().flatten())
    }

    /// [`Self::values`] in place.
    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut f64> {
        let Self { dipole, polarizability, polar_tensor } = self;
        dipole
            .iter_mut()
            .chain(polarizability.iter_mut().flatten())
            .chain(polar_tensor.iter_mut().flatten())
    }
}

/// The dipole moment of the total density of `generated.electronic_state`.
pub(crate) fn state_dipole(
    molecule: &Molecule,
    generated: &crate::integrals::GeneratedScfState,
) -> Result<[f64; 3]> {
    let state = &generated.electronic_state;
    let charges = state.atomic_charges.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("the dipole moment requires atomic charges".to_string())
    })?;
    let mut dipole = [0.0; 3];
    for (atom, charge) in molecule.atoms().iter().zip(charges) {
        for axis in 0..3 {
            dipole[axis] += charge * atom.position[axis];
        }
    }
    if let Some(multipoles) = &state.aes_atomic_multipoles {
        for atomic in &multipoles.dipoles {
            for axis in 0..3 {
                dipole[axis] += atomic[axis];
            }
        }
    }
    Ok(dipole)
}

/// [`ElectricResponse`] from the total-density response to every nuclear
/// coordinate and to the three field directions, at the density and charges of
/// `generated.electronic_state`.
pub(crate) fn electric_response(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &crate::integrals::GeneratedScfState,
    nuclear: &[crate::matrix::Matrix],
    field: &[crate::matrix::Matrix],
) -> Result<ElectricResponse> {
    let mut state = generated.clone();
    if let Some(charges) = &state.electronic_state.atomic_charges {
        state.atomic_charges = charges.clone();
    }
    let mut polarizability = [[0.0; 3]; 3];
    for (a, row) in polarizability.iter_mut().enumerate() {
        let mut direction = [0.0; 3];
        direction[a] = 1.0;
        let operator = state.scc_potential.field_coupling_fock(direction)?;
        for (value, density) in row.iter_mut().zip(field) {
            *value = -operator
                .data()
                .iter()
                .zip(density.data())
                .map(|(h, p)| h * p)
                .sum::<f64>();
        }
    }
    let columns: Vec<_> = nuclear.iter().collect();
    Ok(ElectricResponse {
        dipole: state_dipole(molecule, &state)?,
        polarizability,
        polar_tensor: analytic_apt_from_state_and_responses(
            calculator, molecule, options, &state, &columns,
        )?,
    })
}

/// Check the model constraints independently of the vibrational route.
pub(crate) fn analytic_apt_applies(
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<()> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "molecular APT needs an isolated system; use periodic Born effective charges for a cell"
                .into(),
        ));
    }
    let reference = options.reference_class_for(molecule);
    if !(reference.is_restricted() || reference.is_unrestricted()) {
        return Err(GxtbError::InvalidInput(format!(
            "analytic APT requires a restricted or collinear unrestricted reference; got {}",
            reference.label(),
        )));
    }
    if options.nn_shifts.is_some() {
        if options.nn_path().is_none() {
            return Err(GxtbError::InvalidInput(
                "analytic APT with NN parameter shifts needs shifts that follow the geometry"
                    .into(),
            ));
        }
        if options.resolved_electronic_kt() > 0.0
            || crate::solvation::cpcmx_post::requested(options)
        {
            return Err(GxtbError::InvalidInput(
                "analytic APT with NN parameter shifts has neither smeared occupations nor \
                 post-SCF CPCM-X"
                    .into(),
            ));
        }
    }
    Ok(())
}

pub(crate) fn analytic_apt_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    cache: Option<&mut super::geometry_density::GeometryResponseCache>,
    solver: &super::ResponseSolverConfig,
) -> Result<(Vec<[f64; 3]>, super::solver::ResponseReport)> {
    analytic_apt_applies(molecule, scf_options)?;
    if scf_options.nn_path().is_some() {
        let (apt, status) = crate::nn::path_hessian::following_polar_tensor(
            calculator,
            molecule,
            scf_options,
            solver,
        )?;
        let mut report = super::solver::ResponseReport::new();
        report.converged = status.converged;
        report.max_residual = status.max_residual;
        report.iterations = status.iterations;
        if !status.converged {
            report.warnings.push(format!(
                "WARNING [cpscf] the NN-xTB polar tensor did not converge (largest residual {:.3e})",
                status.max_residual
            ));
        }
        return Ok((apt, report));
    }
    if crate::solvation::cpcmx_post::requested(scf_options) {
        return post_scf_solvated_apt(calculator, molecule, scf_options, solver);
    }
    let mut options = crate::nn::path::fitted(scf_options, molecule)?;
    options.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;

    crate::response::degenerate_shell::warn_derivatives(&generated, "atomic polar tensor (IR intensities)");
    let nat = molecule.len();
    let coordinates: Vec<usize> = (0..3 * nat).collect();
    if let Some(kt) = generated
        .electronic_state
        .electronic_kt
        .filter(|&kt| kt > 0.0)
    {
        if !generated.scf.converged || !generated.scc_converged {
            return Err(GxtbError::InvalidInput(
                "finite-temperature analytic APT requires a converged SCF reference".into(),
            ));
        }
        if let Some(cache) = cache {
            cache.require_solver_config(solver)?;
            cache.require_response_inputs(calculator, molecule, &options, &generated)?;
        }
        let (responses, report) =
            super::geometry_density::thermal_total_density_geometry_derivatives(
                calculator,
                molecule,
                &options,
                &mut generated,
                kt,
                solver,
            )?;
        let references: Vec<_> = responses.iter().collect();
        let apt = analytic_apt_from_state_and_responses(
            calculator,
            molecule,
            &options,
            &generated,
            &references,
        )?;
        return Ok((apt, report));
    }
    if let Some(cache) = cache {
        cache.require_solver_config(solver)?;
        let responses =
            cache.get_or_solve(calculator, molecule, &options, &mut generated, &coordinates)?;
        let apt = analytic_apt_from_state_and_responses(
            calculator, molecule, &options, &generated, &responses,
        )?;
        Ok((apt, cache.report().clone()))
    } else {
        let (responses, report) =
            super::geometry_density::density_geometry_derivatives_for_with_report(
                calculator,
                molecule,
                &options,
                &mut generated,
                &coordinates,
                solver,
            )?;
        let columns: Vec<_> = responses.iter().collect();
        let apt = analytic_apt_from_state_and_responses(
            calculator, molecule, &options, &generated, &columns,
        )?;
        Ok((apt, report))
    }
}

/// `dμ/dR = −d²E/dF dR` of the total post-SCF CPCM-X energy. The restoring
/// free energy enters with the second-order charge response, so the columns of
/// `dP/dR` alone do not give it. A closed shell at integer occupation takes
/// the mixed derivative with `R` as the Hellmann–Feynman index
/// (`solvation::cpcmx_post::raman`), every other reference the slope of the
/// self-consistent model in the strength of the free energy.
fn post_scf_solvated_apt(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    solver: &super::ResponseSolverConfig,
) -> Result<(Vec<[f64; 3]>, super::solver::ResponseReport)> {
    use crate::solvation::restoring_strength;
    let mut report = super::solver::ResponseReport::new();
    let mut absorb = |solved: super::solver::ResponseReport| {
        for summary in solved.solves {
            report.absorb_summary(summary, &[]);
        }
        report.warnings.extend(solved.warnings);
    };
    let tensor = |options: &GeneratedScfOptions| {
        analytic_apt_report(calculator, molecule, options, None, solver)
    };
    let closed_shell = options.reference_class_for(molecule).is_restricted()
        && options.scf.electronic_kt.is_none_or(|kt| kt <= 0.0);
    let (mut apt, solved) = tensor(&restoring_strength::conductor(options))?;
    absorb(solved);
    if closed_shell {
        let mut conductor = restoring_strength::conductor(options);
        conductor.include_derivative_buffers = true;
        let mut generated = calculator.generate_scf_state(molecule, conductor)?;
        let controls = super::taylor_response::TaylorResponseOptions {
            solver: *solver,
            ..Default::default()
        };
        let (restoring, solved) = crate::solvation::cpcmx_post::raman::restoring_polar_tensor(
            calculator, molecule, options, &mut generated, &controls,
        )?;
        absorb(solved);
        restoring_strength::add_to(
            apt.iter_mut().flatten(),
            &restoring.into_iter().flatten().collect::<Vec<_>>(),
        );
        return Ok((apt, report));
    }
    let slope = restoring_strength::slope(options, |options| {
        let (part, solved) = tensor(options)?;
        absorb(solved);
        Ok(part.into_iter().flatten().collect())
    })?;
    restoring_strength::add_to(apt.iter_mut().flatten(), &slope.values);
    report.warnings.push(restoring_strength::note("polar tensor", &slope));
    Ok((apt, report))
}

/// Assemble the production dipole derivative from a converged state and its
/// total density-response columns, without a second SCF or response solve.
/// Both restricted and unrestricted references use the same total-density
/// Mulliken/AES dipole. Per-spin amplitudes remain with the VCD caller.
pub(crate) fn analytic_apt_from_state_and_responses(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &crate::integrals::GeneratedScfState,
    responses: &[&crate::matrix::Matrix],
) -> Result<Vec<[f64; 3]>> {
    let coordinates: Vec<usize> = (0..3 * molecule.len()).collect();
    analytic_apt_columns(
        calculator,
        molecule,
        options,
        generated,
        &coordinates,
        responses,
    )
}

pub(crate) fn analytic_apt_columns(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &crate::integrals::GeneratedScfState,
    coordinates: &[usize],
    responses: &[&crate::matrix::Matrix],
) -> Result<Vec<[f64; 3]>> {
    if coordinates.len() != responses.len() || coordinates.iter().any(|&c| c / 3 >= molecule.len())
    {
        return Err(GxtbError::InvalidInput(
            "analytic APT needs one density-response matrix per valid coordinate".into(),
        ));
    }
    let missing = |what: &str| GxtbError::InvalidInput(format!("analytic APT requires {what}"));
    let density = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| missing("the converged density"))?;
    let overlap = generated
        .electronic_state
        .overlap
        .as_ref()
        .ok_or_else(|| missing("the overlap"))?;
    let overlap_derivatives = generated
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivatives"))?;
    let ao_shell = &generated.scc_potential.ao_shell;
    let shell_atoms = &generated.shell_atoms;
    let atomic_charges = &generated.atomic_charges;
    let aes_on = generated.electronic_state.aes_atomic_multipoles.is_some();
    let aes_frozen_derivatives = if aes_on {
        Some(
            generated
                .electronic_state
                .aes_atomic_multipole_derivatives
                .as_ref()
                .ok_or_else(|| {
                    missing("AES multipole derivative buffers (derivative buffers on)")
                })?,
        )
    } else {
        None
    };

    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let mut apt = Vec::with_capacity(coordinates.len());
    for (slot, &coordinate) in coordinates.iter().enumerate() {
        let atom_moved = coordinate / 3;
        let axis = coordinate % 3;
        let mut entry = [0.0_f64; 3];

        // 1. Static: the moved atom carries its converged Mulliken charge.
        entry[axis] += atomic_charges[atom_moved];

        // 2. Mulliken charge flow (production bilinear contraction twice —
        //    no second convention to drift).
        let from_density = crate::scf::mulliken_ao_populations(responses[slot], overlap)?;
        let from_metric =
            crate::scf::mulliken_ao_populations(density, &overlap_derivatives[coordinate])?;
        for (ao, (dp, dm)) in from_density.iter().zip(from_metric.iter()).enumerate() {
            let atom = shell_atoms[ao_shell[ao]];
            let dq = -(dp + dm);
            for gamma in 0..3 {
                entry[gamma] += dq * positions[atom][gamma];
            }
        }

        if let Some(frozen) = aes_frozen_derivatives {
            // 3. Frozen AES response: the state's own per-coordinate
            //    derivative multipoles (the gradient's source of truth).
            let frozen_row = frozen
                .get(coordinate)
                .ok_or_else(|| missing("a full 3N set of AES multipole derivatives"))?;
            for dipole in frozen_row.dipoles.iter() {
                for gamma in 0..3 {
                    entry[gamma] += dipole[gamma];
                }
            }
            // 4. Density-response AES: dipoles are linear in P, so evaluate
            //    the production builder at dP (the stored "charges" of that
            //    evaluation are meaningless and unused).
            let (response_multipoles, _) = crate::hessian::frozen_aes_row::aes_frozen_multipoles(
                calculator,
                molecule,
                options,
                generated,
                responses[slot],
                false,
            )?;
            for dipole in response_multipoles.dipoles.iter() {
                for gamma in 0..3 {
                    entry[gamma] += dipole[gamma];
                }
            }
        }
        for value in entry.iter() {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "non-finite analytic APT entry at coordinate {coordinate}"
                )));
            }
        }
        apt.push(entry);
    }
    Ok(apt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::CoordinateUnit;
    use crate::parameters::ParameterStore;

    #[test]
    fn the_biased_open_shell_apt_matches_the_independent_field_gradient() {
        use crate::molecule::Atom;
        let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let radical = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 7,
                    position: [0.04, -0.04, 0.07],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.51, 1.08, 0.15],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.49, 1.12, -0.12],
                },
            ],
            0,
            2,
        )
        .unwrap();
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options.scf.residual_tolerance = 1.0e-10;
        for bias in [None, Some([0.008, -0.002, 0.006])] {
            options.electric_field = bias;
            let (analytic, report) = analytic_apt_report(
                &calc,
                &radical,
                &options,
                None,
                &super::super::ResponseSolverConfig::default(),
            )
            .unwrap();
            assert!(report.converged);
            let magnitude = analytic
                .iter()
                .flatten()
                .map(|v| v.abs())
                .fold(0.0, f64::max);
            assert!(magnitude > 0.1);
            let mut previous: Option<Vec<[f64; 3]>> = None;
            let mut errors = Vec::new();
            let mut richardson = f64::INFINITY;
            for step in [0.004, 0.002, 0.001, 0.0005] {
                let field =
                    crate::vibrational::apt_from_field_gradients(&calc, &radical, &options, step)
                        .unwrap();
                let mut error = 0.0_f64;
                let mut extrapolated_error = 0.0_f64;
                for (i, row) in analytic.iter().enumerate() {
                    for axis in 0..3 {
                        error = error.max((field[i][axis] - row[axis]).abs());
                        if let Some(coarse) = &previous {
                            let extrapolated = (4.0 * field[i][axis] - coarse[i][axis]) / 3.0;
                            extrapolated_error =
                                extrapolated_error.max((extrapolated - row[axis]).abs());
                        }
                    }
                }
                if previous.is_some() {
                    richardson = richardson.min(extrapolated_error);
                }
                errors.push(error);
                previous = Some(field);
            }
            eprintln!(
                "NH2 APT at F={bias:?}: raw errors {errors:?}, Richardson {richardson:.4e}, residual {:.4e}",
                report.max_residual
            );
            assert!(
                richardson < 3.0e-7,
                "raw errors={errors:?}, Richardson={richardson:.3e}"
            );
            for a in 0..3 {
                for b in 0..3 {
                    let translated = (0..radical.len())
                        .map(|i| analytic[3 * i + a][b])
                        .sum::<f64>();
                    assert!(translated.abs() < 2.0e-8);
                }
            }
        }
    }

    /// The FD-FREE identity: displacing the WHOLE molecule rigidly changes
    /// the dipole by `Q_total · δR`, so `Σ_atoms ∂μ_γ/∂R_{i,α} = δ_{γα}·Q`
    /// exactly (zero for a neutral molecule). Every chain contributes to
    /// this sum — the static charges cancel against the Mulliken flow, and
    /// the AES atomic dipoles are translation invariant — so a dropped or
    /// double-counted leg breaks it at that leg's own magnitude. No
    /// reference, no step, no truncation: the tightest cheap gate this
    /// module can carry.
    #[test]
    fn analytic_apt_satisfies_the_translational_sum_rule() {
        let calc =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let options = GeneratedScfOptions::default();
        let apt = analytic_apt(&calc, &molecule, &options).expect("analytic APT");

        let mut worst = 0.0f64;
        let mut magnitude = 0.0f64;
        for alpha in 0..3 {
            for gamma in 0..3 {
                let mut sum = 0.0;
                for atom in 0..molecule.len() {
                    sum += apt[3 * atom + alpha][gamma];
                }
                // Neutral water: the exact value is zero for every (α, γ).
                worst = worst.max(sum.abs());
            }
        }
        for row in &apt {
            for value in row {
                magnitude = magnitude.max(value.abs());
            }
        }
        eprintln!(
            "APT translational sum rule: worst |Σ_atoms dμ/dR| = {worst:.3e} \
             (max |APT| = {magnitude:.3})"
        );
        assert!(
            magnitude > 0.1,
            "APT collapsed ({magnitude:.3e}) — vacuous probe"
        );
        // CPHF solves at 1e-10 and the AES chains are analytic, so the sum
        // rule holds at solver precision; 1e-8 leaves two orders of headroom
        // and sits ~7 orders below any dropped chain.
        assert!(
            worst < 1.0e-8,
            "APT breaks the translational sum rule at {worst:.3e} — a chain is \
             missing or double-counted"
        );
    }

    /// The defining cross-gate: analytic APT vs the retired production route
    /// (6 field-displaced analytic gradients, `∂μ/∂R = −∂²E/∂F∂R` by the
    /// mixed-partial identity — an INDEPENDENT differentiation direction, so
    /// nothing is compared against itself). Water exercises charges, the
    /// Mulliken flow AND the AES atomic-dipole chains (both frozen and
    /// response legs — dropping any one of them measured O(1e-2..1e-1) on
    /// this gate during bring-up). Calibration by STEP-SENSITIVITY
    /// arbitration (the house diagnostic): the field route's deviation from
    /// the analytic tensor scales exactly O(h²) — measured 6.0e-5 → 1.5e-5
    /// → 3.76e-6 at h = 4e-3 / 2e-3 / 1e-3 — i.e. the FD route converges
    /// TOWARD the analytic answer, which is therefore the reference side.
    /// The 5e-6 bound sits just above the h = 1e-3 truncation floor and
    /// four orders below a dropped chain.
    #[test]
    fn analytic_apt_matches_the_field_difference_route() {
        let calc =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let options = GeneratedScfOptions::default();

        let analytic = analytic_apt(&calc, &molecule, &options).expect("analytic APT");
        let field =
            crate::vibrational::apt_from_field_gradients(&calc, &molecule, &options, 1.0e-3)
                .expect("field-difference APT");

        let mut worst = 0.0f64;
        let mut magnitude = 0.0f64;
        for (row_analytic, row_field) in analytic.iter().zip(field.iter()) {
            for gamma in 0..3 {
                worst = worst.max((row_analytic[gamma] - row_field[gamma]).abs());
                magnitude = magnitude.max(row_analytic[gamma].abs());
            }
        }
        eprintln!(
            "APT analytic-vs-field gate: worst |Δ| = {worst:.3e}, max |APT| = {magnitude:.3}"
        );
        assert!(
            magnitude > 0.1,
            "APT magnitudes collapsed ({magnitude:.3e}) — vacuous probe"
        );
        assert!(
            worst < 5.0e-6,
            "analytic APT vs field-difference route: worst |Δ| = {worst:.3e} a.u."
        );
    }
}
