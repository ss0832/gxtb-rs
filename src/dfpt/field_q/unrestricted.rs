// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Collinear finite-q longitudinal response on the Born–von Kármán supercell.
//!
//! The real and imaginary parts of the plane wave span a commensurate
//! q sector. Solving their coupled unrestricted orbital response in real
//! space and projecting back to q is equivalent to using (k+q,k) blocks.
//! The finite-temperature route differentiates the spin-resolved Fermi
//! density at fixed spin populations. See [de Gironcoli](https://doi.org/10.1103/PhysRevB.51.6773).

use faer::c64;

use super::{DielectricAtQ, finish_dielectric_at_q};
use crate::dfpt::ground_state::{BlochGroundState, ReferenceChannel};
use crate::dfpt::kernel_q::{CHARGE_MAP_SIGN, ChargeSector};
use crate::dfpt::phased::{PhasedLayout, Torus};
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf_kernel_exchange::shell_charge_response;
use crate::hessian::cpscf_uhf::{PreparedUcphfKernel, SpinPair, UcphfSystem};
use crate::hessian::metallic::UnrestrictedSmearedState;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::{Molecule, dot};
use crate::response::ResponseSolverConfig;
use crate::response::kernel::project_occ_virt;
use crate::response::solver::{
    self, Amplitude, Density, ResponseReport, ResponseSystem, SolveSummary,
};

enum SpinReference {
    Integer(UcphfSystem, ResponseSystem<f64>),
    Smeared(UnrestrictedSmearedState, Matrix),
}

fn require_reference(options: &GeneratedScfOptions, generated: &GeneratedScfState) -> Result<()> {
    generated
        .scc_potential
        .refuse_density_head("the finite-q field response")?;
    if options.solvation.is_some() || generated.scc_potential.solvation_state().is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "finite-q collinear DFPT with a molecular solvent".into(),
            stage: "periodic solvent response".into(),
        });
    }
    Ok(())
}

fn require_positive_gap(
    propagator: &crate::hessian::cpscf::OccVirtResponsePropagator,
    spin: &str,
    min_denominator: f64,
) -> Result<()> {
    if let (Some(&homo), Some(&lumo)) =
        (propagator.occupied().last(), propagator.virtuals().first())
    {
        let occupied = propagator.orbital_energies[homo];
        let vacant = propagator.orbital_energies[lumo];
        let gap = vacant - occupied;
        let floor =
            min_denominator.max(128.0 * f64::EPSILON * occupied.abs().max(vacant.abs()).max(1.0));
        if !gap.is_finite() || gap <= floor {
            return Err(GxtbError::InvalidInput(format!(
                "open-shell finite-q DFPT needs a resolved {spin} gap; got {gap:.6e} hartree"
            )));
        }
    }
    Ok(())
}

pub(super) fn dielectric_at_q(
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    q: [f64; 3],
    config: &ResponseSolverConfig,
) -> Result<DielectricAtQ> {
    require_reference(options, generated)?;
    crate::calculator::require_converged_probe(generated, "open-shell finite-q DFPT")?;
    let ground = BlochGroundState::from_supercell_state_for_spin(
        generated,
        molecule,
        replication,
        ReferenceChannel::Alpha,
    )?;
    // Uses the same commensurability gate as the restricted (k+q,k) solver.
    ground.k_plus_q_index(0, q)?;
    let q_cartesian = ground.cartesian_q(q);
    let norm_squared = dot(q_cartesian, q_cartesian);
    if !norm_squared.is_finite() || norm_squared <= 0.0 {
        return Err(GxtbError::InvalidInput(
            "invalid Cartesian q for open-shell DFPT".into(),
        ));
    }
    let layout = PhasedLayout::new(
        Torus::new(replication)?,
        ground.translations().to_vec(),
        q,
        q_cartesian,
        ground.nao_primitive,
    )?;
    let cells = layout.cells();
    let nat = molecule.len() / cells;
    let state = &generated.electronic_state;
    let potential = &mut generated.scc_potential;
    let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let base_alpha = state
        .alpha_density
        .as_ref()
        .ok_or_else(|| missing("alpha density"))?;
    let base_beta = state
        .beta_density
        .as_ref()
        .ok_or_else(|| missing("beta density"))?;
    let f_alpha = state
        .alpha_fock
        .as_ref()
        .ok_or_else(|| missing("alpha Fock"))?;
    let f_beta = state
        .beta_fock
        .as_ref()
        .ok_or_else(|| missing("beta Fock"))?;
    let n_alpha = state
        .alpha_electron_count
        .ok_or_else(|| missing("alpha electron count"))?;
    let n_beta = state
        .beta_electron_count
        .ok_or_else(|| missing("beta electron count"))?;
    let reference = if let Some(kt) = state.electronic_kt.filter(|&kt| kt > 0.0) {
        SpinReference::Smeared(
            UnrestrictedSmearedState::from_converged(
                f_alpha, f_beta, overlap, n_alpha, n_beta, kt,
            )?,
            Matrix::zeros(overlap.nrows(), overlap.ncols()),
        )
    } else {
        let propagator = UcphfSystem::from_converged(f_alpha, f_beta, overlap, n_alpha, n_beta)?;
        require_positive_gap(&propagator.alpha, "alpha", config.min_denominator)?;
        require_positive_gap(&propagator.beta, "beta", config.min_denominator)?;
        let system = ResponseSystem::molecular_unrestricted(&propagator)?;
        SpinReference::Integer(propagator, system)
    };
    let ao_shell = potential.ao_shell.clone();
    let shell_atoms = potential.shell_atoms.clone();
    let nshell_super = shell_atoms.len();
    let nshell = nshell_super / cells;
    if nshell == 0 || !nshell_super.is_multiple_of(cells) {
        return Err(GxtbError::InvalidInput(
            "open-shell finite-q DFPT needs a cell-major shell layout".into(),
        ));
    }
    for cell in 0..cells {
        for shell in 0..nshell {
            if shell_atoms[shell] >= nat
                || shell_atoms[cell * nshell + shell] != cell * nat + shell_atoms[shell]
            {
                return Err(GxtbError::InvalidInput(format!(
                    "open-shell finite-q DFPT has an inconsistent shell layout at cell {cell}, shell {shell}"
                )));
            }
        }
    }
    let wave: Vec<c64> = shell_atoms
        .iter()
        .map(|&atom| {
            let angle = dot(q_cartesian, molecule.atoms()[atom].position);
            c64::new(angle.cos(), angle.sin())
        })
        .collect();
    let (charge_sector, _, _, _) = ChargeSector::build(state, potential, options, &layout)?;
    let prepared = PreparedUcphfKernel::new(state, potential, options, base_alpha, base_beta)?;
    let mut kernel = |density: &Density<f64>| {
        let (alpha, beta) = density.pair()?;
        let (alpha, beta) = prepared.apply(alpha, beta)?;
        Ok(Density::unrestricted(alpha, beta))
    };
    let mut report = ResponseReport::new();
    let mut solve = |label, component: fn(c64) -> f64| -> Result<Vec<f64>> {
        let nao = overlap.nrows();
        let site: Vec<_> = wave.iter().copied().map(component).collect();
        let mut operator = Matrix::zeros(nao, nao);
        for row in 0..nao {
            for col in 0..nao {
                operator[(row, col)] = CHARGE_MAP_SIGN
                    * 0.5
                    * (site[ao_shell[row]] + site[ao_shell[col]])
                    * overlap[(row, col)];
            }
        }
        let density = match &reference {
            SpinReference::Integer(propagator, system) => {
                let alpha = project_occ_virt(&propagator.alpha, &operator)?.scaled(-1.0);
                let beta = project_occ_virt(&propagator.beta, &operator)?.scaled(-1.0);
                let rhs = Amplitude::from_ov_matrices(system, &[&alpha, &beta])?;
                let solution = solver::solve(system, &mut kernel, &rhs, label, config)?;
                report.absorb(&solution);
                let [alpha, beta]: [Matrix; 2] = solution
                    .amplitudes
                    .to_ov_matrices(system)?
                    .try_into()
                    .map_err(|_| missing("two spin response blocks"))?;
                propagator.amplitudes_to_ao_densities(&SpinPair { alpha, beta })?
            }
            SpinReference::Smeared(smeared, metric) => {
                let solved = smeared.solve(
                    &operator,
                    &operator,
                    metric,
                    &mut |pa, pb| prepared.apply(pa, pb),
                    label,
                    config,
                )?;
                report.absorb_summary(
                    SolveSummary {
                        perturbation: label.into(),
                        residual: solved.residual,
                        iterations: solved.iterations,
                        converged: solved.converged,
                    },
                    &solved.warnings,
                );
                SpinPair {
                    alpha: solved.density_alpha,
                    beta: solved.density_beta,
                }
            }
        };
        let mut total = density.alpha;
        total.add_assign(&density.beta)?;
        shell_charge_response(overlap, &ao_shell, nshell_super, &total)
    };
    let real = solve("finite-q collinear cosine perturbation", |v| v.re)?;
    let imaginary = solve("finite-q collinear sine perturbation", |v| v.im)?;
    let folded: Vec<_> = real
        .into_iter()
        .zip(imaginary)
        .map(|(re, im)| c64::new(re, im))
        .collect();
    let mut charges = vec![c64::new(0.0, 0.0); nshell];
    for cell in 0..cells {
        let phase = layout.phase(cell).conj();
        for shell in 0..nshell {
            charges[shell] += phase * folded[cell * nshell + shell] / cells as f64;
        }
    }
    let mut defect = 0.0_f64;
    let mut scale = 0.0_f64;
    for cell in 0..cells {
        let phase = layout.phase(cell);
        for shell in 0..nshell {
            let unfolded = folded[cell * nshell + shell];
            defect = defect.max((unfolded - phase * charges[shell]).norm());
            scale = scale.max(unfolded.norm());
        }
    }
    if report.converged && defect > 1e-8 * scale.max(1e-6) {
        return Err(GxtbError::InvalidInput(format!(
            "open-shell finite-q DFPT reference breaks primitive translations: shell-response defect {defect:.6e} on scale {scale:.6e}"
        )));
    }
    finish_dielectric_at_q(
        molecule,
        replication,
        q,
        q_cartesian,
        charges,
        &shell_atoms[..nshell],
        &wave[..nshell],
        |delta| Ok(charge_sector.potential(delta)),
        report,
    )
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "open-shell finite-q DFPT needs the reference {what}"
    ))
}
