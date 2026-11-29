// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Site-resolved C, N and O K-edge transitions in a frozen g-xTB valence space.
//! The construction, energy references and finite-cell convention are in
//! docs/nexafs.md. All configuration energies and broadened axes are in eV.

use crate::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::formula::{
    CartesianGaussianPrimitive, ContractedGaussian, moment_cgto_multi,
    spherical_overlap_from_cartesian,
};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::{Molecule, dot, norm};
use crate::periodic::{EwaldSummation, lattice_translations_within, supercell};
use crate::response::HARTREE_TO_EV;
use crate::scf::generalized_symmetric_eigen;
use std::f64::consts::{LN_2, PI};
use std::fmt::Write;

pub const ENERGY_REFERENCE: &str = "Free-atom lowest K ionization threshold plus the ground-state shell charge potential; screened direct electron-hole interaction in the g-xTB valence space. No spectrum-dependent shift.";
pub const MODEL: &str = "Frozen valence, orthogonalized Gaussian 1s, screened monopole direct exciton; electric dipole absorption.";
pub fn atomic_threshold_ev(z: u8) -> Result<f64> {
    match z {
        6 => Ok(296.2),  // Bisgaard et al., Physica Scripta 17, 49 (1978).
        7 => Ok(409.64), // Sant'Anna et al., Phys. Rev. Lett. 107, 033001 (2011).
        8 => Ok(544.02), // Stolte et al., J. Phys. B 30, 4489 (1997).
        _ => Err(invalid(format!(
            "no K-edge reference for atomic number {z}; supported elements are C, N and O"
        ))),
    }
}

fn invalid(message: impl Into<String>) -> GxtbError {
    GxtbError::InvalidInput(format!("NEXAFS: {}", message.into()))
}

#[derive(Clone, Debug)]
pub struct NexafsOptions {
    /// Primitive atom index, zero-based. None selects every matching site.
    pub absorber: Option<usize>,
    /// Optional element filter (atomic number).
    pub element: Option<u8>,
    /// Unit vector is formed internally. None gives the orientational average.
    pub polarization: Option<[f64; 3]>,
    pub energy_range_ev: Option<[f64; 2]>,
    pub step_ev: f64,
    pub fwhm_ev: f64,
    /// Uniform primitive k mesh folded into a neutral supercell.
    pub replication: [usize; 3],
}

impl Default for NexafsOptions {
    fn default() -> Self {
        Self {
            absorber: None,
            element: None,
            polarization: None,
            energy_range_ev: None,
            step_ev: 0.1,
            fwhm_ev: 1.0,
            replication: [1; 3],
        }
    }
}

#[derive(Clone, Debug)]
pub struct NexafsLine {
    pub absorber: usize,
    pub element: u8,
    pub energy_ev: f64,
    /// Energy measured from the lowest state of the same absorber.
    pub relative_ev: f64,
    /// Oscillator strength along three unit Cartesian polarizations.
    pub strength_xyz: [f64; 3],
    pub strength: f64,
    pub transition_dipole: [f64; 3],
    /// 2 for a paired closed-shell channel, 1 for each unrestricted spin.
    pub spin_weight: f64,
    pub spin: &'static str,
}

#[derive(Clone, Debug)]
pub struct NexafsSpectrum {
    pub lines: Vec<NexafsLine>,
    pub energy_ev: Vec<f64>,
    /// Sum over selected sites, oscillator strength per eV.
    pub intensity: Vec<f64>,
    pub replication: [usize; 3],
    pub folded_k_weight: f64,
    pub converged: bool,
    pub scf_cycles: usize,
    pub scc_cycles: usize,
    pub scf_residual: f64,
    pub fwhm_ev: f64,
}

impl NexafsSpectrum {
    pub fn export_text(&self) -> String {
        let mut out = format!(
            "# NEXAFS C/N/O K edges\n# {MODEL}\n# {ENERGY_REFERENCE}\n# replication {:?}; uniform k weight {:.10}; converged {}; SCF/SCC cycles {}/{}; SCF residual {:.4e}\n# Gaussian FWHM {:.6} eV; intensity is summed over the selected sites\n# lines: atom(1-based) Z spin E/eV relative/eV f_x f_y f_z f_selected\n",
            self.replication,
            self.folded_k_weight,
            self.converged,
            self.scf_cycles,
            self.scc_cycles,
            self.scf_residual,
            self.fwhm_ev
        );
        for l in &self.lines {
            writeln!(
                out,
                "# line {} {} {} {:.8} {:.8} {:.10e} {:.10e} {:.10e} {:.10e}",
                l.absorber + 1,
                l.element,
                l.spin,
                l.energy_ev,
                l.relative_ev,
                l.strength_xyz[0],
                l.strength_xyz[1],
                l.strength_xyz[2],
                l.strength
            )
            .unwrap();
        }
        out.push_str("# energy/eV    oscillator strength/eV\n");
        for (e, f) in self.energy_ev.iter().zip(&self.intensity) {
            writeln!(out, "{e:.8} {f:.10e}").unwrap();
        }
        out
    }
}

fn normalized(p: [f64; 3]) -> Result<[f64; 3]> {
    let length = p[0].hypot(p[1]).hypot(p[2]);
    if !length.is_finite() || length == 0.0 {
        return Err(invalid("polarization must be a finite nonzero vector"));
    }
    Ok(p.map(|v| v / length))
}

/// Overlap and three local dipole integrals with one periodically repeated core.
fn core_moments(state: &GeneratedScfState, site: usize) -> Result<Matrix> {
    let pot = &state.scc_potential;
    let atom = &pot.molecule.atoms()[site];
    let zeta = f64::from(atom.atomic_number) - 0.30;
    let alpha = 8.0 * zeta * zeta / (9.0 * PI);
    let core = ContractedGaussian {
        center: atom.position,
        primitives: vec![CartesianGaussianPrimitive {
            exponent: alpha,
            coefficient: 1.0,
            angular: [0; 3],
        }],
    };
    let mut moments = Matrix::zeros(state.ao_count, 4);
    let cell = pot.molecule.cell();
    let core_norm = if let Some(cell) = cell {
        let cutoff = (96.0 / alpha).sqrt();
        let images = lattice_translations_within(cell, cutoff, 0.0)?;
        images
            .iter()
            .map(|t| (-0.5 * alpha * dot(t.translation, t.translation)).exp())
            .sum::<f64>()
            .sqrt()
    } else {
        1.0
    };
    let powers = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]];
    for shell in &pot.shells {
        let functions = shell.cartesian_functions(&shell.coefficients);
        let mut cart: [Matrix; 4] = std::array::from_fn(|_| Matrix::zeros(1, functions.len()));
        let min_exp = shell
            .exponents
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let cutoff = (48.0 * (1.0 / alpha + 1.0 / min_exp)).sqrt();
        let delta = std::array::from_fn(|a| shell.center[a] - atom.position[a]);
        let mut translations = vec![[0.0; 3]];
        let mut center = shell.center;
        if let Some(cell) = cell {
            let nearest = cell.minimum_image_displacement(delta);
            center = std::array::from_fn(|a| atom.position[a] + nearest[a]);
            translations = lattice_translations_within(cell, cutoff, norm(nearest))?
                .into_iter()
                .map(|t| t.translation)
                .collect();
        }
        for translation in translations {
            let image = std::array::from_fn(|a| center[a] + translation[a]);
            if norm(std::array::from_fn(|a| image[a] - atom.position[a])) > cutoff {
                continue;
            }
            for (j, fnc) in functions.iter().enumerate() {
                let mut shell_image = fnc.clone();
                shell_image.center = image;
                let mut values = [0.0; 4];
                moment_cgto_multi(&core, &shell_image, atom.position, &powers, &mut values)?;
                for k in 0..4 {
                    cart[k][(0, j)] += values[k] / core_norm;
                }
            }
        }
        for k in 0..4 {
            let sph = spherical_overlap_from_cartesian(&cart[k], 0, shell.angular_momentum)?;
            for j in 0..sph.ncols() {
                moments[(shell.ao_offset + j, k)] = sph[(0, j)];
            }
        }
    }
    Ok(moments)
}

fn screened_hole(state: &GeneratedScfState, site: usize) -> Result<Vec<f64>> {
    let pot = &state.scc_potential;
    let hole = pot
        .shells
        .iter()
        .position(|s| {
            s.atom_index == site
                && s.angular_momentum == 0
                && crate::integrals::charge_shell_active(s)
        })
        .ok_or_else(|| invalid("absorber has no active s monopole"))?;
    let mut potential: Vec<f64> = if let Some(gamma) = &pot.gamma2 {
        (0..state.shell_count).map(|s| gamma[(s, hole)]).collect()
    } else if let Some(op) = &pot.gamma2_operator {
        let mut charge = vec![0.0; state.shell_count];
        charge[hole] = 1.0;
        op.apply(&charge)?
    } else {
        return Err(invalid(
            "the configured Hamiltonian supplies no screened second-order charge interaction",
        ));
    };
    // Polarization shells have no ground-state hardness parameters. Their
    // electron still sees the atom's monopole field. Complete these entries
    // with the neutral-population average over parametrized shells.
    let mut atomic = vec![(0.0, 0.0); pot.molecule.len()];
    for (s, shell) in pot.shells.iter().enumerate() {
        let weight = shell.reference_occupation;
        let item = &mut atomic[shell.atom_index];
        item.0 += weight * potential[s];
        item.1 += weight;
    }
    for (s, shell) in pot.shells.iter().enumerate() {
        if !crate::integrals::charge_shell_active(shell) {
            let (sum, weight) = atomic[shell.atom_index];
            if weight <= 0.0 {
                return Err(invalid("atom has no parametrized monopole for screening"));
            }
            potential[s] = sum / weight;
        }
    }
    Ok(potential)
}

struct SpinOrbitals {
    energy: Vec<f64>,
    coefficients: Matrix,
    vacancies: Vec<f64>,
    spin: &'static str,
    capacity: f64,
}

fn spin_orbitals(
    fock: &Matrix,
    s: &Matrix,
    density: &Matrix,
    spin: &'static str,
    capacity: f64,
) -> Result<SpinOrbitals> {
    let eig = generalized_symmetric_eigen(fock, s)?;
    let sc = s.mul(&eig.vectors)?;
    let dsc = density.mul(&sc)?;
    let mut vacancies = Vec::with_capacity(eig.values.len());
    for a in 0..eig.values.len() {
        let occupied = (0..s.nrows())
            .map(|i| sc[(i, a)] * dsc[(i, a)])
            .sum::<f64>()
            / capacity;
        if !occupied.is_finite() || !(-1e-6..=1.0 + 1e-6).contains(&occupied) {
            return Err(invalid(format!(
                "orbital {a} occupation per spin {occupied} outside [0,1]"
            )));
        }
        vacancies.push((1.0 - occupied.clamp(0.0, 1.0)).sqrt());
    }
    Ok(SpinOrbitals {
        energy: eig.values,
        coefficients: eig.vectors,
        vacancies,
        spin,
        capacity,
    })
}

fn site_lines(
    state: &GeneratedScfState,
    orbitals: &[SpinOrbitals],
    site: usize,
    pol: Option<[f64; 3]>,
    image_self: f64,
) -> Result<Vec<NexafsLine>> {
    let pot = &state.scc_potential;
    let element = pot.molecule.atoms()[site].atomic_number;
    let moments = core_moments(state, site)?;
    let interaction = screened_hole(state, site)?;
    let (shift, hole) = neutral_core_operators(
        &state.overlap,
        &pot.ao_shell,
        &interaction,
        &state.shell_charges,
        image_self,
    );
    let edge = atomic_threshold_ev(element)? / HARTREE_TO_EV + shift;
    exciton_lines(orbitals, &moments, &hole, site, element, edge, pol)
}

fn neutral_core_operators(
    overlap: &Matrix,
    ao_shell: &[usize],
    interaction: &[f64],
    charges: &[f64],
    image_self: f64,
) -> (f64, Matrix) {
    // Fix the Ewald zero of the neutral excitation before weighting the
    // transition space by sqrt(1 - n). A scalar self-image shift after that
    // weighting leaves n * image_self on a fractionally occupied orbital.
    let relative: Vec<_> = interaction.iter().map(|value| value - image_self).collect();
    let shift = relative.iter().zip(charges).map(|(v, q)| v * q).sum();
    let nao = overlap.nrows();
    let mut hole = Matrix::zeros(nao, nao);
    for i in 0..nao {
        for j in 0..nao {
            hole[(i, j)] = 0.5 * (relative[ao_shell[i]] + relative[ao_shell[j]]) * overlap[(i, j)];
        }
    }
    (shift, hole)
}

fn exciton_lines(
    orbitals: &[SpinOrbitals],
    moments: &Matrix,
    hole: &Matrix,
    site: usize,
    element: u8,
    edge: f64,
    pol: Option<[f64; 3]>,
) -> Result<Vec<NexafsLine>> {
    let nao = hole.nrows();
    let mut lines = Vec::new();
    for orbs in orbitals {
        let mo = orbs.coefficients.transpose().mul(moments)?;
        let norm2 = (0..nao).map(|j| mo[(j, 0)].powi(2)).sum::<f64>();
        if !norm2.is_finite() || norm2 >= 1.0 - 1e-10 {
            return Err(invalid(
                "core orbital is linearly dependent on the valence basis",
            ));
        }
        // (I - g g^T)^(-1/2) = I + g g^T/[s(1+s)], s = sqrt(1-|g|^2).
        let s = (1.0 - norm2).sqrt();
        let corr: [f64; 3] = std::array::from_fn(|k| {
            (0..nao).map(|j| mo[(j, 0)] * mo[(j, k + 1)]).sum::<f64>() / (s * (1.0 + s))
        });
        let virtuals: Vec<_> = (0..nao)
            .filter(|&a| orbs.vacancies[a].powi(2) > 1e-8)
            .collect();
        if virtuals.is_empty() {
            continue;
        }
        let mut c = Matrix::zeros(nao, virtuals.len());
        let mut dipole = Matrix::zeros(virtuals.len(), 3);
        for (p, &a) in virtuals.iter().enumerate() {
            for i in 0..nao {
                c[(i, p)] = orbs.coefficients[(i, a)] * orbs.vacancies[a];
            }
            for k in 0..3 {
                dipole[(p, k)] = (mo[(a, k + 1)] + mo[(a, 0)] * corr[k]) * orbs.vacancies[a];
            }
        }
        let mut h = c.transpose().mul(&hole.mul(&c)?)?;
        for (p, &a) in virtuals.iter().enumerate() {
            for q in 0..=p {
                let v = -0.5 * (h[(p, q)] + h[(q, p)]);
                h[(p, q)] = v;
                h[(q, p)] = v;
            }
            h[(p, p)] += orbs.energy[a] + edge;
        }
        let excitons = generalized_symmetric_eigen(&h, &Matrix::identity(virtuals.len()))?;
        let d = excitons.vectors.transpose().mul(&dipole)?;
        for (n, &e) in excitons.values.iter().enumerate() {
            if !(e > 0.0 && e.is_finite()) {
                return Err(invalid(format!(
                    "non-positive or nonfinite excitation at site {site}: {e} hartree"
                )));
            }
            let transition_dipole = std::array::from_fn(|k| d[(n, k)]);
            let weight = 2.0 * orbs.capacity * e;
            let strength_xyz = transition_dipole.map(|v| weight * v * v);
            let strength = pol.map_or_else(
                || strength_xyz.iter().sum::<f64>() / 3.0,
                |p| weight * dot(p, transition_dipole).powi(2),
            );
            lines.push(NexafsLine {
                absorber: site,
                element,
                energy_ev: e * HARTREE_TO_EV,
                relative_ev: 0.0,
                strength_xyz,
                strength,
                transition_dipole,
                spin_weight: orbs.capacity,
                spin: orbs.spin,
            });
        }
    }
    if lines.is_empty() {
        return Err(invalid(
            "no unoccupied valence states for the core excitation",
        ));
    }
    let onset = lines
        .iter()
        .map(|l| l.energy_ev)
        .fold(f64::INFINITY, f64::min);
    for line in &mut lines {
        line.relative_ev = line.energy_ev - onset;
    }
    Ok(lines)
}

/// Calculate localized-core absorption without adding a 1s electron to the ground-state SCF.
/// A primitive input uses the requested replication. A prebuilt cell-major
/// torus with an SCF k grid uses that grid and the same primitive site indices.
pub fn nexafs_spectrum(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &NexafsOptions,
) -> Result<NexafsSpectrum> {
    if molecule.cell().is_some_and(|cell| !cell.is_bulk()) {
        return Err(GxtbError::NotImplemented {
            feature: "NEXAFS for a slab or chain with mixed periodicity".into(),
            stage: "periodic core-hole electrostatics require a three-dimensional bulk cell".into(),
        });
    }
    let pol = options.polarization.map(normalized).transpose()?;
    if !(options.fwhm_ev > 0.0
        && options.fwhm_ev.is_finite()
        && options.step_ev > 0.0
        && options.step_ev.is_finite())
    {
        return Err(invalid("FWHM and grid spacing must be positive and finite"));
    }
    if let Some([lo, hi]) = options.energy_range_ev
        && !(lo.is_finite() && hi.is_finite() && lo < hi)
    {
        return Err(invalid(
            "energy range requires finite, increasing endpoints in eV",
        ));
    }
    if let Some(z) = options.element {
        atomic_threshold_ev(z)?;
    }
    let replication = scf.kpoint_grid.unwrap_or(options.replication);
    if scf.kpoint_grid.is_some()
        && options.replication != [1; 3]
        && options.replication != replication
    {
        return Err(invalid(
            "the NEXAFS replication and supplied BvK grid differ",
        ));
    }
    let ncell = replication
        .iter()
        .try_fold(1usize, |n, &m| n.checked_mul(m))
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("invalid supercell replication"))?;
    // The SCF k-point API accepts a cell-major prebuilt torus. Restrict the
    // absorber choices to one primitive copy, as on the primitive-input path.
    let primitive_atoms = if scf.kpoint_grid.is_some() {
        if molecule.cell().is_none() || molecule.len() % ncell != 0 {
            return Err(invalid(
                "prebuilt BvK structure does not match its SCF k grid",
            ));
        }
        &molecule.atoms()[..molecule.len() / ncell]
    } else {
        molecule.atoms()
    };
    let sites: Vec<usize> = match options.absorber {
        Some(site) => {
            let atom = primitive_atoms.get(site).ok_or_else(|| {
                invalid(format!("atom {site} is outside the primitive structure"))
            })?;
            atomic_threshold_ev(atom.atomic_number)?;
            if options.element.is_some_and(|z| z != atom.atomic_number) {
                return Err(invalid("selected site and requested element disagree"));
            }
            vec![site]
        }
        None => primitive_atoms
            .iter()
            .enumerate()
            .filter_map(|(i, atom)| {
                ((6..=8).contains(&atom.atomic_number)
                    && options.element.is_none_or(|z| z == atom.atomic_number))
                .then_some(i)
            })
            .collect(),
    };
    if sites.is_empty() {
        return Err(invalid(
            "no matching C, N or O absorption site in this structure",
        ));
    }
    let system = if molecule.cell().is_some() {
        if molecule.total_charge() != 0 {
            return Err(invalid(
                "a periodic core-hole excitation requires a neutral cell",
            ));
        }
        molecule
            .len()
            .checked_mul(ncell)
            .ok_or_else(|| invalid("replicated atom count overflows"))?;
        if scf.kpoint_grid.is_some() {
            molecule.clone()
        } else {
            supercell(molecule, replication)?
        }
    } else {
        if ncell != 1 {
            return Err(invalid("replication requires a periodic structure"));
        }
        molecule.clone()
    };
    let mut opts = scf.clone();
    opts.include_derivative_buffers = false;
    let state = calculator.generate_scf_state(&system, opts)?;
    let image_self = if let Some(cell) = system.cell() {
        EwaldSummation::new(cell, system.len(), 1e-10)?.coulomb_matrix(&[[0.0; 3]])[0][0]
    } else {
        0.0
    };
    let mut orbitals = Vec::new();
    if let Some(u) = &state.unrestricted_scf {
        orbitals.push(spin_orbitals(
            &u.alpha_fock,
            &state.overlap,
            &u.alpha_density,
            "alpha",
            1.0,
        )?);
        orbitals.push(spin_orbitals(
            &u.beta_fock,
            &state.overlap,
            &u.beta_density,
            "beta",
            1.0,
        )?);
    } else {
        orbitals.push(spin_orbitals(
            &state.scf.fock,
            &state.overlap,
            &state.scf.density,
            "paired",
            2.0,
        )?);
    }
    let mut lines = Vec::new();
    for site in sites {
        lines.extend(site_lines(&state, &orbitals, site, pol, image_self)?);
    }
    lines.sort_by(|a, b| a.energy_ev.total_cmp(&b.energy_ev));
    let [lo, hi] = options.energy_range_ev.unwrap_or([
        lines[0].energy_ev - 4.0 * options.fwhm_ev,
        lines.last().unwrap().energy_ev + 4.0 * options.fwhm_ev,
    ]);
    let intervals = ((hi - lo) / options.step_ev).ceil();
    if !(1.0..=1e7).contains(&intervals) {
        return Err(invalid("spectrum grid requires 1 to 10 million intervals"));
    }
    let n = intervals as usize;
    let energy_ev: Vec<_> = (0..=n)
        .map(|i| lo + (hi - lo) * i as f64 / n as f64)
        .collect();
    let mut intensity = vec![0.0; n + 1];
    let alpha = 4.0 * LN_2 / options.fwhm_ev.powi(2);
    let unit_area = (alpha / PI).sqrt();
    for line in &lines {
        for (i, &energy) in energy_ev.iter().enumerate() {
            intensity[i] +=
                line.strength * unit_area * (-alpha * (energy - line.energy_ev).powi(2)).exp();
        }
    }
    let (ok, cycles, history) = state.unrestricted_scf.as_ref().map_or(
        (state.scf.converged, state.scf.cycles, &state.scf.history),
        |u| (u.converged, u.cycles, &u.history),
    );
    Ok(NexafsSpectrum {
        lines,
        energy_ev,
        intensity,
        replication,
        folded_k_weight: 1.0 / ncell as f64,
        converged: ok && state.scc_converged,
        scf_cycles: cycles,
        scc_cycles: state.scc_cycles,
        scf_residual: history.last().map_or(0.0, |v| v.residual_rms),
        fwhm_ev: options.fwhm_ev,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_virtual_state_has_an_analytic_pole_and_residue() {
        // One doubly occupied valence state and one empty state.
        let spin = SpinOrbitals {
            energy: vec![-0.20, 0.15],
            coefficients: Matrix::identity(2),
            vacancies: vec![0.0, 1.0],
            spin: "paired",
            capacity: 2.0,
        };
        let mut moments = Matrix::zeros(2, 4);
        moments[(1, 0)] = 0.6;
        moments[(1, 1)] = 0.24;
        let mut hole = Matrix::zeros(2, 2);
        hole[(1, 1)] = 0.05;
        let lines =
            exciton_lines(&[spin], &moments, &hole, 0, 6, 10.0, Some([1.0, 0.0, 0.0])).unwrap();
        assert_eq!(lines.len(), 1);
        let line = &lines[0];
        assert!((line.energy_ev - 10.1 * HARTREE_TO_EV).abs() < 1e-12);
        // The projected state has norm sqrt(1-0.6^2)=0.8.
        assert!((line.transition_dipole[0] - 0.30).abs() < 1e-12);
        assert!((line.strength - 4.0 * 10.1 * 0.30_f64.powi(2)).abs() < 1e-12);
        assert_eq!(line.strength_xyz[1..], [0.0; 2]);
    }

    #[test]
    fn neutral_ewald_offset_cancels_before_fractional_vacancy_projection() {
        let spin = SpinOrbitals {
            energy: vec![-0.20, 0.15],
            coefficients: Matrix::identity(2),
            vacancies: vec![0.0, 0.75_f64.sqrt()],
            spin: "paired",
            capacity: 2.0,
        };
        let overlap = Matrix::identity(2);
        let mut moments = Matrix::zeros(2, 4);
        moments[(1, 1)] = 0.30;
        let charges = [-0.2, 0.2];
        let relative = [0.08, 0.05];
        let edge = 10.0 - 0.2 * 0.08 + 0.2 * 0.05 + 0.15 - 0.75 * 0.05;
        let intensity = 4.0 * edge * (0.75 * 0.30_f64.powi(2));
        for image in [-0.11, 0.0, 0.23] {
            let interaction = relative.map(|value| value + image);
            let (shift, hole) =
                neutral_core_operators(&overlap, &[0, 1], &interaction, &charges, image);
            let lines = exciton_lines(
                std::slice::from_ref(&spin),
                &moments,
                &hole,
                0,
                6,
                10.0 + shift,
                Some([1.0, 0.0, 0.0]),
            )
            .unwrap();
            assert_eq!(lines.len(), 1);
            assert!((lines[0].energy_ev - edge * HARTREE_TO_EV).abs() < 1e-12);
            assert!((lines[0].strength - intensity).abs() < 1e-14);
            if image != 0.0 {
                let old_shift = (1.0 - 0.75) * image * HARTREE_TO_EV;
                assert!(old_shift.abs() > 0.5);
            }
        }
    }
}
