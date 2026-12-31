// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

mod density;
pub mod thermal;
use density::occupied_outer_product;

use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Mat, MatRef, Par, Side};

use std::cmp::Ordering;

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;

#[derive(Clone, Debug, PartialEq)]
pub struct ScfOptions {
    pub max_cycles: usize,
    pub energy_tolerance: f64,
    pub density_tolerance: f64,
    pub residual_tolerance: f64,
    pub damping: f64,
    pub adaptive_damping: bool,
    pub damping_min: f64,
    pub damping_max: f64,
    pub level_shift: f64,
    pub diis_start_cycle: usize,
    pub diis_reset_factor: f64,
    pub diis_size: usize,
    pub verbose: bool,
    /// Which SCC mixer the Fock-mixing drivers run. `None` = automatic:
    /// the ADIIS→CDIIS hybrid for closed-shell SCF, `Legacy` for the
    /// unrestricted driver (on open-shell transition-metal systems the
    /// hybrid can converge to a DIFFERENT, often lower-energy SCF solution
    /// than the reference program's basin — measured 0.126 Eh on
    /// cobaltocene — so the reference-validated trajectory stays the
    /// open-shell default). `Some(kind)` forces that mixer on both drivers.
    pub mixer: Option<crate::accel::MixerKind>,
    /// Electronic temperature for the Fermi filling, in HARTREE (not Kelvin).
    ///
    /// `None` (default) defers to [`scf_electronic_kt`], i.e. the
    /// `DIAG_ELECTRONIC_KT` / `DIAG_NO_FERMI` environment behaviour whose
    /// default is `0.0` — so an unset field reproduces the previous arithmetic
    /// exactly and the bit-parity fixtures are untouched. `Some(kt)` is the
    /// programmatic route behind the CLI's `--etemp` (which takes KELVIN and
    /// converts) and the Python/ASE `etemp=` argument.
    ///
    /// Read it through [`ScfOptions::resolved_electronic_kt`], never by
    /// calling [`scf_electronic_kt`] at a filling site: a site that consults
    /// the environment while the rest of the run honours an explicit `etemp`
    /// would fill some spin channels or k-points at a different temperature
    /// than the others — a silently wrong density, not an error.
    ///
    /// A non-zero value makes the variational quantity the Mermin FREE energy
    /// `A = E − T·S_el`; see [`crate::calculator::EnergyBreakdown::free_energy`].
    pub electronic_kt: Option<f64>,
    /// Check a converged variational spinor (GKS) reference for instabilities
    /// against all complex spinor rotations, and follow each to a lower
    /// stationary point. Off by default: the reference is then the stationary
    /// point the starting density leads to, which keeps the collinear limit.
    /// Read by the GKS drivers only; `response::stability` serves the collinear
    /// references.
    pub follow_spinor_instabilities: bool,
    /// Divide-and-conquer: replace the SCF's global diagonalization with
    /// per-subsystem eigenproblems sharing one chemical potential.
    ///
    /// `None` (default) is the molecular path, arithmetic untouched. `Some`
    /// substitutes ONLY the density step — the Fock build, the mixing and the
    /// stop rule stay production's — so everything downstream (SCC charges,
    /// q-vSZP effective charges, gradient, stress) is derived from the DC
    /// density with no further wiring, and the single-subsystem limit runs
    /// through this same code path rather than a parallel one.
    pub dc: Option<std::sync::Arc<crate::dc::DcSolver>>,
}

impl ScfOptions {
    /// The electronic temperature this run should use, in HARTREE — the single
    /// resolver for [`Self::electronic_kt`].
    pub fn resolved_electronic_kt(&self) -> f64 {
        self.electronic_kt.unwrap_or_else(scf_electronic_kt)
    }
}

impl Default for ScfOptions {
    fn default() -> Self {
        Self {
            max_cycles: 200,
            energy_tolerance: 1.0e-10,
            density_tolerance: 1.0e-8,
            residual_tolerance: 1.0e-7,
            damping: 0.35,
            adaptive_damping: true,
            damping_min: 0.05,
            damping_max: 1.0,
            level_shift: 0.0,
            diis_start_cycle: 2,
            diis_reset_factor: 3.0,
            diis_size: 6,
            verbose: false,
            mixer: None,
            electronic_kt: None,
            follow_spinor_instabilities: false,
            dc: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScfInput {
    pub h_core: Matrix,
    pub overlap: Matrix,
    pub electrons: usize,
    pub initial_density: Option<Matrix>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScfCycleInfo {
    pub cycle: usize,
    pub energy: f64,
    pub energy_delta: f64,
    pub density_rms: f64,
    pub residual_rms: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScfResult {
    pub energy_electronic: f64,
    pub density: Matrix,
    pub fock: Matrix,
    pub orbital_energies: Vec<f64>,
    pub cycles: usize,
    pub converged: bool,
    pub history: Vec<ScfCycleInfo>,
    /// Divide-and-conquer outputs: present only on a DC run.
    ///
    /// `orbital_energies` under DC is the pooled list of every subsystem's
    /// spectrum, which is a density of states and NOT a molecular orbital
    /// spectrum — there are more entries than orbitals and no `Aufbau` reading
    /// of them is meaningful. Anything that needs the DC entropy or the shared
    /// chemical potential must read them here rather than reconstruct them,
    /// which is why [`ScfResult::electronic_entropy_term`] defers to this.
    pub dc: Option<DcScfOutputs>,
}

/// The parts of a DC solve that cannot be recovered from the converged Fock.
#[derive(Clone, Debug, PartialEq)]
pub struct DcScfOutputs {
    /// The energy-weighted density, assembled with the DC pair weights.
    pub energy_weighted_density: Matrix,
    /// The one chemical potential shared by every subsystem (Eh).
    pub fermi_level: f64,
    /// `−T·S_el` (Eh, non-positive), central-region weighted.
    pub entropy_term: f64,
    /// Subsystem count, for reporting.
    pub subsystem_count: usize,
}

impl ScfResult {
    /// The Mermin entropy term `−T·S_el` (Eh, NON-POSITIVE) for this converged
    /// restricted result at electronic temperature `kt` (Hartree).
    ///
    /// Recomputed from `orbital_energies` rather than stored, because the
    /// occupations are already a deterministic function of exactly this data
    /// (`fermi_occupations` is what the driver itself filled with) and one
    /// extra Newton solve is free next to an SCF. Storing it instead would have
    /// meant threading a field through eleven construction sites, several of
    /// them early returns on non-convergence where the right value is not
    /// obvious.
    ///
    /// The factor 2 is the restricted spin degeneracy: `electronic_entropy`
    /// works on ONE spin channel of occupations in `[0, 1]`, and a restricted
    /// fill has two identical ones. Returns exactly `0.0` at `kt <= 0`, so the
    /// default (integer filling) path is untouched.
    /// On a DC run the stored, CENTRAL-REGION-WEIGHTED entropy is returned
    /// instead. Refilling the pooled subsystem spectra here would double-count
    /// every atom that sits in more than one subsystem, which is the whole
    /// reason the weighting exists.
    pub fn electronic_entropy_term(&self, electrons: usize, kt: f64) -> f64 {
        if let Some(dc) = &self.dc {
            return dc.entropy_term;
        }
        if kt <= 0.0 {
            return 0.0;
        }
        let energies = &self.orbital_energies;
        let filling = fermi_filling_detail(energies, electrons as f64 / 2.0, kt);
        2.0 * filling.entropy(energies, kt)
    }
}

impl UnrestrictedScfResult {
    /// The Mermin entropy term `−T·S_el` (Eh, NON-POSITIVE) summed over both
    /// spin channels. Per-spin, with NO factor 2 — the two channels are filled
    /// independently and are summed here explicitly, which is the distinction
    /// the restricted sibling's factor 2 stands in for.
    pub fn electronic_entropy_term(
        &self,
        alpha_electrons: usize,
        beta_electrons: usize,
        kt: f64,
    ) -> f64 {
        // On a DC run the stored, CENTRAL-REGION-WEIGHTED entropy is returned.
        // Refilling the pooled subsystem spectra would double-count every atom
        // in more than one subsystem, which is why the weighting exists.
        if let Some(dc) = &self.dc {
            return dc.entropy_term;
        }
        if kt <= 0.0 {
            return 0.0;
        }
        let alpha = fermi_filling_detail(&self.orbital_energies_alpha, alpha_electrons as f64, kt);
        let beta = fermi_filling_detail(&self.orbital_energies_beta, beta_electrons as f64, kt);
        alpha.entropy(&self.orbital_energies_alpha, kt) + beta.entropy(&self.orbital_energies_beta, kt)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct UnrestrictedScfInput {
    pub h_core: Matrix,
    pub overlap: Matrix,
    pub alpha_electrons: usize,
    pub beta_electrons: usize,
    pub initial_alpha_density: Option<Matrix>,
    pub initial_beta_density: Option<Matrix>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct UnrestrictedScfResult {
    pub energy_electronic: f64,
    pub alpha_density: Matrix,
    pub beta_density: Matrix,
    pub density: Matrix,
    pub alpha_fock: Matrix,
    pub beta_fock: Matrix,
    pub orbital_energies_alpha: Vec<f64>,
    pub orbital_energies_beta: Vec<f64>,
    pub cycles: usize,
    pub converged: bool,
    pub history: Vec<ScfCycleInfo>,
    /// Divide-and-conquer outputs, per spin: present only on a DC run.
    ///
    /// The energy-weighted density here is `Wα + Wβ`, matching what the
    /// molecular path builds from the two spin Focks, and the entropy is the
    /// SUM of the two channels with NO factor 2 — the two are filled
    /// independently, which is the distinction the restricted path's factor 2
    /// stands in for.
    pub dc: Option<DcScfOutputs>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EigenDecomposition {
    pub values: Vec<f64>,
    pub vectors: Matrix,
}

pub trait ScfPotential {
    fn energy_and_fock(&mut self, density: &Matrix, fock: &mut Matrix) -> Result<f64>;

    /// Model-specific self-consistency error for the density convergence test.
    ///
    /// The reference g-xTB stops on the RMS over the mixed SCC variables
    /// (shell charges + atomic dipoles + quadrupoles) between consecutive
    /// cycles, not on the density-matrix RMS. Potentials that carry such
    /// variables can override this; `None` falls back to the density-matrix
    /// delta.
    fn scc_convergence_error(&mut self, _density: &Matrix) -> Result<Option<f64>> {
        Ok(None)
    }
}

pub trait UnrestrictedScfPotential {
    fn energy_and_focks(
        &mut self,
        alpha_density: &Matrix,
        beta_density: &Matrix,
        alpha_fock: &mut Matrix,
        beta_fock: &mut Matrix,
    ) -> Result<f64>;
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct NoPotential;

impl ScfPotential for NoPotential {
    fn energy_and_fock(&mut self, _density: &Matrix, _fock: &mut Matrix) -> Result<f64> {
        Ok(0.0)
    }
}

impl UnrestrictedScfPotential for NoPotential {
    fn energy_and_focks(
        &mut self,
        _alpha_density: &Matrix,
        _beta_density: &Matrix,
        _alpha_fock: &mut Matrix,
        _beta_fock: &mut Matrix,
    ) -> Result<f64> {
        Ok(0.0)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FixedShellPotential {
    pub overlap: Matrix,
    pub ao_shell: Vec<usize>,
    pub shell_potential: Vec<f64>,
    pub energy: f64,
}

impl ScfPotential for FixedShellPotential {
    fn energy_and_fock(&mut self, _density: &Matrix, fock: &mut Matrix) -> Result<f64> {
        add_shell_potential_to_ao(fock, &self.overlap, &self.ao_shell, &self.shell_potential)?;
        Ok(self.energy)
    }
}

impl UnrestrictedScfPotential for FixedShellPotential {
    fn energy_and_focks(
        &mut self,
        _alpha_density: &Matrix,
        _beta_density: &Matrix,
        alpha_fock: &mut Matrix,
        beta_fock: &mut Matrix,
    ) -> Result<f64> {
        add_shell_potential_to_ao(
            alpha_fock,
            &self.overlap,
            &self.ao_shell,
            &self.shell_potential,
        )?;
        add_shell_potential_to_ao(
            beta_fock,
            &self.overlap,
            &self.ao_shell,
            &self.shell_potential,
        )?;
        Ok(self.energy)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SccPackedState {
    pub shell_charges: Vec<f64>,
    pub atomic_charges: Vec<f64>,
    pub multipoles: Vec<f64>,
}

pub fn scc_packed_state_len(
    shell_count: usize,
    atom_count: usize,
    multipole_count: usize,
) -> usize {
    shell_count + atom_count + multipole_count
}

pub fn pack_scc_charge_multipole_state(
    shell_charges: &[f64],
    atomic_charges: &[f64],
    multipoles: &[f64],
) -> Vec<f64> {
    let mut packed = Vec::with_capacity(scc_packed_state_len(
        shell_charges.len(),
        atomic_charges.len(),
        multipoles.len(),
    ));
    packed.extend_from_slice(shell_charges);
    packed.extend_from_slice(atomic_charges);
    packed.extend_from_slice(multipoles);
    packed
}

pub fn unpack_scc_charge_multipole_state(
    packed: &[f64],
    shell_count: usize,
    atom_count: usize,
    multipole_count: usize,
) -> Result<SccPackedState> {
    let expected = scc_packed_state_len(shell_count, atom_count, multipole_count);
    if packed.len() != expected {
        return Err(GxtbError::DimensionMismatch {
            context: "SCC packed state".to_string(),
            expected: format!("{expected} packed values"),
            actual: format!("{} packed values", packed.len()),
        });
    }
    let atom_offset = shell_count;
    let multipole_offset = atom_offset + atom_count;
    Ok(SccPackedState {
        shell_charges: packed[..shell_count].to_vec(),
        atomic_charges: packed[atom_offset..multipole_offset].to_vec(),
        multipoles: packed[multipole_offset..].to_vec(),
    })
}

pub fn run_scf(input: &ScfInput, options: &ScfOptions) -> Result<ScfResult> {
    let mut potential = NoPotential;
    run_scf_with_potential(input, &mut potential, options)
}

struct GenericScfBasis<'a> {
    overlap: &'a Matrix,
    eigensolver: GeneralizedEigenContext,
    kt: f64,
    level_shift: f64,
}

impl<'a> GenericScfBasis<'a> {
    fn new(overlap: &'a Matrix, options: &ScfOptions) -> Result<Self> {
        let kt = options.resolved_electronic_kt();
        if !kt.is_finite() || kt < 0.0 {
            return Err(GxtbError::InvalidInput(
                "SCF electronic temperature must be finite and non-negative".into(),
            ));
        }
        Ok(Self {
            overlap,
            eigensolver: GeneralizedEigenContext::new(overlap)?,
            kt,
            level_shift: options.level_shift,
        })
    }

    fn validate_restricted_electrons(&self, electrons: usize) -> Result<()> {
        if self.kt > 0.0 && !electrons.is_multiple_of(2) {
            return Err(GxtbError::InvalidInput(
                "restricted thermal SCF needs even electron numbers for the molecular filling convention; use unrestricted SCF for odd electron numbers".into(),
            ));
        }
        Ok(())
    }

    fn density(&self, fock: &Matrix, electrons: usize, degeneracy: usize) -> Result<Matrix> {
        if self.kt > 0.0 {
            return self
                .eigensolver
                .iteration_density(fock, electrons, degeneracy, self.kt)
                .map(|(density, _)| density);
        }
        let spectrum = self.eigensolver.eigen(fock)?;
        if degeneracy == 2 {
            density_from_orbitals(&spectrum.vectors, electrons)
        } else {
            spin_density_from_orbitals(&spectrum.vectors, electrons)
        }
    }

    fn trial_density(
        &self,
        fock: &Matrix,
        current: &Matrix,
        electrons: usize,
        degeneracy: usize,
    ) -> Result<Matrix> {
        if self.level_shift == 0.0 {
            return self.density(fock, electrons, degeneracy);
        }
        let mut shifted = fock.clone();
        if self.kt > 0.0 {
            let canonical_density = self.density(fock, electrons, degeneracy)?;
            apply_thermal_level_shift_to_fock(
                &mut shifted, self.overlap, current, &canonical_density,
                degeneracy as f64, self.level_shift, self.kt,
            )?;
        } else {
            apply_level_shift_to_fock(
                &mut shifted,
                self.overlap,
                current,
                degeneracy as f64,
                self.level_shift,
            )?;
        }
        self.density(&shifted, electrons, degeneracy)
    }

    fn converged_spectrum(
        &self,
        fock: &Matrix,
        density: &Matrix,
        electrons: usize,
        degeneracy: usize,
        density_tolerance: f64,
    ) -> Result<Option<Vec<f64>>> {
        if self.kt == 0.0 {
            return self.eigensolver.eigen(fock).map(|eigen| Some(eigen.values));
        }
        // A Fock-density commutator cannot detect incorrect diagonal
        // occupations. Check the actual Fermi fixed point before accepting.
        let (fixed_density, spectrum) = self
            .eigensolver
            .iteration_density(fock, electrons, degeneracy, self.kt)?;
        Ok((fixed_density.sub(density)?.rms() <= density_tolerance).then_some(spectrum))
    }
}

/// Shift the thermal occupation error in the AO metric. The shift vanishes
/// at the physical fixed point. Bounding it by `kT` keeps the artificial
/// Fermi slope at most `1/4` in an orthonormal basis.
pub(crate) fn apply_thermal_level_shift_to_fock(
    fock: &mut Matrix,
    overlap: &Matrix,
    density: &Matrix,
    canonical_density: &Matrix,
    max_occupation: f64,
    level_shift: f64,
    kt: f64,
) -> Result<()> {
    let error = canonical_density.sub(density)?;
    let metric_error = overlap.mul(&error)?.mul(overlap)?;
    fock.add_scaled_assign(&metric_error, level_shift.min(kt) / max_occupation)?;
    fock.symmetrize();
    Ok(())
}

/// Restricted generic SCF with the same molecular filling convention as
/// the generated SCF. See [Mermin (1965)](https://doi.org/10.1103/PhysRev.137.A1441)
/// for the thermal variational energy; the returned electronic energy excludes
/// the separately available [entropy term](ScfResult::electronic_entropy_term).
pub fn run_scf_with_potential<P: ScfPotential>(
    input: &ScfInput,
    potential: &mut P,
    options: &ScfOptions,
) -> Result<ScfResult> {
    validate_scf_input(input, options)?;
    let basis = GenericScfBasis::new(&input.overlap, options)?;
    basis.validate_restricted_electrons(input.electrons)?;
    let n = input.h_core.nrows();
    let mut density = match &input.initial_density {
        Some(initial) => initial.clone(),
        None => basis.density(&input.h_core, input.electrons, 2)?,
    };
    density.symmetrize();

    let mut history = Vec::new();
    let mut previous_energy = None;
    let mut previous_residual_rms = None;
    let mut diis = DiisMixer::new(options.diis_size);

    for cycle in 1..=options.max_cycles {
        let _iteration_scope = crate::profiler::profile_scope("scf.iteration.generic");
        let (fock, _) = build_fock_for_density(input, potential, &density)?;
        let residual = fock_commutator_residual(&fock, &density, &input.overlap)?;
        let residual_rms = residual.rms();

        let mut candidate_fock = fock.clone();
        if options.diis_size > 1 {
            if should_taint_diis(
                previous_residual_rms,
                residual_rms,
                options.diis_reset_factor,
            ) {
                diis.clear();
            }
            diis.push(fock.data().to_vec(), residual.data().to_vec())?;
            if cycle >= options.diis_start_cycle
                && let Some(extrapolated) = diis.extrapolate()?
            {
                candidate_fock = Matrix::from_vec(n, n, extrapolated)?;
                candidate_fock.symmetrize();
            }
        }

        let mut candidate_density =
            basis.trial_density(&candidate_fock, &density, input.electrons, 2)?;
        candidate_density.symmetrize();

        let damping = effective_scf_damping(options, residual_rms);
        let mut next_density = density.scaled(1.0 - damping);
        next_density.add_scaled_assign(&candidate_density, damping)?;
        next_density.symmetrize();

        let density_delta = next_density.sub(&density)?.rms();
        let (_, energy) = build_fock_for_density(input, potential, &next_density)?;
        let energy_delta = previous_energy
            .map(|previous| f64::abs(energy - previous))
            .unwrap_or(f64::INFINITY);

        history.push(ScfCycleInfo {
            cycle,
            energy,
            energy_delta,
            density_rms: density_delta,
            residual_rms,
        });
        if options.verbose {
            eprintln!(
                "scf {:>4} energy={:>18.10e} dE={:>12.4e} dP={:>12.4e} residual={:>12.4e}",
                cycle, energy, energy_delta, density_delta, residual_rms
            );
        }

        if energy_delta <= options.energy_tolerance
            && density_delta <= options.density_tolerance
            && residual_rms <= options.residual_tolerance
        {
            let (final_fock, final_energy) =
                build_fock_for_density(input, potential, &next_density)?;
            if let Some(orbital_energies) = basis.converged_spectrum(
                &final_fock,
                &next_density,
                input.electrons,
                2,
                options.density_tolerance,
            )? {
                return Ok(ScfResult {
                    energy_electronic: final_energy,
                    density: next_density,
                    fock: final_fock,
                    orbital_energies,
                    cycles: cycle,
                    converged: true,
                    history,
                    dc: None,
                });
            }
            diis.clear();
        }

        density = next_density;
        previous_energy = Some(energy);
        previous_residual_rms = Some(residual_rms);
    }

    let (final_fock, final_energy) = build_fock_for_density(input, potential, &density)?;
    let final_eigen = basis.eigensolver.eigen(&final_fock)?;
    Ok(ScfResult {
        energy_electronic: final_energy,
        density,
        fock: final_fock,
        orbital_energies: final_eigen.values,
        cycles: options.max_cycles,
        converged: false,
        history,
        dc: None,
    })
}

pub fn run_density_mixed_scf_with_potential<P: ScfPotential>(
    input: &ScfInput,
    potential: &mut P,
    options: &ScfOptions,
) -> Result<ScfResult> {
    validate_scf_input(input, options)?;
    let basis = GenericScfBasis::new(&input.overlap, options)?;
    basis.validate_restricted_electrons(input.electrons)?;
    let n = input.h_core.nrows();
    let mut density = match &input.initial_density {
        Some(initial) => initial.clone(),
        None if basis.kt > 0.0 => basis.density(&input.h_core, input.electrons, 2)?,
        None => Matrix::zeros(n, n),
    };
    density.symmetrize();

    let mut history = Vec::new();
    let mut previous_energy = None;
    let mut density_diis = DiisMixer::new(options.diis_size);

    for cycle in 1..=options.max_cycles {
        let _iteration_scope = crate::profiler::profile_scope("scf.iteration.generic");
        let (fock, _) = build_fock_for_density(input, potential, &density)?;
        let residual = fock_commutator_residual(&fock, &density, &input.overlap)?;
        let residual_rms = residual.rms();

        let mut target_density = basis.trial_density(&fock, &density, input.electrons, 2)?;
        target_density.symmetrize();

        let density_residual = target_density.sub(&density)?;
        if cycle >= 2 && options.diis_size > 1 {
            density_diis.push(
                target_density.data().to_vec(),
                density_residual.data().to_vec(),
            )?;
        }

        let mut next_density = if cycle + 1 >= options.diis_start_cycle && options.diis_size > 1 {
            match density_diis.extrapolate()? {
                Some(extrapolated) => Matrix::from_vec(n, n, extrapolated)?,
                None => {
                    let mut simple = density.clone();
                    simple.add_scaled_assign(&density_residual, options.damping)?;
                    simple
                }
            }
        } else {
            let mut simple = density.clone();
            simple.add_scaled_assign(&density_residual, options.damping)?;
            simple
        };
        next_density.symmetrize();

        let density_delta = density_residual.rms();
        let (_, energy) = build_fock_for_density(input, potential, &next_density)?;
        let energy_delta = previous_energy
            .map(|previous| f64::abs(energy - previous))
            .unwrap_or(f64::INFINITY);

        history.push(ScfCycleInfo {
            cycle,
            energy,
            energy_delta,
            density_rms: density_delta,
            residual_rms,
        });
        if options.verbose {
            eprintln!(
                "scf {:>4} energy={:>18.10e} dE={:>12.4e} dP={:>12.4e} residual={:>12.4e}",
                cycle, energy, energy_delta, density_delta, residual_rms
            );
        }

        if energy_delta <= options.energy_tolerance
            && density_delta <= options.density_tolerance
            && residual_rms <= options.residual_tolerance
        {
            let (final_fock, final_energy) =
                build_fock_for_density(input, potential, &next_density)?;
            if let Some(orbital_energies) = basis.converged_spectrum(
                &final_fock,
                &next_density,
                input.electrons,
                2,
                options.density_tolerance,
            )? {
                return Ok(ScfResult {
                    energy_electronic: final_energy,
                    density: next_density,
                    fock: final_fock,
                    orbital_energies,
                    cycles: cycle,
                    converged: true,
                    history,
                    dc: None,
                });
            }
            density_diis.clear();
        }

        previous_energy = Some(energy);
        density = next_density;
    }

    let (final_fock, final_energy) = build_fock_for_density(input, potential, &density)?;
    let final_eigen = basis.eigensolver.eigen(&final_fock)?;
    Ok(ScfResult {
        energy_electronic: final_energy,
        density,
        fock: final_fock,
        orbital_energies: final_eigen.values,
        cycles: options.max_cycles,
        converged: false,
        history,
        dc: None,
    })
}

pub fn run_unrestricted_scf(
    input: &UnrestrictedScfInput,
    options: &ScfOptions,
) -> Result<UnrestrictedScfResult> {
    let mut potential = NoPotential;
    run_unrestricted_scf_with_potential(input, &mut potential, options)
}

/// Generic unrestricted SCF with separately conserved spin populations.
/// At positive electronic temperature both channels use the molecular Fermi
/// filling and the final unshifted Fock determines their entropy.
pub fn run_unrestricted_scf_with_potential<P: UnrestrictedScfPotential>(
    input: &UnrestrictedScfInput,
    potential: &mut P,
    options: &ScfOptions,
) -> Result<UnrestrictedScfResult> {
    validate_unrestricted_scf_input(input, options)?;
    let basis = GenericScfBasis::new(&input.overlap, options)?;
    let n = input.h_core.nrows();
    let mut alpha_density = match &input.initial_alpha_density {
        Some(initial) => initial.clone(),
        None => basis.density(&input.h_core, input.alpha_electrons, 1)?,
    };
    let mut beta_density = match &input.initial_beta_density {
        Some(initial) => initial.clone(),
        None => basis.density(&input.h_core, input.beta_electrons, 1)?,
    };
    alpha_density.symmetrize();
    beta_density.symmetrize();

    let mut history = Vec::new();
    let mut previous_energy = None;
    let mut previous_residual_rms = None;
    let mut alpha_diis = DiisMixer::new(options.diis_size);
    let mut beta_diis = DiisMixer::new(options.diis_size);

    for cycle in 1..=options.max_cycles {
        let _iteration_scope = crate::profiler::profile_scope("scf.iteration.generic");
        let (alpha_fock, beta_fock, _) =
            build_unrestricted_focks_for_density(input, potential, &alpha_density, &beta_density)?;
        let alpha_residual = fock_commutator_residual(&alpha_fock, &alpha_density, &input.overlap)?;
        let beta_residual = fock_commutator_residual(&beta_fock, &beta_density, &input.overlap)?;
        let residual_rms = pair_rms(&alpha_residual, &beta_residual)?;

        let mut candidate_alpha_fock = alpha_fock.clone();
        let mut candidate_beta_fock = beta_fock.clone();
        if options.diis_size > 1 {
            if should_taint_diis(
                previous_residual_rms,
                residual_rms,
                options.diis_reset_factor,
            ) {
                alpha_diis.clear();
                beta_diis.clear();
            }
            alpha_diis.push(alpha_fock.data().to_vec(), alpha_residual.data().to_vec())?;
            beta_diis.push(beta_fock.data().to_vec(), beta_residual.data().to_vec())?;
            if cycle >= options.diis_start_cycle {
                if let Some(extrapolated) = alpha_diis.extrapolate()? {
                    candidate_alpha_fock = Matrix::from_vec(n, n, extrapolated)?;
                    candidate_alpha_fock.symmetrize();
                }
                if let Some(extrapolated) = beta_diis.extrapolate()? {
                    candidate_beta_fock = Matrix::from_vec(n, n, extrapolated)?;
                    candidate_beta_fock.symmetrize();
                }
            }
        }

        let target_alpha_density = basis.trial_density(
            &candidate_alpha_fock,
            &alpha_density,
            input.alpha_electrons,
            1,
        )?;
        let target_beta_density =
            basis.trial_density(&candidate_beta_fock, &beta_density, input.beta_electrons, 1)?;

        let damping = effective_scf_damping(options, residual_rms);
        let mut next_alpha_density = alpha_density.scaled(1.0 - damping);
        next_alpha_density.add_scaled_assign(&target_alpha_density, damping)?;
        next_alpha_density.symmetrize();
        let mut next_beta_density = beta_density.scaled(1.0 - damping);
        next_beta_density.add_scaled_assign(&target_beta_density, damping)?;
        next_beta_density.symmetrize();

        let density_delta = pair_rms(
            &next_alpha_density.sub(&alpha_density)?,
            &next_beta_density.sub(&beta_density)?,
        )?;
        let (_, _, energy) = build_unrestricted_focks_for_density(
            input,
            potential,
            &next_alpha_density,
            &next_beta_density,
        )?;
        let energy_delta = previous_energy
            .map(|previous| f64::abs(energy - previous))
            .unwrap_or(f64::INFINITY);

        history.push(ScfCycleInfo {
            cycle,
            energy,
            energy_delta,
            density_rms: density_delta,
            residual_rms,
        });
        if options.verbose {
            eprintln!(
                "uhf {:>4} energy={:>18.10e} dE={:>12.4e} dP={:>12.4e} residual={:>12.4e}",
                cycle, energy, energy_delta, density_delta, residual_rms
            );
        }

        if energy_delta <= options.energy_tolerance
            && density_delta <= options.density_tolerance
            && residual_rms <= options.residual_tolerance
        {
            let (final_alpha_fock, final_beta_fock, final_energy) =
                build_unrestricted_focks_for_density(
                    input,
                    potential,
                    &next_alpha_density,
                    &next_beta_density,
                )?;
            if let Some(orbital_energies_alpha) = basis.converged_spectrum(
                &final_alpha_fock,
                &next_alpha_density,
                input.alpha_electrons,
                1,
                options.density_tolerance,
            )? && let Some(orbital_energies_beta) = basis.converged_spectrum(
                &final_beta_fock,
                &next_beta_density,
                input.beta_electrons,
                1,
                options.density_tolerance,
            )? {
                let total_density = summed_density(&next_alpha_density, &next_beta_density)?;
                return Ok(UnrestrictedScfResult {
                    energy_electronic: final_energy,
                    alpha_density: next_alpha_density,
                    beta_density: next_beta_density,
                    density: total_density,
                    alpha_fock: final_alpha_fock,
                    beta_fock: final_beta_fock,
                    orbital_energies_alpha,
                    orbital_energies_beta,
                    cycles: cycle,
                    converged: true,
                    history,
                    dc: None,
                });
            }
            alpha_diis.clear();
            beta_diis.clear();
        }

        alpha_density = next_alpha_density;
        beta_density = next_beta_density;
        previous_energy = Some(energy);
        previous_residual_rms = Some(residual_rms);
    }

    let (final_alpha_fock, final_beta_fock, final_energy) =
        build_unrestricted_focks_for_density(input, potential, &alpha_density, &beta_density)?;
    let final_alpha_eigen = basis.eigensolver.eigen(&final_alpha_fock)?;
    let final_beta_eigen = basis.eigensolver.eigen(&final_beta_fock)?;
    let total_density = summed_density(&alpha_density, &beta_density)?;
    Ok(UnrestrictedScfResult {
        energy_electronic: final_energy,
        alpha_density,
        beta_density,
        density: total_density,
        alpha_fock: final_alpha_fock,
        beta_fock: final_beta_fock,
        orbital_energies_alpha: final_alpha_eigen.values,
        orbital_energies_beta: final_beta_eigen.values,
        cycles: options.max_cycles,
        converged: false,
        history,
        dc: None,
    })
}

fn fock_commutator_residual(fock: &Matrix, density: &Matrix, overlap: &Matrix) -> Result<Matrix> {
    let fps = fock.mul(density)?.mul(overlap)?;
    let spf = overlap.mul(density)?.mul(fock)?;
    fps.sub(&spf)
}

fn apply_level_shift_to_fock(
    fock: &mut Matrix,
    overlap: &Matrix,
    density: &Matrix,
    max_occupation: f64,
    level_shift: f64,
) -> Result<()> {
    if level_shift <= 0.0 {
        return Ok(());
    }
    let virtual_projector = level_shift_virtual_projector(overlap, density, max_occupation)?;
    fock.add_scaled_assign(&virtual_projector, level_shift)?;
    fock.symmetrize();
    Ok(())
}

fn level_shift_virtual_projector(
    overlap: &Matrix,
    density: &Matrix,
    max_occupation: f64,
) -> Result<Matrix> {
    validate_square_pair(density, overlap, "SCF level-shift density/overlap")?;
    if max_occupation <= 0.0 || !max_occupation.is_finite() {
        return Err(GxtbError::InvalidInput(
            "SCF level-shift maximum occupation must be positive and finite".to_string(),
        ));
    }

    let occupied_projector = overlap
        .mul(density)?
        .mul(overlap)?
        .scaled(1.0 / max_occupation);
    let mut virtual_projector = overlap.clone();
    virtual_projector.add_scaled_assign(&occupied_projector, -1.0)?;
    virtual_projector.symmetrize();
    Ok(virtual_projector)
}

pub fn generalized_symmetric_eigen(fock: &Matrix, overlap: &Matrix) -> Result<EigenDecomposition> {
    validate_square_pair(fock, overlap, "generalized symmetric eigenproblem")?;
    let context = GeneralizedEigenContext::new(overlap)?;
    context.eigen(fock)
}

/// Fix the sign of every eigenvector column so the result is REPRODUCIBLE.
///
/// An eigenvector of a non-degenerate eigenvalue is defined only up to a sign,
/// and LAPACK's choice is an artefact of the arithmetic — it differs between
/// platforms. Measured on water: the same MO coefficient comes
/// out `+8.5295719819140503e-1` under Linux and `-8.5295719819140525e-1` under
/// MSVC, magnitudes agreeing to fifteen digits. Every consumer that PRINTS
/// orbitals inherits that: `--molden`, `--orbitals-save`, and `--response-save`
/// (whose amplitudes live in the MO basis) all flipped, so their golden files
/// could not be satisfied on both platforms at once — regenerating on one only
/// moved the failure to the other.
///
/// The convention is the usual one: make the coefficient of largest magnitude
/// positive, tie-broken by the lowest index so an exact tie is still
/// deterministic.
///
/// # Why this cannot change any physics
///
/// The density is `P = C f Cᴴ`, so a column scaled by `−1` contributes
/// `(−c_i)(−c_j) = c_i c_j` to every element — `P` is unchanged **exactly**,
/// not just to rounding. Everything built from `P` (the Fock, every energy
/// term, the SCF iteration path, strict bit-parity) is therefore untouched, and
/// observables built from pairs of amplitudes are invariant for the same
/// reason. What changes is only the printed gauge.
///
/// # What it does NOT fix
///
/// A DEGENERATE eigenvalue's subspace is fixed only up to a rotation, not a
/// sign, so degenerate orbitals can still differ between runs and platforms.
/// Benzene's `e1g`/`e2u` pairs are where that shows. This convention makes the
/// non-degenerate case reproducible and nothing more; it must not be read as a
/// guarantee that orbital output is unique.
///
/// It also does not reach the COMPLEX eigensolver
/// ([`crate::periodic::complex::generalized_hermitian_eigen`], used by the
/// k-point SCF, the Bloch `d/dk` states and the finite-`B` complex SCF).
/// There the gauge freedom is a phase `e^{iθ}` rather than a sign, so this
/// rule does not even apply, and nothing in the crate PRINTS those
/// coefficients today — `--orbitals-save` and `--molden` both read
/// `generated.electronic_state`, which is the real path. If a complex
/// orbital output is ever added it needs its own convention; do not assume
/// this one covers it.
fn fix_eigenvector_phase(vectors: &mut Matrix) {
    let n = vectors.nrows();
    for column in 0..vectors.ncols() {
        let mut best = 0usize;
        let mut best_abs = -1.0f64;
        for row in 0..n {
            let magnitude = vectors[(row, column)].abs();
            // Strict `>`: the lowest index wins a tie, so the choice is
            // deterministic even for a symmetric pair of coefficients.
            if magnitude > best_abs {
                best_abs = magnitude;
                best = row;
            }
        }
        if vectors[(best, column)] < 0.0 {
            for row in 0..n {
                vectors[(row, column)] = -vectors[(row, column)];
            }
        }
    }
}

/// The overlap-side state of the generalized symmetric eigenproblem
/// `F C = S C e`: the Cholesky factor `S = L L^T` (or the identity shortcut).
/// `S` is fixed across an SCF, so the drivers build this ONCE and reuse it
/// every cycle instead of refactorizing (the factorization is ~n^3/3 of each
/// `generalized_symmetric_eigen` call). Same arithmetic as the one-shot
/// path — bit-identical results.
pub struct GeneralizedEigenContext {
    dimension: usize,
    /// `None` when the overlap is the identity.
    llt: Option<faer::linalg::solvers::Llt<f64>>,
}

impl GeneralizedEigenContext {
    pub fn new(overlap: &Matrix) -> Result<Self> {
        if !overlap.is_symmetric(1.0e-10) || overlap.data().iter().any(|v| !v.is_finite()) {
            return Err(GxtbError::InvalidInput(
                "overlap matrix must be finite and symmetric".to_string(),
            ));
        }
        // An approximate identity still defines a distinct metric.
        if overlap.is_identity_approx(0.0) {
            return Ok(Self {
                dimension: overlap.nrows(),
                llt: None,
            });
        }
        let overlap_faer = matrix_to_faer(overlap);
        let llt = overlap_faer.llt(Side::Lower).map_err(|err| {
            GxtbError::InvalidInput(format!(
                "overlap matrix must be positive definite for faer LLT factorization: {err:?}"
            ))
        })?;
        Ok(Self {
            dimension: overlap.nrows(),
            llt: Some(llt),
        })
    }

    pub fn eigen(&self, fock: &Matrix) -> Result<EigenDecomposition> {
        let (values, vectors) = self.eigen_columns(fock, <[f64]>::len)?;
        Ok(EigenDecomposition { values, vectors })
    }

    /// SCF density and complete orbital spectrum. Determine the occupation
    /// from every eigenvalue before restricting the metric back-transform.
    /// The symmetric eigensolver still diagonalizes its full orthogonal-space
    /// matrix, including entire degenerate subspaces.
    /// See [axtb solve_lowest](https://github.com/atomsforhumanity/axtb/blob/65d0f64a9a8211f73b0738ff908b7a414975f50b/crates/base/src/linalg/eigen.rs).
    pub(crate) fn iteration_density(
        &self,
        fock: &Matrix,
        electrons: usize,
        degeneracy: usize,
        kt: f64,
    ) -> Result<(Matrix, Vec<f64>)> {
        let mut weights = Vec::new();
        let (values, columns) = self.eigen_columns(fock, |spectrum| {
            weights = fermi_occupations(spectrum, electrons as f64 / degeneracy as f64, kt);
            let count = weights
                .iter()
                .rposition(|&value| value != 0.0)
                .map_or(0, |i| i + 1);
            weights.truncate(count);
            for weight in &mut weights {
                *weight *= degeneracy as f64;
            }
            count
        })?;
        Ok((density_from_occupations(&columns, &weights), values))
    }

    fn eigen_columns(
        &self,
        fock: &Matrix,
        select: impl FnOnce(&[f64]) -> usize,
    ) -> Result<(Vec<f64>, Matrix)> {
        let _scope = crate::profiler::profile_scope("scf.generalized_eigen");
        if fock.nrows() != self.dimension || fock.ncols() != self.dimension {
            return Err(GxtbError::DimensionMismatch {
                context: "generalized symmetric eigenproblem".to_string(),
                expected: format!("{0} x {0}", self.dimension),
                actual: format!("{} x {}", fock.nrows(), fock.ncols()),
            });
        }
        if !fock.is_symmetric(1.0e-10) || fock.data().iter().any(|v| !v.is_finite()) {
            return Err(GxtbError::InvalidInput(
                "Fock/Hamiltonian matrix must be finite and symmetric".to_string(),
            ));
        }

        let fock_faer = matrix_to_faer(fock);
        let Some(llt) = &self.llt else {
            let (values, columns) =
                selected_symmetric_eigen(&fock_faer, "Fock/Hamiltonian matrix", select)?;
            return Ok((values, matrix_from_faer(columns.as_ref())?));
        };
        let lower = llt.L();

        // design §12 (the scaling survey) (memory, D0): each `nao²` stage below is released as
        // soon as the next one has been formed from it — the left-solved copy,
        // the transposed work copy, the orthogonalized Fock once the EVD has
        // returned, and the orthonormal-basis eigenvectors once copied into
        // the back-transform. They used to live to the end of the function,
        // beside the EVD's own workspace (the SCF's peak phase at 128 atoms).
        // Drops only: every value is formed by the same operations.
        let mut left_solved = fock_faer;
        solve_lower_triangular_in_place(lower, left_solved.as_mut(), Par::rayon(0));
        let mut transformed_work =
            Mat::from_fn(left_solved.ncols(), left_solved.nrows(), |i, j| {
                left_solved[(j, i)]
            });
        drop(left_solved);
        solve_lower_triangular_in_place(lower, transformed_work.as_mut(), Par::rayon(0));
        let mut transformed = Mat::from_fn(
            transformed_work.ncols(),
            transformed_work.nrows(),
            |i, j| transformed_work[(j, i)],
        );
        drop(transformed_work);
        symmetrize_faer(&mut transformed);

        let (values, mut columns) = selected_symmetric_eigen(
            &transformed,
            "orthogonalized Fock/Hamiltonian matrix",
            select,
        )?;
        drop(transformed);
        if columns.ncols() != 0 {
            solve_upper_triangular_in_place(lower.transpose(), columns.as_mut(), Par::rayon(0));
        }
        let mut vectors = matrix_from_faer(columns.as_ref())?;
        fix_eigenvector_phase(&mut vectors);
        Ok((values, vectors))
    }

    /// `L^{-1} M L^{-T}` — the orthonormal-basis image of an AO-basis
    /// operator (identity overlap: `M` unchanged). Used for the CDIIS
    /// residual `L^{-1}(FPS − SPF)L^{-T}`; no symmetrization is applied
    /// (the commutator is antisymmetric and stays so).
    pub fn orthonormalize(&self, matrix: &Matrix) -> Result<Matrix> {
        if matrix.nrows() != self.dimension || matrix.ncols() != self.dimension {
            return Err(GxtbError::DimensionMismatch {
                context: "orthonormal-basis transform".to_string(),
                expected: format!("{0} x {0}", self.dimension),
                actual: format!("{} x {}", matrix.nrows(), matrix.ncols()),
            });
        }
        let Some(llt) = &self.llt else {
            return Ok(matrix.clone());
        };
        let lower = llt.L();
        let mut left_solved = matrix_to_faer(matrix);
        solve_lower_triangular_in_place(lower, left_solved.as_mut(), Par::rayon(0));
        let mut transposed = Mat::from_fn(left_solved.ncols(), left_solved.nrows(), |i, j| {
            left_solved[(j, i)]
        });
        solve_lower_triangular_in_place(lower, transposed.as_mut(), Par::rayon(0));
        let transformed = Mat::from_fn(transposed.ncols(), transposed.nrows(), |i, j| {
            transposed[(j, i)]
        });
        matrix_from_faer(transformed.as_ref())
    }
}

fn matrix_to_faer(matrix: &Matrix) -> Mat<f64> {
    Mat::from_fn(matrix.nrows(), matrix.ncols(), |row, col| {
        matrix[(row, col)]
    })
}

fn matrix_from_faer(matrix: MatRef<'_, f64>) -> Result<Matrix> {
    let mut data = vec![0.0; matrix.nrows() * matrix.ncols()];
    for row in 0..matrix.nrows() {
        for col in 0..matrix.ncols() {
            data[row * matrix.ncols() + col] = matrix[(row, col)];
        }
    }
    Matrix::from_vec(matrix.nrows(), matrix.ncols(), data)
}

fn selected_symmetric_eigen(
    matrix: &Mat<f64>,
    context: &str,
    select: impl FnOnce(&[f64]) -> usize,
) -> Result<(Vec<f64>, Mat<f64>)> {
    let eigen = matrix.self_adjoint_eigen(Side::Lower).map_err(|err| {
        GxtbError::InvalidInput(format!(
            "{context} faer self-adjoint diagonalization failed: {err:?}"
        ))
    })?;
    let n = matrix.nrows();
    let values: Vec<_> = (0..n).map(|i| eigen.S()[i]).collect();
    let count = select(&values);
    let vectors = Mat::from_fn(n, count, |row, col| eigen.U()[(row, col)]);
    Ok((values, vectors))
}

#[cfg(test)]
fn faer_self_adjoint_eigen(matrix: &Mat<f64>, context: &str) -> Result<EigenDecomposition> {
    let (values, columns) = selected_symmetric_eigen(matrix, context, <[f64]>::len)?;
    Ok(EigenDecomposition {
        values,
        vectors: matrix_from_faer(columns.as_ref())?,
    })
}

fn symmetrize_faer(matrix: &mut Mat<f64>) {
    let n = matrix.nrows().min(matrix.ncols());
    for i in 0..n {
        for j in (i + 1)..n {
            let average = 0.5 * (matrix[(i, j)] + matrix[(j, i)]);
            matrix[(i, j)] = average;
            matrix[(j, i)] = average;
        }
    }
}

pub fn density_from_orbitals(coefficients: &Matrix, electrons: usize) -> Result<Matrix> {
    let norb = coefficients.ncols();
    if electrons > 2 * norb {
        return Err(GxtbError::InvalidInput(format!(
            "{electrons} electrons cannot fit into {norb} restricted orbitals"
        )));
    }

    let mut weighted_orbitals = Vec::new();
    let mut remaining = electrons as f64;
    for orbital in 0..norb {
        if remaining <= 0.0 {
            break;
        }
        let occupation = remaining.min(2.0);
        remaining -= occupation;
        weighted_orbitals.push((orbital, occupation));
    }
    Ok(occupied_outer_product(coefficients, &weighted_orbitals))
}

pub fn spin_density_from_orbitals(coefficients: &Matrix, electrons: usize) -> Result<Matrix> {
    let norb = coefficients.ncols();
    if electrons > norb {
        return Err(GxtbError::InvalidInput(format!(
            "{electrons} spin electrons cannot fit into {norb} orbitals"
        )));
    }

    let weighted_orbitals: Vec<(usize, f64)> =
        (0..electrons).map(|orbital| (orbital, 1.0)).collect();
    Ok(occupied_outer_product(coefficients, &weighted_orbitals))
}

/// g-xTB electronic temperature in Hartree.
///
/// The reference `xtb --gxtb` runs at the xtb default electronic temperature of
/// 300 K (tblite `TTBLiteInput%etemp = 300.0`), converted to Hartree with the
/// tblite factor `kt = 3.166808578545117e-06` Eh/K (xtb_src tblite/calculator.F90:
/// `calc%etemp = input%etemp * kt`). The SCF fills the orbitals with a Fermi
/// distribution at this temperature (tblite `get_fermi_filling`); the near-
/// degenerate metal d/f frontier of open-shell transition-metal complexes is
/// fractionally occupied, which is what selects the reference implementation's SCC density basin.
pub const GXTB_ELECTRONIC_KT: f64 = 300.0 * KT_PER_KELVIN;

/// Boltzmann constant in Eh/K, the tblite value (`xtb_src`
/// tblite/calculator.F90). The ONE place the Kelvin↔Hartree boundary is
/// defined: user-facing surfaces (`--etemp`, Python `etemp=`) take Kelvin,
/// every internal `kt` is Hartree, and mixing the two silently gives a
/// temperature wrong by five orders of magnitude.
pub const KT_PER_KELVIN: f64 = 3.166808578545117e-06;

/// Electronic temperature (Hartree) used by the production SCF density build.
///
/// Defaults to 0 (aufbau/integer filling): reference-derived on the reference implementation,
/// the gxtb wavefunction runs `get_fermi_filling` with kt = 0.0 (cobaltocene
/// uhf=1, per-spin nel 30/29) — the xtb 300 K default does NOT reach the gxtb
/// SCF. `DIAG_ELECTRONIC_KT` overrides (Hartree) for smearing studies, e.g. the
/// xtb-app value [`GXTB_ELECTRONIC_KT`]; `DIAG_NO_FERMI` forces 0.
pub fn scf_electronic_kt() -> f64 {
    if crate::diagnostics::flag("DIAG_NO_FERMI") {
        return 0.0;
    }
    crate::diagnostics::env_parse_or("DIAG_ELECTRONIC_KT", 0.0)
}

/// Fermi–Dirac occupations for `nel` electrons in a single spin channel spread
/// over the ascending molecular-orbital energies `emo` at temperature `kt`
/// (Hartree). Ports tblite `get_fermi_filling`: an aufbau seed fixes the HOMO
/// index and the initial Fermi level, then a Newton iteration on the conserved
/// (integer) particle number converges the level. Occupations lie in `[0, 1]`.
/// With `kt <= 0` this reduces to the aufbau (integer) filling.
pub fn fermi_occupations(emo: &[f64], nel: f64, kt: f64) -> Vec<f64> {
    fermi_occupations_with_level(emo, nel, kt).0
}

/// [`fermi_occupations`] returning the FERMI LEVEL alongside the occupations.
///
/// The level was previously computed and thrown away, which made it impossible
/// to report `E_F` or to place the zero of a density of states without redoing
/// the Newton solve. Occupations are bit-identical to [`fermi_occupations`] —
/// that function is now this one's `.0`, so the two cannot diverge.
///
/// The returned level is:
/// - the converged Newton level for `kt > 0`;
/// - the HOMO–LUMO midpoint for `kt <= 0` (the aufbau convention, and exactly
///   the seed the Newton iteration would start from);
/// - `NaN` when there are no electrons or no orbitals, because there is then no
///   Fermi level to report and a plausible-looking `0.0` would be incorrect.
pub fn fermi_occupations_with_level(emo: &[f64], nel: f64, kt: f64) -> (Vec<f64>, f64) {
    let filling = fermi_filling_detail(emo, nel, kt);
    (filling.occupations, filling.level)
}

/// [`fermi_occupations_with_level`] with the level the occupations were
/// EVALUATED at. The Newton loop fills, then moves the level, then tests the
/// count, so the reported level is one update past the filling; the exact
/// derivative of the filling (`integrals::density_derivative`, theory §29.9)
/// needs the level the occupations belong to.
pub(crate) struct FermiFilling {
    pub(crate) occupations: Vec<f64>,
    /// The reported level (see [`fermi_occupations_with_level`]).
    pub(crate) level: f64,
    /// The origin and relative level at which the occupations were evaluated.
    pub(crate) evaluation_origin: f64,
    pub(crate) evaluation_level: f64,
}

impl FermiFilling {
    pub(crate) fn entropy(&self, energies: &[f64], kt: f64) -> f64 {
        self.rule(kt).entropy(energies, &self.occupations)
    }

    pub(crate) fn rule(&self, kt: f64) -> crate::integrals::density_derivative::FillingRule {
        crate::integrals::density_derivative::FillingRule {
            origin: self.evaluation_origin,
            level: self.evaluation_level,
            kt,
            cutoff: true,
        }
    }
}

/// The one implementation behind [`fermi_occupations_with_level`].
pub(crate) fn fermi_filling_detail(emo: &[f64], nel: f64, kt: f64) -> FermiFilling {
    let n = emo.len();
    let mut occ = vec![0.0; n];
    if nel <= 0.0 || n == 0 {
        return FermiFilling {
            occupations: occ,
            level: f64::NAN,
            evaluation_origin: 0.0,
            evaluation_level: f64::NAN,
        };
    }
    // tblite get_aufbau_filling: fully occupy floor(nel) orbitals, put the
    // fractional remainder on the next one, and round the HOMO index.
    let filled = (nel.floor() as usize).min(n);
    let frac = nel - nel.floor();
    for o in occ.iter_mut().take(filled) {
        *o = 1.0;
    }
    if filled < n {
        occ[filled] = frac;
    }
    // 1-based count of occupied orbitals (homo), rounded like tblite.
    let homo = if frac > 0.5 { filled + 1 } else { filled };
    if homo == 0 {
        return FermiFilling {
            occupations: occ,
            level: f64::NAN,
            evaluation_origin: 0.0,
            evaluation_level: f64::NAN,
        };
    }
    let hi = (homo - 1).min(n - 1);
    let lo = homo.min(n - 1);
    let aufbau_level = emo[hi].midpoint(emo[lo]);
    if kt <= 0.0 {
        return FermiFilling {
            occupations: occ,
            level: aufbau_level,
            evaluation_origin: 0.0,
            evaluation_level: aufbau_level,
        };
    }

    // tblite get_fermi_filling_: conserve the integer particle number `occt`.
    let occt = homo as f64;
    // Retain the frontier origin separately throughout the solve. Adding a
    // sub-ulp Newton step to an absolute chemical potential can stall the
    // iteration even when every input level spacing is exactly represented.
    let origin = emo[hi];
    let mut e_fermi = 0.5 * (emo[lo] - origin);
    let mut evaluation_level = e_fermi;
    let thr = f64::EPSILON.sqrt();
    let sqrttiny = f64::MIN_POSITIVE.sqrt();
    // Inside `thr` the loop goes on to the rounding of the sum: a count off by
    // `d` carries `mu * d` into the energy and the free energy, which are
    // variational only at the exact count.
    let rounding = 4.0 * f64::EPSILON * occt;
    let mut accepted = f64::INFINITY;
    for _ in 0..200 {
        let mut total_number = 0.0;
        let mut total_dfermi = 0.0;
        evaluation_level = e_fermi;
        for (iao, &e) in emo.iter().enumerate() {
            let x = ((e - origin) - e_fermi) / kt;
            if x < crate::integrals::density_derivative::FERMI_EXPONENT_CUTOFF {
                let (electron, hole) = thermal::fermi_pair(x);
                occ[iao] = electron;
                total_number += electron;
                total_dfermi += electron * hole / kt;
            } else {
                occ[iao] = 0.0;
            }
        }
        let change = if total_dfermi > sqrttiny {
            (occt - total_number) / total_dfermi
        } else {
            0.0
        };
        e_fermi += change;
        let miss = (occt - total_number).abs();
        if miss <= rounding || (miss <= thr && miss > 0.5 * accepted) {
            break;
        }
        if miss <= thr {
            accepted = miss;
        }
    }
    FermiFilling {
        occupations: occ,
        level: origin + e_fermi,
        evaluation_origin: origin,
        evaluation_level,
    }
}

/// Electronic (free-energy) entropy contribution `kt * Σ [f ln f + (1-f) ln(1-f)]`
/// for one spin channel, matching tblite `get_electronic_entropy`. The value is
/// non-positive and is added to the total energy (Mermin free energy).
///
/// This occupation-only API also supports constrained or mixed states whose
/// occupations need not be Fermi distributions. When the energy and chemical
/// potential are available, the thermal routines can resolve smaller tails.
pub fn electronic_entropy(occ: &[f64], kt: f64) -> f64 {
    let mut s = 0.0;
    for &f in occ {
        if f > 0.0 && f < 1.0 {
            let minor = f.min(1.0 - f);
            s += minor * minor.ln() + (1.0 - minor) * (-minor).ln_1p();
        }
    }
    s * kt
}

pub(crate) fn density_from_occupations(coefficients: &Matrix, occupations: &[f64]) -> Matrix {
    let mut weighted_orbitals: Vec<(usize, f64)> = Vec::new();
    for (orbital, &f) in occupations.iter().enumerate() {
        if f != 0.0 {
            weighted_orbitals.push((orbital, f));
        }
    }
    occupied_outer_product(coefficients, &weighted_orbitals)
}

/// Single-spin-channel density from Fermi-smeared occupations (occupations in
/// `[0, 1]`). Mirrors [`spin_density_from_orbitals`] but with a finite
/// electronic temperature `kt`.
pub fn spin_density_from_orbitals_fermi(
    coefficients: &Matrix,
    orbital_energies: &[f64],
    electrons: f64,
    kt: f64,
) -> Result<Matrix> {
    let norb = coefficients.ncols();
    if orbital_energies.len() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "Fermi spin density orbital energies".to_string(),
            expected: format!("{norb} orbital energies"),
            actual: format!("{} orbital energies", orbital_energies.len()),
        });
    }
    let occ = fermi_occupations(orbital_energies, electrons, kt);
    Ok(density_from_occupations(coefficients, &occ))
}

/// Closed-shell (restricted) density from Fermi-smeared occupations. tblite fills
/// both spin channels on the shared spatial orbitals (`focc(:,1)+focc(:,2)`), so
/// with `Nα = Nβ = electrons/2` the per-orbital occupation is `2 · f_Fermi`.
/// Mirrors [`density_from_orbitals`] with a finite electronic temperature `kt`.
pub fn density_from_orbitals_fermi(
    coefficients: &Matrix,
    orbital_energies: &[f64],
    electrons: usize,
    kt: f64,
) -> Result<Matrix> {
    let norb = coefficients.ncols();
    if orbital_energies.len() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "Fermi density orbital energies".to_string(),
            expected: format!("{norb} orbital energies"),
            actual: format!("{} orbital energies", orbital_energies.len()),
        });
    }
    if electrons > 2 * norb {
        return Err(GxtbError::InvalidInput(format!(
            "{electrons} electrons cannot fit into {norb} restricted orbitals"
        )));
    }
    let occ = fermi_occupations(orbital_energies, electrons as f64 / 2.0, kt);
    let doubled: Vec<f64> = occ.iter().map(|f| 2.0 * f).collect();
    Ok(density_from_occupations(coefficients, &doubled))
}

pub fn energy_weighted_density_from_orbitals(
    coefficients: &Matrix,
    orbital_energies: &[f64],
    electrons: usize,
) -> Result<Matrix> {
    let norb = coefficients.ncols();
    if orbital_energies.len() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "energy-weighted density orbital energies".to_string(),
            expected: format!("{norb} orbital energies"),
            actual: format!("{} orbital energies", orbital_energies.len()),
        });
    }
    if electrons > 2 * norb {
        return Err(GxtbError::InvalidInput(format!(
            "{electrons} electrons cannot fit into {norb} restricted orbitals"
        )));
    }

    let mut weighted_orbitals = Vec::new();
    let mut remaining = electrons as f64;
    for orbital in 0..norb {
        if remaining <= 0.0 {
            break;
        }
        let occupation = remaining.min(2.0);
        remaining -= occupation;
        weighted_orbitals.push((orbital, occupation * orbital_energies[orbital]));
    }
    Ok(occupied_outer_product(coefficients, &weighted_orbitals))
}

pub fn spin_energy_weighted_density_from_orbitals(
    coefficients: &Matrix,
    orbital_energies: &[f64],
    electrons: usize,
) -> Result<Matrix> {
    let norb = coefficients.ncols();
    if orbital_energies.len() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "spin energy-weighted density orbital energies".to_string(),
            expected: format!("{norb} orbital energies"),
            actual: format!("{} orbital energies", orbital_energies.len()),
        });
    }
    if electrons > norb {
        return Err(GxtbError::InvalidInput(format!(
            "{electrons} spin electrons cannot fit into {norb} orbitals"
        )));
    }

    let weighted_orbitals: Vec<(usize, f64)> = (0..electrons)
        .map(|orbital| (orbital, orbital_energies[orbital]))
        .collect();
    Ok(occupied_outer_product(coefficients, &weighted_orbitals))
}

pub fn energy_weighted_density(
    fock: &Matrix,
    overlap: &Matrix,
    electrons: usize,
) -> Result<Matrix> {
    let eigen = generalized_symmetric_eigen(fock, overlap)?;
    energy_weighted_density_from_orbitals(&eigen.vectors, &eigen.values, electrons)
}

pub fn spin_energy_weighted_density(
    fock: &Matrix,
    overlap: &Matrix,
    electrons: usize,
) -> Result<Matrix> {
    let eigen = generalized_symmetric_eigen(fock, overlap)?;
    spin_energy_weighted_density_from_orbitals(&eigen.vectors, &eigen.values, electrons)
}

/// Restricted energy-weighted density at a finite electronic temperature —
/// the smeared partner of [`energy_weighted_density_from_orbitals`].
///
/// `W = Σ_p 2 f_p ε_p c_p c_pᵀ` with `f_p = fermi_occupations(ε, N/2, kT)`, the
/// SAME occupation vector [`density_from_orbitals_fermi`] builds `P` from, and
/// assembled by the same `f != 0` filter so `W` is literally `P`'s builder with
/// `f_p → f_p ε_p`.
///
/// The aufbau builder fills `⌊N/2⌋` orbitals at `f = 2` whatever the
/// temperature. Pairing that `W` with a smeared `P` makes the Pulay force
/// `−Tr(W ∂S/∂R)` the derivative of no functional at all: on a dimerized Li
/// chain supercell at `kT = 5e-3 Eh` the mismatch was 7.0e-3 Eh/bohr on a
/// 7.4e-3 Eh/bohr force — the whole force — against the central difference of
/// the Mermin free energy `A = E − T·S_el`.
///
/// Refuses `kT <= 0`: there the aufbau `W` is the correct one, and the integer
/// path must stay bit-identical rather than route through a second builder.
pub fn fermi_energy_weighted_density_from_orbitals(
    coefficients: &Matrix,
    orbital_energies: &[f64],
    electrons: usize,
    kt: f64,
) -> Result<Matrix> {
    let norb = coefficients.ncols();
    if orbital_energies.len() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "Fermi energy-weighted density orbital energies".to_string(),
            expected: format!("{norb} orbital energies"),
            actual: format!("{} orbital energies", orbital_energies.len()),
        });
    }
    if electrons > 2 * norb {
        return Err(GxtbError::InvalidInput(format!(
            "{electrons} electrons cannot fit into {norb} restricted orbitals"
        )));
    }
    require_positive_kt(kt, "fermi_energy_weighted_density")?;
    let occ = fermi_occupations(orbital_energies, electrons as f64 / 2.0, kt);
    let weighted_orbitals: Vec<(usize, f64)> = occ
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, f)| *f != 0.0)
        .map(|(orbital, f)| (orbital, 2.0 * f * orbital_energies[orbital]))
        .collect();
    Ok(occupied_outer_product(coefficients, &weighted_orbitals))
}

/// Single-spin-channel energy-weighted density at a finite electronic
/// temperature: `W_σ = Σ_p f_p ε_p c_p c_pᵀ` with
/// `f_p = fermi_occupations(ε_σ, N_σ, kT)` in `[0, 1]` — the occupation vector
/// [`spin_density_from_orbitals_fermi`] builds `P_σ` from. The smeared partner
/// of [`spin_energy_weighted_density_from_orbitals`]; see that function's
/// restricted sibling above for why the aufbau fill is wrong at `kT > 0`.
pub fn spin_fermi_energy_weighted_density_from_orbitals(
    coefficients: &Matrix,
    orbital_energies: &[f64],
    electrons: f64,
    kt: f64,
) -> Result<Matrix> {
    let norb = coefficients.ncols();
    if orbital_energies.len() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "Fermi spin energy-weighted density orbital energies".to_string(),
            expected: format!("{norb} orbital energies"),
            actual: format!("{} orbital energies", orbital_energies.len()),
        });
    }
    if electrons > norb as f64 {
        return Err(GxtbError::InvalidInput(format!(
            "{electrons} spin electrons cannot fit into {norb} orbitals"
        )));
    }
    require_positive_kt(kt, "spin_fermi_energy_weighted_density")?;
    let occ = fermi_occupations(orbital_energies, electrons, kt);
    let weighted_orbitals: Vec<(usize, f64)> = occ
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, f)| *f != 0.0)
        .map(|(orbital, f)| (orbital, f * orbital_energies[orbital]))
        .collect();
    Ok(occupied_outer_product(coefficients, &weighted_orbitals))
}

/// A finite, strictly positive electronic temperature, or a typed refusal that
/// names the caller. The smeared energy-weighted densities exist ONLY for
/// `kT > 0`; at `kT <= 0` the aufbau builders are the right ones and silently
/// accepting a zero here would route the integer path through different
/// arithmetic for no gain.
fn require_positive_kt(kt: f64, caller: &str) -> Result<()> {
    if kt.is_finite() && kt > 0.0 {
        return Ok(());
    }
    Err(GxtbError::InvalidInput(format!(
        "{caller}: kT must be finite and strictly positive, got {kt} Eh (at kT <= 0 the aufbau \
         energy-weighted density is the correct one)"
    )))
}

/// [`fermi_energy_weighted_density_from_orbitals`] from the converged
/// `(fock, overlap)` pair, diagonalizing exactly as [`energy_weighted_density`]
/// does — so the only difference between the two `W` is the occupation vector.
pub fn fermi_energy_weighted_density(
    fock: &Matrix,
    overlap: &Matrix,
    electrons: usize,
    kt: f64,
) -> Result<Matrix> {
    let eigen = generalized_symmetric_eigen(fock, overlap)?;
    fermi_energy_weighted_density_from_orbitals(&eigen.vectors, &eigen.values, electrons, kt)
}

/// [`spin_fermi_energy_weighted_density_from_orbitals`] from the converged
/// spin `(fock, overlap)` pair; the smeared partner of
/// [`spin_energy_weighted_density`].
pub fn spin_fermi_energy_weighted_density(
    fock: &Matrix,
    overlap: &Matrix,
    electrons: f64,
    kt: f64,
) -> Result<Matrix> {
    let eigen = generalized_symmetric_eigen(fock, overlap)?;
    spin_fermi_energy_weighted_density_from_orbitals(&eigen.vectors, &eigen.values, electrons, kt)
}

pub fn mulliken_ao_populations(density: &Matrix, overlap: &Matrix) -> Result<Vec<f64>> {
    validate_square_pair(density, overlap, "Mulliken AO populations")?;
    let n = density.nrows();
    let mut populations = vec![0.0; n];
    for mu in 0..n {
        for nu in 0..n {
            populations[mu] += density[(mu, nu)] * overlap[(mu, nu)];
        }
    }
    Ok(populations)
}

pub fn mulliken_shell_populations(
    density: &Matrix,
    overlap: &Matrix,
    ao_shell: &[usize],
    shell_count: usize,
) -> Result<Vec<f64>> {
    validate_square_pair(density, overlap, "Mulliken shell populations")?;
    if ao_shell.len() != density.nrows() {
        return Err(GxtbError::DimensionMismatch {
            context: "Mulliken AO-to-shell map".to_string(),
            expected: format!("{} AO shell indices", density.nrows()),
            actual: format!("{} AO shell indices", ao_shell.len()),
        });
    }

    let ao_populations = mulliken_ao_populations(density, overlap)?;
    let mut shell_populations = vec![0.0; shell_count];
    for (ao, &shell) in ao_shell.iter().enumerate() {
        if shell >= shell_count {
            return Err(GxtbError::InvalidInput(format!(
                "AO {ao} references shell {shell}, but only {shell_count} shells were provided"
            )));
        }
        shell_populations[shell] += ao_populations[ao];
    }
    Ok(shell_populations)
}

pub fn mulliken_shell_charges(
    reference_shell_populations: &[f64],
    density: &Matrix,
    overlap: &Matrix,
    ao_shell: &[usize],
) -> Result<Vec<f64>> {
    let populations = mulliken_shell_populations(
        density,
        overlap,
        ao_shell,
        reference_shell_populations.len(),
    )?;
    Ok(reference_shell_populations
        .iter()
        .zip(populations.iter())
        .map(|(reference, population)| reference - population)
        .collect())
}

pub fn mulliken_atomic_charges(
    shell_charges: &[f64],
    shell_atoms: &[usize],
    atom_count: usize,
) -> Result<Vec<f64>> {
    if shell_charges.len() != shell_atoms.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "Mulliken shell-to-atom map".to_string(),
            expected: format!("{} shell atom indices", shell_charges.len()),
            actual: format!("{} shell atom indices", shell_atoms.len()),
        });
    }

    let mut atomic_charges = vec![0.0; atom_count];
    for (shell, &atom) in shell_atoms.iter().enumerate() {
        if atom >= atom_count {
            return Err(GxtbError::InvalidInput(format!(
                "shell {shell} references atom {atom}, but only {atom_count} atoms were provided"
            )));
        }
        atomic_charges[atom] += shell_charges[shell];
    }
    Ok(atomic_charges)
}

pub fn add_shell_potential_to_ao(
    fock: &mut Matrix,
    overlap: &Matrix,
    ao_shell: &[usize],
    shell_potential: &[f64],
) -> Result<()> {
    // `shell_potential` is dE/dq_sh for the g-xTB charge convention
    // q_sh = q_ref,sh - population_sh.  Since d population_sh / dP_mu_nu =
    // 0.5 * (S_mu_nu on shell_mu + S_mu_nu on shell_nu), the AO Fock
    // contribution is the negative shell-potential average times the overlap.
    add_shell_potential_to_ao_with_sign(fock, overlap, ao_shell, shell_potential, -1.0)
}

pub fn add_shell_population_potential_to_ao(
    fock: &mut Matrix,
    overlap: &Matrix,
    ao_shell: &[usize],
    shell_potential: &[f64],
) -> Result<()> {
    // For true population adjoints, for example spin magnetization in the
    // alpha/beta population variables, no q = reference - population sign flip
    // is applied.
    add_shell_potential_to_ao_with_sign(fock, overlap, ao_shell, shell_potential, 1.0)
}

fn add_shell_potential_to_ao_with_sign(
    fock: &mut Matrix,
    overlap: &Matrix,
    ao_shell: &[usize],
    shell_potential: &[f64],
    sign: f64,
) -> Result<()> {
    validate_square_pair(fock, overlap, "shell potential AO mapping")?;
    if ao_shell.len() != fock.nrows() {
        return Err(GxtbError::DimensionMismatch {
            context: "shell potential AO map".to_string(),
            expected: format!("{} AO shell indices", fock.nrows()),
            actual: format!("{} AO shell indices", ao_shell.len()),
        });
    }

    let n = fock.nrows();
    // Pre-validate every AO->shell index so the row-parallel loop below is
    // infallible.
    for (ao, &shell) in ao_shell.iter().enumerate() {
        checked_shell_index(shell, shell_potential.len(), ao)?;
    }
    let row_body = |mu: usize, fock_row: &mut [f64], overlap_row: &[f64]| {
        let shell_mu = ao_shell[mu];
        for nu in 0..n {
            let shell_nu = ao_shell[nu];
            fock_row[nu] += sign
                * 0.5
                * (shell_potential[shell_mu] + shell_potential[shell_nu])
                * overlap_row[nu];
        }
    };
    let overlap_data = overlap.data();
    if n >= 128 {
        // Row-owner writes with the per-row inner order unchanged: identical
        // element-wise arithmetic order, so bit-identical at any thread count.
        use rayon::prelude::*;
        fock.data_mut()
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(mu, fock_row)| row_body(mu, fock_row, &overlap_data[mu * n..(mu + 1) * n]));
    } else {
        for (mu, fock_row) in fock.data_mut().chunks_mut(n).enumerate() {
            row_body(mu, fock_row, &overlap_data[mu * n..(mu + 1) * n]);
        }
    }
    Ok(())
}

/// Historical name of the generic-driver DIIS window — now a thin wrapper
/// over the single [`crate::accel::Diis`] core (the former line-for-line
/// duplicate implementation was removed; 0-ulp identical).
#[derive(Clone, Debug, PartialEq)]
pub struct DiisMixer {
    inner: crate::accel::Diis,
}

impl DiisMixer {
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: crate::accel::Diis::new_legacy(capacity),
        }
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn clear(&mut self) {
        self.inner.clear();
    }

    pub fn push(&mut self, value: Vec<f64>, residual: Vec<f64>) -> Result<()> {
        self.inner.push(value, residual)
    }

    pub fn extrapolate(&self) -> Result<Option<Vec<f64>>> {
        self.inner.extrapolate()
    }
}

fn validate_scf_input(input: &ScfInput, options: &ScfOptions) -> Result<()> {
    validate_square_pair(&input.h_core, &input.overlap, "SCF input")?;
    if !input.h_core.is_symmetric(1.0e-10) {
        return Err(GxtbError::InvalidInput(
            "core Hamiltonian matrix must be symmetric".to_string(),
        ));
    }
    if !input.overlap.is_symmetric(1.0e-10) {
        return Err(GxtbError::InvalidInput(
            "overlap matrix must be symmetric".to_string(),
        ));
    }
    if input.electrons > 2 * input.h_core.nrows() {
        return Err(GxtbError::InvalidInput(format!(
            "{} electrons cannot fit into {} restricted orbitals",
            input.electrons,
            input.h_core.nrows()
        )));
    }
    if let Some(initial) = &input.initial_density {
        validate_square_pair(initial, &input.h_core, "initial density")?;
    }
    if options.max_cycles == 0 {
        return Err(GxtbError::InvalidInput(
            "SCF max_cycles must be greater than zero".to_string(),
        ));
    }
    if options.energy_tolerance <= 0.0 || !options.energy_tolerance.is_finite() {
        return Err(GxtbError::InvalidInput(
            "SCF energy_tolerance must be positive and finite".to_string(),
        ));
    }
    if options.density_tolerance <= 0.0 || !options.density_tolerance.is_finite() {
        return Err(GxtbError::InvalidInput(
            "SCF density_tolerance must be positive and finite".to_string(),
        ));
    }
    if options.residual_tolerance <= 0.0 || !options.residual_tolerance.is_finite() {
        return Err(GxtbError::InvalidInput(
            "SCF residual_tolerance must be positive and finite".to_string(),
        ));
    }
    validate_scf_damping_options(options)?;
    validate_diis_options(options)?;
    if options.level_shift < 0.0 || !options.level_shift.is_finite() {
        return Err(GxtbError::InvalidInput(
            "SCF level_shift must be non-negative and finite".to_string(),
        ));
    }
    Ok(())
}

fn validate_unrestricted_scf_input(
    input: &UnrestrictedScfInput,
    options: &ScfOptions,
) -> Result<()> {
    validate_square_pair(&input.h_core, &input.overlap, "unrestricted SCF input")?;
    if !input.h_core.is_symmetric(1.0e-10) {
        return Err(GxtbError::InvalidInput(
            "core Hamiltonian matrix must be symmetric".to_string(),
        ));
    }
    if !input.overlap.is_symmetric(1.0e-10) {
        return Err(GxtbError::InvalidInput(
            "overlap matrix must be symmetric".to_string(),
        ));
    }
    let n = input.h_core.nrows();
    if input.alpha_electrons > n || input.beta_electrons > n {
        return Err(GxtbError::InvalidInput(format!(
            "unrestricted occupation alpha={} beta={} cannot fit into {n} orbitals",
            input.alpha_electrons, input.beta_electrons
        )));
    }
    if let Some(initial) = &input.initial_alpha_density {
        validate_square_pair(initial, &input.h_core, "initial alpha density")?;
    }
    if let Some(initial) = &input.initial_beta_density {
        validate_square_pair(initial, &input.h_core, "initial beta density")?;
    }
    if options.max_cycles == 0 {
        return Err(GxtbError::InvalidInput(
            "SCF max_cycles must be greater than zero".to_string(),
        ));
    }
    if options.energy_tolerance <= 0.0 || !options.energy_tolerance.is_finite() {
        return Err(GxtbError::InvalidInput(
            "SCF energy_tolerance must be positive and finite".to_string(),
        ));
    }
    if options.density_tolerance <= 0.0 || !options.density_tolerance.is_finite() {
        return Err(GxtbError::InvalidInput(
            "SCF density_tolerance must be positive and finite".to_string(),
        ));
    }
    if options.residual_tolerance <= 0.0 || !options.residual_tolerance.is_finite() {
        return Err(GxtbError::InvalidInput(
            "SCF residual_tolerance must be positive and finite".to_string(),
        ));
    }
    validate_scf_damping_options(options)?;
    validate_diis_options(options)?;
    if options.level_shift < 0.0 || !options.level_shift.is_finite() {
        return Err(GxtbError::InvalidInput(
            "SCF level_shift must be non-negative and finite".to_string(),
        ));
    }
    Ok(())
}

fn validate_diis_options(options: &ScfOptions) -> Result<()> {
    if options.diis_reset_factor <= 1.0 || !options.diis_reset_factor.is_finite() {
        return Err(GxtbError::InvalidInput(
            "SCF diis_reset_factor must be finite and greater than one".to_string(),
        ));
    }
    Ok(())
}

fn validate_scf_damping_options(options: &ScfOptions) -> Result<()> {
    if !(0.0..=1.0).contains(&options.damping) || options.damping == 0.0 {
        return Err(GxtbError::InvalidInput(
            "SCF damping must be in the interval (0, 1]".to_string(),
        ));
    }
    if !(0.0..=1.0).contains(&options.damping_min) || options.damping_min == 0.0 {
        return Err(GxtbError::InvalidInput(
            "SCF damping_min must be in the interval (0, 1]".to_string(),
        ));
    }
    if !(0.0..=1.0).contains(&options.damping_max) || options.damping_max == 0.0 {
        return Err(GxtbError::InvalidInput(
            "SCF damping_max must be in the interval (0, 1]".to_string(),
        ));
    }
    if options.damping_min > options.damping_max {
        return Err(GxtbError::InvalidInput(
            "SCF damping_min must not exceed damping_max".to_string(),
        ));
    }
    Ok(())
}

fn should_taint_diis(previous_residual_rms: Option<f64>, residual_rms: f64, factor: f64) -> bool {
    let Some(previous) = previous_residual_rms else {
        return false;
    };
    residual_rms.is_finite()
        && previous.is_finite()
        && residual_rms > factor * previous.max(1.0e-30)
}

fn effective_scf_damping(options: &ScfOptions, residual_rms: f64) -> f64 {
    if !options.adaptive_damping {
        return options.damping;
    }

    // g-xTB SCF stabilization uses simple, DIIS, and Broyden-style mixers and
    // starts the aggressive mixer only after a configurable warm-up.  This path
    // mixes density matrices, mirroring the same stabilization idea by reducing
    // the step whenever the Fock commutator is large.
    let mut damping = options.damping;
    if residual_rms > 1.0e-1 {
        damping = damping.min(0.10);
    } else if residual_rms > 1.0e-2 {
        damping = damping.min(0.20);
    }
    damping.max(options.damping_min).min(options.damping_max)
}

fn build_fock_for_density<P: ScfPotential>(
    input: &ScfInput,
    potential: &mut P,
    density: &Matrix,
) -> Result<(Matrix, f64)> {
    let mut fock = input.h_core.clone();
    let nonlinear_energy = potential.energy_and_fock(density, &mut fock)?;
    fock.symmetrize();
    let h0_energy = density.trace_product(&input.h_core)?;
    Ok((fock, h0_energy + nonlinear_energy))
}

fn build_unrestricted_focks_for_density<P: UnrestrictedScfPotential>(
    input: &UnrestrictedScfInput,
    potential: &mut P,
    alpha_density: &Matrix,
    beta_density: &Matrix,
) -> Result<(Matrix, Matrix, f64)> {
    let mut alpha_fock = input.h_core.clone();
    let mut beta_fock = input.h_core.clone();
    let nonlinear_energy =
        potential.energy_and_focks(alpha_density, beta_density, &mut alpha_fock, &mut beta_fock)?;
    alpha_fock.symmetrize();
    beta_fock.symmetrize();
    let total_density = summed_density(alpha_density, beta_density)?;
    let h0_energy = total_density.trace_product(&input.h_core)?;
    Ok((alpha_fock, beta_fock, h0_energy + nonlinear_energy))
}

pub fn updown_to_total_magnet_values(alpha: &[f64], beta: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    if alpha.len() != beta.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "spin up/down value arrays".to_string(),
            expected: format!("{} beta values", alpha.len()),
            actual: format!("{} beta values", beta.len()),
        });
    }

    let mut total = Vec::with_capacity(alpha.len());
    let mut magnet = Vec::with_capacity(alpha.len());
    for (&a, &b) in alpha.iter().zip(beta.iter()) {
        total.push(a + b);
        magnet.push(a - b);
    }
    Ok((total, magnet))
}

pub fn total_magnet_to_updown_values(
    total: &[f64],
    magnet: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    if total.len() != magnet.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "spin total/magnet value arrays".to_string(),
            expected: format!("{} magnetization values", total.len()),
            actual: format!("{} magnetization values", magnet.len()),
        });
    }

    let mut alpha = Vec::with_capacity(total.len());
    let mut beta = Vec::with_capacity(total.len());
    for (&rho, &m) in total.iter().zip(magnet.iter()) {
        alpha.push(0.5 * (rho + m));
        beta.push(0.5 * (rho - m));
    }
    Ok((alpha, beta))
}

pub fn updown_to_total_magnet_matrices(
    alpha_density: &Matrix,
    beta_density: &Matrix,
) -> Result<(Matrix, Matrix)> {
    validate_square_pair(alpha_density, beta_density, "spin up/down density matrices")?;
    let mut total = alpha_density.clone();
    total.add_assign(beta_density)?;
    let mut magnet = alpha_density.clone();
    magnet.add_scaled_assign(beta_density, -1.0)?;
    Ok((total, magnet))
}

pub fn total_magnet_to_updown_matrices(
    total_density: &Matrix,
    magnet_density: &Matrix,
) -> Result<(Matrix, Matrix)> {
    validate_square_pair(
        total_density,
        magnet_density,
        "spin total/magnet density matrices",
    )?;
    let mut alpha = total_density.clone();
    alpha.add_assign(magnet_density)?;
    alpha = alpha.scaled(0.5);
    let mut beta = total_density.clone();
    beta.add_scaled_assign(magnet_density, -1.0)?;
    beta = beta.scaled(0.5);
    Ok((alpha, beta))
}

fn summed_density(alpha_density: &Matrix, beta_density: &Matrix) -> Result<Matrix> {
    updown_to_total_magnet_matrices(alpha_density, beta_density).map(|(total, _)| total)
}

fn pair_rms(left: &Matrix, right: &Matrix) -> Result<f64> {
    if left.nrows() != right.nrows() || left.ncols() != right.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "paired matrix RMS".to_string(),
            expected: format!("{}x{} matrices", left.nrows(), left.ncols()),
            actual: format!(
                "{}x{} and {}x{}",
                left.nrows(),
                left.ncols(),
                right.nrows(),
                right.ncols()
            ),
        });
    }
    let mut sum = 0.0;
    for value in left.data().iter().chain(right.data().iter()) {
        sum += value * value;
    }
    let len = left.data().len() + right.data().len();
    if len == 0 {
        Ok(0.0)
    } else {
        Ok((sum / len as f64).sqrt())
    }
}

fn validate_square_pair(left: &Matrix, right: &Matrix, context: &str) -> Result<()> {
    if !left.is_square() || !right.is_square() || left.nrows() != right.nrows() {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: format!(
                "square matrices with the same size as {}x{}",
                left.nrows(),
                left.ncols()
            ),
            actual: format!(
                "{}x{} and {}x{}",
                left.nrows(),
                left.ncols(),
                right.nrows(),
                right.ncols()
            ),
        });
    }
    Ok(())
}

fn checked_shell_index(shell: usize, shell_count: usize, ao: usize) -> Result<usize> {
    if shell >= shell_count {
        return Err(GxtbError::InvalidInput(format!(
            "AO {ao} references shell {shell}, but only {shell_count} shell potentials were provided"
        )));
    }
    Ok(shell)
}

#[cfg(test)]
mod tests {
    #[test]
    fn weighted_zero_temperature_level_brackets_the_frontier() {
        for (target, expected_level, expected_occupations) in [
            (0.75, -0.5, [0.0, 1.0, 0.0, 0.0]),
            (1.00, 0.0, [0.0, 1.0, 0.5, 0.0]),
            (1.25, 0.5, [0.0, 1.0, 1.0, 0.0]),
            (2.25, 1.0, [1.0, 1.0, 1.0, 0.0]),
        ] {
            let (occupation, level) = super::weighted_fermi_occupations_with_level(
                &[1.0, -1.0, 0.0, -0.25], &[1.0, 0.75, 0.5, 0.0], target, 0.0,
            )
            .unwrap();
            assert_eq!(occupation, expected_occupations);
            assert_eq!(level, expected_level);
        }
    }

    use super::*;

    fn close(lhs: f64, rhs: f64) -> bool {
        (lhs - rhs).abs() < 1.0e-10
    }

    #[test]
    fn no_potential_scf_fills_lowest_orbital() {
        let input = ScfInput {
            h_core: Matrix::from_vec(2, 2, vec![-1.0, 0.0, 0.0, 0.5]).unwrap(),
            overlap: Matrix::identity(2),
            electrons: 2,
            initial_density: None,
        };
        let options = ScfOptions {
            damping: 1.0,
            ..ScfOptions::default()
        };
        let result = run_scf(&input, &options).unwrap();
        assert!(result.converged);
        assert!(close(result.energy_electronic, -2.0));
        assert!(close(result.density[(0, 0)], 2.0));
        assert!(close(result.density[(1, 1)], 0.0));
        assert!(close(result.orbital_energies[0], -1.0));
        assert!(close(result.orbital_energies[1], 0.5));
    }

    fn rotated_orbitals(size: usize, angles: &[f64]) -> Matrix {
        let mut rotation = Matrix::identity(size);
        for (left, &angle) in angles.iter().enumerate() {
            let (sin, cos) = angle.sin_cos();
            let right = left + 1;
            for row in 0..size {
                let (a, b) = (rotation[(row, left)], rotation[(row, right)]);
                rotation[(row, left)] = cos * a + sin * b;
                rotation[(row, right)] = -sin * a + cos * b;
            }
        }
        rotation
    }

    /// The energy carries `mu` times whatever the count misses, so the count
    /// is held to the rounding of its sum: over unequal degeneracies on the
    /// two sides of the gap, narrow and wide gaps, and temperatures at which
    /// the carriers number from 1e-20 to a sizeable part of the electrons.
    #[test]
    fn fermi_occupations_conserve_the_count_to_the_rounding_of_its_sum() {
        for (below, above) in [(1usize, 1usize), (1, 6), (5, 1), (3, 4), (40, 90)] {
            for gap in [0.0, 1e-3, 0.05, 0.4] {
                for kt in [1e-4, 1e-3, 1e-2, 0.038, 0.1] {
                    let mut levels: Vec<f64> = (0..below)
                        .map(|k| -0.3 - 0.011 * (below - 1 - k) as f64)
                        .collect();
                    levels.extend((0..above).map(|k| -0.3 + gap + 0.007 * k as f64));
                    let filling = fermi_filling_detail(&levels, below as f64, kt);
                    let miss = filling.occupations.iter().sum::<f64>() - below as f64;
                    let sum_rounding = f64::EPSILON * (below * (below + above)) as f64;
                    assert!(
                        miss.abs() <= 4.0 * sum_rounding,
                        "{below} below, {above} above, gap {gap}, kT {kt}: {miss:e}"
                    );
                    let moved =
                        filling.level - filling.evaluation_origin - filling.evaluation_level;
                    let carriers: f64 = filling.occupations.iter().map(|f| f * (1.0 - f)).sum();
                    if carriers > 1e-6 {
                        assert!(moved.abs() < 1e-8 * kt, "{moved:e}");
                    }
                }
            }
        }
    }

    #[test]
    fn fermi_occupations_entropy_and_response_are_invariant_to_the_energy_origin() {
        let kt = 2.0_f64.powi(-12);
        let mut max_error = 0.0_f64;
        for reduced in [
            [-3.0_f64, -1.0, 1.0, 3.0],
            [-40.0, -1.0, 1.0, 40.0],
            [-7.0, -1.0, 2.0, 4.0],
        ] {
            let mut lower = reduced[0] - 40.0;
            let mut upper = reduced[3] + 40.0;
            let occupation = |energy: f64, mu: f64| 1.0 / (1.0 + (energy - mu).exp());
            for _ in 0..160 {
                let middle = lower.midpoint(upper);
                if reduced.iter().map(|&e| occupation(e, middle)).sum::<f64>() > 2.0 {
                    upper = middle;
                } else {
                    lower = middle;
                }
            }
            let mu = lower.midpoint(upper);
            let expected = reduced.map(|energy| occupation(energy, mu));
            let reference_entropy = reduced
                .iter()
                .map(|&energy| {
                    let x = energy - mu;
                    let electron = occupation(energy, mu);
                    let hole = occupation(-energy, -mu);
                    if x > 0.0 {
                        electron * electron.ln() + hole * (-electron).ln_1p()
                    } else {
                        hole * hole.ln() + electron * (-hole).ln_1p()
                    }
                })
                .sum::<f64>();
            let levels = reduced.map(|energy| energy * kt);
            let at_zero = fermi_filling_detail(&levels, 2.0, kt);
            let zero_entropy = at_zero.entropy(&levels, kt);
            for offset in [0.0, 2.0_f64.powi(20), -2.0_f64.powi(20)] {
                let shifted = levels.map(|level| level + offset);
                let filling = fermi_filling_detail(&shifted, 2.0, kt);
                assert_eq!(at_zero.occupations, filling.occupations);
                assert_eq!(zero_entropy, filling.entropy(&shifted, kt));
                assert!(
                    (filling.level - (offset + mu * kt)).abs()
                        <= 8.0 * f64::EPSILON * offset.abs().max(kt)
                );
                assert!((filling.occupations.iter().sum::<f64>() - 2.0).abs() < 2.0e-9);
                for i in 0..4 {
                    let error = (filling.occupations[i] - expected[i]).abs();
                    max_error = max_error.max(error);
                    let slope = filling.rule(kt).divided_difference(
                        shifted[i],
                        filling.occupations[i],
                        shifted[i],
                        filling.occupations[i],
                    );
                    assert_eq!(
                        slope,
                        at_zero.rule(kt).divided_difference(
                            levels[i],
                            at_zero.occupations[i],
                            levels[i],
                            at_zero.occupations[i],
                        )
                    );
                    assert!((kt * slope + expected[i] * occupation(-reduced[i], -mu)).abs() < 2e-9);
                }
                assert!((filling.entropy(&shifted, kt) / kt - reference_entropy).abs() < 2e-9);
                assert!(filling.occupations[3] > 0.0);
            }
        }
        eprintln!("Maximum occupation error against the bisection reference {max_error:.3e}");
        assert!(max_error < 2e-9);
    }

    #[test]
    fn thermal_pulay_density_obeys_the_energy_origin_law_in_both_spin_conventions() {
        let coefficients = rotated_orbitals(4, &[0.37, -0.41, 0.23]);
        let kt = 2.0_f64.powi(-8);
        let levels = [-3.0_f64, -1.0, 1.0, 3.0].map(|e| e * kt);
        let occupations = levels.map(|e| 1.0 / (1.0 + (e / kt).exp()));
        let density = coefficients
            .mul(&diagonal_matrix(&occupations))
            .unwrap()
            .mul(&coefficients.transpose())
            .unwrap();
        let mut overlap_direction = diagonal_matrix(&[0.1, -0.2, 0.3, 0.05]);
        overlap_direction[(1, 2)] = 0.04;
        overlap_direction[(2, 1)] = 0.04;
        let trace = |a: &Matrix, b: &Matrix| -> f64 {
            a.data().iter().zip(b.data()).map(|(x, y)| x * y).sum()
        };
        let mut worst_matrix = 0.0_f64;
        let mut worst_pulay = 0.0_f64;
        for (degeneracy, build) in [
            (
                1.0,
                spin_fermi_energy_weighted_density_from_orbitals(&coefficients, &levels, 2.0, kt)
                    .unwrap(),
            ),
            (
                2.0,
                fermi_energy_weighted_density_from_orbitals(&coefficients, &levels, 4, kt).unwrap(),
            ),
        ] {
            let contract = trace(&density, &overlap_direction);
            assert!(contract.abs() > 0.01);
            for offset in [128.0, -128.0] {
                let shifted = levels.map(|energy| energy + offset);
                let weighted = if degeneracy == 1.0 {
                    spin_fermi_energy_weighted_density_from_orbitals(
                        &coefficients,
                        &shifted,
                        2.0,
                        kt,
                    )
                    .unwrap()
                } else {
                    fermi_energy_weighted_density_from_orbitals(&coefficients, &shifted, 4, kt)
                        .unwrap()
                };
                let difference = weighted.sub(&build).unwrap();
                worst_matrix = worst_matrix.max(
                    difference
                        .sub(&density.scaled(degeneracy * offset))
                        .unwrap()
                        .max_abs(),
                );
                worst_pulay = worst_pulay.max(
                    (trace(&difference, &overlap_direction) - degeneracy * offset * contract).abs(),
                );
            }
        }
        eprintln!("Thermal W matrix error {worst_matrix:.3e}, Pulay error {worst_pulay:.3e}");
        assert!(worst_matrix < 2e-12 && worst_pulay < 2e-12);
    }

    fn diagonal_matrix(diagonal: &[f64]) -> Matrix {
        let mut matrix = Matrix::zeros(diagonal.len(), diagonal.len());
        for (index, &value) in diagonal.iter().enumerate() {
            matrix[(index, index)] = value;
        }
        matrix
    }

    #[test]
    fn generalized_eigen_preserves_the_metric_under_ao_rescaling() {
        // The known Cholesky factor supplies the independent forward pencil.
        let lower = Matrix::from_vec(
            3,
            3,
            vec![
                1.0,
                0.0,
                0.0,
                0.25,
                0.9682458365518543,
                0.0,
                0.0,
                0.12909944487358055,
                0.9916316520429011,
            ],
        )
        .unwrap();
        let orthogonal = rotated_orbitals(3, &[0.37, -0.41]);
        let projected = lower.mul(&orthogonal).unwrap();
        let values = [-0.5, 0.2, 1.1];
        let mut overlap = lower.mul(&lower.transpose()).unwrap();
        let mut fock = projected
            .mul(&diagonal_matrix(&values))
            .unwrap()
            .mul(&projected.transpose())
            .unwrap();
        overlap.symmetrize();
        fock.symmetrize();
        let mut errors = [0.0_f64; 4];
        for exponent in [0, 4, 8, 80, 200] {
            let scales = [2.0_f64.powi(exponent), 1.0, 2.0_f64.powi(-exponent)];
            let scale = diagonal_matrix(&scales);
            let metric = scale.mul(&overlap).unwrap().mul(&scale).unwrap();
            let scaled_fock = scale.mul(&fock).unwrap().mul(&scale).unwrap();
            let eigen = generalized_symmetric_eigen(&scaled_fock, &metric).unwrap();
            let gram = eigen
                .vectors
                .transpose()
                .mul(&metric)
                .unwrap()
                .mul(&eigen.vectors)
                .unwrap();
            errors[0] = errors[0].max(gram.sub(&Matrix::identity(3)).unwrap().max_abs());
            for (&value, &known) in eigen.values.iter().zip(&values) {
                errors[1] = errors[1].max((value - known).abs());
            }
            let diagonal = diagonal_matrix(&eigen.values);
            let residual = |f: &Matrix, s: &Matrix, c: &Matrix| {
                f.mul(c)
                    .unwrap()
                    .sub(&s.mul(c).unwrap().mul(&diagonal).unwrap())
                    .unwrap()
                    .max_abs()
                    / ((f.max_abs() + s.max_abs() * diagonal.max_abs()) * c.max_abs())
            };
            errors[2] = errors[2].max(residual(&scaled_fock, &metric, &eigen.vectors));
            let equilibrated = scale.mul(&eigen.vectors).unwrap();
            errors[3] = errors[3].max(residual(&fock, &overlap, &equilibrated));
        }
        assert!(errors.iter().all(|&e| e < 2.0e-13), "{errors:?}");
        eprintln!("Metric, eigenvalue, original and equilibrated residual errors {errors:?}");

        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let metric = diagonal_matrix(&[1.0, 1.0, bad]);
            assert!(matches!(
                generalized_symmetric_eigen(&fock, &metric),
                Err(GxtbError::InvalidInput(_))
            ));
        }
        let metric = diagonal_matrix(&[1.0, 1.0 + 2.0_f64.powi(-41)]);
        let h = diagonal_matrix(&[-0.5, 0.25 * metric[(1, 1)]]);
        let eigen = generalized_symmetric_eigen(&h, &metric).unwrap();
        assert!((eigen.values[1] - 0.25).abs() <= 2.0 * f64::EPSILON);
        assert!(
            eigen
                .vectors
                .transpose()
                .mul(&metric)
                .unwrap()
                .mul(&eigen.vectors)
                .unwrap()
                .sub(&Matrix::identity(2))
                .unwrap()
                .max_abs()
                <= 4.0 * f64::EPSILON
        );
    }

    #[test]
    fn fractional_density_preserves_metric_populations_under_a_nonorthogonal_basis_change() {
        let lower =
            Matrix::from_vec(3, 3, vec![1.0, 0.0, 0.0, 0.4, 1.0, 0.0, -0.2, 0.3, 1.0]).unwrap();
        let inverse_dual =
            Matrix::from_vec(3, 3, vec![1.0, -0.4, 0.32, 0.0, 1.0, -0.3, 0.0, 0.0, 1.0]).unwrap();
        let coefficients = inverse_dual
            .mul(&rotated_orbitals(3, &[0.37, -0.41]))
            .unwrap();
        let overlap = lower.mul(&lower.transpose()).unwrap();
        let scale = 64.0_f64;
        let change = Matrix::from_vec(
            3,
            3,
            vec![scale, 0.25, 0.0, 0.0, 1.0, 0.125, 0.0, 0.0, 1.0 / scale],
        )
        .unwrap();
        let inverse = Matrix::from_vec(
            3,
            3,
            vec![
                1.0 / scale,
                -0.25 / scale,
                0.03125,
                0.0,
                1.0,
                -0.125 * scale,
                0.0,
                0.0,
                scale,
            ],
        )
        .unwrap();
        let transformed_overlap = change
            .transpose()
            .mul(&overlap)
            .unwrap()
            .mul(&change)
            .unwrap();
        let transformed_coefficients = inverse.mul(&coefficients).unwrap();
        let mut max_tiny_error = 0.0_f64;
        let mut max_covariance_error = 0.0_f64;
        for (occupation, transformed) in [
            (2.0_f64.powi(-40), false),
            (2.0_f64.powi(-16), true),
            (1.0, true),
        ] {
            let reference = density_from_occupations(&coefficients, &[1.0, occupation, 0.0]);
            let (c, s, p) = if transformed {
                let density =
                    density_from_occupations(&transformed_coefficients, &[1.0, occupation, 0.0]);
                let independent = inverse
                    .mul(&reference)
                    .unwrap()
                    .mul(&inverse.transpose())
                    .unwrap();
                max_covariance_error = max_covariance_error
                    .max(density.sub(&independent).unwrap().max_abs() / independent.max_abs());
                (&transformed_coefficients, &transformed_overlap, density)
            } else {
                (&coefficients, &overlap, reference)
            };
            let metric_columns = s.mul(c).unwrap();
            let mo_density = metric_columns
                .transpose()
                .mul(&p)
                .unwrap()
                .mul(&metric_columns)
                .unwrap();
            let expected = diagonal_matrix(&[1.0, occupation, 0.0]);
            let error = mo_density.sub(&expected).unwrap().max_abs();
            assert!(error < 1.0e-12);
            let population = mulliken_ao_populations(&p, s).unwrap().iter().sum::<f64>();
            assert!((population - (1.0 + occupation)).abs() < 1.0e-12);
            if occupation == 1.0 {
                let defect = p
                    .mul(s)
                    .unwrap()
                    .mul(&p)
                    .unwrap()
                    .sub(&p)
                    .unwrap()
                    .max_abs()
                    / p.max_abs();
                assert!(defect < 1e-12);
            } else if !transformed {
                // A termwise bound using the component sizes of S, C and P.
                let magnitude = 9.0 * metric_columns.max_abs().powi(2) * p.max_abs();
                let uncertainty = 32.0 * f64::EPSILON * magnitude;
                max_tiny_error = (mo_density[(1, 1)] - occupation).abs();
                assert!(uncertainty < occupation / 10.0 && max_tiny_error < uncertainty);
                eprintln!(
                    "Tiny occupation error {max_tiny_error:.3e}, absolute rounding bound {uncertainty:.3e}"
                );
            }
        }
        assert!(max_covariance_error < 1.0e-12 && max_tiny_error < 1e-14);
        eprintln!(
            "Maximum normalized fractional density covariance error {max_covariance_error:.3e}"
        );
    }

    #[test]
    fn generalized_eigen_uses_overlap_metric() {
        let fock = Matrix::from_vec(2, 2, vec![2.0, 0.0, 0.0, 3.0]).unwrap();
        let overlap = Matrix::from_vec(2, 2, vec![2.0, 0.0, 0.0, 1.0]).unwrap();
        let eigen = generalized_symmetric_eigen(&fock, &overlap).unwrap();
        assert!(close(eigen.values[0], 1.0));
        assert!(close(eigen.values[1], 3.0));
        assert!(close(eigen.vectors[(0, 0)].abs(), 1.0 / 2.0_f64.sqrt()));
        assert!(close(eigen.vectors[(1, 1)].abs(), 1.0));
    }

    #[test]
    fn generalized_eigen_faer_respects_coupled_overlap_metric() {
        let fock = Matrix::from_vec(
            3,
            3,
            vec![1.2, 0.15, -0.04, 0.15, 0.9, 0.08, -0.04, 0.08, 1.6],
        )
        .unwrap();
        let overlap = Matrix::from_vec(
            3,
            3,
            vec![1.0, 0.12, 0.03, 0.12, 1.0, -0.05, 0.03, -0.05, 1.0],
        )
        .unwrap();
        let eigen = generalized_symmetric_eigen(&fock, &overlap).unwrap();

        for orbital in 0..3 {
            let lambda = eigen.values[orbital];
            for row in 0..3 {
                let mut lhs = 0.0;
                let mut rhs = 0.0;
                for col in 0..3 {
                    lhs += fock[(row, col)] * eigen.vectors[(col, orbital)];
                    rhs += overlap[(row, col)] * eigen.vectors[(col, orbital)];
                }
                assert!((lhs - lambda * rhs).abs() < 1.0e-10);
            }

            let mut metric_norm = 0.0;
            for row in 0..3 {
                for col in 0..3 {
                    metric_norm += eigen.vectors[(row, orbital)]
                        * overlap[(row, col)]
                        * eigen.vectors[(col, orbital)];
                }
            }
            assert!((metric_norm - 1.0).abs() < 1.0e-10);
        }
    }

    #[test]
    fn level_shift_virtual_projector_selects_unoccupied_restricted_space() {
        let overlap = Matrix::identity(2);
        let density = Matrix::from_vec(2, 2, vec![2.0, 0.0, 0.0, 0.0]).unwrap();
        let projector = level_shift_virtual_projector(&overlap, &density, 2.0).unwrap();
        assert!(close(projector[(0, 0)], 0.0));
        assert!(close(projector[(1, 1)], 1.0));
    }

    #[test]
    fn level_shift_is_removed_from_reported_final_orbital_energies() {
        let input = ScfInput {
            h_core: Matrix::from_vec(2, 2, vec![-1.0, 0.0, 0.0, 0.5]).unwrap(),
            overlap: Matrix::identity(2),
            electrons: 2,
            initial_density: None,
        };
        let options = ScfOptions {
            damping: 1.0,
            level_shift: 0.25,
            ..ScfOptions::default()
        };
        let result = run_scf(&input, &options).unwrap();
        assert!(result.converged);
        assert!(close(result.orbital_energies[0], -1.0));
        assert!(close(result.orbital_energies[1], 0.5));
    }

    #[test]
    fn mulliken_shell_charges_are_reference_minus_population() {
        let density = Matrix::from_vec(2, 2, vec![2.0, 0.0, 0.0, 1.0]).unwrap();
        let charges =
            mulliken_shell_charges(&[1.0, 1.0], &density, &Matrix::identity(2), &[0, 1]).unwrap();
        assert!(close(charges[0], -1.0));
        assert!(close(charges[1], 0.0));
    }

    #[test]
    fn shell_potential_maps_to_ao_fock_with_overlap_average() {
        let mut fock = Matrix::zeros(2, 2);
        let overlap = Matrix::from_vec(2, 2, vec![1.0, 0.2, 0.2, 1.0]).unwrap();
        add_shell_potential_to_ao(&mut fock, &overlap, &[0, 1], &[0.3, 0.7]).unwrap();
        assert!(close(fock[(0, 0)], -0.3));
        assert!(close(fock[(0, 1)], -0.1));
        assert!(close(fock[(1, 0)], -0.1));
        assert!(close(fock[(1, 1)], -0.7));
    }

    #[test]
    fn spin_updown_total_magnet_values_roundtrip() {
        let alpha = vec![0.8, 0.1, 0.4];
        let beta = vec![0.2, 0.3, 0.4];
        let (total, magnet) = updown_to_total_magnet_values(&alpha, &beta).unwrap();
        assert_eq!(total, vec![1.0, 0.4, 0.8]);
        assert_eq!(magnet, vec![0.6000000000000001, -0.19999999999999998, 0.0]);
        let (alpha_back, beta_back) = total_magnet_to_updown_values(&total, &magnet).unwrap();
        for ((a, b), (a0, b0)) in alpha_back
            .iter()
            .zip(beta_back.iter())
            .zip(alpha.iter().zip(beta.iter()))
        {
            assert!(close(*a, *a0));
            assert!(close(*b, *b0));
        }
    }

    #[test]
    fn spin_updown_total_magnet_matrices_roundtrip() {
        let alpha = Matrix::from_vec(2, 2, vec![0.7, 0.1, 0.1, 0.2]).unwrap();
        let beta = Matrix::from_vec(2, 2, vec![0.3, -0.1, -0.1, 0.4]).unwrap();
        let (total, magnet) = updown_to_total_magnet_matrices(&alpha, &beta).unwrap();
        let (alpha_back, beta_back) = total_magnet_to_updown_matrices(&total, &magnet).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!(close(alpha[(i, j)], alpha_back[(i, j)]));
                assert!(close(beta[(i, j)], beta_back[(i, j)]));
            }
        }
    }

    #[test]
    fn diis_extrapolates_from_residual_metric() {
        let mut mixer = DiisMixer::new(4);
        mixer.push(vec![0.0], vec![1.0]).unwrap();
        mixer.push(vec![2.0], vec![-1.0]).unwrap();
        let extrapolated = mixer.extrapolate().unwrap().unwrap();
        assert!(close(extrapolated[0], 1.0));
    }

    #[test]
    fn packed_scc_state_roundtrips() {
        let packed = pack_scc_charge_multipole_state(&[0.1, -0.2], &[0.3], &[0.4, 0.5]);
        assert_eq!(packed.len(), scc_packed_state_len(2, 1, 2));
        let unpacked = unpack_scc_charge_multipole_state(&packed, 2, 1, 2).unwrap();
        assert_eq!(unpacked.shell_charges, vec![0.1, -0.2]);
        assert_eq!(unpacked.atomic_charges, vec![0.3]);
        assert_eq!(unpacked.multipoles, vec![0.4, 0.5]);
    }

    #[test]
    fn fixed_shell_potential_injects_scc_fock_terms() {
        let input = ScfInput {
            h_core: Matrix::from_vec(2, 2, vec![-1.0, 0.0, 0.0, 0.5]).unwrap(),
            overlap: Matrix::identity(2),
            electrons: 2,
            initial_density: None,
        };
        let mut potential = FixedShellPotential {
            overlap: Matrix::from_vec(2, 2, vec![1.0, 0.2, 0.2, 1.0]).unwrap(),
            ao_shell: vec![0, 1],
            shell_potential: vec![0.3, 0.7],
            energy: 0.25,
        };
        let result =
            run_scf_with_potential(&input, &mut potential, &ScfOptions::default()).unwrap();
        assert!(result.energy_electronic > -2.0);
        assert_eq!(result.history.len(), result.cycles);
    }

    #[test]
    fn verbose_scf_keeps_regular_history() {
        let input = ScfInput {
            h_core: Matrix::from_vec(2, 2, vec![-1.0, 0.0, 0.0, 0.5]).unwrap(),
            overlap: Matrix::identity(2),
            electrons: 2,
            initial_density: None,
        };
        let options = ScfOptions {
            damping: 1.0,
            verbose: true,
            ..ScfOptions::default()
        };
        let result = run_scf(&input, &options).unwrap();
        assert!(result.converged);
        assert!(!result.history.is_empty());
    }

    #[test]
    fn iteration_density_preserves_metric_eigenvectors_and_thermal_tails() {
        let n = 7;
        let overlap = Matrix::from_vec(
            n,
            n,
            (0..n * n)
                .map(|i| {
                    let (r, c) = (i / n, i % n);
                    if r == c { 1.0 + 0.03 * r as f64 } else { 0.014 }
                })
                .collect(),
        )
        .unwrap();
        let fock = Matrix::from_vec(
            n,
            n,
            (0..n * n)
                .map(|i| {
                    let (r, c) = (i / n, i % n);
                    if r == c {
                        0.11 * r as f64 - 0.4
                    } else {
                        0.007 * ((r + c) as f64).sin()
                    }
                })
                .collect(),
        )
        .unwrap();
        let solver = GeneralizedEigenContext::new(&overlap).unwrap();
        let full = solver.eigen(&fock).unwrap();
        let (values, selected) = solver.eigen_columns(&fock, |_| 3).unwrap();
        assert_eq!(values, full.values);
        assert_eq!(selected.ncols(), 3);
        let metric = selected
            .transpose()
            .mul(&overlap.mul(&selected).unwrap())
            .unwrap();
        assert!(metric.sub(&Matrix::identity(3)).unwrap().max_abs() < 1e-13);
        let fc = fock.mul(&selected).unwrap();
        let sc = overlap.mul(&selected).unwrap();
        for i in 0..n {
            for j in 0..3 {
                assert!((fc[(i, j)] - sc[(i, j)] * values[j]).abs() < 1e-13);
            }
        }
        for (electrons, degeneracy, kt) in [
            (0, 1, 0.01),
            (3, 1, 0.0),
            (5, 2, 0.0),
            (4, 2, 0.03),
            (4, 2, 0.5),
        ] {
            let (density, values) = solver
                .iteration_density(&fock, electrons, degeneracy, kt)
                .unwrap();
            let reference = if degeneracy == 2 {
                density_from_orbitals_fermi(&full.vectors, &full.values, electrons, kt).unwrap()
            } else {
                spin_density_from_orbitals_fermi(&full.vectors, &full.values, electrons as f64, kt)
                    .unwrap()
            };
            assert_eq!(values, full.values);
            assert!(density.sub(&reference).unwrap().max_abs() < 1e-13);
        }
        // F = I - 1.7 P has a triply degenerate occupied subspace.
        let mut projector = Matrix::zeros(n, n);
        for (axis, other, angle) in [(0, 4, 0.4_f64), (1, 5, -0.6), (2, 6, 0.2)] {
            let (sin, cos) = angle.sin_cos();
            projector[(axis, axis)] = cos * cos;
            projector[(other, other)] = sin * sin;
            projector[(axis, other)] = sin * cos;
            projector[(other, axis)] = sin * cos;
        }
        let mut degenerate = Matrix::identity(n);
        degenerate.add_scaled_assign(&projector, -1.7).unwrap();
        let solver = GeneralizedEigenContext::new(&Matrix::identity(n)).unwrap();
        let (density, _) = solver.iteration_density(&degenerate, 3, 1, 0.0).unwrap();
        assert!(density.sub(&projector).unwrap().max_abs() < 1e-14);
    }

    #[test]
    fn faer_density_build_matches_direct_loop_for_large_systems() {
        // Exercise the blocked triangular product against a scalar contraction.
        let n = density::BLOCKED_MIN_DIM + 10;
        let mut coefficients = Matrix::zeros(n, n);
        for row in 0..n {
            for col in 0..n {
                let x = (row as f64) * 0.017 + (col as f64) * 0.031 + 0.3;
                coefficients[(row, col)] = x.sin() - 0.25 * x.cos();
            }
        }
        let electrons = 2 * (n / 3) + 1; // odd count exercises the fractional last orbital
        let faer_density = density_from_orbitals(&coefficients, electrons).unwrap();

        // Reference: explicit direct triple loop with the same occupations.
        let mut remaining = electrons as f64;
        let mut reference = Matrix::zeros(n, n);
        for orbital in 0..n {
            if remaining <= 0.0 {
                break;
            }
            let occupation = remaining.min(2.0);
            remaining -= occupation;
            for mu in 0..n {
                let weighted = occupation * coefficients[(mu, orbital)];
                for nu in 0..n {
                    reference[(mu, nu)] += weighted * coefficients[(nu, orbital)];
                }
            }
        }

        let mut max_abs = 0.0_f64;
        for (lhs, rhs) in faer_density.data().iter().zip(reference.data().iter()) {
            max_abs = max_abs.max((lhs - rhs).abs());
        }
        assert!(max_abs < 1.0e-9, "faer density max abs diff {max_abs}");
    }

    #[test]
    fn small_density_build_is_bit_identical_to_scalar_outer_product() {
        // Water-scale systems stay on the direct loop, so the build must be
        // exactly the scalar outer product (no faer rounding).
        let coefficients = Matrix::from_vec(2, 2, vec![0.8, -0.3, 0.5, 0.9]).unwrap();
        let density = density_from_orbitals(&coefficients, 3).unwrap();
        // electrons=3 -> orbital0 occ2, orbital1 occ1.
        let mut reference = Matrix::zeros(2, 2);
        for (orbital, occ) in [(0usize, 2.0_f64), (1, 1.0)] {
            for mu in 0..2 {
                let weighted = occ * coefficients[(mu, orbital)];
                for nu in 0..2 {
                    reference[(mu, nu)] += weighted * coefficients[(nu, orbital)];
                }
            }
        }
        for (lhs, rhs) in density.data().iter().zip(reference.data().iter()) {
            assert_eq!(lhs.to_bits(), rhs.to_bits());
        }
    }

    #[test]
    fn energy_weighted_density_uses_occupied_orbital_energies() {
        let fock = Matrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 3.0]).unwrap();
        let overlap = Matrix::identity(2);
        let weighted = energy_weighted_density(&fock, &overlap, 2).unwrap();
        assert!(close(weighted[(0, 0)], 2.0));
        assert!(close(weighted[(1, 1)], 0.0));
    }
}

/// Fermi–Dirac occupations with PER-STATE WEIGHTS: solve `Σ_i w_i f_i = target`
/// for one spin channel, returning the occupations in `[0,1]` and the Fermi
/// level.
///
/// This is what a symmetry-reduced k set needs. The unweighted
/// [`fermi_occupations`] conserves a plain COUNT of states, which is the
/// weighted condition only when every weight is equal — true for a full grid,
/// false the moment time reversal folds a ±k pair into one point with double
/// weight. Filling a reduced set with the unweighted routine puts the Fermi
/// level in the wrong place and produces a density with the wrong electron
/// count, and the SCF converges anyway.
///
/// `energies` need not be sorted. At `kt <= 0` this is the weighted aufbau
/// fill: states in ascending energy take `f = 1` until the accumulated weight
/// reaches `target`, and the boundary state takes the fractional remainder
/// divided by its own weight. A fractional frontier pins the chemical potential;
/// an integer filling places it halfway across the occupied–empty gap.
pub fn weighted_fermi_occupations_with_level(
    energies: &[f64],
    weights: &[f64],
    target: f64,
    kt: f64,
) -> Result<(Vec<f64>, f64)> {
    if energies.len() != weights.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "weighted Fermi filling".to_string(),
            expected: format!("{} weights", energies.len()),
            actual: format!("{} weights", weights.len()),
        });
    }
    let n = energies.len();
    let mut occupations = vec![0.0f64; n];
    if n == 0 || target <= 0.0 {
        return Ok((occupations, f64::NAN));
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        energies[a]
            .partial_cmp(&energies[b])
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });

    // Weighted aufbau, which both is the kt = 0 answer and seeds the Newton.
    let mut accumulated = 0.0;
    let mut aufbau_level = f64::NAN;
    for &index in &order {
        let weight = weights[index];
        if weight == 0.0 {
            continue;
        }
        let energy = energies[index];
        if accumulated >= target {
            aufbau_level = 0.5 * aufbau_level + 0.5 * energy;
            break;
        }
        aufbau_level = energy;
        if accumulated + weight > target {
            occupations[index] = (target - accumulated) / weight;
            break;
        }
        occupations[index] = 1.0;
        accumulated += weight;
    }
    if kt <= 0.0 {
        return Ok((occupations, aufbau_level));
    }

    // SAFEGUARDED Newton. A bare Newton step is unusable here: for a GAPPED
    // spectrum at a low temperature the derivative
    // `Σ w e^x/(kt(1+e^x)²)` is exponentially small, so `(target −
    // number)/derivative` explodes, the level leaves the spectrum entirely, and
    // every subsequent iteration sees `x > 50` — returning ALL-ZERO occupations
    // and a level that satisfies nothing. That is not a corner case: it is what
    // any molecule with a HOMO–LUMO gap does at 300 K, and it was found by the
    // divide-and-conquer filling, whose spectra are gapped where the
    // symmetry-reduced k-point fixture's were dense.
    //
    // The bracket makes the solve unconditionally convergent: the weighted
    // electron count is monotone in the level, so bisection always makes
    // progress and Newton is accepted only when it stays inside.
    let capacity: f64 = weights.iter().sum();
    let lowest = energies.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // At either bound replace every energy by the same band edge. Monotonicity
    // then brackets the desired count even in an exponentially dilute channel.
    let (mut low, mut high) = if target < capacity {
        let displacement = kt * (target.ln() - (capacity - target).ln());
        (lowest + displacement, highest + displacement)
    } else {
        (lowest, highest + 746.0 * kt)
    };
    let mut level = aufbau_level.clamp(low, high);
    // Work relative to a filled zero-temperature sea. An occupied level
    // contributes minus its hole probability to the residual even when its
    // stored electron probability rounds to exactly one.
    let tolerance = 4.0 * f64::EPSILON * target.abs().min((capacity - target).abs()).min(1.0);
    for _ in 0..200 {
        let mut filled_weight = 0.0;
        let mut particles = 0.0;
        let mut holes = 0.0;
        let mut charge_slope = 0.0;
        for (&energy, &weight) in energies.iter().zip(weights) {
            let x = (energy - level) / kt;
            let (electron, hole) = thermal::fermi_pair(x);
            if x <= 0.0 {
                filled_weight += weight;
                holes += weight * hole;
            } else {
                particles += weight * electron;
            }
            charge_slope += weight * electron * hole;
        }
        let residual = (filled_weight - target) + (particles - holes);
        // In a gap the filled sea already has the target count. A tolerance
        // scaled by that count can be larger than both excited populations,
        // even though their ratio still determines the chemical potential.
        let stopping_tolerance = if filled_weight == target && target < capacity {
            tolerance.min(4.0 * f64::EPSILON * (particles + holes))
        } else {
            tolerance
        };
        if residual.abs() <= stopping_tolerance {
            break;
        }
        if residual > 0.0 {
            high = level;
        } else {
            low = level;
        }
        let newton = level - (residual / charge_slope) * kt;
        let next = if newton > low && newton < high {
            newton
        } else {
            0.5 * low + 0.5 * high
        };
        if next == level { break; }
        level = next;
    }
    // Recompute the occupations AT the returned level, so the two are
    // consistent: the loop above updates the level after filling, and a caller
    // that trusts both would otherwise see a level and a filling from different
    // iterations.
    for (index, &energy) in energies.iter().enumerate() {
        let x = (energy - level) / kt;
        occupations[index] = thermal::fermi_pair(x).0;
    }
    Ok((occupations, level))
}

/// design §12 (the scaling survey) memory gate (D0): the generalized eigensolve with its
/// transients released early is the former body, word for word.
#[cfg(test)]
mod eigen_memory_gates {
    use super::*;

    /// The former `GeneralizedEigenContext::eigen` tail, VERBATIM (every
    /// stage alive to the end) — the reference arm.
    fn legacy_eigen(context: &GeneralizedEigenContext, fock: &Matrix) -> EigenDecomposition {
        let llt = context.llt.as_ref().expect("a non-identity overlap");
        let fock_faer = matrix_to_faer(fock);
        let lower = llt.L();

        let mut left_solved = fock_faer;
        solve_lower_triangular_in_place(lower, left_solved.as_mut(), Par::rayon(0));
        let mut transformed_work =
            Mat::from_fn(left_solved.ncols(), left_solved.nrows(), |i, j| {
                left_solved[(j, i)]
            });
        solve_lower_triangular_in_place(lower, transformed_work.as_mut(), Par::rayon(0));
        let mut transformed = Mat::from_fn(
            transformed_work.ncols(),
            transformed_work.nrows(),
            |i, j| transformed_work[(j, i)],
        );
        symmetrize_faer(&mut transformed);

        let mut ordinary =
            faer_self_adjoint_eigen(&transformed, "orthogonalized Fock/Hamiltonian matrix")
                .expect("eigen");
        let mut vectors = matrix_to_faer(&ordinary.vectors);
        solve_upper_triangular_in_place(lower.transpose(), vectors.as_mut(), Par::rayon(0));
        ordinary.vectors = matrix_from_faer(vectors.as_ref()).expect("vectors");
        fix_eigenvector_phase(&mut ordinary.vectors);
        ordinary
    }

    #[test]
    fn the_early_release_eigensolve_is_the_former_one_bit_for_bit() {
        let mut seed = 0x6A09_E667_F3BC_C908_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        for n in [7usize, 40, 97] {
            // S = 1 + small symmetric coupling (positive definite), F symmetric.
            let mut overlap = Matrix::identity(n);
            let mut fock = Matrix::zeros(n, n);
            for i in 0..n {
                for j in i..n {
                    let s = if i == j { 0.0 } else { 0.3 * next() / n as f64 };
                    overlap[(i, j)] += s;
                    if i != j {
                        overlap[(j, i)] += s;
                    }
                    let f = next();
                    fock[(i, j)] = f;
                    fock[(j, i)] = f;
                }
            }
            let context = GeneralizedEigenContext::new(&overlap).expect("context");
            let fresh = context.eigen(&fock).expect("eigen");
            let reference = legacy_eigen(&context, &fock);
            assert_eq!(fresh.values.len(), n);
            for (k, (a, b)) in fresh.values.iter().zip(reference.values.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "n {n}: value {k}");
            }
            assert_eq!(fresh.vectors.nrows(), n);
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(
                        fresh.vectors[(i, j)].to_bits(),
                        reference.vectors[(i, j)].to_bits(),
                        "n {n}: vector ({i}, {j})"
                    );
                }
            }
        }
    }
}
