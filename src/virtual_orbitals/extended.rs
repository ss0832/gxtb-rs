// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Self-consistent g-xTB/Hartree–Fock difference energy in an augmented AO space.
//! The subtractive construction is analogous to the energy combination in
//! Svensson et al., <https://doi.org/10.1021/jp962071j>. The density projection
//! and frozen parent Gaussian basis define this project's particular model.

mod functional;
mod nuclear;
mod nuclear_excited;
mod nuclear_hessian;
mod nuclear_td_hessian;
mod response;

pub use nuclear::{ExtendedGroundGradient, extended_ground_gradient};
pub use nuclear_excited::{ExtendedExcitedGradient, extended_excited_gradient};
pub use nuclear_hessian::{ExtendedGroundHessian, extended_ground_hessian};
pub use nuclear_td_hessian::{ExtendedExcitedHessian, extended_excited_hessian};

use super::{
    IonicVirtualOptions, augment, convergence, frozen_core_shells, gaussians, spin_counts,
};
use crate::formula::coulomb::{CoulombShell, coulomb_basis_from_potential};
use crate::integrals::GeneratedScfState;
use crate::matrix::Matrix;
use crate::response::TdMethod;
use crate::{GeneratedScfOptions, GxtbCalculator, GxtbError, Molecule, Result};
use std::fmt::Write;

/// What a calculation keeps in memory beside the integrals themselves.
#[derive(Clone, Copy)]
enum Storage {
    Spectrum,
    GroundGradient,
    ExcitedGradient,
    Hessian,
}

impl Storage {
    /// Estimated peak in bytes: packed integrals and their nuclear
    /// derivatives, and square matrices over the particle–hole pairs.
    fn bytes(self, aos: usize, pairs: usize, coordinates: usize, integrals: bool) -> Option<u64> {
        let coordinates = coordinates as u64;
        let copies = match self {
            Self::Spectrum | Self::GroundGradient => 1,
            Self::ExcitedGradient => 2,
            // One first derivative per coordinate, and one mixed derivative
            // for each worker.
            Self::Hessian => coordinates
                .checked_add(1)?
                .checked_add(rayon::current_num_threads() as u64)?,
        };
        let squares = match self {
            Self::GroundGradient => 0,
            Self::Spectrum => 12,
            Self::ExcitedGradient | Self::Hessian => 16,
        };
        let repulsion = if integrals {
            gaussians::packed_bytes(aos)?.checked_mul(copies)?
        } else {
            0
        };
        (pairs as u64)
            .checked_pow(2)?
            .checked_mul(8 * squares)?
            .checked_add(repulsion)
    }
}

/// Gaussian basis and eigenproblem controls for the extended-space model.
#[derive(Clone, Debug)]
pub struct ExtendedTdOptions {
    pub shells: usize,
    pub largest_exponent: f64,
    pub ratio: f64,
    pub max_l: usize,
    pub metric_cutoff: f64,
    pub states: usize,
    pub method: TdMethod,
    /// Largest memory in bytes for the dense arrays. Defaults to the memory
    /// that the operating system reports as available.
    pub memory_limit_bytes: Option<u64>,
}

impl Default for ExtendedTdOptions {
    fn default() -> Self {
        let basis = IonicVirtualOptions::default();
        Self {
            shells: basis.shells,
            largest_exponent: basis.largest_exponent,
            ratio: basis.ratio,
            max_l: basis.max_l,
            metric_cutoff: basis.metric_cutoff,
            states: 8,
            method: TdMethod::Rpa,
            memory_limit_bytes: basis.memory_limit_bytes,
        }
    }
}

/// Spin-conserving vertical excitations of the self-consistent extended model.
#[derive(Debug)]
pub struct ExtendedExcitations {
    pub method: TdMethod,
    pub parent_energy_hartree: f64,
    pub ground_energy_hartree: f64,
    pub ground_scf_cycles: usize,
    pub ground_scf_residual_hartree: f64,
    pub original_ao_count: usize,
    pub frozen_core_orbitals: usize,
    pub augmented_ao_count: usize,
    pub retained_active_orbitals: usize,
    pub excitation_space_size: usize,
    pub energies_hartree: Vec<f64>,
    /// Electronic length-gauge transition dipoles, x/y/z in e bohr.
    pub dipoles: Matrix,
    pub oscillator_strengths: Vec<f64>,
    /// Dominant particle–hole pair and all-pair diffuse particle weight.
    pub state_characters: Vec<ExtendedStateCharacter>,
    /// Largest component of the eigenproblem residual across the full spectrum.
    pub max_response_residual_hartree: f64,
    /// Largest deviation of the full response metric from the identity.
    pub max_response_norm_error: f64,
    rpa_spectrum: Option<response::RpaSpectrum>,
}

/// An extended spectrum with spin-resolved transition density shapes for
/// matching the same excitation at neighboring geometries or basis sizes.
#[derive(Debug)]
pub struct ExtendedExcitationStates {
    pub spectrum: ExtendedExcitations,
    shells: Vec<CoulombShell>,
    transitions: Vec<[Matrix; 2]>,
}

impl ExtendedExcitationStates {
    /// Signed overlaps of the normalized one-sided X+Y transition matrices
    /// with the physical intergeometry AO metric. Compare absolute values
    /// when the independently solved states have arbitrary phase.
    pub fn cross_transition_overlaps(&self, other: &Self) -> Result<Matrix> {
        let [s, ..] = gaussians::cross_moments(&self.shells, &other.shells, [0.0; 3])?;
        let st = s.transpose();
        let mut overlaps = Matrix::zeros(self.transitions.len(), other.transitions.len());
        for (j, state) in other.transitions.iter().enumerate() {
            let to_left = |m: &Matrix| s.mul(m)?.mul(&st);
            let mapped = [to_left(&state[0])?, to_left(&state[1])?];
            for (i, trial) in self.transitions.iter().enumerate() {
                overlaps[(i, j)] =
                    trial[0].trace_product(&mapped[0])? + trial[1].trace_product(&mapped[1])?;
            }
        }
        Ok(overlaps)
    }
}

/// Character of a normalized length-gauge transition-density vector.
#[derive(Clone, Copy, Debug)]
pub struct ExtendedStateCharacter {
    pub spin_channel: &'static str,
    /// Zero-based occupied orbital index within the spin channel.
    pub from: usize,
    /// Zero-based virtual orbital index within the spin channel.
    pub to: usize,
    /// Leading squared X+Y amplitude divided by the sum of squares.
    pub pair_weight: f64,
    /// Fraction of the particle-side transition-density norm in the
    /// orthonormal complement of the frozen-core-projected parent span.
    pub diffuse_particle_weight: f64,
}

impl ExtendedExcitations {
    /// Real, undamped length-gauge dipole polarizability at a photon energy in
    /// hartree, in units of e² bohr²/hartree. At zero this is the static
    /// electronic tensor at the same geometry. All retained RPA modes enter
    /// the sum, including modes above the requested list of spectral lines.
    pub fn polarizability(&self, frequency_hartree: f64) -> Result<[[f64; 3]; 3]> {
        self.rpa_spectrum
            .as_ref()
            .ok_or_else(|| invalid("the all-mode polarizability requires full RPA"))?
            .polarizability(frequency_hartree)
    }

    pub fn export_text(&self) -> String {
        let mut out = format!(
            "# Self-consistent augmented g-xTB/HF {:?}\n# parent_Eh {:.15} ground_Eh {:.15}\n# original_ao {} augmented_ao {} frozen_core {} retained_active {} excitation_space {}\n# scf_cycles {} scf_residual_Eh {:.9e} response_residual_Eh {:.9e} response_norm_error {:.9e}\n# root excitation_Eh mu_x_ea0 mu_y_ea0 mu_z_ea0 f\n",
            self.method,
            self.parent_energy_hartree,
            self.ground_energy_hartree,
            self.original_ao_count,
            self.augmented_ao_count,
            self.frozen_core_orbitals,
            self.retained_active_orbitals,
            self.excitation_space_size,
            self.ground_scf_cycles,
            self.ground_scf_residual_hartree,
            self.max_response_residual_hartree,
            self.max_response_norm_error,
        );
        for (i, &energy) in self.energies_hartree.iter().enumerate() {
            writeln!(
                &mut out,
                "{} {:.15} {:.15} {:.15} {:.15} {:.15}",
                i + 1,
                energy,
                self.dipoles[(i, 0)],
                self.dipoles[(i, 1)],
                self.dipoles[(i, 2)],
                self.oscillator_strengths[i]
            )
            .unwrap();
        }
        writeln!(
            &mut out,
            "# root spin from_MO_1_based to_MO_1_based pair_weight diffuse_particle_weight"
        )
        .unwrap();
        for (i, character) in self.state_characters.iter().enumerate() {
            writeln!(
                &mut out,
                "{} {} {} {} {:.12} {:.12}",
                i + 1,
                character.spin_channel,
                character.from + 1,
                character.to + 1,
                character.pair_weight,
                character.diffuse_particle_weight
            )
            .unwrap();
        }
        out
    }
}

fn invalid(message: impl AsRef<str>) -> GxtbError {
    GxtbError::InvalidInput(format!("extended-space excitations: {}", message.as_ref()))
}

fn sum(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    let mut result = a.clone();
    result.add_assign(b)?;
    Ok(result)
}

fn basis(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    state: &GeneratedScfState,
    options: &ExtendedTdOptions,
    storage: Storage,
) -> Result<(Vec<CoulombShell>, usize, [usize; 2])> {
    let mut shells = coulomb_basis_from_potential(&state.scc_potential)?;
    let (core, ecp_electrons) = frozen_core_shells(calculator, molecule)?;
    let mut offset = state.ao_count;
    for mut shell in core {
        shell.ao_offset = offset;
        offset += 2 * shell.angular_momentum + 1;
        shells.push(shell);
    }
    let frozen = offset - state.ao_count;
    let active = molecule
        .atoms()
        .iter()
        .map(|a| i64::from(a.atomic_number))
        .sum::<i64>()
        - molecule.total_charge() as i64
        - ecp_electrons as i64
        - 2 * frozen as i64;
    let active = usize::try_from(active)
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| invalid("at least one active valence electron is required"))?;
    let counts = spin_counts(active, molecule.spin_multiplicity())?;
    if counts.iter().any(|&n| n > state.ao_count) {
        return Err(invalid(
            "the parent valence space cannot hold the requested spin populations",
        ));
    }
    augment(
        &mut shells,
        offset,
        molecule,
        &IonicVirtualOptions {
            shells: options.shells,
            largest_exponent: options.largest_exponent,
            ratio: options.ratio,
            max_l: options.max_l,
            metric_cutoff: options.metric_cutoff,
            ion_multiplicity: None,
            memory_limit_bytes: options.memory_limit_bytes,
        },
        |aos| {
            let channels = if molecule.spin_multiplicity() == 1 {
                1
            } else {
                2
            };
            let pairs = counts[..channels].iter().try_fold(0_usize, |sum, &occ| {
                sum.checked_add(occ.checked_mul(aos.checked_sub(frozen + occ)?)?)
            })?;
            storage.bytes(aos, pairs, 3 * molecule.len(), options.shells > 0)
        },
    )?;
    Ok((shells, frozen, counts))
}

/// Solve the variational extended ground state and the spin-conserving TDA or
/// full RPA. Restricted references return the singlet sector. Unrestricted
/// references couple both spin-preserving channels.
pub fn extended_excitations(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &ExtendedTdOptions,
) -> Result<ExtendedExcitations> {
    Ok(extended_spectrum(calculator, molecule, scf, options, false)?.0)
}

/// Solve the spectrum and retain the physical transition densities.
pub fn extended_excitation_states(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &ExtendedTdOptions,
) -> Result<ExtendedExcitationStates> {
    let (spectrum, tracking) = extended_spectrum(calculator, molecule, scf, options, true)?;
    let (shells, transitions) = tracking.expect("transition densities requested");
    Ok(ExtendedExcitationStates {
        spectrum,
        shells,
        transitions,
    })
}

type RetainedTransitions = (Vec<CoulombShell>, Vec<[Matrix; 2]>);

fn extended_spectrum(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &ExtendedTdOptions,
    retain_shapes: bool,
) -> Result<(ExtendedExcitations, Option<RetainedTransitions>)> {
    if options.states == 0 {
        return Err(invalid("a positive excitation count is required"));
    }
    validate_reference(calculator, molecule, scf)?;
    let (parent, state) = calculator.calculate_with_generated_state(molecule, scf.clone())?;
    let (basis, frozen, counts) = basis(calculator, molecule, &state, options, Storage::Spectrum)?;
    convergence(&state, counts.iter().sum())?;
    let ao_count = ao_count(&basis);
    let [overlap, x, y, z] =
        gaussians::cross_moments(&basis, &basis, molecule.atoms()[0].position)?;
    let reference_ao = state.ao_count;
    let parent_energy = parent.energy.total();
    let mut model = functional::Functional::new(
        molecule,
        &basis,
        &overlap,
        frozen,
        state,
        options.metric_cutoff,
    )?;
    let ground = model.solve(counts, &scf.scf, parent_energy)?;
    let dipole = [x, y, z].map(|d| d.scaled(-1.0));
    let spectrum =
        response::solve_with_shapes(&mut model, &ground, counts, &dipole, options, retain_shapes)?;
    let report = ExtendedExcitations {
        method: options.method,
        parent_energy_hartree: parent_energy,
        ground_energy_hartree: ground.energy,
        ground_scf_cycles: ground.cycles,
        ground_scf_residual_hartree: ground.residual,
        original_ao_count: reference_ao,
        frozen_core_orbitals: frozen,
        augmented_ao_count: ao_count,
        retained_active_orbitals: model.basis.ncols(),
        excitation_space_size: spectrum.dimension,
        energies_hartree: spectrum.energies,
        dipoles: spectrum.dipoles,
        oscillator_strengths: spectrum.strengths,
        state_characters: spectrum.characters,
        max_response_residual_hartree: spectrum.residual,
        max_response_norm_error: spectrum.norm_error,
        rpa_spectrum: spectrum.rpa,
    };
    Ok((report, spectrum.transitions.map(|shapes| (basis, shapes))))
}

fn validate_reference(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
) -> Result<()> {
    if molecule.cell().is_some()
        || scf.kpoint_grid.is_some()
        || scf.electric_field.is_some()
        || calculator.options().electric_field.is_some()
        || scf.magnetic_field.is_some()
        || scf.solvation.is_some()
        || scf.nn_shifts.is_some()
    {
        return Err(invalid(
            "an isolated gas-phase molecule without fields or NN shifts is required",
        ));
    }
    if scf.resolved_electronic_kt() != 0.0 || scf.scf.dc.is_some() {
        return Err(invalid(
            "zero electronic temperature and global molecular SCF are required",
        ));
    }
    Ok(())
}

fn ao_count(basis: &[CoulombShell]) -> usize {
    basis.iter().map(|s| 2 * s.angular_momentum + 1).sum()
}

#[cfg(test)]
mod storage_tests {
    use super::{Storage, gaussians::packed_bytes};

    const ALL: [Storage; 4] = [
        Storage::Spectrum,
        Storage::GroundGradient,
        Storage::ExcitedGradient,
        Storage::Hessian,
    ];

    #[test]
    fn packed_size_counts_the_unique_integrals() {
        for n in 0..7_usize {
            let mut count = 0;
            for i in 0..n {
                for j in 0..=i {
                    for k in 0..n {
                        for l in 0..=k {
                            count += u64::from((k, l) <= (i, j));
                        }
                    }
                }
            }
            assert_eq!(packed_bytes(n), Some(8 * count), "{n}");
        }
        assert_eq!(packed_bytes(usize::MAX), None);
        assert_eq!(packed_bytes(1 << 20), None);
    }

    #[test]
    fn estimates_grow_with_each_size_and_report_overflow() {
        for storage in ALL {
            let base = storage.bytes(40, 100, 9, true).unwrap();
            assert!(storage.bytes(41, 100, 9, true).unwrap() > base);
            assert!(storage.bytes(40, 101, 9, true).unwrap() >= base);
            assert!(storage.bytes(40, 100, 12, true).unwrap() >= base);
            assert!(storage.bytes(40, 100, 9, false).unwrap() < base);
            assert_eq!(storage.bytes(usize::MAX, 1, 9, true), None);
            assert_eq!(storage.bytes(1, usize::MAX, 9, true), None);
        }
        assert_eq!(Storage::GroundGradient.bytes(40, 100, 9, false), Some(0));
        assert_eq!(Storage::Spectrum.bytes(0, 100, 9, true), Some(960_000));
        assert_eq!(Storage::Hessian.bytes(1, 1, usize::MAX, true), None);
    }
}
