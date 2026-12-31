// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Frozen ionic-core virtual spin orbitals in an augmented molecular AO basis.
//! See `docs/ionic-virtual-orbitals.md` for conventions and applicability.
//! Ionic reference motivation: Šmydke, Phys. Chem. Chem. Phys. (2023),
//! <https://doi.org/10.1039/D2CP04633D>. The g-xTB energy-difference
//! threshold and the frozen-density coupling here are a project model.

mod atomic_eri;
pub mod atomic_radial;
mod core;
pub mod derivatives;
mod ecp;
#[cfg(test)]
mod ecp_tests;
pub mod extended;
mod gaussians;
mod optical;
mod parent;
pub(crate) mod spin_orbit;
pub use optical::IonicExcitations;
pub use parent::{
    ParentExcitationStates, ParentExcitations, ionic_parent_excitation_states,
    ionic_parent_excitations,
};
pub use spin_orbit::{SpinOrbitExcitations, SpinOrbitLine, ionic_spin_orbit_excitations};
pub mod two_component;
#[cfg(test)]
mod two_component_tests;
pub use two_component::{
    TwoComponentExcitations, TwoComponentLevel, TwoComponentLine,
    ionic_two_component_excitations,
};
#[cfg(test)]
mod tests;
use crate::formula::coulomb::{CoulombShell, coulomb_basis_from_potential};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::scf::{EigenDecomposition, generalized_symmetric_eigen};
use crate::{GxtbCalculator, GxtbError, Molecule, Result};
use std::fmt::Write;

pub const MODEL: &str = "Frozen g-xTB ionic density, Coulomb/exchange attachment with H-Ne all-electron treatment and Na-Lr scalar q-vSZP ECPs, vertical g-xTB delta-SCF ionization threshold";

/// A guide-MO window normalized in the physical Gaussian metric, together
/// with its exact Hermite electron-repulsion integrals.
pub(crate) struct GuideActiveOrbitals {
    pub(crate) coefficients: Matrix,
    pub(crate) energies: Vec<f64>,
    repulsion: gaussians::PackedRepulsion,
}

impl GuideActiveOrbitals {
    pub(crate) fn repulsion(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        self.repulsion.get(self.energies.len(), p, q, r, s)
    }

    pub(crate) fn reference_fock(&self, pairs: usize) -> Matrix {
        let n = self.energies.len();
        let mut spin_density = Matrix::zeros(n, n);
        for i in 0..pairs {
            spin_density[(i, i)] = 1.0;
        }
        let [fock, _] = self.repulsion.spin_actions(&spin_density, &spin_density);
        fock
    }
}

pub(crate) fn guide_active_orbitals(
    state: &GeneratedScfState,
    first: usize,
    count: usize,
) -> Result<GuideActiveOrbitals> {
    let end = first.checked_add(count).ok_or_else(|| {
        GxtbError::InvalidInput("invalid guide MO window".into())
    })?;
    if end > state.ao_count || count == 0 {
        return Err(GxtbError::InvalidInput(
            "guide CI needs a nonempty orbital window inside the parent basis".into(),
        ));
    }
    // The projection expands the packed AO integrals to a square matrix.
    let packed = gaussians::packed_bytes(state.ao_count);
    crate::memory::admit(
        &format!("the guide CI integrals over {} AOs", state.ao_count),
        packed.and_then(|n| n.checked_mul(3)),
        None,
    )?;
    let shells = coulomb_basis_from_potential(&state.scc_potential)?;
    let integrals = gaussians::Integrals::build(&state.scc_potential.molecule, &shells, true)?;
    let orbitals = generalized_symmetric_eigen(&state.scf.fock, &integrals.overlap)?;
    let mut coefficients = Matrix::zeros(state.ao_count, count);
    for i in 0..state.ao_count {
        for j in 0..count {
            coefficients[(i, j)] = orbitals.vectors[(i, first + j)];
        }
    }
    let repulsion = integrals.packed_repulsion()?.project(&coefficients)?;
    Ok(GuideActiveOrbitals {
        coefficients,
        energies: orbitals.values[first..end].to_vec(),
        repulsion,
    })
}

#[derive(Clone, Debug)]
pub struct IonicVirtualOptions {
    /// Number of uncontracted even-tempered shells per angular momentum and atom.
    pub shells: usize,
    /// Tightest additional Gaussian exponent in bohr^-2.
    pub largest_exponent: f64,
    /// Ratio of consecutive exponents, zeta(k) = zeta(0) / ratio^k.
    pub ratio: f64,
    /// Highest angular momentum of the additional shells (0, 1 or 2).
    pub max_l: usize,
    /// Spin multiplicity of the N-1 ion. Defaults to the lower accessible spin.
    pub ion_multiplicity: Option<u8>,
    /// Relative threshold on the projected overlap eigenvalues.
    pub metric_cutoff: f64,
    /// Largest memory in bytes for the dense arrays. Defaults to the memory
    /// that the operating system reports as available.
    pub memory_limit_bytes: Option<u64>,
}

impl Default for IonicVirtualOptions {
    fn default() -> Self {
        Self {
            shells: 4,
            largest_exponent: 0.25,
            ratio: 3.0,
            max_l: 1,
            ion_multiplicity: None,
            metric_cutoff: 1e-9,
            memory_limit_bytes: None,
        }
    }
}

/// Integral caches of the direct Fock build: one map per worker over the
/// orbital pairs that one AO row touches, at 40 bytes per entry.
fn direct_fock_bytes(n: usize) -> Option<u64> {
    (n as u64)
        .checked_pow(3)?
        .checked_mul(40)?
        .checked_mul(rayon::current_num_threads() as u64)
}

#[derive(Clone, Debug)]
pub struct IonicVirtualOrbitals {
    pub parent_energy_hartree: f64,
    pub ion_energy_hartree: f64,
    pub ionization_hartree: f64,
    pub ion_multiplicity: u8,
    pub attachment_spin: &'static str,
    pub core_electrons: [usize; 2],
    pub parent_scf_cycles: usize,
    pub ion_scf_cycles: usize,
    pub parent_scf_residual: f64,
    pub ion_scf_residual: f64,
    pub original_ao_count: usize,
    /// Explicit doubly occupied frozen orbitals following the original AOs.
    /// Electrons represented by a scalar effective core potential are excluded.
    pub frozen_core_orbitals: usize,
    pub discarded_metric_directions: usize,
    pub basis: Vec<CoulombShell>,
    /// Negative energies describe bound states. Finite-basis positive roots are pseudostates.
    pub orbital_energies_hartree: Vec<f64>,
    /// Vertical attachment levels relative to the N-electron reference.
    pub excitation_energies_hartree: Vec<f64>,
    /// AO rows by orbital columns, using the reported spherical basis.
    pub coefficients: Matrix,
    pub orthonormality_error: f64,
    pub core_overlap_error: f64,
    pub projected_residual_hartree: f64,
}

impl IonicVirtualOrbitals {
    pub fn export_text(&self) -> String {
        let mut out = format!(
            "# Ionic virtual orbitals\n# {MODEL}\n# parent_Eh {:.15} ion_Eh {:.15} ionization_Eh {:.15}\n# spin {} ion_multiplicity {} core_alpha {} core_beta {} original_ao {} augmented_ao {} dropped_metric {}\n# converged true parent_scf_cycles {} ion_scf_cycles {} parent_scf_residual {:.12e} ion_scf_residual {:.12e}\n# orthonormality_error {:.12e} core_overlap_error {:.12e} projected_residual_Eh {:.12e}\n# root orbital_Eh excitation_Eh\n",
            self.parent_energy_hartree,
            self.ion_energy_hartree,
            self.ionization_hartree,
            self.attachment_spin,
            self.ion_multiplicity,
            self.core_electrons[0],
            self.core_electrons[1],
            self.original_ao_count,
            self.coefficients.nrows(),
            self.discarded_metric_directions,
            self.parent_scf_cycles,
            self.ion_scf_cycles,
            self.parent_scf_residual,
            self.ion_scf_residual,
            self.orthonormality_error,
            self.core_overlap_error,
            self.projected_residual_hartree
        );
        for (i, (orbital, excitation)) in self
            .orbital_energies_hartree
            .iter()
            .zip(&self.excitation_energies_hartree)
            .enumerate()
        {
            writeln!(&mut out, "{} {:.15} {:.15}", i + 1, orbital, excitation).unwrap();
        }
        out
    }
}

fn invalid(message: impl Into<String>) -> GxtbError {
    GxtbError::InvalidInput(format!("ionic virtual orbitals: {}", message.into()))
}

fn spin_counts(n: usize, multiplicity: u8) -> Result<[usize; 2]> {
    let spin = usize::from(
        multiplicity
            .checked_sub(1)
            .ok_or_else(|| invalid("multiplicity must be positive"))?,
    );
    if n < spin || !(n - spin).is_multiple_of(2) {
        return Err(invalid(format!(
            "multiplicity {multiplicity} is incompatible with {n} electrons"
        )));
    }
    Ok([(n + spin) / 2, (n - spin) / 2])
}

fn symmetric_eigen(a: &Matrix) -> Result<EigenDecomposition> {
    generalized_symmetric_eigen(a, &Matrix::identity(a.nrows()))
}

fn congruence(a: &Matrix, c: &Matrix) -> Result<Matrix> {
    let mut b = c.transpose().mul(&a.mul(c)?)?;
    b.symmetrize();
    Ok(b)
}

/// Spectral metric orthogonalization, following P.-O. Löwdin, J. Chem. Phys.
/// 18, 365 (1950), <https://doi.org/10.1063/1.1747632>. Occupied directions
/// are removed with the exact S-metric projector before numerical rank selection.
fn canonical_space(metric: &Matrix, cutoff: f64, maximum_rank: usize) -> Result<Matrix> {
    if metric.data().iter().any(|x| !x.is_finite()) {
        return Err(invalid("the AO overlap is non-finite for this basis"));
    }
    let eigen = symmetric_eigen(metric)?;
    let max = eigen.values.last().copied().unwrap_or_default();
    if max <= 0.0 {
        return Err(invalid("the projected AO metric has zero rank"));
    }
    let columns: Vec<_> = eigen
        .values
        .iter()
        .enumerate()
        .skip(metric.nrows() - maximum_rank)
        .filter(|(_, s)| **s > max.max(1.0) * cutoff.max(f64::EPSILON * metric.nrows() as f64))
        .collect();
    if columns.is_empty() {
        return Err(invalid(
            "no independent virtual directions remain in the projected metric",
        ));
    }
    let mut w = Matrix::zeros(metric.nrows(), columns.len());
    for (col, (k, s)) in columns.into_iter().enumerate() {
        for i in 0..w.nrows() {
            w[(i, col)] = eigen.vectors[(i, k)] / s.sqrt();
        }
    }
    Ok(w)
}

/// Recover the occupied spin subspace from the actual density, including a
/// broken-symmetry reference. Convert the SCF's regularized metric to physical
/// Gaussian normalization inside this subspace before evaluating J and K.
fn occupied(density: &Matrix, count: usize, scf_s: &Matrix, raw_s: &Matrix) -> Result<Matrix> {
    let n = density.nrows();
    let eigen = symmetric_eigen(density)?;
    if count > n {
        return Err(invalid(
            "the original AO space cannot hold the ionic spin population",
        ));
    }
    let mut b = Matrix::zeros(n, count);
    for col in 0..count {
        let k = n - count + col;
        if eigen.values[k] <= 0.0 {
            return Err(invalid("an occupied spin orbital has zero density weight"));
        }
        for i in 0..n {
            b[(i, col)] = eigen.vectors[(i, k)] * eigen.values[k].sqrt();
        }
    }
    let mut occupation_error = congruence(scf_s, &b)?;
    occupation_error.add_scaled_assign(&Matrix::identity(count), -1.0)?;
    let mut reconstruction = b.mul(&b.transpose())?;
    reconstruction.add_scaled_assign(density, -1.0)?;
    if occupation_error.max_abs() > 1e-6
        || reconstruction.max_abs() > 1e-6 * density.max_abs().max(1.0)
    {
        return Err(invalid(
            "the converged ionic spin density is not an integer-occupied determinant",
        ));
    }
    if count == 0 {
        return Ok(b);
    }
    let w = canonical_space(&congruence(raw_s, &b)?, 1e-12, count)?;
    if w.ncols() != count {
        return Err(invalid(
            "ionic occupied spin orbitals are linearly dependent in the physical metric",
        ));
    }
    b.mul(&w)
}

fn convergence(state: &GeneratedScfState, expected_electrons: usize) -> Result<(usize, f64)> {
    let (ok, cycles, history) = state.unrestricted_scf.as_ref().map_or(
        (state.scf.converged, state.scf.cycles, &state.scf.history),
        |s| (s.converged, s.cycles, &s.history),
    );
    if !ok || !state.scc_converged {
        return Err(invalid("both parent and ionic SCF and SCC must converge"));
    }
    let total_density = state
        .unrestricted_scf
        .as_ref()
        .map_or(&state.scf.density, |u| &u.density);
    let mut population = 0.0;
    for i in 0..state.ao_count {
        for j in 0..state.ao_count {
            population += state.overlap[(i, j)] * total_density[(j, i)];
        }
    }
    if !population.is_finite() || (population - expected_electrons as f64).abs() > 1e-6 {
        return Err(invalid(format!(
            "the selected g-xTB valence basis carries {population} electrons, expected {expected_electrons}"
        )));
    }
    Ok((
        cycles,
        history
            .last()
            .ok_or_else(|| invalid("SCF has no residual history"))?
            .residual_rms,
    ))
}

fn augment(
    shells: &mut Vec<CoulombShell>,
    original: usize,
    molecule: &Molecule,
    opt: &IonicVirtualOptions,
    required: impl Fn(usize) -> Option<u64>,
) -> Result<()> {
    if opt.max_l > 2
        || !(opt.ratio.is_finite()
            && opt.ratio > 1.0
            && opt.largest_exponent.is_finite()
            && opt.largest_exponent > 0.0
            && opt.metric_cutoff.is_finite()
            && opt.metric_cutoff > 0.0
            && opt.metric_cutoff < 1.0)
    {
        return Err(invalid(
            "require max_l in 0..=2, a positive finite exponent, finite ratio > 1 and 0 < metric_cutoff < 1",
        ));
    }
    let per_layer = (opt.max_l + 1).pow(2);
    let total = opt
        .shells
        .checked_mul(per_layer)
        .and_then(|n| n.checked_mul(molecule.len()))
        .and_then(|n| n.checked_add(original))
        .ok_or_else(|| invalid("the number of augmented AOs exceeds the integer range"))?;
    crate::memory::admit(
        &format!("a calculation with {total} augmented AOs"),
        required(total),
        opt.memory_limit_bytes,
    )?;
    let mut offset = original;
    for atom in molecule.atoms() {
        let mut exponent = opt.largest_exponent;
        for _ in 0..opt.shells {
            if exponent == 0.0
                || exponent < f64::MIN_POSITIVE.sqrt()
                || exponent > f64::MAX.sqrt().sqrt()
            {
                return Err(invalid(
                    "Gaussian exponent is outside the representable integral range",
                ));
            }
            for l in 0..=opt.max_l {
                shells.push(CoulombShell {
                    angular_momentum: l,
                    center: atom.position,
                    exponents: vec![exponent],
                    coefficients: vec![1.0],
                    ao_offset: offset,
                });
                offset += 2 * l + 1;
            }
            exponent /= opt.ratio;
        }
    }
    Ok(())
}

pub fn ionic_virtual_orbitals(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &IonicVirtualOptions,
) -> Result<IonicVirtualOrbitals> {
    Ok(calculate(calculator, molecule, scf, options, false)?.0)
}

/// Restores the core shells omitted by the standard g-xTB parameters.
fn frozen_core_shells(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
) -> Result<(Vec<CoulombShell>, usize)> {
    let view = calculator.parameters().gxtb();
    let mut ecp_electrons = 0;
    let mut shells = Vec::new();
    let mut atomic_cores = std::collections::BTreeMap::new();
    for atom in molecule.atoms() {
        let z = atom.atomic_number;
        let mut explicit = 0.0;
        for l in 0..view.qvszp_nshell(z)? {
            explicit += view.reference_occ(z, l)?;
        }
        let missing = f64::from(z) - explicit;
        let implicit = if z >= 11 { ecp::potential(z)?.ncore } else { 0 };
        if let std::collections::btree_map::Entry::Vacant(v) = atomic_cores.entry(z) {
            v.insert(match z {
                1 | 2 => Vec::new(),
                3..=10 => vec![core::atomic_core(z, -4, 6)?.0],
                _ => ecp::semicore(z),
            });
        }
        let atomic = &atomic_cores[&z];
        let count: usize = atomic.iter().map(|s| 2 * s.angular_momentum + 1).sum();
        if !missing.is_finite() || (missing - (implicit + 2 * count) as f64).abs() > 1e-8 {
            return Err(invalid(format!("Z={z} valence reference requires {missing} core electrons, ECP plus frozen shells supply {}", implicit + 2 * count)));
        }
        for shell in atomic {
            let mut shell = shell.clone();
            shell.center = atom.position;
            shells.push(shell);
        }
        ecp_electrons += implicit;
    }
    Ok((shells, ecp_electrons))
}

fn calculate(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &IonicVirtualOptions,
    with_parent: bool,
) -> Result<(IonicVirtualOrbitals, Option<parent::Reference>)> {
    let (orbitals, parent, _) =
        calculate_attachment(calculator, molecule, scf, options, with_parent, false)?;
    Ok((orbitals, parent))
}

struct AttachmentReference {
    parent: GeneratedScfState,
    ion: GeneratedScfState,
    ion_molecule: Molecule,
    parent_gradient: Option<Vec<[f64; 3]>>,
    ion_gradient: Option<Vec<[f64; 3]>>,
    occupied: [Matrix; 2],
    spin: usize,
    fock: Matrix,
    integrals: gaussians::Integrals,
}

fn calculate_attachment(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &IonicVirtualOptions,
    with_parent: bool,
    retain_reference: bool,
) -> Result<(
    IonicVirtualOrbitals,
    Option<parent::Reference>,
    Option<AttachmentReference>,
)> {
    if molecule.cell().is_some()
        || scf.kpoint_grid.is_some()
        || scf.electric_field.is_some()
        || calculator.options().electric_field.is_some()
        || scf.magnetic_field.is_some()
        || scf.solvation.is_some()
    {
        return Err(invalid(
            "the Coulomb attachment operator requires an isolated field-free gas-phase molecule",
        ));
    }
    if scf.nn_shifts.is_some() {
        return Err(invalid(
            "geometry-specific NN shifts must be rebuilt separately for the two charge states",
        ));
    }
    if scf.resolved_electronic_kt() != 0.0 || scf.scf.dc.is_some() {
        return Err(invalid(
            "use zero electronic temperature and a global molecular SCF determinant",
        ));
    }
    let (core_shells, ecp_electrons) = frozen_core_shells(calculator, molecule)?;
    let frozen_count: usize = core_shells.iter().map(|s| 2 * s.angular_momentum + 1).sum();
    let nuclear_charge = molecule
        .atoms()
        .iter()
        .map(|a| i64::from(a.atomic_number))
        .sum::<i64>()
        - ecp_electrons as i64;
    let n = usize::try_from(nuclear_charge - i64::from(molecule.total_charge()))
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| invalid("the parent must have at least one electron"))?;
    let parent_mult = molecule.spin_multiplicity();
    let ion_mult =
        options
            .ion_multiplicity
            .unwrap_or(if parent_mult == 1 { 2 } else { parent_mult - 1 });
    if n <= 2 * frozen_count {
        return Err(invalid(
            "the parent must have a removable valence electron outside the frozen core",
        ));
    }
    let initial = spin_counts(n, parent_mult)?;
    let counts = spin_counts(n - 1, ion_mult)?;
    let spin = match (
        initial[0].checked_sub(counts[0]),
        initial[1].checked_sub(counts[1]),
    ) {
        (Some(1), Some(0)) => 0,
        (Some(0), Some(1)) => 1,
        _ => {
            return Err(invalid(
                "parent and ion must differ by one alpha or beta electron",
            ));
        }
    };
    let ion = Molecule::with_charge_and_multiplicity(
        molecule.atoms().to_vec(),
        molecule
            .total_charge()
            .checked_add(1)
            .ok_or_else(|| invalid("ionic charge overflow"))?,
        ion_mult,
    )?;
    let (parent_result, parent) =
        calculator.calculate_with_generated_state(molecule, scf.clone())?;

    let (parent_cycles, parent_residual) = convergence(&parent, n - 2 * frozen_count)?;
    let (ion_result, ion_state) = calculator.calculate_with_generated_state(&ion, scf.clone())?;
    let (ion_cycles, ion_residual) = convergence(&ion_state, n - 1 - 2 * frozen_count)?;
    let mut basis = coulomb_basis_from_potential(&ion_state.scc_potential)?;
    let original = ion_state.ao_count;
    let original_shells = basis.len();
    if counts.iter().any(|&c| c < frozen_count)
        || initial
            .iter()
            .any(|&c| c < frozen_count || c - frozen_count > parent.ao_count)
    {
        return Err(invalid(
            "the requested spin state cannot fit the frozen core and the original valence space",
        ));
    }
    let mut offset = original;
    for mut shell in core_shells {
        shell.ao_offset = offset;
        offset += 2*shell.angular_momentum+1;
        basis.push(shell);
    }
    let core_shells_end = basis.len();
    let reference_size = original + frozen_count;
    augment(&mut basis, reference_size, &ion, options, direct_fock_bytes)?;
    let integrals = gaussians::Integrals::build(&ion, &basis, n > 1)?;
    let s = &integrals.overlap;
    let mut s0 = Matrix::zeros(original, original);
    for i in 0..original {
        for j in 0..original {
            s0[(i, j)] = s[(i, j)];
        }
    }
    let half = ion_state.scf.density.scaled(0.5);
    let densities = ion_state
        .unrestricted_scf
        .as_ref()
        .map_or([&half, &half], |u| [&u.alpha_density, &u.beta_density]);
    let mut ref_s = Matrix::zeros(reference_size, reference_size);
    for i in 0..reference_size {
        for j in 0..reference_size {
            ref_s[(i, j)] = s[(i, j)];
        }
    }
    let mut frozen = Matrix::zeros(reference_size, frozen_count);
    for j in 0..frozen_count {
        frozen[(original + j, j)] = 1.0;
    }
    if frozen_count > 0 {
        let w = canonical_space(&congruence(&ref_s, &frozen)?, 1e-12, frozen_count)?;
        if w.ncols() != frozen_count {
            return Err(invalid("atomic frozen cores are linearly dependent"));
        }
        frozen = frozen.mul(&w)?;
    }
    let spin_space = |spin: usize| {
        let valence = occupied(
            densities[spin],
            counts[spin] - frozen_count,
            &ion_state.overlap,
            &s0,
        )?;
        core::complete_occupied(&valence, &ref_s, &frozen)
    };
    let occupied_alpha = spin_space(0)?;
    let occupied_beta = spin_space(1)?;
    let spaces = [&occupied_alpha, &occupied_beta];
    let density = |c: &Matrix| c.mul(&c.transpose());
    let mut total_density = density(spaces[0])?;
    total_density.add_scaled_assign(&density(spaces[1])?, 1.0)?;
    let f = integrals.fock(&total_density, &density(spaces[spin])?)?;
    if f.data().iter().any(|x| !x.is_finite()) {
        return Err(invalid(
            "non-finite ionic Fock integrals for the requested basis",
        ));
    }
    let mut occ = Matrix::zeros(s.nrows(), counts[spin]);
    for i in 0..reference_size {
        for j in 0..occ.ncols() {
            occ[(i, j)] = spaces[spin][(i, j)];
        }
    }
    let mut q = Matrix::identity(s.nrows());
    q.add_scaled_assign(&occ.mul(&occ.transpose().mul(s)?)?, -1.0)?;
    let w = q.mul(&canonical_space(
        &congruence(s, &q)?,
        options.metric_cutoff,
        s.nrows() - counts[spin],
    )?)?;
    let hf = congruence(&f, &w)?;
    let roots = symmetric_eigen(&hf)?;
    let c = w.mul(&roots.vectors)?;
    let core_overlap_error = occ.transpose().mul(&s.mul(&c)?)?.max_abs();
    let mut metric_error = congruence(s, &c)?;
    metric_error.add_scaled_assign(&Matrix::identity(c.ncols()), -1.0)?;
    let mut residual = hf.mul(&roots.vectors)?;
    for i in 0..residual.nrows() {
        for j in 0..residual.ncols() {
            residual[(i, j)] -= roots.values[j] * roots.vectors[(i, j)];
        }
    }
    let parent_energy = parent_result.energy.total();
    let ion_energy = ion_result.energy.total();
    let ionization = ion_energy - parent_energy;
    let retained_occupied = retain_reference.then(|| [occupied_alpha.clone(), occupied_beta.clone()]);
    let reference = if with_parent {
        let mut parent_basis = coulomb_basis_from_potential(&parent.scc_potential)?;
        parent_basis.extend_from_slice(&basis[original_shells..core_shells_end]);
        Some(parent::Reference::new(
            &parent,
            parent_basis,
            initial,
            &frozen,
            [occupied_alpha, occupied_beta],
            spin,
        )?)
    } else {
        None
    };
    let orbitals = IonicVirtualOrbitals {
            parent_energy_hartree: parent_energy,
            ion_energy_hartree: ion_energy,
            ionization_hartree: ionization,
            ion_multiplicity: ion_mult,
            attachment_spin: ["alpha", "beta"][spin],
            core_electrons: counts.map(|n| n + ecp_electrons / 2),
            parent_scf_cycles: parent_cycles,
            ion_scf_cycles: ion_cycles,
            parent_scf_residual: parent_residual,
            ion_scf_residual: ion_residual,
            original_ao_count: original,
            frozen_core_orbitals: frozen_count,
            discarded_metric_directions: s.nrows() - counts[spin] - c.ncols(),
            basis,
            excitation_energies_hartree: roots.values.iter().map(|e| e + ionization).collect(),
            orbital_energies_hartree: roots.values,
            coefficients: c,
            orthonormality_error: metric_error.max_abs(),
            core_overlap_error,
            projected_residual_hartree: residual.max_abs(),
    };
    let retained = retained_occupied.map(|occupied| AttachmentReference {
        parent,
        ion: ion_state,
        ion_molecule: ion,
        parent_gradient: parent_result.cartesian_gradient().map(<[_]>::to_vec),
        ion_gradient: ion_result.cartesian_gradient().map(<[_]>::to_vec),
        occupied,
        spin,
        fock: f,
        integrals,
    });
    Ok((orbitals, reference, retained))
}
