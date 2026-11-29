// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Neutral determinant to relaxed-ion determinant transitions. By determinant
//! multilinearity the coefficient of t in det(S + t D) is the sum of
//! determinants with one column of S replaced by the corresponding column of D.
//! This is the one-body nonorthogonal Slater--Condon rule, including zero
//! overlaps (Burton, JCP 154, 144109, <https://doi.org/10.1063/5.0045442>).
//! The single-ion channel, delta-SCF energy zero and the projected attachment
//! Hamiltonian used here are project approximations.

use super::{
    IonicVirtualOptions, IonicVirtualOrbitals, canonical_space, congruence, core, gaussians,
    invalid, occupied, symmetric_eigen,
};
use crate::{
    GxtbCalculator, Molecule, Result,
    formula::CoulombShell,
    integrals::{GeneratedScfOptions, GeneratedScfState},
    matrix::Matrix,
};
use std::fmt::Write;

pub(super) struct Reference {
    pub(super) basis: Vec<CoulombShell>,
    pub(super) parent: [Matrix; 2],
    pub(super) ion: [Matrix; 2],
    pub(super) active_spin: usize,
}

impl Reference {
    pub fn new(
        state: &GeneratedScfState,
        basis: Vec<CoulombShell>,
        counts: [usize; 2],
        core: &Matrix,
        ion: [Matrix; 2],
        active_spin: usize,
    ) -> Result<Self> {
        let [s, ..] = gaussians::cross_moments(&basis, &basis, basis[0].center)?;
        let n = state.ao_count;
        let mut val_s = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                val_s[(i, j)] = s[(i, j)];
            }
        }
        let half = state.scf.density.scaled(0.5);
        let density = state
            .unrestricted_scf
            .as_ref()
            .map_or([&half, &half], |u| [&u.alpha_density, &u.beta_density]);
        let channel = |k: usize| {
            let val = occupied(density[k], counts[k] - core.ncols(), &state.overlap, &val_s)?;
            core::complete_occupied(&val, &s, core)
        };
        Ok(Self {
            parent: [channel(0)?, channel(1)?],
            basis,
            ion,
            active_spin,
        })
    }
}

#[derive(Debug)]
pub struct ParentExcitations {
    pub spin: &'static str,
    pub ionization_hartree: f64,
    /// Constrained attachment energies measured from the ionic threshold.
    pub orbital_energies_hartree: Vec<f64>,
    /// Vertical transition energies from the actual neutral parent, in hartree.
    pub energies_hartree: Vec<f64>,
    /// Per-state electronic transition dipoles in e bohr, x/y/z columns.
    pub dipoles: Matrix,
    pub oscillator_strengths: Vec<f64>,
    pub parent_overlap_error: f64,
    pub max_scf_residual: f64,
}

/// An excitation spectrum with the normalized final determinant states
/// retained for overlap-based tracking across geometries or basis sizes.
#[derive(Debug)]
pub struct ParentExcitationStates {
    pub spectrum: ParentExcitations,
    basis: Vec<CoulombShell>,
    occupied: [Matrix; 2],
    active_spin: usize,
    attachment_coefficients: Matrix,
}

impl ParentExcitationStates {
    /// Whole-determinant overlaps. Row and column indices select the final
    /// states of the two calculations. Orbital phase choices can change
    /// signs, so use their absolute values to follow an isolated state.
    pub fn cross_final_state_overlaps(&self, other: &Self) -> Result<Matrix> {
        let mut overlaps = Matrix::zeros(
            self.attachment_coefficients.ncols(),
            other.attachment_coefficients.ncols(),
        );
        for spin in 0..2 {
            let left_count = self.occupied[spin].ncols() + usize::from(self.active_spin == spin);
            let right_count = other.occupied[spin].ncols() + usize::from(other.active_spin == spin);
            if left_count != right_count {
                return Ok(overlaps);
            }
        }
        if self.active_spin != other.active_spin {
            return Err(invalid("tracking requires the same attached-electron spin"));
        }
        let [metric, ..] =
            gaussians::cross_moments(&self.basis, &other.basis, self.basis[0].center)?;
        let spin = self.active_spin;
        let sibling = 1 - spin;
        let spectator = determinant(
            &self.occupied[sibling]
                .transpose()
                .mul(&metric.mul(&other.occupied[sibling])?)?,
        );
        let left = &self.occupied[spin];
        let right = &other.occupied[spin];
        let vv = self
            .attachment_coefficients
            .transpose()
            .mul(&metric.mul(&other.attachment_coefficients)?)?;
        let lo = self
            .attachment_coefficients
            .transpose()
            .mul(&metric.mul(right)?)?;
        let or = left
            .transpose()
            .mul(&metric.mul(&other.attachment_coefficients)?)?;
        let oo = left.transpose().mul(&metric.mul(right)?)?;
        let n = oo.nrows();
        let mut determinant_overlap = Matrix::zeros(n + 1, n + 1);
        for i in 0..n {
            for j in 0..n {
                determinant_overlap[(i, j)] = oo[(i, j)];
            }
        }
        for i in 0..overlaps.nrows() {
            for j in 0..n {
                determinant_overlap[(n, j)] = lo[(i, j)];
            }
            for a in 0..overlaps.ncols() {
                for j in 0..n {
                    determinant_overlap[(j, n)] = or[(j, a)];
                }
                determinant_overlap[(n, n)] = vv[(i, a)];
                overlaps[(i, a)] = spectator * determinant(&determinant_overlap);
            }
        }
        Ok(overlaps)
    }
}

impl ParentExcitations {
    pub fn export_text(&self) -> String {
        let mut out = format!(
            "# Parent to ionic-core attachment excitations, spin {}\n# delta_SCF_Eh {:.15} max_parent_overlap {:.4e}\n# root orbital_Eh excitation_Eh mu_x_ea0 mu_y_ea0 mu_z_ea0 f\n",
            self.spin, self.ionization_hartree, self.parent_overlap_error
        );
        for (i, &energy) in self.energies_hartree.iter().enumerate() {
            writeln!(
                &mut out,
                "{} {:.15} {:.15} {:.15} {:.15} {:.15} {:.15}",
                i + 1,
                self.orbital_energies_hartree[i],
                energy,
                self.dipoles[(i, 0)],
                self.dipoles[(i, 1)],
                self.dipoles[(i, 2)],
                self.oscillator_strengths[i]
            )
            .unwrap();
        }
        out
    }
}

pub(super) fn determinant(a: &Matrix) -> f64 {
    let n = a.nrows();
    let mut m = a.clone();
    let mut product = 1.0;
    for i in 0..n {
        let mut pivot = i;
        for j in i + 1..n {
            if m[(j, i)].abs() > m[(pivot, i)].abs() {
                pivot = j;
            }
        }
        let diagonal = m[(pivot, i)];
        if diagonal == 0.0 {
            return 0.0;
        }
        if pivot != i {
            for j in i..n {
                let t = m[(i, j)];
                m[(i, j)] = m[(pivot, j)];
                m[(pivot, j)] = t;
            }
            product = -product;
        }
        product *= diagonal;
        for k in i + 1..n {
            let ratio = m[(k, i)] / diagonal;
            for j in i + 1..n {
                let v = ratio * m[(i, j)];
                m[(k, j)] -= v;
            }
        }
    }
    product
}

/// Direct cofactor contraction by column substitution remains valid for both
/// singular overlaps and opposite determinant phases. det(empty) is one.
fn determinant_moments(moment: &[Matrix; 4]) -> [f64; 4] {
    let s = &moment[0];
    let mut values = [0.; 4];
    values[0] = determinant(s);
    for d in 1..4 {
        let mut column = s.clone();
        for j in 0..s.ncols() {
            for i in 0..s.nrows() {
                column[(i, j)] = moment[d][(i, j)];
            }
            values[d] += determinant(&column);
            for i in 0..s.nrows() {
                column[(i, j)] = s[(i, j)];
            }
        }
    }
    values
}

pub(super) fn moments(
    orbitals: &IonicVirtualOrbitals,
    reference: &Reference,
) -> Result<(Matrix, Matrix)> {
    let ao =
        gaussians::cross_moments(&reference.basis, &orbitals.basis, reference.basis[0].center)?;
    let active = reference.active_spin;
    let other = 1 - active;
    let project = |spin: usize, a: &Matrix| -> Result<Matrix> {
        let ion = &reference.ion[spin];
        let mut c = Matrix::zeros(a.ncols(), ion.ncols());
        for i in 0..ion.nrows() {
            for j in 0..ion.ncols() {
                c[(i, j)] = ion[(i, j)];
            }
        }
        reference.parent[spin].transpose().mul(&a.mul(&c)?)
    };
    let [s, x, y, z] = &ao;
    let spectator = determinant_moments(&[
        project(other, s)?,
        project(other, x)?,
        project(other, y)?,
        project(other, z)?,
    ]);
    let p = [
        project(active, s)?,
        project(active, x)?,
        project(active, y)?,
        project(active, z)?,
    ];
    let active_bra = reference.parent[active].transpose();
    let attach = |a: &Matrix| active_bra.mul(&a.mul(&orbitals.coefficients)?);
    let a = [attach(s)?, attach(x)?, attach(y)?, attach(z)?];
    let n = p[0].nrows();
    let nroot = orbitals.coefficients.ncols();
    let mut squared: [Matrix; 4] = std::array::from_fn(|d| {
        let mut m = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n - 1 {
                m[(i, j)] = p[d][(i, j)];
            }
        }
        m
    });
    let mut overlaps = Matrix::zeros(nroot, 1);
    let mut dipoles = Matrix::zeros(nroot, 3);
    for root in 0..nroot {
        for d in 0..4 {
            for i in 0..n {
                squared[d][(i, n - 1)] = a[d][(i, root)];
            }
        }
        let state = determinant_moments(&squared);
        overlaps[(root, 0)] = spectator[0] * state[0];
        for d in 0..3 {
            dipoles[(root, d)] = spectator[0] * state[d + 1] + spectator[d + 1] * state[0];
        }
    }
    Ok((overlaps, dipoles))
}

/// Orthogonality to the actual parent is one linear constraint on the
/// attached orbital because the ionic spectator determinant is common to all
/// final states. Diagonalize the frozen ionic Hamiltonian within that
/// constrained subspace so final states stay mutually orthonormal. The
/// restricted variational principle is described in "Orthogonality constrained
/// excited states", <https://doi.org/10.1016/S0009-2614(00)00714-4>.
pub fn ionic_parent_excitations(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &IonicVirtualOptions,
    n_states: usize,
) -> Result<ParentExcitations> {
    Ok(solve_parent(calculator, molecule, scf, options, n_states, false)?.0)
}

/// Evaluate the parent spectrum and retain its final determinants for
/// overlap-based state tracking.
pub fn ionic_parent_excitation_states(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &IonicVirtualOptions,
    n_states: usize,
) -> Result<ParentExcitationStates> {
    let (spectrum, tracker) = solve_parent(calculator, molecule, scf, options, n_states, true)?;
    let (basis, occupied, active_spin, attachment_coefficients) =
        tracker.expect("state tracking requested");
    Ok(ParentExcitationStates {
        spectrum,
        basis,
        occupied,
        active_spin,
        attachment_coefficients,
    })
}

type TrackedStates = (Vec<CoulombShell>, [Matrix; 2], usize, Matrix);

pub(super) fn constrained_rotation(
    orbitals: &IonicVirtualOrbitals,
    overlaps: &Matrix,
) -> Result<(Vec<f64>, Matrix)> {
    let n = overlaps.nrows();
    let norm = overlaps.data().iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut w = Matrix::identity(n);
    if norm > 32.0 * f64::EPSILON * n as f64 {
        if n == 1 {
            return Err(invalid(
                "no parent-orthogonal final state in the selected basis",
            ));
        }
        let v = overlaps.scaled(1.0 / norm);
        w.add_scaled_assign(&v.mul(&v.transpose())?, -1.0)?;
        w = canonical_space(&w, 1e-12, n - 1)?;
    }
    let mut diagonal = Matrix::zeros(n, n);
    for (i, e) in orbitals.orbital_energies_hartree.iter().enumerate() {
        diagonal[(i, i)] = *e;
    }
    let roots = symmetric_eigen(&congruence(&diagonal, &w)?)?;
    let rotation = w.mul(&roots.vectors)?;
    Ok((roots.values, rotation))
}

fn solve_parent(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &IonicVirtualOptions,
    n_states: usize,
    track: bool,
) -> Result<(ParentExcitations, Option<TrackedStates>)> {
    if n_states == 0 {
        return Err(invalid("a positive excitation count is required"));
    }
    let (orbitals, reference) = super::calculate(calculator, molecule, scf, options, true)?;
    let reference = reference.expect("parent reference requested");
    let (s, d) = moments(&orbitals, &reference)?;
    let (values, rotation) = constrained_rotation(&orbitals, &s)?;
    let final_d = rotation.transpose().mul(&d)?;
    let max_overlap = rotation.transpose().mul(&s)?.max_abs();
    let tol = (16.0 * orbitals.projected_residual_hartree)
        .max(128.0 * f64::EPSILON * values.iter().copied().map(f64::abs).fold(1.0, f64::max));
    // A negative gap indicates that this frozen channel is below the assumed
    // parent ground reference. Taking its absolute value would invent absorption.
    if values[0] + orbitals.ionization_hartree <= 0.0 {
        return Err(invalid(format!(
            "parent is unstable against this attachment channel: lowest constrained gap {:.12e} Eh",
            values[0] + orbitals.ionization_hartree
        )));
    }
    let highest = values[n_states.min(values.len()) - 1];
    let end = values.partition_point(|e| *e - highest <= tol);
    let mut dipoles = Matrix::zeros(end, 3);
    let mut oscillator_strengths = Vec::with_capacity(end);
    let mut energies = Vec::with_capacity(end);
    for i in 0..end {
        let energy = values[i] + orbitals.ionization_hartree;
        for d in 0..3 {
            dipoles[(i, d)] = final_d[(i, d)];
        }
        let f = (2.0 / 3.0) * energy * (0..3).map(|d| dipoles[(i, d)].powi(2)).sum::<f64>();
        oscillator_strengths.push(f);
        energies.push(energy);
    }
    let spectrum = ParentExcitations {
        spin: orbitals.attachment_spin,
        orbital_energies_hartree: values[..end].to_vec(),
        energies_hartree: energies,
        ionization_hartree: orbitals.ionization_hartree,
        dipoles,
        oscillator_strengths,
        parent_overlap_error: max_overlap,
        max_scf_residual: orbitals.parent_scf_residual.max(orbitals.ion_scf_residual),
    };
    let tracking = if track {
        let mut selected = Matrix::zeros(rotation.nrows(), end);
        for i in 0..selected.nrows() {
            for j in 0..end {
                selected[(i, j)] = rotation[(i, j)];
            }
        }
        let coefficients = orbitals.coefficients.mul(&selected)?;
        let occupied = reference.ion.map(|spin| {
            let mut full = Matrix::zeros(coefficients.nrows(), spin.ncols());
            for i in 0..spin.nrows() {
                for j in 0..spin.ncols() {
                    full[(i, j)] = spin[(i, j)];
                }
            }
            full
        });
        Some((
            orbitals.basis,
            occupied,
            reference.active_spin,
            coefficients,
        ))
    } else {
        None
    };
    Ok((spectrum, tracking))
}
