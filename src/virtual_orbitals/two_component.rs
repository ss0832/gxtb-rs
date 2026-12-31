// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Two-component attachment spectrum of a molecule with semilocal spin–orbit
//! effective cores. A closed-shell frozen ion and one active electron give the
//! one-electron Hamiltonian
//!
//! ```text
//! H = F ⊗ 1 − (i/2) Σ_k B^k ⊗ σ_k
//! ```
//!
//! in the Pauli-projected attachment space of the scalar calculation. `F` is
//! the spin-free frozen ionic Fock operator (identical for both spins of a
//! closed-shell ion), and `B^k` are the real antisymmetric radial–angular
//! matrices of every Fr, Ra and Lr spin–orbit potential at its own nucleus
//! (`ecp::spin_orbit_matrices`). The operator is time-reversal symmetric, so
//! every level is an even (Kramers) multiplet.
//!
//! The semilocal operator form Σ_l U_l P_l ℓ·s P_l follows Pitzer and Winter,
//! J. Phys. Chem. 92, 3061 (1988), <https://doi.org/10.1021/j100322a011>;
//! the Fr, Ra and Lr potentials are those referenced in `spin_orbit.rs`.
//! Applying them to a frozen g-xTB molecular ion is a project model
//! assumption, as for the atomic calculation.

use super::{IonicVirtualOptions, ecp, gaussians, invalid, ionic_virtual_orbitals};
use crate::matrix::Matrix;
use crate::periodic::complex::generalized_hermitian_eigen;
use crate::{GeneratedScfOptions, GxtbCalculator, Molecule, Result};
use faer::{Mat, c64};
use std::fmt::Write;

/// One Kramers-degenerate (or symmetry-degenerate) two-component level.
#[derive(Clone, Debug)]
pub struct TwoComponentLevel {
    pub energy_hartree: f64,
    /// Number of spinors in the level (always even).
    pub degeneracy: usize,
    /// Zero-based scalar attachment root with the largest averaged weight.
    pub dominant_scalar_root: usize,
    /// Its weight, averaged over the spinors of the level (0 to 1).
    pub dominant_scalar_weight: f64,
}

/// Absorption from the lowest bound level into one complete final level.
#[derive(Clone, Debug)]
pub struct TwoComponentLine {
    /// Index into `TwoComponentExcitations::levels`.
    pub final_level: usize,
    pub excitation_energy_hartree: f64,
    pub oscillator_strength: f64,
    /// Cartesian line-strength tensor summed over final spinors and averaged
    /// over the initial spinors, in (e bohr)^2.
    pub line_strength_e2_bohr2: [[f64; 3]; 3],
}

#[derive(Clone, Debug)]
pub struct TwoComponentExcitations {
    /// Vertical g-xTB ionization threshold of the parent, E(N−1) − E(N).
    pub ionization_hartree: f64,
    /// Spin-free attachment eigenvalues of the same projected space.
    pub scalar_orbital_energies_hartree: Vec<f64>,
    /// Two-component levels in increasing energy. Level 0 is the initial state.
    pub levels: Vec<TwoComponentLevel>,
    pub lines: Vec<TwoComponentLine>,
    /// Zero-based atoms whose spin–orbit potential enters the Hamiltonian.
    pub spin_orbit_atoms: Vec<usize>,
    /// Largest energy spread inside a grouped level, in hartree.
    pub max_level_spread_hartree: f64,
    /// Largest |Hu − εu| of the two-component eigenvectors, in hartree.
    pub max_eigen_residual_hartree: f64,
    pub max_scf_residual: f64,
    pub discarded_metric_directions: usize,
}

impl TwoComponentExcitations {
    pub fn export_text(&self) -> String {
        let mut out = format!(
            "# Two-component frozen ionic-core attachment levels (semilocal spin-orbit ECP)\n# ionization_Eh {:.15}\n# level degeneracy orbital_Eh scalar_root scalar_weight\n",
            self.ionization_hartree
        );
        for (i, level) in self.levels.iter().enumerate() {
            writeln!(
                &mut out,
                "{} {} {:.15} {} {:.6}",
                i,
                level.degeneracy,
                level.energy_hartree,
                level.dominant_scalar_root,
                level.dominant_scalar_weight
            )
            .unwrap();
        }
        writeln!(&mut out, "# final_level excitation_Eh f Sxx Syy Szz (e2 a0^2)").unwrap();
        for line in &self.lines {
            let s = &line.line_strength_e2_bohr2;
            writeln!(
                &mut out,
                "{} {:.15} {:.15} {:.15} {:.15} {:.15}",
                line.final_level,
                line.excitation_energy_hartree,
                line.oscillator_strength,
                s[0][0],
                s[1][1],
                s[2][2]
            )
            .unwrap();
        }
        out
    }
}

/// Group sorted eigenvalues whose consecutive differences stay below `tol`.
fn groups(values: &[f64], tol: f64) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    for i in 1..=values.len() {
        if i == values.len() || values[i] - values[i - 1] > tol {
            out.push(start..i);
            start = i;
        }
    }
    out
}

/// The two-component Hamiltonian in the orthonormal scalar eigenbasis,
/// spin-major: rows `σ·r + i` for spin σ ∈ {α, β} and scalar root i.
pub(crate) fn hamiltonian(energies: &[f64], b: &[Matrix; 3], scale: f64) -> Mat<c64> {
    let r = energies.len();
    let mut h = Mat::<c64>::zeros(2 * r, 2 * r);
    for i in 0..r {
        h[(i, i)] = c64::new(energies[i], 0.0);
        h[(r + i, r + i)] = c64::new(energies[i], 0.0);
    }
    // −(i/2) Σ_k B^k ⊗ σ_k with σ_x = [[0,1],[1,0]], σ_y = [[0,−i],[i,0]],
    // σ_z = diag(1,−1).
    let half = 0.5 * scale;
    for i in 0..r {
        for j in 0..r {
            let (bx, by, bz) = (b[0][(i, j)], b[1][(i, j)], b[2][(i, j)]);
            h[(i, j)] += c64::new(0.0, -half * bz);
            h[(r + i, r + j)] += c64::new(0.0, half * bz);
            // αβ: −(i/2)(B^x − i B^y) = −(1/2) B^y − (i/2) B^x.
            h[(i, r + j)] += c64::new(-half * by, -half * bx);
            // βα: −(i/2)(B^x + i B^y) = (1/2) B^y − (i/2) B^x.
            h[(r + i, j)] += c64::new(half * by, -half * bx);
        }
    }
    h
}

/// Frozen ionic-core attachment spectrum with semilocal spin–orbit coupling
/// for molecules containing Fr, Ra or Lr. The parent must be a doublet whose
/// ion is a closed-shell singlet, so the frozen operator is spin-free and the
/// single active electron carries the whole spin–orbit interaction.
/// `n_levels` selects the number of complete final levels above the lowest
/// bound level.
pub fn ionic_two_component_excitations(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &IonicVirtualOptions,
    n_levels: usize,
) -> Result<TwoComponentExcitations> {
    two_component_with_scale(calculator, molecule, scf, options, n_levels, 1.0)
}

/// As [`ionic_two_component_excitations`] with the spin–orbit operator
/// multiplied by `scale`. Zero gives the Kramers-doubled scalar spectrum.
pub(crate) fn two_component_with_scale(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &IonicVirtualOptions,
    n_levels: usize,
    scale: f64,
) -> Result<TwoComponentExcitations> {
    if n_levels == 0 || !scale.is_finite() {
        return Err(invalid(
            "two-component absorption requires a positive level count and a finite scale",
        ));
    }
    if molecule.spin_multiplicity() != 2 || options.ion_multiplicity.is_some_and(|m| m != 1) {
        return Err(invalid(
            "two-component attachment requires a doublet parent and a closed-shell singlet ion",
        ));
    }
    let spin_orbit_atoms: Vec<usize> = molecule
        .atoms()
        .iter()
        .enumerate()
        .filter(|(_, a)| ecp::has_spin_orbit(a.atomic_number))
        .map(|(i, _)| i)
        .collect();
    if spin_orbit_atoms.is_empty() {
        return Err(invalid(
            "the tabulated two-component ECPs cover Fr, Ra and Lr; the molecule contains none",
        ));
    }
    let orbitals = ionic_virtual_orbitals(calculator, molecule, scf, options)?;
    let c = &orbitals.coefficients;
    let r = c.ncols();
    let mut b: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(r, r));
    for &atom in &spin_orbit_atoms {
        let a = &molecule.atoms()[atom];
        let ao = ecp::spin_orbit_matrices(a.atomic_number, a.position, &orbitals.basis)?;
        for k in 0..3 {
            let projected = c.transpose().mul(&ao[k].mul(c)?)?;
            b[k].add_assign(&projected)?;
        }
    }
    // Exact antisymmetry in the projected space.
    for m in &mut b {
        for i in 0..r {
            for j in 0..i {
                let v = 0.5 * (m[(i, j)] - m[(j, i)]);
                m[(i, j)] = v;
                m[(j, i)] = -v;
            }
            m[(i, i)] = 0.0;
        }
    }
    let energies = &orbitals.orbital_energies_hartree;
    let h = hamiltonian(energies, &b, scale);
    let eig = generalized_hermitian_eigen(&h, &Mat::<c64>::identity(2 * r, 2 * r))?;
    let values = eig.values;
    let u = eig.vectors;
    let hu = &h * &u;
    let mut residual = 0f64;
    for a in 0..2 * r {
        for i in 0..2 * r {
            residual = residual.max((hu[(i, a)] - u[(i, a)] * values[a]).norm());
        }
    }
    let magnitude = values.iter().map(|v| v.abs()).fold(1.0, f64::max);
    let tol = (1e-8f64).max(64.0 * residual).max(256.0 * f64::EPSILON * magnitude);
    let ranges = groups(&values, tol);
    let mut levels = Vec::with_capacity(ranges.len());
    let mut spread = 0f64;
    for range in &ranges {
        let g = range.len();
        if !g.is_multiple_of(2) {
            return Err(invalid(
                "a two-component level has odd degeneracy; the Kramers pairs are not resolved",
            ));
        }
        spread = spread.max(values[range.end - 1] - values[range.start]);
        let energy = range.clone().map(|a| values[a]).sum::<f64>() / g as f64;
        let mut weights = vec![0.0; r];
        for a in range.clone() {
            for (i, w) in weights.iter_mut().enumerate() {
                *w += (u[(i, a)].norm_sqr() + u[(r + i, a)].norm_sqr()) / g as f64;
            }
        }
        let (root, weight) = weights
            .iter()
            .copied()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(&y.1))
            .unwrap_or((0, 0.0));
        levels.push(TwoComponentLevel {
            energy_hartree: energy,
            degeneracy: g,
            dominant_scalar_root: root,
            dominant_scalar_weight: weight,
        });
    }
    let initial = &ranges[0];
    if levels[0].energy_hartree >= 0.0 || ranges.len() < 2 {
        return Err(invalid(
            "two-component absorption requires a bound initial level with a distinct final level",
        ));
    }
    let origin = orbitals.basis[0].center;
    let [_, x, y, z] = gaussians::cross_moments(&orbitals.basis, &orbitals.basis, origin)?;
    let dipole = [x, y, z].map(|d| c.transpose().mul(&d.mul(c).unwrap()).unwrap());
    // μ_ab = Σ_σ u_aσ† D u_bσ with the real projected dipole D.
    let moment = |axis: usize, a: usize, f: usize| -> c64 {
        let d = &dipole[axis];
        let mut sum = c64::new(0.0, 0.0);
        for sigma in 0..2 {
            for i in 0..r {
                let left = u[(sigma * r + i, a)].conj();
                if left.norm() == 0.0 {
                    continue;
                }
                let mut ket = c64::new(0.0, 0.0);
                for j in 0..r {
                    ket += u[(sigma * r + j, f)] * d[(i, j)];
                }
                sum += left * ket;
            }
        }
        sum
    };
    let gi = initial.len() as f64;
    let mut lines = Vec::new();
    for (level, range) in ranges.iter().enumerate().skip(1).take(n_levels) {
        let mut tensor = [[0.0; 3]; 3];
        for a in initial.clone() {
            for f in range.clone() {
                let mu = [moment(0, a, f), moment(1, a, f), moment(2, a, f)];
                for (i, row) in tensor.iter_mut().enumerate() {
                    for (j, value) in row.iter_mut().enumerate() {
                        *value += (mu[i].conj() * mu[j]).re / gi;
                    }
                }
            }
        }
        let gap = levels[level].energy_hartree - levels[0].energy_hartree;
        let trace = tensor[0][0] + tensor[1][1] + tensor[2][2];
        lines.push(TwoComponentLine {
            final_level: level,
            excitation_energy_hartree: gap,
            oscillator_strength: (2.0 / 3.0) * gap * trace,
            line_strength_e2_bohr2: tensor,
        });
    }
    Ok(TwoComponentExcitations {
        ionization_hartree: orbitals.ionization_hartree,
        scalar_orbital_energies_hartree: energies.clone(),
        levels,
        lines,
        spin_orbit_atoms,
        max_level_spread_hartree: spread,
        max_eigen_residual_hartree: residual,
        max_scf_residual: orbitals.parent_scf_residual.max(orbitals.ion_scf_residual),
        discarded_metric_directions: orbitals.discarded_metric_directions,
    })
}
