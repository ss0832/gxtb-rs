// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Electric-dipole absorption of one attached electron in a frozen spin channel.
//! The length-gauge absorption formula and initial degeneracy convention follow
//! the NIST Atomic Spectroscopy Compendium, "Spectral Lines",
//! <https://www.nist.gov/pml/atomic-spectroscopy-compendium-basic-ideas-notation-data-and-formulas/atomic-spectroscopy>.
//! The frozen g-xTB ionic density and the choice of its lowest bound attachment
//! manifold as the initial ensemble are project model assumptions.

use super::{IonicVirtualOrbitals, gaussians, invalid};
use crate::{Result, matrix::Matrix};
use std::fmt::Write;

#[derive(Debug)]
pub struct IonicExcitations {
    /// One-electron channel. The active electron keeps its spin.
    pub spin: &'static str,
    pub initial_energies_hartree: Vec<f64>,
    pub final_energies_hartree: Vec<f64>,
    /// Rows are initial states, columns are final states. Units are hartree.
    pub energy_gaps_hartree: Matrix,
    /// One initial by final matrix per Cartesian component, in e bohr.
    pub dipoles: [Matrix; 3],
    /// Per final state, summed over initial states with equal populations.
    pub oscillator_strengths: Vec<f64>,
}

impl IonicExcitations {
    pub fn export_text(&self) -> String {
        let mut out = format!(
            "# Frozen ionic-core dipole absorption, spin {}\n# initial final gap_Eh mu_x_ea0 mu_y_ea0 mu_z_ea0 final_ensemble_f\n",
            self.spin
        );
        for a in 0..self.energy_gaps_hartree.ncols() {
            for i in 0..self.energy_gaps_hartree.nrows() {
                writeln!(
                    &mut out,
                    "{} {} {:.15} {:.15} {:.15} {:.15} {:.15}",
                    i + 1,
                    self.initial_energies_hartree.len() + a + 1,
                    self.energy_gaps_hartree[(i, a)],
                    self.dipoles[0][(i, a)],
                    self.dipoles[1][(i, a)],
                    self.dipoles[2][(i, a)],
                    self.oscillator_strengths[a]
                )
                .unwrap();
            }
        }
        out
    }
}

impl IonicVirtualOrbitals {
    /// Spin-conserving, length-gauge absorption from the lowest bound attachment
    /// manifold. Include the whole final multiplet if the root limit cuts a
    /// numerical degeneracy. A positive final eigenvalue denotes a discretized
    /// continuum state whose individual intensity is basis dependent.
    pub fn optical_excitations(&self, n_states: usize) -> Result<IonicExcitations> {
        let energies = &self.orbital_energies_hartree;
        let ground = *energies
            .first()
            .ok_or_else(|| invalid("empty orbital spectrum"))?;
        if n_states == 0 || ground >= 0.0 {
            return Err(invalid(
                "optical absorption requires a bound initial level and a positive root count",
            ));
        }
        // Use the observed projected eigensolver precision to treat unresolved
        // initial states equally, keeping distinct resolved transitions separate.
        let tol = (16.0 * self.projected_residual_hartree)
            .max(128.0 * f64::EPSILON * energies.iter().copied().map(f64::abs).fold(1.0, f64::max));
        let ni = energies.partition_point(|e| *e - ground <= tol);
        if ni == energies.len() {
            return Err(invalid("no distinct final levels remain in this basis"));
        }
        let requested_end = ni.saturating_add(n_states).min(energies.len());
        let upper = energies[requested_end - 1];
        let end = energies.partition_point(|e| *e - upper <= tol);
        let nf = end - ni;
        let n = self.coefficients.nrows();
        let mut ci = Matrix::zeros(n, ni);
        let mut cf = Matrix::zeros(n, nf);
        for row in 0..n {
            for i in 0..ni {
                ci[(row, i)] = self.coefficients[(row, i)];
            }
            for a in 0..nf {
                cf[(row, a)] = self.coefficients[(row, ni + a)];
            }
        }
        let origin = self.basis[0].center;
        let [_, x, y, z] = gaussians::cross_moments(&self.basis, &self.basis, origin)?;
        let bra = ci.transpose();
        let project = |d: &Matrix| bra.mul(&d.mul(&cf)?);
        let dipoles = [project(&x)?, project(&y)?, project(&z)?];
        let mut gaps = Matrix::zeros(ni, nf);
        let mut strengths = vec![0.0; nf];
        for a in 0..nf {
            for i in 0..ni {
                gaps[(i, a)] = energies[ni + a] - energies[i];
                let moment2: f64 = dipoles.iter().map(|d| d[(i, a)].powi(2)).sum();
                strengths[a] += (2.0 / 3.0) * gaps[(i, a)] * moment2 / ni as f64;
            }
        }
        Ok(IonicExcitations {
            spin: self.attachment_spin,
            initial_energies_hartree: energies[..ni].to_vec(),
            final_energies_hartree: energies[ni..end].to_vec(),
            energy_gaps_hartree: gaps,
            dipoles,
            oscillator_strengths: strengths,
        })
    }
}
