// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Independent weak-field density-matrix expansion through the third positive harmonic.
//! Nonlinear susceptibility conventions follow Orr and Ward (1971), DOI 10.1080/00268977100100481. The phase-probed g-xTB commutator recurrence is derived in docs/floquet-validation.md.

use faer::{Mat, linalg::solvers::Solve};
use gxtb_rs::magnetic::{
    MagneticModel,
    field::{LondonPhaseModel, MagneticFieldOptions, magnetic_energy_and_fock},
    scf_complex::ComplexMatrix,
};
use gxtb_rs::matrix::Matrix;
use gxtb_rs::response::perturbation::{AoBlocks, ElectricField, Perturbation, ResponseContext};
use gxtb_rs::{
    GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Molecule, Result,
    generalized_symmetric_eigen,
};

pub struct DensityExpansion<'a> {
    state: &'a GeneratedScfState,
    scf: &'a GeneratedScfOptions,
    full_complex: bool,
    c: Matrix,
    e: Vec<f64>,
    occ: usize,
    fields: Vec<Matrix>,
    jac: Mat<f64>,
    step: f64,
}

impl<'a> DensityExpansion<'a> {
    pub fn new(
        calc: &GxtbCalculator,
        mol: &Molecule,
        scf: &'a GeneratedScfOptions,
        state: &'a GeneratedScfState,
        full_complex: bool,
        step: f64,
    ) -> Result<Self> {
        let eig = generalized_symmetric_eigen(&state.scf.fock, &state.overlap)?;
        let n = eig.values.len();
        let occ = state.scf.density.trace_product(&state.overlap)?.round() as usize / 2;
        let ctx = ResponseContext {
            calculator: calc,
            molecule: mol,
            options: scf,
            state,
            density: &state.scf.density,
        };
        let mut fields = Vec::new();
        for axis in 0..3 {
            let AoBlocks::Molecular(w) = ElectricField::new(axis).first_order(&ctx)?.fock else {
                unreachable!()
            };
            fields.push(eig.vectors.transpose().mul(&w)?.mul(&eig.vectors)?);
        }
        let mut this = Self {
            state,
            scf,
            full_complex,
            c: eig.vectors,
            e: eig.values,
            occ,
            fields,
            jac: Mat::zeros(n * n, n * n),
            step,
        };
        // A real positive-frequency coefficient B is generally nonsymmetric. Its physical
        // Hermitian perturbation is B exp(i*t) + B^T exp(-i*t).
        for column in 0..n * n {
            let mut b = Matrix::zeros(n, n);
            b[(column / n, column % n)] = 1.;
            let jac = this.taylor_fock(&[b], 1)?;
            for row in 0..n * n {
                this.jac[(row, column)] = jac[(row / n, row % n)];
            }
        }
        Ok(this)
    }
    fn fock(&self, re: &Matrix, im: &Matrix) -> Result<ComplexMatrix> {
        let config = MagneticFieldOptions {
            model: MagneticModel::LondonPhaseInheritance,
            phase_model: LondonPhaseModel::PairMidpoint,
            ..Default::default()
        };
        let ct = self.c.transpose();
        let mut p = ComplexMatrix::from_real(self.state.scf.density.clone());
        p.re.add_assign(&self.c.mul(re)?.mul(&ct)?)?;
        if self.full_complex {
            p.im = self.c.mul(im)?.mul(&ct)?;
        }
        let (_, f) = magnetic_energy_and_fock(self.state, self.scf, [0.; 3], &config, &p)?;
        Ok(ComplexMatrix {
            re: ct.mul(&f.re)?.mul(&self.c)?,
            im: ct.mul(&f.im)?.mul(&self.c)?,
        })
    }
    // Interpolate the Taylor coefficient of the FULL Fock in amplitude. Then project
    // the positive frequency. At leading order k only positive harmonics can sum to k.
    fn taylor_fock(&self, lower: &[Matrix], order: usize) -> Result<Matrix> {
        let n = self.e.len();
        let h = self.step;
        let nodes = if order == 1 {
            vec![-2., -1., 1., 2.]
        } else {
            vec![-3., -2., -1., 0., 1., 2., 3.]
        };
        let vandermonde = Mat::from_fn(nodes.len(), nodes.len(), |k, i| {
            f64::powi(nodes[i], k as i32)
        });
        let rhs = Mat::from_fn(nodes.len(), 1, |k, _| f64::from(k == order));
        let weights = vandermonde.partial_piv_lu().solve(&rhs);
        let samples = if order == 1 { 4 } else { 16 };
        let mut out = Matrix::zeros(n, n);
        for (q, &node) in nodes.iter().enumerate() {
            let amplitude = node * h;
            if weights[(q, 0)].abs() < 1e-12 || node == 0. {
                continue;
            }
            for sample in 0..samples {
                let theta = std::f64::consts::TAU * sample as f64 / samples as f64;
                let mut re = Matrix::zeros(n, n);
                let mut im = Matrix::zeros(n, n);
                for (r, b) in lower.iter().enumerate() {
                    let factor = amplitude.powi(r as i32 + 1);
                    let (sin, cos) = ((r + 1) as f64 * theta).sin_cos();
                    for i in 0..n {
                        for j in 0..n {
                            re[(i, j)] += factor * cos * (b[(i, j)] + b[(j, i)]);
                            im[(i, j)] += factor * sin * (b[(i, j)] - b[(j, i)]);
                        }
                    }
                }
                let f = self.fock(&re, &im)?;
                let weight = weights[(q, 0)] / (h.powi(order as i32) * samples as f64);
                let (sin, cos) = (order as f64 * theta).sin_cos();
                // Subtract the zero-field diagonal analytically before Fourier projection.
                for i in 0..n {
                    for j in 0..n {
                        out[(i, j)] += weight
                            * (cos * (f.re[(i, j)] - if i == j { self.e[i] } else { 0. })
                                + sin * f.im[(i, j)]);
                    }
                }
            }
        }
        Ok(out)
    }
    pub fn moments(&self, omega: f64, p: [f64; 3]) -> Result<[[f64; 3]; 3]> {
        let n = self.e.len();
        let mut p0 = Matrix::zeros(n, n);
        for i in 0..self.occ {
            p0[(i, i)] = 2.;
        }
        let mut density = vec![p0];
        let mut focks: Vec<Matrix> = Vec::new();
        let mut mu = [[0.; 3]; 3];
        for order in 1..=3 {
            let known = if order == 1 {
                let mut d = Matrix::zeros(n, n);
                for (axis, field) in self.fields.iter().enumerate() {
                    d.add_scaled_assign(field, 0.5 * p[axis])?;
                }
                d
            } else {
                self.taylor_fock(&density[1..], order)?
            };
            let mut source = known.mul(&density[0])?.sub(&density[0].mul(&known)?)?;
            for r in 1..order {
                let p = &density[order - r];
                let h = &focks[r - 1];
                source.add_assign(&h.mul(p)?.sub(&p.mul(h)?)?)?;
            }
            let op = Mat::from_fn(n * n, n * n, |row, col| {
                let (i, j) = (row / n, row % n);
                let f = density[0][(j, j)] - density[0][(i, i)];
                f * self.jac[(row, col)]
                    + if row == col {
                        self.e[i] - self.e[j] + order as f64 * omega
                    } else {
                        0.
                    }
            });
            let rhs = Mat::from_fn(n * n, 1, |row, _| -source[(row / n, row % n)]);
            let solved = op.partial_piv_lu().solve(&rhs);
            let mut pk = Matrix::zeros(n, n);
            let mut fk = known;
            for row in 0..n * n {
                let (i, j) = (row / n, row % n);
                pk[(i, j)] = solved[(row, 0)];
                fk[(i, j)] += (0..n * n)
                    .map(|col| self.jac[(row, col)] * solved[(col, 0)])
                    .sum::<f64>();
            }
            for k in 0..3 {
                mu[order - 1][k] = -self.fields[k].trace_product(&pk)?;
            }
            focks.push(fk);
            density.push(pk);
        }
        Ok(mu)
    }
}
