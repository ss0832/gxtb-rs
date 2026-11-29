// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! SCC Broyden and density-DIIS mixers plus the dense linear solve they share.

use super::*;

#[derive(Clone, Debug)]
pub(crate) struct SccBroydenMixer {
    pub(crate) ndim: usize,
    pub(crate) memory: usize,
    pub(crate) iter: usize,
    pub(crate) damp: f64,
    pub(crate) df: Vec<Vec<f64>>,
    pub(crate) u: Vec<Vec<f64>>,
    pub(crate) a: Vec<Vec<f64>>,
    pub(crate) dq: Vec<f64>,
    pub(crate) dqlast: Vec<f64>,
    pub(crate) qlast_in: Vec<f64>,
    pub(crate) omega: Vec<f64>,
    pub(crate) q_in: Vec<f64>,
}

impl SccBroydenMixer {
    pub(crate) fn new(ndim: usize, memory: usize, damp: f64, initial: Vec<f64>) -> Result<Self> {
        if initial.len() != ndim {
            return Err(GxtbError::DimensionMismatch {
                context: "SCC Broyden initial vector".to_string(),
                expected: format!("{ndim} values"),
                actual: format!("{} values", initial.len()),
            });
        }
        let memory = memory.max(1);
        Ok(Self {
            ndim,
            memory,
            iter: 0,
            damp,
            df: vec![vec![0.0; ndim]; memory],
            u: vec![vec![0.0; ndim]; memory],
            a: vec![vec![0.0; memory]; memory],
            dq: vec![0.0; ndim],
            dqlast: vec![0.0; ndim],
            qlast_in: vec![0.0; ndim],
            omega: vec![0.0; memory],
            q_in: initial,
        })
    }

    pub(crate) fn set(&mut self, values: &[f64]) -> Result<()> {
        if values.len() != self.ndim {
            return Err(GxtbError::DimensionMismatch {
                context: "SCC Broyden set vector".to_string(),
                expected: format!("{} values", self.ndim),
                actual: format!("{} values", values.len()),
            });
        }
        self.q_in.copy_from_slice(values);
        Ok(())
    }

    pub(crate) fn diff(&mut self, values: &[f64]) -> Result<()> {
        if values.len() != self.ndim {
            return Err(GxtbError::DimensionMismatch {
                context: "SCC Broyden diff vector".to_string(),
                expected: format!("{} values", self.ndim),
                actual: format!("{} values", values.len()),
            });
        }
        for (out, (&new_value, &old_value)) in
            self.dq.iter_mut().zip(values.iter().zip(self.q_in.iter()))
        {
            *out = new_value - old_value;
        }
        Ok(())
    }

    pub(crate) fn next(&mut self) -> Result<Vec<f64>> {
        self.iter += 1;
        if self.iter == 1 {
            self.dqlast.copy_from_slice(&self.dq);
            self.qlast_in.copy_from_slice(&self.q_in);
            for i in 0..self.ndim {
                self.q_in[i] += self.damp * self.dq[i];
            }
            return Ok(self.q_in.clone());
        }

        let itn = self.iter - 1;
        let it1 = (itn - 1) % self.memory;
        const OMEGA0: f64 = 0.01;
        const MINW: f64 = 1.0;
        const MAXW: f64 = 100000.0;
        const WFAC: f64 = 0.01;

        let dq_norm = vector_dot(&self.dq, &self.dq).sqrt();
        self.omega[it1] = if dq_norm > WFAC / MAXW {
            WFAC / dq_norm
        } else {
            MAXW
        }
        .max(MINW);

        for i in 0..self.ndim {
            self.df[it1][i] = self.dq[i] - self.dqlast[i];
        }
        let inv = 1.0
            / vector_dot(&self.df[it1], &self.df[it1])
                .sqrt()
                .max(f64::EPSILON);
        for i in 0..self.ndim {
            self.df[it1][i] *= inv;
        }

        let first = itn.saturating_sub(self.memory) + 1;
        let active: Vec<usize> = (first..=itn).map(|j| (j - 1) % self.memory).collect();
        for &idx in &active {
            let a = vector_dot(&self.df[idx], &self.df[it1]);
            self.a[idx][it1] = a;
            self.a[it1][idx] = a;
        }

        let m = active.len();
        let mut beta = vec![vec![0.0; m]; m];
        let mut rhs = vec![0.0; m];
        for (row, &irow) in active.iter().enumerate() {
            rhs[row] = self.omega[irow] * vector_dot(&self.df[irow], &self.dq);
            for (col, &icol) in active.iter().enumerate() {
                beta[row][col] = self.omega[irow] * self.omega[icol] * self.a[irow][icol];
            }
            beta[row][row] += OMEGA0 * OMEGA0;
        }
        let coeff = solve_dense_linear_system(beta, rhs).ok_or_else(|| {
            GxtbError::InvalidInput("SCC Broyden linear solve failed".to_string())
        })?;

        for i in 0..self.ndim {
            self.u[it1][i] = self.damp * self.df[it1][i] + inv * (self.q_in[i] - self.qlast_in[i]);
        }
        self.dqlast.copy_from_slice(&self.dq);
        self.qlast_in.copy_from_slice(&self.q_in);

        for i in 0..self.ndim {
            self.q_in[i] += self.damp * self.dq[i];
        }
        for (&idx, &coef) in active.iter().zip(coeff.iter()) {
            let scale = self.omega[idx] * coef;
            for i in 0..self.ndim {
                self.q_in[i] -= scale * self.u[idx][i];
            }
        }
        Ok(self.q_in.clone())
    }

    pub(crate) fn error(&self) -> f64 {
        if self.dq.is_empty() {
            0.0
        } else {
            (vector_dot(&self.dq, &self.dq) / self.dq.len() as f64).sqrt()
        }
    }
}

/// Historical name of the production Fock-difference DIIS window — now a
/// thin wrapper over the single [`crate::accel::Diis`] core (the former
/// line-for-line duplicate implementation was removed; 0-ulp identical).
#[derive(Clone, Debug)]
pub(crate) struct DensityDiisMixer {
    inner: crate::accel::Diis,
}

impl DensityDiisMixer {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            inner: crate::accel::Diis::new_legacy(capacity),
        }
    }

    pub(crate) fn push(&mut self, value: Vec<f64>, residual: Vec<f64>) -> Result<()> {
        self.inner.push(value, residual)
    }

    pub(crate) fn extrapolate(&self) -> Result<Option<Vec<f64>>> {
        self.inner.extrapolate()
    }
}

pub(crate) fn vector_dot(lhs: &[f64], rhs: &[f64]) -> f64 {
    lhs.iter().zip(rhs.iter()).map(|(a, b)| a * b).sum()
}

pub(crate) use crate::accel::solve_dense_linear_system;
