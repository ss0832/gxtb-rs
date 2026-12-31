// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Nuclear Hessian of the stationary molecular Floquet action in a truncated Sambe basis.
//! Implicit orbital relaxation follows the variational response principle of Gerratt and Mills (1968), DOI 10.1063/1.1670299. The periodic action, rotation blocks and null-space check are derived here.

use super::{FloquetOptions, invalid, scc::DensityKernel, scc_exchange_jet};
use crate::jet::{
    Jet,
    builder::{Direction, JetDirections},
};
use crate::matrix::Matrix;
use crate::response::strain_frozen::{FrozenContext, JetMat};
use crate::{
    GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Molecule, Result,
    generalized_symmetric_eigen,
};
use faer::{Mat, c64};
use rayon::prelude::*;

type J = Jet<2, 2, 6>;

/// The Schur complement eliminates all independent periodic occupied-to-complement rotations.
pub struct ActionHessian {
    pub matrix: Matrix,
    pub response_residual: f64,
    pub nullity: usize,
}

pub(super) fn real_modes(modes: &Mat<c64>, n: usize, opts: &FloquetOptions) -> Result<Matrix> {
    let mut out = Matrix::zeros(modes.nrows(), modes.ncols());
    for a in 0..modes.ncols() {
        let column: Vec<_> = (0..modes.nrows())
            .map(|i| {
                let phase = -((i / n) as f64 - opts.cutoff as f64) * opts.phase;
                let (s, c) = phase.sin_cos();
                modes[(i, a)] * c64::new(c, s)
            })
            .collect();
        let pivot = column
            .iter()
            .max_by(|u, v| u.norm().total_cmp(&v.norm()))
            .unwrap();
        let phase = pivot.conj() / pivot.norm();
        for (i, &v) in column.iter().enumerate() {
            let value = v * phase;
            if value.im.abs() > 1e-7 {
                return Err(invalid(
                    "the periodic branch breaks the time-reversal symmetry required by this molecular nuclear Hessian",
                ));
            }
            out[(i, a)] = value.re;
        }
    }
    Ok(out)
}

fn complement(u: &Matrix) -> Result<Matrix> {
    let dim = u.nrows();
    let occ = u.ncols();
    let mut basis = Matrix::zeros(dim, dim - occ);
    let mut next = 0;
    for row in 0..dim {
        let mut v = vec![0.; dim];
        v[row] = 1.;
        for _ in 0..2 {
            for (m, count) in [(u, occ), (&basis, next)] {
                for col in 0..count {
                    let dot = (0..dim).map(|i| v[i] * m[(i, col)]).sum::<f64>();
                    for i in 0..dim {
                        v[i] -= dot * m[(i, col)];
                    }
                }
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm < 1e-9 {
            continue;
        }
        for i in 0..dim {
            basis[(i, next)] = v[i] / norm;
        }
        next += 1;
        if next == dim - occ {
            return Ok(basis);
        }
    }
    Err(invalid(
        "the occupied Floquet modes do not have a numerically complete orthogonal complement",
    ))
}

struct Action<'a> {
    context: FrozenContext<'a>,
    mo: Matrix,
    modes: Matrix,
    complement: Matrix,
    shells: &'a [usize],
    kernel: DensityKernel,
    drive: &'a FloquetOptions,
    grid: usize,
    nat: usize,
}

impl Action<'_> {
    fn nuclear_direction(&self, index: usize) -> Direction {
        let mut p = vec![[0.; 3]; self.nat];
        if index < 3 * self.nat {
            p[index / 3][index % 3] = 1.;
        }
        Direction::Cartesian(p)
    }
    fn rotation(&self, index: usize) -> Option<(usize, usize)> {
        index
            .checked_sub(3 * self.nat)
            .map(|k| (k / self.modes.ncols(), k % self.modes.ncols()))
    }
    fn mixed(&self, left: usize, right: usize) -> Result<(f64, f64)> {
        let dirs = JetDirections::new(
            vec![self.nuclear_direction(left), self.nuclear_direction(right)],
            2,
        )?;
        let mut geo = self.context.seed().seed_route_a::<2, 2, 6>(&dirs)?;
        let n = self.mo.nrows();
        let occ = self.modes.ncols();
        let blocks = self.modes.nrows() / n;
        let x = J::variable(0., 0);
        let y = J::variable(0., 1);
        let xy = x * y;
        let zero = J::constant(0.);
        let mut u: JetMat<J> = (0..self.modes.nrows())
            .map(|i| (0..occ).map(|a| J::constant(self.modes[(i, a)])).collect())
            .collect();
        let dl = self.rotation(left);
        let dr = self.rotation(right);
        for (direction, variable) in [(dl, x), (dr, y)] {
            if let Some((k, a)) = direction {
                for (i, row) in u.iter_mut().enumerate() {
                    row[a] += variable * self.complement[(i, k)];
                }
            }
        }
        // (U+QZ)(I+Z^T Z)^(-1/2), including its second-order normalization.
        if let (Some((k, a)), Some((l, b))) = (dl, dr) {
            if k == l {
                for (i, row) in u.iter_mut().enumerate() {
                    row[a] -= xy * (0.5 * self.modes[(i, b)]);
                    row[b] -= xy * (0.5 * self.modes[(i, a)]);
                }
            }
        }
        let mut berry = zero;
        for (i, row) in u.iter().enumerate() {
            let photon = (i / n) as f64 - self.drive.cutoff as f64;
            for v in row {
                berry += *v * *v * (2. * self.drive.omega * photon);
            }
        }
        let metric = self.context.metric_jet(&geo)?;
        let mut ds = vec![vec![zero; n]; n];
        for a in 0..n {
            for b in 0..n {
                for i in 0..n {
                    for j in 0..n {
                        ds[a][b] += metric[i][j] * (self.mo[(i, a)] * self.mo[(j, b)]);
                    }
                }
                let base = ds[a][b].derivative(&[0, 0]).unwrap();
                if (base - f64::from(a == b)).abs() > 1e-8 {
                    return Err(invalid(
                        "action Hessian and SCF reference use inconsistent AO metrics",
                    ));
                }
                ds[a][b] -= J::constant(base);
            }
        }
        // The inverse square root of I+dS through second order defines a smooth moving orthonormal frame.
        let mut ao = vec![vec![zero; n]; n];
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let mut transport = J::constant(f64::from(j == k)) - ds[k][j] * 0.5;
                    for a in 0..n {
                        transport += ds[k][a] * ds[a][j] * 0.375;
                    }
                    ao[i][j] += transport * self.mo[(i, k)];
                }
            }
        }
        let mut coefficients = vec![vec![zero; occ]; n * blocks];
        for b in 0..blocks {
            for i in 0..n {
                for j in 0..n {
                    for a in 0..occ {
                        coefficients[b * n + i][a] += ao[i][j] * u[b * n + j][a];
                    }
                }
            }
        }
        let [px, py, pz] = self.drive.polarization;
        let norm = px.hypot(py).hypot(pz);
        let mut derivative = 0.;
        let mut first = 0.;
        for q in 0..self.grid {
            let theta = std::f64::consts::TAU * q as f64 / self.grid as f64;
            geo.field = Some(
                self.drive
                    .polarization
                    .map(|p| J::constant(p / norm * self.drive.field * theta.cos())),
            );
            let mut re = vec![vec![zero; occ]; n];
            let mut im = re.clone();
            for b in 0..blocks {
                let (s, c) = ((b as f64 - self.drive.cutoff as f64) * theta).sin_cos();
                for i in 0..n {
                    for a in 0..occ {
                        re[i][a] += coefficients[b * n + i][a] * c;
                        im[i][a] += coefficients[b * n + i][a] * s;
                    }
                }
            }
            let mut real = vec![vec![zero; n]; n];
            let mut imaginary = real.clone();
            for i in 0..n {
                for j in 0..n {
                    for a in 0..occ {
                        real[i][j] += (re[i][a] * re[j][a] + im[i][a] * im[j][a]) * 2.;
                        imaginary[i][j] += (im[i][a] * re[j][a] - re[i][a] * im[j][a]) * 2.;
                    }
                }
            }
            let total = self.context.on_seed_with_density(&geo, &real)?.total;
            derivative += total.derivative(&[1, 1]).unwrap();
            if left == right {
                first += total.derivative(&[1, 0]).unwrap();
            }
            if self.kernel == DensityKernel::FullComplex {
                let frame = self.context.spin_flip_frame(&geo, &real)?;
                let (mixed, dx) =
                    scc_exchange_jet::mixed(&frame, &imaginary, self.shells, left == right)?;
                derivative += mixed;
                first += dx;
            }
        }
        Ok((
            berry.derivative(&[1, 1]).unwrap() + derivative / self.grid as f64,
            berry.derivative(&[1, 0]).unwrap() + first / self.grid as f64,
        ))
    }
}

pub(super) fn evaluate(
    calc: &GxtbCalculator,
    mol: &Molecule,
    scf: &GeneratedScfOptions,
    state: &GeneratedScfState,
    opts: &super::scc::SccOptions,
    modes: &Mat<c64>,
) -> Result<ActionHessian> {
    let nr = 3 * mol.len();
    let nv = (modes.nrows() - modes.ncols()) * modes.ncols();
    if nv + nr > 256 {
        return Err(invalid(
            "the dense analytic SCC Floquet Hessian supports at most 256 combined nuclear and orbital rotation directions",
        ));
    }
    let mo = generalized_symmetric_eigen(&state.scf.fock, &state.overlap)?.vectors;
    let density = state
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| invalid("the SCC Hessian requires a converged AO density"))?;
    let context = FrozenContext::gather_with_weighted(
        calc,
        mol,
        scf,
        state,
        density,
        Matrix::zeros(mo.nrows(), mo.nrows()),
    )?;
    let real = real_modes(modes, mo.nrows(), &opts.drive)?;
    let basis = complement(&real)?;
    let a = Action {
        context,
        mo,
        modes: real,
        complement: basis,
        shells: state.scc_potential.ao_shell_indices(),
        kernel: opts.kernel,
        drive: &opts.drive,
        grid: opts.samples,
        nat: mol.len(),
    };
    let mut nuclear = Matrix::zeros(nr, nr);
    let mut coupling = Matrix::zeros(nv, nr);
    let mut electronic = Matrix::zeros(nv, nv);
    // Each mixed second derivative is an independent periodic-action Jet, so
    // the lower triangle is evaluated in parallel. Results are consumed in the
    // serial (i, j) order, which keeps every value, the error reported first
    // and the assembled matrices identical to the serial loop.
    let pairs: Vec<(usize, usize)> = (0..nr + nv)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .collect();
    let values: Vec<Result<(f64, f64)>> = pairs
        .par_iter()
        .map(|&(i, j)| a.mixed(i, j))
        .collect();
    for (&(i, j), value) in pairs.iter().zip(values) {
        {
            let (h, first) = value?;
            if i == j && i >= nr && first.abs() > 1e-7 {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "SCC Floquet action has orbital stationarity residual {first:.3e} Eh in rotation {}",
                    i - nr
                )));
            }
            if i < nr {
                nuclear[(i, j)] = h;
                nuclear[(j, i)] = h;
            } else if j < nr {
                coupling[(i - nr, j)] = h;
            } else {
                electronic[(i - nr, j - nr)] = h;
                electronic[(j - nr, i - nr)] = h;
            }
        }
    }
    let eig = generalized_symmetric_eigen(&electronic, &Matrix::identity(nv))?;
    let projected = eig.vectors.transpose().mul(&coupling)?;
    let mut response = projected.clone();
    let threshold = 1e-8 * electronic.max_abs().max(1.);
    let mut nullity = 0;
    for (k, &v) in eig.values.iter().enumerate() {
        if v.abs() <= threshold {
            nullity += 1;
            for i in 0..nr {
                if projected[(k, i)].abs() > 1e-7 {
                    return Err(invalid(
                        "nuclear motion couples to an unresolved periodic orbital rotation; select an isolated branch",
                    ));
                }
                response[(k, i)] = 0.;
            }
        } else {
            for i in 0..nr {
                response[(k, i)] /= v;
            }
        }
    }
    let residual = electronic
        .mul(&eig.vectors.mul(&response)?)?
        .sub(&coupling)?
        .max_abs();
    if residual > 1e-7 {
        return Err(invalid(
            "the implicit nuclear-density response did not solve the stationary action equations",
        ));
    }
    let matrix = nuclear.sub(&projected.transpose().mul(&response)?)?;
    Ok(ActionHessian {
        matrix,
        response_residual: residual,
        nullity,
    })
}
