// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Interpolate the matched Hamiltonian in symmetric orthogonal AO coordinates.
//!
//! Unfolding S while retaining an aliased AO F changes the generalized pencil
//! between SCF samples. Instead Fourier-interpolate S^-1/2 F S^-1/2 from those
//! samples and return F(k)=S(k)^1/2 H(k) S(k)^1/2 with the unfolded metric.
//! This retains the complete SCF pencil on its grid without clipping any band.
//! Square-root derivatives solve Sylvester equations, including mixed second
//! derivatives, so band response differentiates the same interpolant.
use super::dk_sternheimer::BlochImages;
use super::dk_sternheimer::{
    hermitian_bloch_derivative, hermitian_mo_derivative, imaginary_bloch_derivative,
};
use super::ground_state::BlochGroundState;
use super::metric_transport::{product, roots};
use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::periodic::complex::bloch_matrix;
use faer::{Mat, Side, c64};

#[derive(Clone, Debug)]
pub(crate) struct OrthogonalFock {
    blocks: Vec<Matrix>,
    translations: Vec<[f64; 3]>,
    imaginary: bool,
}

#[cfg(test)]
fn add(target: &mut Mat<c64>, source: &Mat<c64>, scale: f64) {
    for i in 0..target.nrows() {
        for j in 0..target.ncols() {
            target[(i, j)] += source[(i, j)] * scale;
        }
    }
}
fn triple(a: &Mat<c64>, b: &Mat<c64>, c: &Mat<c64>) -> Mat<c64> {
    product(&product(a, b), c)
}

/// Accumulate a term together with its adjoint, evaluating each independent
/// entry once. This preserves the product rule at cancellation points.
fn add_adjoint_pair(target: &mut Mat<c64>, term: &Mat<c64>, scale: f64) {
    for i in 0..target.nrows() {
        target[(i, i)] += c64::new(2.0 * scale * term[(i, i)].re, 0.0);
        for j in i + 1..target.ncols() {
            target[(i, j)] += (term[(i, j)] + term[(j, i)].conj()) * scale;
            target[(j, i)] = target[(i, j)].conj();
        }
    }
}

/// R X + X R = A for a positive Hermitian R. Its denominators are sums of
/// positive metric roots, unrelated to occupied/virtual energy differences.
fn sylvester(root: &Mat<c64>, rhs: &Mat<c64>) -> Result<Mat<c64>> {
    let n = root.nrows();
    let eigen = root.self_adjoint_eigen(Side::Lower).map_err(|e| {
        GxtbError::InvalidInput(format!("metric-root Sylvester eigensolve failed: {e:?}"))
    })?;
    let u = eigen.U().to_owned();
    let adj = Mat::from_fn(n, n, |i, j| u[(j, i)].conj());
    let mut a = hermitian_mo_derivative(&u, rhs)?;
    for i in 0..n {
        for j in 0..n {
            let denominator = eigen.S()[i].re + eigen.S()[j].re;
            if !(denominator > 0.0 && denominator.is_finite()) {
                return Err(GxtbError::InvalidInput(
                    "metric square root is not positive in its derivative".into(),
                ));
            }
            a[(i, j)] /= denominator;
        }
    }
    hermitian_mo_derivative(&adj, &a)
}

impl OrthogonalFock {
    pub(crate) fn from_ground(ground: &BlochGroundState, centres: &[[f64; 3]]) -> Result<Self> {
        let n = ground.nao_primitive;
        let cells = ground.kpoints().len();
        let mut grid = Vec::with_capacity(cells);
        for (index, point) in ground.kpoints().iter().enumerate() {
            let k =
                std::array::from_fn(|a| (0..3).map(|b| point[b] * ground.reciprocal()[b][a]).sum());
            let s = bloch_matrix(ground.overlap_blocks(), ground.translations(), k)?;
            let (root, _) = roots(&s)?;
            // The ground-state eigensystem defines the Hermitian SCF pencil.
            // Home-row blocks can differ from exact translation invariance
            // by the SCF residual. Use the already validated eigensystem,
            // rather than treating that residual as an exact off-grid image.
            let eigen = ground.eigen_at(index)?;
            let orthogonal = product(&root, &eigen.vectors);
            let adjoint = Mat::from_fn(n, n, |i, j| orthogonal[(j, i)].conj());
            let energies = Mat::from_fn(n, n, |i, j| {
                c64::new(if i == j { eigen.values[i] } else { 0.0 }, 0.0)
            });
            grid.push(hermitian_mo_derivative(&adjoint, &energies)?);
        }
        Self::from_grid(ground, centres, &grid, false)
    }

    /// Interpolate a first-order Fock at fixed AO metric. The perturbation
    /// is odd under time reversal, so its inverse transform is purely
    /// imaginary and antisymmetric under image reversal and AO transposition.
    pub(crate) fn imaginary_variation(
        ground: &BlochGroundState,
        centres: &[[f64; 3]],
        imaginary_blocks: &[Matrix],
    ) -> Result<Self> {
        let images = BlochImages::minimum_image(
            imaginary_blocks,
            ground.overlap_blocks(),
            ground.replication,
            *ground.primitive_vectors(),
            *ground.reciprocal(),
            ground.kpoints(),
            centres,
        )?;
        let mut grid = Vec::with_capacity(ground.kpoints().len());
        for &point in ground.kpoints() {
            let k = ground.cartesian_q(point);
            let s = bloch_matrix(ground.overlap_blocks(), ground.translations(), k)?;
            let (_, inverse) = roots(&s)?;
            let source = imaginary_bloch_derivative(&images.fock, &images.translations, k, &[])?;
            grid.push(hermitian_mo_derivative(&inverse, &source)?);
        }
        Self::from_grid(ground, centres, &grid, true)
    }

    fn from_grid(
        ground: &BlochGroundState,
        centres: &[[f64; 3]],
        grid: &[Mat<c64>],
        imaginary: bool,
    ) -> Result<Self> {
        Self::from_orthogonal_samples(
            grid,
            centres,
            ground.replication,
            *ground.primitive_vectors(),
            *ground.reciprocal(),
            ground.kpoints(),
            imaginary,
        )
    }

    /// Interpolate one real-space component of a spin-free or spinor Fock.
    /// The samples must be in the full, cell-major Γ-centered mesh order.
    pub(crate) fn from_orthogonal_samples(
        grid: &[Mat<c64>],
        centres: &[[f64; 3]],
        factors: [usize; 3],
        primitive_vectors: [[f64; 3]; 3],
        reciprocal: [[f64; 3]; 3],
        fractional: &[[f64; 3]],
        imaginary: bool,
    ) -> Result<Self> {
        let n = centres.len();
        let cells = grid.len();
        if n == 0
            || cells == 0
            || cells != fractional.len()
            || cells != factors.into_iter().product::<usize>()
            || grid.iter().any(|h| h.nrows() != n || h.ncols() != n)
        {
            return Err(GxtbError::InvalidInput(
                "orthogonal Fock samples must cover the full mesh and match its basis centres"
                    .into(),
            ));
        }
        let mut blocks = Vec::with_capacity(cells);
        let mut identity = Vec::with_capacity(cells);
        let mut unexpected_component = 0.0_f64;
        let mut scale = 1.0_f64;
        for cell in 0..cells {
            let key = [
                cell / (factors[1] * factors[2]),
                (cell / factors[2]) % factors[1],
                cell % factors[2],
            ];
            let mut block = Mat::<c64>::zeros(n, n);
            for (point, h) in fractional.iter().zip(grid) {
                let angle =
                    -std::f64::consts::TAU * (0..3).map(|a| point[a] * key[a] as f64).sum::<f64>();
                let phase = crate::periodic::complex::unit_phase(angle) / cells as f64;
                for i in 0..n {
                    for j in 0..n {
                        block[(i, j)] += h[(i, j)] * phase;
                    }
                }
            }
            for i in 0..n {
                for j in 0..n {
                    let value = block[(i, j)];
                    unexpected_component =
                        unexpected_component.max(if imaginary { value.re } else { value.im }.abs());
                    scale = scale.max(value.norm());
                }
            }
            blocks.push(Matrix::from_vec(
                n,
                n,
                (0..n)
                    .flat_map(|i| (0..n).map(move |j| (i, j)))
                    .map(|(i, j)| {
                        if imaginary {
                            block[(i, j)].im
                        } else {
                            block[(i, j)].re
                        }
                    })
                    .collect(),
            )?);
            let mut unit = Matrix::zeros(n, n);
            if cell == 0 {
                for i in 0..n {
                    unit[(i, i)] = 1.0;
                }
            }
            identity.push(unit);
        }
        if unexpected_component > 1.0e-10 * scale {
            return Err(GxtbError::InvalidInput(format!(
                "orthogonal Hamiltonian inverse Fourier transform has the wrong time-reversal parity: {unexpected_component:e}"
            )));
        }
        let family = BlochImages::minimum_image(
            &blocks,
            &identity,
            factors,
            primitive_vectors,
            reciprocal,
            fractional,
            centres,
        )?;
        let result = Self {
            blocks: family.fock,
            translations: family.translations,
            imaginary,
        };
        let mut error = 0.0_f64;
        for (point, reference) in fractional.iter().zip(grid) {
            let k = std::array::from_fn(|a| (0..3).map(|b| point[b] * reciprocal[b][a]).sum());
            let actual = result.derivative(k, &[])?;
            for i in 0..n {
                for j in 0..n {
                    error = error.max((actual[(i, j)] - reference[(i, j)]).norm());
                }
            }
        }
        if error > 1.0e-9 * scale {
            return Err(GxtbError::InvalidInput(format!(
                "orthogonal Hamiltonian does not reproduce its SCF grid: {error:e}"
            )));
        }
        Ok(result)
    }

    fn derivative(&self, k: [f64; 3], axes: &[usize]) -> Result<Mat<c64>> {
        if self.imaginary {
            imaginary_bloch_derivative(&self.blocks, &self.translations, k, axes)
        } else {
            hermitian_bloch_derivative(&self.blocks, &self.translations, k, axes)
        }
    }

    pub(crate) fn ao_fock(
        &self,
        overlap: &[Matrix],
        translations: &[[f64; 3]],
        k: [f64; 3],
        axes: &[usize],
    ) -> Result<Mat<c64>> {
        if axes.len() > 2 || axes.iter().any(|a| *a >= 3) {
            return Err(GxtbError::InvalidInput(
                "matched off-grid Fock supports Cartesian k derivatives through second order"
                    .into(),
            ));
        }
        let s = hermitian_bloch_derivative(overlap, translations, k, &[])?;
        let (r, _) = roots(&s)?;
        let h = self.derivative(k, &[])?;
        if axes.is_empty() {
            return hermitian_mo_derivative(&r, &h);
        }
        let a = axes[0];
        let ra = sylvester(
            &r,
            &hermitian_bloch_derivative(overlap, translations, k, &[a])?,
        )?;
        let ha = self.derivative(k, &[a])?;
        if axes.len() == 1 {
            let mut out = hermitian_mo_derivative(&r, &ha)?;
            add_adjoint_pair(&mut out, &triple(&ra, &h, &r), 1.0);
            return Ok(out);
        }
        let b = axes[1];
        let rb = sylvester(
            &r,
            &hermitian_bloch_derivative(overlap, translations, k, &[b])?,
        )?;
        let hb = self.derivative(k, &[b])?;
        let hab = self.derivative(k, &[a, b])?;
        let mut rhs = hermitian_bloch_derivative(overlap, translations, k, &[a, b])?;
        add_adjoint_pair(&mut rhs, &product(&ra, &rb), -1.0);
        let rab = sylvester(&r, &rhs)?;
        let mut out = hermitian_mo_derivative(&r, &hab)?;
        for term in [
            triple(&rab, &h, &r),
            triple(&ra, &hb, &r),
            triple(&ra, &h, &rb),
            triple(&rb, &ha, &r),
        ] {
            add_adjoint_pair(&mut out, &term, 1.0);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn noncommuting_square_root_derivatives_recover_a_known_matrix_polynomial() {
        let r = Mat::from_fn(2, 2, |i, j| c64::new([[1.7, 0.2], [0.2, 1.1]][i][j], 0.0));
        let a = Mat::from_fn(2, 2, |i, j| c64::new([[0.1, 0.3], [0.3, -0.2]][i][j], 0.0));
        let b = Mat::from_fn(2, 2, |i, j| c64::new([[-0.2, 0.1], [0.1, 0.4]][i][j], 0.0));
        let ab = Mat::from_fn(2, 2, |i, j| c64::new([[0.4, -0.1], [-0.1, 0.2]][i][j], 0.0));
        let mut sa = product(&r, &a);
        add(&mut sa, &product(&a, &r), 1.0);
        let actual_a = sylvester(&r, &sa).unwrap();
        // Obtain S_xy independently from S(x,y)=R(x,y)^2. The symmetric
        // stencil is exact for R=r+x*a+y*b+x*y*ab at the origin.
        let step = 0.1;
        let mut sab = Mat::<c64>::zeros(2, 2);
        for (x, y, weight) in [
            (step, step, 1.0),
            (step, -step, -1.0),
            (-step, step, -1.0),
            (-step, -step, 1.0),
        ] {
            let mut polynomial = r.clone();
            add(&mut polynomial, &a, x);
            add(&mut polynomial, &b, y);
            add(&mut polynomial, &ab, x * y);
            add(
                &mut sab,
                &product(&polynomial, &polynomial),
                weight / (4.0 * step * step),
            );
        }
        add(&mut sab, &product(&a, &b), -1.0);
        add(&mut sab, &product(&b, &a), -1.0);
        let actual_ab = sylvester(&r, &sab).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!((actual_a[(i, j)] - a[(i, j)]).norm() < 1.0e-14);
                assert!((actual_ab[(i, j)] - ab[(i, j)]).norm() < 1.0e-13);
            }
        }
    }
}
