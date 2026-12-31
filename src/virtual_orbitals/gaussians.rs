// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! All-electron integrals for the frozen ionic Fock operator.
//! The four-centre recurrence follows L. E. McMurchie and E. R. Davidson,
//! J. Comput. Phys. 26, 218 (1978), <https://doi.org/10.1016/0021-9991(78)90092-X>.
//! Each derivative on the second pair contributes a minus sign because its
//! product centre enters the Coulomb auxiliary through P-Q.

use crate::formula::overlap::{cartesian_primitive_normalization, primitive_overlap_raw};
use crate::formula::{
    CoulombShell, HermiteCoulomb, cartesian_angular_tuples, cartesian_to_spherical_transform,
    hermite_expansion_coefficients, nuclear_attraction_matrix,
};
use crate::matrix::Matrix;
use crate::{Molecule, Result};
use rayon::prelude::*;
use std::f64::consts::PI;

#[derive(Clone, Copy)]
pub(super) struct Term {
    pub exponent: f64,
    pub weight: f64,
    pub angular: [usize; 3],
    pub center: [f64; 3],
}

pub(super) fn functions(shells: &[CoulombShell]) -> Result<Vec<Vec<Term>>> {
    let mut aos = Vec::new();
    for shell in shells {
        let transform = cartesian_to_spherical_transform(shell.angular_momentum)?;
        let tuples = cartesian_angular_tuples(shell.angular_momentum);
        for m in 0..transform.ncols() {
            let mut terms = Vec::new();
            for (row, &angular) in tuples.iter().enumerate() {
                let scale = transform[(row, m)];
                if scale == 0.0 {
                    continue;
                }
                for (&exponent, &c) in shell.exponents.iter().zip(&shell.coefficients) {
                    terms.push(Term {
                        exponent,
                        angular,
                        center: shell.center,
                        weight: c * scale * cartesian_primitive_normalization(exponent, angular),
                    });
                }
            }
            aos.push(terms);
        }
    }
    Ok(aos)
}

pub(super) fn overlap(a: &Term, b: &Term, angular_b: [usize; 3]) -> f64 {
    primitive_overlap_raw(
        a.exponent, a.angular, a.center, b.exponent, angular_b, b.center,
    )
}

/// Exact electronic length-gauge dipole in the real spherical basis. Raising
/// a ket power gives (r-B) and the residual centre-to-origin term restores
/// (r-O). The electron charge supplies the minus sign in atomic units.
pub(super) fn cross_moments(
    left: &[CoulombShell],
    right: &[CoulombShell],
    origin: [f64; 3],
) -> Result<[Matrix; 4]> {
    let bras = functions(left)?;
    let kets = functions(right)?;
    let mut matrices = std::array::from_fn(|_| Matrix::zeros(bras.len(), kets.len()));
    for (i, bra) in bras.iter().enumerate() {
        for (j, ket) in kets.iter().enumerate() {
            for a in bra {
                for b in ket {
                    let s = overlap(a, b, b.angular);
                    matrices[0][(i, j)] += a.weight * b.weight * s;
                    for axis in 0..3 {
                        let mut k = b.angular;
                        k[axis] += 1;
                        matrices[axis + 1][(i, j)] -= a.weight
                            * b.weight
                            * (overlap(a, b, k) + (b.center[axis] - origin[axis]) * s);
                    }
                }
            }
        }
    }
    Ok(matrices)
}

pub(super) fn kinetic(a: &Term, b: &Term, s: f64) -> f64 {
    let l: usize = b.angular.iter().sum();
    let mut t = b.exponent * (2 * l + 3) as f64 * s;
    for axis in 0..3 {
        let mut k = b.angular;
        k[axis] += 2;
        t -= 2.0 * b.exponent.powi(2) * overlap(a, b, k);
        let power = b.angular[axis];
        if power >= 2 {
            k[axis] = power - 2;
            t -= 0.5 * (power * (power - 1)) as f64 * overlap(a, b, k);
        }
    }
    t
}

#[derive(Clone)]
pub(super) struct Pair {
    p: f64,
    center: [f64; 3],
    order: usize,
    hermites: Vec<([usize; 3], f64)>,
}

impl Pair {
    pub(super) fn new(a: &Term, b: &Term) -> Result<Self> {
        let p = a.exponent + b.exponent;
        let center =
            std::array::from_fn(|d| (a.exponent * a.center[d] + b.exponent * b.center[d]) / p);
        let mut e = [Vec::new(), Vec::new(), Vec::new()];
        for d in 0..3 {
            e[d] = hermite_expansion_coefficients(
                a.angular[d],
                b.angular[d],
                a.exponent,
                b.exponent,
                a.center[d],
                b.center[d],
            )?;
        }
        let mut hermites = Vec::new();
        for (t, &x) in e[0].iter().enumerate() {
            for (u, &y) in e[1].iter().enumerate() {
                for (v, &z) in e[2].iter().enumerate() {
                    let weight = a.weight * b.weight * x * y * z;
                    if weight != 0.0 {
                        hermites.push(([t, u, v], weight));
                    }
                }
            }
        }
        Ok(Self {
            p,
            center,
            order: a.angular.iter().chain(&b.angular).sum(),
            hermites,
        })
    }

    /// Sum Hermite coefficients that multiply the same Gaussian product.
    /// A derivative can generate several angular shifts at the same
    /// centre and exponent. Combining them shares their Coulomb recurrence.
    pub fn combine_products(pairs: Vec<Self>) -> Vec<Self> {
        let mut by_product = std::collections::HashMap::<[u64; 4], usize>::new();
        let mut output: Vec<Self> = Vec::new();
        for pair in pairs {
            let [x, y, z] = pair.center.map(f64::to_bits);
            let product = [pair.p.to_bits(), x, y, z];
            if let Some(&index) = by_product.get(&product) {
                let existing = &mut output[index];
                existing.order = existing.order.max(pair.order);
                for (angular, coefficient) in pair.hermites {
                    if let Some((_, weight)) = existing
                        .hermites
                        .iter_mut()
                        .find(|(powers, _)| *powers == angular)
                    {
                        *weight += coefficient;
                    } else {
                        existing.hermites.push((angular, coefficient));
                    }
                }
            } else {
                by_product.insert(product, output.len());
                output.push(pair);
            }
        }
        for pair in &mut output {
            pair.hermites.retain(|(_, weight)| *weight != 0.0);
        }
        output
    }

    pub fn scaled(&self, weight: f64) -> Self {
        let mut product = self.clone();
        for (_, coefficient) in &mut product.hermites {
            *coefficient *= weight;
        }
        product
    }
}

pub(super) fn eri(ab: &[Pair], cd: &[Pair]) -> Result<f64> {
    let mut integral = 0.0;
    for a in ab {
        for b in cd {
            let rho = a.p * b.p / (a.p + b.p);
            let displacement = std::array::from_fn(|d| a.center[d] - b.center[d]);
            if a.hermites.is_empty() || b.hermites.is_empty() {
                continue;
            }
            if a.order + b.order == 0 {
                let x = rho * displacement.iter().map(|v| v * v).sum::<f64>();
                let mut boys = [0.0];
                crate::formula::boys_function_table(0, x, &mut boys)?;
                integral += 2.0 * PI.powf(2.5) * a.hermites[0].1 * b.hermites[0].1 * boys[0]
                    / (a.p * b.p * (a.p + b.p).sqrt());
                continue;
            }
            // At coincident product centres only even Hermite derivatives
            // survive. R_{2i,2j,2k}(0) follows from F_n(0)=1/(2n+1).
            let same_center = displacement == [0.; 3];
            let r = if same_center {
                None
            } else {
                Some(HermiteCoulomb::build_eri(
                    a.order + b.order,
                    rho,
                    displacement,
                )?)
            };
            let mut sum = 0.0;
            for &(i, ea) in &a.hermites {
                for &(j, eb) in &b.hermites {
                    let sign = if (j[0] + j[1] + j[2]) % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    let [x, y, z] = std::array::from_fn(|d| i[d] + j[d]);
                    let auxiliary = if let Some(r) = &r {
                        r.at(x, y, z)
                    } else {
                        if (x | y | z) & 1 != 0 {
                            continue;
                        }
                        let n = (x + y + z) / 2;
                        let factors = [x, y, z]
                            .into_iter()
                            .map(|v| (1..v).step_by(2).product::<usize>())
                            .product::<usize>();
                        factors as f64 * (-2. * rho).powi(n as i32) / (2 * n + 1) as f64
                    };
                    sum += sign * ea * eb * auxiliary;
                }
            }
            integral += 2.0 * PI.powf(2.5) * sum / (a.p * b.p * (a.p + b.p).sqrt());
        }
    }
    Ok(integral)
}

#[cfg(test)]
#[test]
fn displaced_p_quartets_match_independent_ssss_derivatives() {
    let alpha = [0.4, 0.7, 0.3, 0.8];
    let centers = [
        [-0.7, 0.1, 0.6],
        [0.5, 0.4, -0.2],
        [0.1, -0.3, -0.5],
        [-0.3, 0.6, 0.2],
    ];
    // Integrate F0 directly rather than using the Boys recursion under test.
    let independent = |c: [[f64; 3]; 4]| {
        let pair = |i: usize, j: usize| {
            let p = alpha[i] + alpha[j];
            let r2: f64 = (0..3).map(|d| (c[i][d] - c[j][d]).powi(2)).sum();
            let center: [f64; 3] =
                std::array::from_fn(|d| (alpha[i] * c[i][d] + alpha[j] * c[j][d]) / p);
            let overlap = (2.0 * (alpha[i] * alpha[j]).sqrt() / p).powf(1.5)
                * (-alpha[i] * alpha[j] * r2 / p).exp();
            (p, center, overlap)
        };
        let (p, a, sab) = pair(0, 1);
        let (q, b, scd) = pair(2, 3);
        let rho = p * q / (p + q);
        let x = rho * (0..3).map(|d| (a[d] - b[d]).powi(2)).sum::<f64>();
        let mut integral = 0.0;
        for j in 0..=128 {
            let weight = if j == 0 || j == 128 {
                1.0
            } else if j % 2 == 0 {
                2.0
            } else {
                4.0
            };
            integral += weight * (-x * (f64::from(j) / 128.0).powi(2)).exp();
        }
        2.0 * (rho / PI).sqrt() * sab * scd * integral / (3.0 * 128.0)
    };
    let term = |i: usize, axis: Option<usize>| {
        let mut angular = [0; 3];
        if let Some(d) = axis {
            angular[d] = 1;
        }
        Term {
            exponent: alpha[i],
            weight: cartesian_primitive_normalization(alpha[i], angular),
            center: centers[i],
            angular,
        }
    };
    let stencil = [(-2., 1.), (-1., -8.), (1., 8.), (2., -1.)];
    for d in 0..3 {
        for e in 0..3 {
            let ab = Pair::new(&term(0, Some(d)), &term(1, None)).unwrap();
            let cd = Pair::new(&term(2, Some(e)), &term(3, None)).unwrap();
            let actual = eri(&[ab], &[cd]).unwrap();
            let h = 0.003;
            let mut derivative = 0.0;
            for (i, wi) in stencil {
                for (j, wj) in stencil {
                    let mut displaced = centers;
                    displaced[0][d] += i * h;
                    displaced[2][e] += j * h;
                    derivative += wi * wj * independent(displaced);
                }
            }
            let expected = derivative / (144.0 * h * h * (alpha[0] * alpha[2]).sqrt());
            assert!(
                (actual - expected).abs() < 2e-9,
                "{d},{e}: {actual} vs {expected}"
            );
        }
    }
}

#[cfg(test)]
#[test]
fn four_center_f_quartet_matches_all_pyscf_spherical_components() {
    let centers = [
        [0.; 3],
        [0.4, 0.2, -0.6],
        [0.2, -0.7, 0.3],
        [-0.5, 0.1, 0.8],
    ];
    let shells: Vec<_> = centers
        .into_iter()
        .enumerate()
        .map(|(i, center)| CoulombShell {
            angular_momentum: 3,
            center,
            ao_offset: 7 * i,
            exponents: vec![0.4 + 0.1 * i as f64],
            coefficients: vec![1.],
        })
        .collect();
    let aos = functions(&shells).unwrap();
    let products = |i: usize, j: usize| {
        let mut v = vec![];
        for a in &aos[i] {
            for b in &aos[j] {
                v.push(Pair::new(a, b).unwrap());
            }
        }
        v
    };
    let oracle: Vec<f64> = include_str!("../../tests/fixtures/ionic_core/four_center_ffff.tsv")
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let mut max: f64 = 0.;
    for i in 0..7 {
        for j in 0..7 {
            let ab = products(i, j + 7);
            for k in 0..7 {
                for l in 0..7 {
                    let cd = products(k + 14, l + 21);
                    let reference = oracle[343 * i + 49 * j + 7 * k + l];
                    max = max.max((eri(&ab, &cd).unwrap() - reference).abs());
                }
            }
        }
    }
    assert!(max < 3e-12, "four-centre ffff error {max:e}");
}

pub(super) fn pair_index(i: usize, j: usize) -> usize {
    let (a, b) = (i.max(j), i.min(j));
    a * (a + 1) / 2 + b
}

pub(super) struct Integrals {
    pub overlap: Matrix,
    pub core: Matrix,
    products: Vec<Vec<Pair>>,
    atomic: Option<Vec<CoulombShell>>,
}

impl Integrals {
    pub fn build(molecule: &Molecule, shells: &[CoulombShell], occupied: bool) -> Result<Self> {
        let atomic = (occupied
            && molecule.len() == 1
            && shells
                .iter()
                .all(|s| s.center == molecule.atoms()[0].position))
        .then(|| shells.to_vec());
        let occupied = occupied && atomic.is_none();
        let aos = functions(shells)?;
        let n = aos.len();
        let mut s = Matrix::zeros(n, n);
        let mut h = Matrix::zeros(n, n);
        let mut products = Vec::new();
        for (i, bra) in aos.iter().enumerate() {
            for (j, ket) in aos[..=i].iter().enumerate() {
                let mut pairs = Vec::new();
                for a in bra {
                    for b in ket {
                        let weight = a.weight * b.weight;
                        let ov = overlap(a, b, b.angular);
                        s[(i, j)] += weight * ov;
                        h[(i, j)] += weight * kinetic(a, b, ov);
                        if occupied {
                            pairs.push(Pair::new(a, b)?);
                        }
                    }
                }
                if occupied {
                    products.push(pairs);
                }
                s[(j, i)] = s[(i, j)];
                h[(j, i)] = h[(i, j)];
            }
        }
        for atom in molecule.atoms() {
            let mut charge = f64::from(atom.atomic_number);
            if atom.atomic_number >= 11 {
                let potential = super::ecp::potential(atom.atomic_number)?;
                charge -= potential.ncore as f64;
                h.add_scaled_assign(&super::ecp::matrix(potential, atom.position, shells)?, 1.)?;
            }
            h.add_scaled_assign(&nuclear_attraction_matrix(shells, atom.position)?, -charge)?;
        }
        Ok(Self {
            overlap: s,
            core: h,
            products,
            atomic,
        })
    }

    pub fn fock(&self, density: &Matrix, spin_density: &Matrix) -> Result<Matrix> {
        let mut f = self.core.clone();
        self.add_repulsion_fock(&mut f, density, spin_density)?;
        Ok(f)
    }

    pub(super) fn add_repulsion_fock(
        &self,
        f: &mut Matrix,
        density: &Matrix,
        spin_density: &Matrix,
    ) -> Result<()> {
        if let Some(shells) = &self.atomic {
            super::atomic_eri::AtomicEri::new(shells)?.add_fock(f, density, spin_density);
            return Ok(());
        }
        if self.products.is_empty() {
            return Ok(());
        }
        // Rows are independent. Each entry keeps the serial accumulation
        // order over (k, l), so the parallel contraction is bit-identical to
        // the row-by-row loop it replaces. Zero density entries never
        // contributed and are skipped up front.
        let n = density.nrows();
        let coulomb: Vec<(usize, usize, f64, f64)> = (0..n)
            .flat_map(|k| (0..density.ncols()).map(move |l| (k, l)))
            .filter(|&(k, l)| density[(k, l)] != 0.0 || spin_density[(k, l)] != 0.0)
            .map(|(k, l)| (k, l, density[(k, l)], spin_density[(k, l)]))
            .collect();
        let rows = (0..f.nrows())
            .into_par_iter()
            .map(|i| -> Result<Vec<f64>> {
                // Contract one AO row at a time, without retaining a quartic ERI tensor.
                let mut cache = std::collections::HashMap::new();
                let mut get = |a: usize, b: usize| -> Result<f64> {
                    let key = (a.min(b), a.max(b));
                    if let Some(&v) = cache.get(&key) {
                        return Ok(v);
                    }
                    let value = eri(&self.products[key.0], &self.products[key.1])?;
                    cache.insert(key, value);
                    Ok(value)
                };
                let mut row = Vec::with_capacity(i + 1);
                for j in 0..=i {
                    let mut value = f[(i, j)];
                    for &(k, l, d, sd) in &coulomb {
                        if d != 0.0 {
                            value += d * get(pair_index(i, j), pair_index(k, l))?;
                        }
                        if sd != 0.0 {
                            value -= sd * get(pair_index(i, k), pair_index(j, l))?;
                        }
                    }
                    row.push(value);
                }
                Ok(row)
            })
            .collect::<Vec<_>>();
        for (i, row) in rows.into_iter().enumerate() {
            for (j, value) in row?.into_iter().enumerate() {
                f[(i, j)] = value;
                f[(j, i)] = value;
            }
        }
        Ok(())
    }

    /// Pack all unique AO ERIs for repeated SCF and response contractions.
    pub(super) fn packed_repulsion(&self) -> Result<PackedRepulsion> {
        let n = self.overlap.nrows();
        let pairs: Vec<_> = (0..n).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
        let len = packed_bytes(n)
            .and_then(|bytes| usize::try_from(bytes / 8).ok())
            .ok_or_else(|| super::invalid("too many AOs for packed integrals"))?;
        let mut values = crate::memory::reserve("the packed electron-repulsion integrals", len)?;
        if let Some(shells) = &self.atomic {
            let mut atomic = super::atomic_eri::AtomicEri::new(shells)?;
            for (ij, &(i, j)) in pairs.iter().enumerate() {
                for &(k, l) in &pairs[..=ij] {
                    values.push(atomic.integral(i, j, k, l));
                }
            }
        } else {
            pack_rows(&mut values, len, pairs.len(), |ij, kl| {
                eri(&self.products[ij], &self.products[kl])
            })?;
        }
        PackedRepulsion::from_values(n, values)
    }
}

/// Bytes of the packed integrals over `n` AOs with their eightfold symmetry.
pub(super) fn packed_bytes(n: usize) -> Option<u64> {
    let n = n as u64;
    let pairs = n.checked_mul(n.checked_add(1)?)? / 2;
    (pairs.checked_mul(pairs.checked_add(1)?)? / 2).checked_mul(8)
}

/// Fill the lower triangle over `pairs` orbital pairs in place. The rows are
/// independent, and each is written to its own part of the reserved storage.
pub(super) fn pack_rows(
    values: &mut Vec<f64>,
    len: usize,
    pairs: usize,
    integral: impl Fn(usize, usize) -> Result<f64> + Sync,
) -> Result<()> {
    values.resize(len, 0.0);
    let mut rows = Vec::with_capacity(pairs);
    let mut rest = values.as_mut_slice();
    for ij in 0..pairs {
        let (row, tail) = rest.split_at_mut(ij + 1);
        rows.push(row);
        rest = tail;
    }
    let outcomes = rows
        .into_par_iter()
        .enumerate()
        .map(|(ij, row)| -> Result<()> {
            for (kl, value) in row.iter_mut().enumerate() {
                *value = integral(ij, kl)?;
            }
            Ok(())
        })
        .collect::<Vec<_>>();
    outcomes.into_iter().collect()
}

pub(super) struct PackedRepulsion {
    values: Vec<f64>,
    pairs: Vec<usize>,
}

impl PackedRepulsion {
    pub(super) fn from_values(n: usize, values: Vec<f64>) -> Result<Self> {
        if values.iter().any(|v| !v.is_finite()) {
            return Err(super::invalid(
                "the augmented electron-repulsion integrals are non-finite",
            ));
        }
        let pairs = (0..n)
            .flat_map(|i| (0..n).map(move |j| pair_index(i, j)))
            .collect();
        Ok(Self { values, pairs })
    }

    pub(super) fn get(&self, n: usize, p: usize, q: usize, r: usize, s: usize) -> f64 {
        self.values[pair_index(self.pairs[p * n + q], self.pairs[r * n + s])]
    }

    /// Congruence in the symmetric orbital-pair basis. Off-diagonal AO pairs
    /// carry both products of the corresponding orbital coefficients.
    pub(super) fn project(&self, coefficients: &Matrix) -> Result<Self> {
        let nao = coefficients.nrows();
        let norb = coefficients.ncols();
        let ao_pairs: Vec<_> = (0..nao)
            .flat_map(|a| (0..=a).map(move |b| (a, b)))
            .collect();
        let mo_pairs: Vec<_> = (0..norb)
            .flat_map(|p| (0..=p).map(move |q| (p, q)))
            .collect();
        let mut coulomb = Matrix::zeros(ao_pairs.len(), ao_pairs.len());
        for i in 0..ao_pairs.len() {
            for j in 0..=i {
                let integral = self.values[pair_index(i, j)];
                coulomb[(i, j)] = integral;
                coulomb[(j, i)] = integral;
            }
        }
        let mut mixing = Matrix::zeros(ao_pairs.len(), mo_pairs.len());
        for (i, &(a, b)) in ao_pairs.iter().enumerate() {
            for (j, &(p, q)) in mo_pairs.iter().enumerate() {
                mixing[(i, j)] = coefficients[(a, p)] * coefficients[(b, q)];
                if a != b {
                    mixing[(i, j)] += coefficients[(b, p)] * coefficients[(a, q)];
                }
            }
        }
        let projected = mixing.transpose_mul(&coulomb.mul(&mixing)?)?;
        let mut values = Vec::with_capacity(mo_pairs.len() * (mo_pairs.len() + 1) / 2);
        for i in 0..mo_pairs.len() {
            for j in 0..=i {
                values.push(0.5 * (projected[(i, j)] + projected[(j, i)]));
            }
        }
        Self::from_values(norb, values)
    }

    /// Coulomb from the summed density and exchange from each spin density.
    /// The exchange contraction preserves the order of the density indices,
    /// including its antisymmetric component in time-dependent response.
    pub(super) fn spin_actions(&self, alpha: &Matrix, beta: &Matrix) -> [Matrix; 2] {
        let n = alpha.nrows();
        let mut actions = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
        let nonzero: Vec<_> = alpha
            .data()
            .iter()
            .zip(beta.data())
            .enumerate()
            .filter_map(|(kl, (&da, &db))| {
                (da != 0.0 || db != 0.0).then_some((kl, kl / n, kl % n, da, db))
            })
            .collect();
        for i in 0..n {
            let irow = &self.pairs[i * n..(i + 1) * n];
            for j in 0..n {
                let jrow = &self.pairs[j * n..(j + 1) * n];
                let ij = irow[j];
                let mut coulomb = 0.0;
                let mut exchange = [0.0; 2];
                for &(kl, k, l, da, db) in &nonzero {
                    coulomb += (da + db) * self.values[pair_index(ij, self.pairs[kl])];
                    let value = self.values[pair_index(irow[k], jrow[l])];
                    exchange[0] += da * value;
                    exchange[1] += db * value;
                }
                for spin in 0..2 {
                    actions[spin][(i, j)] = coulomb - exchange[spin];
                }
            }
        }
        actions
    }
}

#[cfg(test)]
#[test]
fn parallel_repulsion_fock_is_bit_identical_to_the_serial_row_contraction() {
    use crate::Atom;
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.3, -0.2, 1.4],
            },
        ],
        0,
    )
    .unwrap();
    let shell = |l: usize, c: [f64; 3], a: f64, offset: usize| CoulombShell {
        angular_momentum: l,
        center: c,
        ao_offset: offset,
        exponents: vec![a, 0.4 * a],
        coefficients: vec![0.7, 0.4],
    };
    let shells = vec![
        shell(0, [0.0; 3], 1.1, 0),
        shell(1, [0.0; 3], 0.8, 1),
        shell(0, [0.3, -0.2, 1.4], 0.9, 4),
        shell(2, [0.3, -0.2, 1.4], 0.6, 5),
    ];
    let integrals = Integrals::build(&molecule, &shells, true).unwrap();
    let n = integrals.overlap.nrows();
    let mut density = Matrix::zeros(n, n);
    let mut spin = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            // Zero rows and columns, as for the unoccupied added shells.
            if i < 6 && j < 6 {
                density[(i, j)] = 0.1 + 0.03 * ((i * 5 + j * 3) % 7) as f64;
                spin[(i, j)] = 0.05 + 0.02 * ((i * 3 + j * 5) % 5) as f64;
            }
        }
    }
    density.symmetrize();
    spin.symmetrize();
    let parallel = integrals.fock(&density, &spin).unwrap();
    // The serial contraction the parallel rows replace.
    let mut serial = integrals.core.clone();
    let mut cache = std::collections::HashMap::new();
    for i in 0..n {
        cache.clear();
        let mut get = |a: usize, b: usize| -> f64 {
            let key = (a.min(b), a.max(b));
            *cache
                .entry(key)
                .or_insert_with(|| eri(&integrals.products[key.0], &integrals.products[key.1]).unwrap())
        };
        for j in 0..=i {
            for k in 0..n {
                for l in 0..n {
                    if density[(k, l)] != 0.0 {
                        serial[(i, j)] += density[(k, l)] * get(pair_index(i, j), pair_index(k, l));
                    }
                    if spin[(k, l)] != 0.0 {
                        serial[(i, j)] -= spin[(k, l)] * get(pair_index(i, k), pair_index(j, l));
                    }
                }
            }
            serial[(j, i)] = serial[(i, j)];
        }
    }
    for (a, b) in parallel.data().iter().zip(serial.data()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
