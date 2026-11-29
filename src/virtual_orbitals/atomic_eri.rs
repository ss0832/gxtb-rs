// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Exact one-centre Gaussian Coulomb/exchange quadratures using the Laplace
//! expansion (Slater, Phys. Rev. 34, 1293, <https://doi.org/10.1103/PhysRev.34.1293>).
//! Integrating the outer Gaussian analytically gives the finite polynomial
//! below because L_pair-k is an even nonnegative integer. Each radial shell
//! quartet is shared by every magnetic sublevel, including open-shell densities.

use super::ecp::{Mono, half_gamma, harmonics};
use crate::{Result, formula::CoulombShell, matrix::Matrix};
use std::collections::HashMap;

fn fact(n: usize) -> f64 {
    (1..=n).map(|i| i as f64).product()
}
fn sphere(p: [usize; 3]) -> f64 {
    if p.iter().any(|i| i % 2 != 0) {
        return 0.;
    }
    2. * p.iter().map(|i| half_gamma(i + 1)).product::<f64>()
        / half_gamma(p.iter().sum::<usize>() + 3)
}
fn outside(a: usize, b: usize, k: usize, p: f64, q: f64) -> f64 {
    let m = (a - k) / 2;
    let mut sum = 0.;
    for j in 0..=m {
        let n = b + k + 3 + 2 * j;
        sum += p.powi(j as i32) / fact(j) * half_gamma(n) / (p + q).powf(n as f64 * 0.5);
    }
    0.25 * fact(m) / p.powi((m + 1) as i32) * sum
}
#[derive(Clone)]
struct Product {
    l: usize,
    // Sum of Gaussian pair exponents and product of normalized radial weights.
    terms: Vec<(f64, f64)>,
}
impl Product {
    fn new(a: &CoulombShell, b: &CoulombShell) -> Self {
        let radial =
            |l: usize, e: f64| (2. * (2. * e).powf(l as f64 + 1.5) / half_gamma(2 * l + 3)).sqrt();
        let mut terms = vec![];
        for (&p, &c) in a.exponents.iter().zip(&a.coefficients) {
            for (&q, &d) in b.exponents.iter().zip(&b.coefficients) {
                terms.push((
                    p + q,
                    c * d * radial(a.angular_momentum, p) * radial(b.angular_momentum, q),
                ));
            }
        }
        // Many semicore orbitals and symmetric contractions share exponents.
        terms.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut merged: Vec<(f64, f64)> = vec![];
        for (p, c) in terms {
            if let Some(last) = merged.last_mut().filter(|v| v.0 == p) {
                last.1 += c;
            } else {
                merged.push((p, c));
            }
        }
        Self {
            l: a.angular_momentum + b.angular_momentum,
            terms: merged,
        }
    }
}
fn pair(i: usize, j: usize) -> usize {
    let a = i.max(j);
    a * (a + 1) / 2 + i.min(j)
}
fn sorted(i: usize, j: usize) -> (usize, usize) {
    (i.min(j), i.max(j))
}

pub(super) struct AtomicEri {
    radial: Vec<Product>,
    // Integral of Y_i Y_j times the Cartesian powers occurring in P_k(u.v).
    angular: Vec<Vec<Vec<f64>>>,
    weights: Vec<Vec<f64>>,
    indices: Vec<(usize, usize)>,
    radial_cache: HashMap<(usize, usize), Vec<f64>>,
    angular_cache: HashMap<(usize, usize), Vec<f64>>,
}

impl AtomicEri {
    pub fn new(shells: &[CoulombShell]) -> Result<Self> {
        let lmax = shells.iter().map(|s| s.angular_momentum).max().unwrap_or(0);
        let mut ys = Vec::<Vec<Mono>>::new();
        for l in 0..=lmax {
            ys.extend(harmonics(l)?);
        }
        let mut powers = vec![];
        let mut weights = vec![];
        for k in 0..=2 * lmax {
            let mut p = vec![];
            let mut w = vec![];
            for h in 0..=k / 2 {
                let n = k - 2 * h;
                let leg = (-1.0_f64).powi(h as i32) * fact(2 * k - 2 * h)
                    / (2.0_f64.powi(k as i32) * fact(h) * fact(k - h) * fact(n));
                for x in 0..=n {
                    for y in 0..=n - x {
                        let z = n - x - y;
                        p.push([x, y, z]);
                        w.push(leg * fact(n) / (fact(x) * fact(y) * fact(z)));
                    }
                }
            }
            powers.push(p);
            weights.push(w);
        }
        let mut angular = vec![];
        for (i, a) in ys.iter().enumerate() {
            for b in &ys[..=i] {
                angular.push(
                    powers
                        .iter()
                        .map(|ps| {
                            ps.iter()
                                .map(|p| {
                                    a.iter()
                                        .map(|(v, x)| {
                                            b.iter()
                                                .map(|(u, y)| {
                                                    x * y
                                                        * sphere(std::array::from_fn(|d| {
                                                            p[d] + u[d] + v[d]
                                                        }))
                                                })
                                                .sum::<f64>()
                                        })
                                        .sum()
                                })
                                .collect()
                        })
                        .collect(),
                );
            }
        }
        let mut radial = vec![];
        let mut aos = vec![];
        for (i, a) in shells.iter().enumerate() {
            for b in &shells[..=i] {
                radial.push(Product::new(a, b));
            }
            for m in 0..2 * a.angular_momentum + 1 {
                aos.push((i, a.angular_momentum.pow(2) + m));
            }
        }
        let mut indices = vec![];
        for (i, a) in aos.iter().enumerate() {
            for b in &aos[..=i] {
                indices.push((pair(a.0, b.0), pair(a.1, b.1)));
            }
        }
        Ok(Self {
            radial,
            angular,
            weights,
            indices,
            radial_cache: HashMap::new(),
            angular_cache: HashMap::new(),
        })
    }
    pub(super) fn integral(&mut self, i: usize, j: usize, k: usize, l: usize) -> f64 {
        let a = self.indices[pair(i, j)];
        let b = self.indices[pair(k, l)];
        let key = sorted(a.1, b.1);
        let y = self.angular_cache.entry(key).or_insert_with(|| {
            (0..self.weights.len())
                .map(|k| {
                    self.weights[k]
                        .iter()
                        .zip(&self.angular[key.0][k])
                        .zip(&self.angular[key.1][k])
                        .map(|((w, x), y)| w * x * y)
                        .sum::<f64>()
                })
                .collect()
        });
        if y.iter().all(|&value| value == 0.0) {
            return 0.0;
        }
        let key = sorted(a.0, b.0);
        let r = self.radial_cache.entry(key).or_insert_with(|| {
            let a = &self.radial[key.0];
            let b = &self.radial[key.1];
            (0..=a.l.min(b.l))
                .map(|k| {
                    if (a.l - k) % 2 != 0 || (b.l - k) % 2 != 0 {
                        return 0.;
                    }
                    a.terms
                        .iter()
                        .map(|&(p, c)| {
                            b.terms
                                .iter()
                                .map(|&(q, d)| {
                                    c * d
                                        * (outside(a.l, b.l, k, p, q) + outside(b.l, a.l, k, q, p))
                                })
                                .sum::<f64>()
                        })
                        .sum()
                })
                .collect()
        });
        y.iter().zip(r).map(|(a, b)| a * *b).sum()
    }

    pub(super) fn clear_radial_cache(&mut self) {
        self.radial_cache.clear();
    }

    pub fn add_fock(&mut self, f: &mut Matrix, d: &Matrix, spin: &Matrix) {
        for i in 0..f.nrows() {
            for j in 0..=i {
                for k in 0..d.nrows() {
                    for l in 0..d.ncols() {
                        if d[(k, l)] != 0. {
                            f[(i, j)] += d[(k, l)] * self.integral(i, j, k, l);
                        }
                        if spin[(k, l)] != 0. {
                            f[(i, j)] -= spin[(k, l)] * self.integral(i, k, j, l);
                        }
                    }
                }
                f[(j, i)] = f[(i, j)];
            }
        }
    }
}
