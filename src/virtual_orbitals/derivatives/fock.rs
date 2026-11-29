// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Physical Hartree–Fock Fock derivative in a moving Gaussian basis. The
//! integral and relaxed-density contributions follow the finite-basis
//! variational operator of Roothaan, <https://doi.org/10.1103/RevModPhys.23.69>.

use super::gaussian::{
    OrbitalTerms, PairResponse, ShellResponse, attraction_integral, basis_response,
    kinetic_integral, mixed_basis_response, overlap_integral, two_center_derivative,
    two_center_mixed_derivative,
};
use super::metric::MatrixMotion;
use crate::formula::CoulombShell;
use crate::matrix::Matrix;
use crate::virtual_orbitals::{
    ecp,
    gaussians::{Integrals, PackedRepulsion, Term, pair_index},
};
use crate::{Molecule, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::RwLock;

type RepulsionDerivative = fn(&PairResponse, &PairResponse) -> Result<f64>;
const MAX_CACHED_DERIVATIVE_INTEGRALS: usize = 1 << 18;

pub(in crate::virtual_orbitals) struct FockGeometry {
    pub overlap: Matrix,
    one_electron: Matrix,
    pairs: Vec<PairResponse>,
    repulsion_derivative: RepulsionDerivative,
    cache: Vec<RwLock<HashMap<usize, f64>>>,
}

impl FockGeometry {
    pub fn one_electron(&self) -> &Matrix {
        &self.one_electron
    }

    pub fn spin_repulsion(&self, alpha: &Matrix, beta: &Matrix) -> Result<[Matrix; 2]> {
        let mut total = alpha.clone();
        total.add_assign(beta)?;
        Ok([
            self.repulsion_action(&total, alpha)?,
            self.repulsion_action(&total, beta)?,
        ])
    }

    pub fn packed_repulsion(&self) -> Result<PackedRepulsion> {
        // Every entry is visited only once when building the dense operator.
        let rows = (0..self.pairs.len())
            .into_par_iter()
            .map(|ij| {
                (0..=ij)
                    .map(|kl| (self.repulsion_derivative)(&self.pairs[ij], &self.pairs[kl]))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        PackedRepulsion::from_values(self.overlap.nrows(), rows.into_iter().flatten().collect())
    }

    /// Share physical ERI derivatives between the Coulomb and exchange
    /// contractions, their spin channels and multiple relaxed densities.
    /// Sparse storage retains only the integrals those contractions use.
    fn integral(&self, a: usize, b: usize) -> Result<f64> {
        let (a, b) = (a.min(b), a.max(b));
        let row = &self.cache[a];
        if let Some(&value) = row.read().expect("Gaussian derivative cache").get(&b) {
            return Ok(value);
        }
        let value = (self.repulsion_derivative)(&self.pairs[a], &self.pairs[b])?;
        let mut row = row.write().expect("Gaussian derivative cache");
        if row.len() < MAX_CACHED_DERIVATIVE_INTEGRALS / self.cache.len() {
            row.insert(b, value);
        }
        Ok(value)
    }

    pub fn build(
        molecule: &Molecule,
        shells: &[CoulombShell],
        aos: &[Vec<Term>],
        shell_response: &[ShellResponse],
        coordinate: usize,
        occupied: bool,
    ) -> Result<Self> {
        let response = basis_response(shells, aos, shell_response, [0.0; 3])?;
        let mut overlap = two_center_derivative(aos, aos, &response, &response, overlap_integral)?;
        overlap.symmetrize();
        let mut one_electron =
            two_center_derivative(aos, aos, &response, &response, kinetic_integral)?;
        let n = aos.len();
        for (atom_index, atom) in molecule.atoms().iter().enumerate() {
            let mut operator_velocity = [0.0; 3];
            if coordinate / 3 == atom_index {
                operator_velocity[coordinate % 3] = 1.0;
            }
            let shifted = basis_response(shells, aos, shell_response, operator_velocity)?;
            let mut charge = f64::from(atom.atomic_number);
            if atom.atomic_number >= 11 {
                let potential = ecp::potential(atom.atomic_number)?;
                charge -= potential.ncore as f64;
                if shifted.iter().any(|ao| !ao.is_empty()) {
                    let mut blocks = aos.to_vec();
                    blocks.extend(shifted.iter().cloned());
                    let cross = ecp::matrix_from_terms(potential, atom.position, shells, &blocks)?;
                    for i in 0..n {
                        for j in 0..n {
                            one_electron[(i, j)] += cross[(i + n, j)] + cross[(i, j + n)];
                        }
                    }
                }
            }
            let point = two_center_derivative(aos, aos, &shifted, &shifted, |a, b| {
                attraction_integral(a, b, atom.position)
            })?;
            one_electron.add_scaled_assign(&point, -charge)?;
        }
        one_electron.symmetrize();
        let pairs = if occupied {
            let indices: Vec<_> = (0..n).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
            let orbital = |i: usize| OrbitalTerms {
                value: &aos[i],
                x: &response[i],
                y: &[],
                xy: &[],
            };
            indices
                .into_par_iter()
                .map(|(i, j)| PairResponse::new(orbital(i), orbital(j)))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let cache = (0..pairs.len()).map(|_| RwLock::default()).collect();
        Ok(Self {
            overlap,
            one_electron,
            pairs,
            repulsion_derivative: PairResponse::repulsion_derivative,
            cache,
        })
    }

    /// `h′ + J′[Pα+Pβ] − K′[Pσ] + J[Pα′+Pβ′] − K[Pσ′]`, using the
    /// standard ionic solver's physical Gaussian operator for density response.
    #[cfg(test)]
    pub fn relaxed_fock(
        &self,
        value_integrals: &Integrals,
        total: &Matrix,
        active: &Matrix,
        dtotal: &Matrix,
        dactive: &Matrix,
    ) -> Result<Matrix> {
        let mut fock = self.one_electron.clone();
        fock.add_assign(&self.repulsion_action(total, active)?)?;
        value_integrals.add_repulsion_fock(&mut fock, dtotal, dactive)?;
        Ok(fock)
    }

    fn repulsion_action(&self, total: &Matrix, active: &Matrix) -> Result<Matrix> {
        let mut fock = Matrix::zeros(self.overlap.nrows(), self.overlap.ncols());
        if self.pairs.is_empty() {
            return Ok(fock);
        }
        let density: Vec<_> = (0..total.nrows())
            .flat_map(|k| (0..total.ncols()).map(move |l| (k, l)))
            .filter_map(|(k, l)| {
                let (p, s) = (total[(k, l)], active[(k, l)]);
                (p != 0.0 || s != 0.0).then_some((k, l, p, s))
            })
            .collect();
        let rows = (0..fock.nrows())
            .into_par_iter()
            .map(|i| {
                (0..=i)
                    .map(|j| {
                        let mut value = 0.0;
                        for &(k, l, total, spin) in &density {
                            if total != 0.0 {
                                value +=
                                    total * self.integral(pair_index(i, j), pair_index(k, l))?;
                            }
                            if spin != 0.0 {
                                value -=
                                    spin * self.integral(pair_index(i, k), pair_index(j, l))?;
                            }
                        }
                        Ok(value)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        for (i, row) in rows.into_iter().enumerate() {
            for (j, value) in row.into_iter().enumerate() {
                fock[(i, j)] = value;
                fock[(j, i)] = fock[(i, j)];
            }
        }
        Ok(fock)
    }

    pub fn build_mixed(
        molecule: &Molecule,
        shells: &[CoulombShell],
        aos: &[Vec<Term>],
        x: &[ShellResponse],
        y: &[ShellResponse],
        xy: &[Vec<f64>],
        coordinates: [usize; 2],
        occupied: bool,
    ) -> Result<Self> {
        let zeros = [0.0; 3];
        let dx = basis_response(shells, aos, x, zeros)?;
        let dy = basis_response(shells, aos, y, zeros)?;
        let dxy = mixed_basis_response(shells, aos, x, y, xy, zeros, zeros)?;
        let terms = orbital_terms(aos, &dx, &dy, &dxy);
        let mut overlap = two_center_mixed_derivative(&terms, &terms, overlap_integral)?;
        overlap.symmetrize();
        let mut one_electron = two_center_mixed_derivative(&terms, &terms, kinetic_integral)?;
        let n = aos.len();
        for (atom_index, atom) in molecule.atoms().iter().enumerate() {
            let [vx, vy] = coordinates.map(|coordinate| {
                let mut v = [0.0; 3];
                if coordinate / 3 == atom_index {
                    v[coordinate % 3] = 1.0;
                }
                v
            });
            let ax = basis_response(shells, aos, x, vx)?;
            let ay = basis_response(shells, aos, y, vy)?;
            let axy = mixed_basis_response(shells, aos, x, y, xy, vx, vy)?;
            let shifted = orbital_terms(aos, &ax, &ay, &axy);
            let mut charge = f64::from(atom.atomic_number);
            if atom.atomic_number >= 11 {
                let potential = ecp::potential(atom.atomic_number)?;
                charge -= potential.ncore as f64;
                let mut blocks = aos.to_vec();
                blocks.extend(ax.iter().cloned());
                blocks.extend(ay.iter().cloned());
                blocks.extend(axy.iter().cloned());
                let integral = ecp::matrix_from_terms(potential, atom.position, shells, &blocks)?;
                for i in 0..n {
                    for j in 0..n {
                        one_electron[(i, j)] += integral[(i + 3 * n, j)]
                            + integral[(i + n, j + 2 * n)]
                            + integral[(i + 2 * n, j + n)]
                            + integral[(i, j + 3 * n)];
                    }
                }
            }
            let point = two_center_mixed_derivative(&shifted, &shifted, |a, b| {
                attraction_integral(a, b, atom.position)
            })?;
            one_electron.add_scaled_assign(&point, -charge)?;
        }
        one_electron.symmetrize();
        let pairs = if occupied {
            let indices: Vec<_> = (0..n).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
            indices
                .into_par_iter()
                .map(|(i, j)| PairResponse::new(terms[i], terms[j]))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let cache = (0..pairs.len()).map(|_| RwLock::default()).collect();
        Ok(Self {
            overlap,
            one_electron,
            pairs,
            repulsion_derivative: PairResponse::repulsion_mixed_derivative,
            cache,
        })
    }

    fn contracted_pair(&self, weight: impl Fn(usize, usize) -> f64) -> PairResponse {
        let n = self.overlap.nrows();
        let lower = (0..n).flat_map(|i| (0..=i).map(move |j| (i, j)));
        PairResponse::contracted(self.pairs.iter().zip(lower).map(|(pair, (i, j))| {
            let value = if i == j {
                weight(i, j)
            } else {
                weight(i, j) + weight(j, i)
            };
            (pair, value)
        }))
    }

    /// Apply the first relaxed Fock derivative to a fixed root. Form the
    /// trial–root and trial–occupied product densities before evaluating
    /// the derivative of the Coulomb and exchange terms.
    pub fn relaxed_action(
        &self,
        value_integrals: &Integrals,
        total: &Matrix,
        total_first: &Matrix,
        active_first: &Matrix,
        orbitals: &Matrix,
        root: &Matrix,
    ) -> Result<Matrix> {
        let mut one_electron = self.one_electron.clone();
        value_integrals.add_repulsion_fock(&mut one_electron, total_first, active_first)?;
        let mut action = one_electron.mul(root)?;
        if self.pairs.is_empty() {
            return Ok(action);
        }
        let occupied_total = self.contracted_pair(|i, j| total[(i, j)]);
        let exchange = (0..orbitals.ncols())
            .map(|k| self.contracted_pair(|i, j| root[(i, 0)] * orbitals[(j, k)]))
            .collect::<Vec<_>>();
        let n = root.nrows();
        let values = (0..n)
            .into_par_iter()
            .map(|i| {
                let trial = |column: &Matrix, k: usize| {
                    PairResponse::contracted(
                        (0..n).map(|j| (&self.pairs[pair_index(i, j)], column[(j, k)])),
                    )
                };
                let mut value = trial(root, 0).repulsion_derivative(&occupied_total)?;
                for (k, term) in exchange.iter().enumerate() {
                    value -= trial(orbitals, k).repulsion_derivative(term)?;
                }
                Ok(value)
            })
            .collect::<Result<Vec<_>>>()?;
        for (i, value) in values.into_iter().enumerate() {
            action[(i, 0)] += value;
        }
        Ok(action)
    }

    pub fn relaxed_expectation(
        &self,
        total: &Matrix,
        total_first: &Matrix,
        occupied: &Matrix,
        occupied_first: &Matrix,
        root: &Matrix,
    ) -> Result<f64> {
        let one_electron = root.transpose_mul(&self.one_electron.mul(root)?)?[(0, 0)];
        if self.pairs.is_empty() {
            return Ok(one_electron);
        }
        let density = self.contracted_pair(|i, j| root[(i, 0)] * root[(j, 0)]);
        let occupied_total = self.contracted_pair(|i, j| total[(i, j)]);
        let induced_total = self.contracted_pair(|i, j| total_first[(i, j)]);
        let coulomb =
            density.repulsion_derivative(&occupied_total)? + density.repulsion(&induced_total)?;
        let exchange = (0..occupied.ncols())
            .into_par_iter()
            .map(|k| {
                let pair = self.contracted_pair(|i, j| root[(i, 0)] * occupied[(j, k)]);
                let induced = self.contracted_pair(|i, j| root[(i, 0)] * occupied_first[(j, k)]);
                Ok(pair.repulsion_derivative(&pair)? + 2.0 * pair.repulsion(&induced)?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(one_electron + coulomb - exchange.into_iter().sum::<f64>())
    }

    /// Contract the mixed relaxed Fock with the fixed attachment orbital.
    /// Occupied-frame products and the root are folded into the Gaussian
    /// product densities before the Coulomb recurrence.
    pub fn mixed_relaxed_expectation(
        &self,
        x: &Self,
        y: &Self,
        total: &MatrixMotion,
        active_orbitals: &MatrixMotion,
        root: &Matrix,
    ) -> Result<f64> {
        let mut expectation = root.transpose_mul(&self.one_electron.mul(root)?)?[(0, 0)];
        if self.pairs.is_empty() {
            return Ok(expectation);
        }
        let root_density =
            |geometry: &Self| geometry.contracted_pair(|i, j| root[(i, 0)] * root[(j, 0)]);
        let [root_xy, root_x, root_y] = [root_density(self), root_density(x), root_density(y)];
        for (geometry, density, bra) in [
            (self, &total.value, &root_xy),
            (x, &total.y, &root_x),
            (y, &total.x, &root_y),
        ] {
            let ket = geometry.contracted_pair(|i, j| density[(i, j)]);
            expectation += (geometry.repulsion_derivative)(bra, &ket)?;
        }
        let ket = self.contracted_pair(|i, j| total.xy[(i, j)]);
        expectation += root_xy.repulsion(&ket)?;
        let exchange = (0..active_orbitals.value.ncols())
            .into_par_iter()
            .map(|k| {
                let root_pair = |geometry: &Self, orbitals: &Matrix| {
                    geometry.contracted_pair(|i, j| root[(i, 0)] * orbitals[(j, k)])
                };
                let c = &active_orbitals.value;
                let base = root_pair(self, c);
                let orbital_x = root_pair(self, &active_orbitals.x);
                let orbital_y = root_pair(self, &active_orbitals.y);
                let orbital_xy = root_pair(self, &active_orbitals.xy);
                let mixed = (self.repulsion_derivative)(&base, &base)?;
                let x_at_y =
                    (x.repulsion_derivative)(&root_pair(x, c), &root_pair(x, &active_orbitals.y))?;
                let y_at_x =
                    (y.repulsion_derivative)(&root_pair(y, c), &root_pair(y, &active_orbitals.x))?;
                let relaxed = base.repulsion(&orbital_xy)? + orbital_x.repulsion(&orbital_y)?;
                Ok(mixed + 2.0 * (x_at_y + y_at_x + relaxed))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(expectation - exchange.into_iter().sum::<f64>())
    }
}

pub(super) fn orbital_terms<'a>(
    values: &'a [Vec<Term>],
    x: &'a [Vec<Term>],
    y: &'a [Vec<Term>],
    xy: &'a [Vec<Term>],
) -> Vec<OrbitalTerms<'a>> {
    values
        .iter()
        .zip(x)
        .zip(y)
        .zip(xy)
        .map(|(((value, x), y), xy)| OrbitalTerms { value, x, y, xy })
        .collect()
}

#[cfg(test)]
#[test]
fn contracted_mixed_fock_matches_every_term_of_the_dense_expectation() {
    use crate::Atom;
    use crate::virtual_orbitals::gaussians::functions;

    let centers = [[-0.52, 0.31, 0.47], [0.71, -0.12, -0.68]];
    let molecule = Molecule::new(
        centers
            .into_iter()
            .map(|position| Atom {
                atomic_number: 1,
                position,
            })
            .collect(),
        0,
    )
    .unwrap();
    let shells: Vec<_> = centers
        .into_iter()
        .enumerate()
        .map(|(i, center)| CoulombShell {
            angular_momentum: i,
            center,
            exponents: vec![0.4, 1.1],
            coefficients: vec![0.7, 0.2],
            ao_offset: i,
        })
        .collect();
    let aos = functions(&shells).unwrap();
    let rx = [
        ShellResponse {
            center: [1.0, 0.0, 0.0],
            coefficients: vec![0.2, -0.3],
        },
        ShellResponse {
            center: [0.0; 3],
            coefficients: vec![-0.3, 0.4],
        },
    ];
    let ry = [
        ShellResponse {
            center: [0.0; 3],
            coefficients: vec![-0.11, 0.32],
        },
        ShellResponse {
            center: [0.0, 1.0, 0.0],
            coefficients: vec![0.27, 0.15],
        },
    ];
    let xy = [vec![-0.18, 0.09], vec![0.22, -0.32]];
    let x = FockGeometry::build(&molecule, &shells, &aos, &rx, 0, true).unwrap();
    let y = FockGeometry::build(&molecule, &shells, &aos, &ry, 4, true).unwrap();
    let mixed =
        FockGeometry::build_mixed(&molecule, &shells, &aos, &rx, &ry, &xy, [0, 4], true).unwrap();
    let central = Integrals::build(&molecule, &shells, true).unwrap();
    let make = |count: usize, phase: f64| {
        Matrix::from_vec(
            4,
            count,
            (0..4 * count)
                .map(|i| 0.3 * (phase + 0.37 * i as f64).sin())
                .collect(),
        )
        .unwrap()
    };
    let frames = |count, phase| MatrixMotion {
        value: make(count, phase),
        x: make(count, phase + 0.71),
        y: make(count, phase + 0.84),
        xy: make(count, phase + 0.94),
    };
    let alpha = frames(2, 1.02);
    let beta = frames(1, -0.44);
    let p_alpha = alpha.mul(&alpha.transpose()).unwrap();
    let p_beta = beta.mul(&beta.transpose()).unwrap();
    let mut total = p_alpha.clone();
    total.add_scaled_assign(&p_beta, 1.0).unwrap();
    let root = make(1, 1.55);
    for (active, occupied) in [(&p_alpha, &alpha), (&p_beta, &beta)] {
        let first = x
            .relaxed_fock(&central, &total.value, &active.value, &total.x, &active.x)
            .unwrap();
        let dense_action = first.mul(&root).unwrap();
        let contracted_action = x
            .relaxed_action(
                &central,
                &total.value,
                &total.x,
                &active.x,
                &occupied.value,
                &root,
            )
            .unwrap();
        assert!(dense_action.sub(&contracted_action).unwrap().max_abs() < 2e-12);
        let dense_first = root.transpose_mul(&dense_action).unwrap()[(0, 0)];
        let contracted_first = x
            .relaxed_expectation(&total.value, &total.x, &occupied.value, &occupied.x, &root)
            .unwrap();
        assert!((dense_first - contracted_first).abs() < 2e-12);
        let mut dense = mixed.one_electron.clone();
        for (geometry, p, q) in [
            (&mixed, &total.value, &active.value),
            (&x, &total.y, &active.y),
            (&y, &total.x, &active.x),
        ] {
            dense
                .add_assign(&geometry.repulsion_action(p, q).unwrap())
                .unwrap();
        }
        central
            .add_repulsion_fock(&mut dense, &total.xy, &active.xy)
            .unwrap();
        let reference = root.transpose_mul(&dense.mul(&root).unwrap()).unwrap()[(0, 0)];
        let contracted = mixed
            .mixed_relaxed_expectation(&x, &y, &total, occupied, &root)
            .unwrap();
        assert!(
            (reference - contracted).abs() < 2e-12,
            "{reference} {contracted}"
        );
    }
}
