// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Independent checks of the displaced semilocal spin–orbit matrices and of
//! the two-component attachment Hamiltonian.

use super::two_component::{hamiltonian, two_component_with_scale};
use super::{IonicVirtualOptions, ecp, gaussians};
use crate::formula::CoulombShell;
use crate::matrix::Matrix;
use crate::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn shell(l: usize, center: [f64; 3], exponent: f64, offset: usize) -> CoulombShell {
    CoulombShell {
        angular_momentum: l,
        center,
        ao_offset: offset,
        exponents: vec![exponent],
        coefficients: vec![1.0],
    }
}

fn mul(a: &Matrix, b: &Matrix) -> Matrix {
    a.mul(b).unwrap()
}

#[test]
fn rotation_generators_are_orthonormal_and_close_the_angular_momentum_algebra() {
    for l in 1..=4usize {
        let ([x, y, z], gram) = ecp::rotation_generators(l).unwrap();
        assert!(gram < 1e-13, "l={l} harmonic Gram error {gram:e}");
        // ℓ = −iΛ: [ℓx, ℓy] = iℓz is [Λx, Λy] = −Λz, and ℓ² = −ΣΛ² = l(l+1).
        let mut commutator = mul(&x, &y);
        commutator.add_scaled_assign(&mul(&y, &x), -1.0).unwrap();
        commutator.add_assign(&z).unwrap();
        let mut casimir = mul(&x, &x);
        casimir.add_assign(&mul(&y, &y)).unwrap();
        casimir.add_assign(&mul(&z, &z)).unwrap();
        casimir
            .add_scaled_assign(&Matrix::identity(2 * l + 1), (l * (l + 1)) as f64)
            .unwrap();
        assert!(commutator.max_abs() < 1e-12, "l={l} commutator");
        assert!(casimir.max_abs() < 1e-11, "l={l} Casimir");
    }
}

/// Spin–orbit radial terms parsed separately from the production reader.
fn so_terms(z: u8) -> Vec<(usize, usize, f64, f64)> {
    include_str!("../../data/ionic_core/spin_orbit.tsv")
        .lines()
        .filter(|s| !s.starts_with('#') && !s.trim().is_empty())
        .filter_map(|line| {
            let c: Vec<f64> = line
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            (c[0] as u8 == z).then_some((c[1] as usize, c[2] as usize, c[3], c[4]))
        })
        .collect()
}

fn ao_value_and_gradient(terms: &[gaussians::Term], p: [f64; 3]) -> (f64, [f64; 3]) {
    let mut value = 0.0;
    let mut gradient = [0.0; 3];
    for t in terms {
        let d: [f64; 3] = std::array::from_fn(|k| p[k] - t.center[k]);
        let r2: f64 = d.iter().map(|x| x * x).sum();
        let e = t.weight * (-t.exponent * r2).exp();
        let poly: f64 = (0..3).map(|k| d[k].powi(t.angular[k] as i32)).product();
        value += e * poly;
        for k in 0..3 {
            let mut lowered = 1.0;
            for j in 0..3 {
                if j == k {
                    lowered *= if t.angular[j] == 0 {
                        0.0
                    } else {
                        t.angular[j] as f64 * d[j].powi(t.angular[j] as i32 - 1)
                    };
                } else {
                    lowered *= d[j].powi(t.angular[j] as i32);
                }
            }
            gradient[k] += e * (lowered - 2.0 * t.exponent * d[k] * poly);
        }
    }
    (value, gradient)
}

fn gauss_legendre(n: usize, a: f64, b: f64) -> Vec<(f64, f64)> {
    let (x, w) = crate::magnetic::quadrature::gauss_legendre(n);
    x.iter()
        .zip(&w)
        .map(|(x, w)| (0.5 * (a + b) + 0.5 * (b - a) * x, 0.5 * (b - a) * w))
        .collect()
}

/// B^k_μν = Σ_l ∫ r² U_l(r) ⟨P_l χ_μ, (r×∇)_k χ_ν⟩_Ω dr by brute-force
/// product quadrature, using [Λ, P_l] = 0 and the analytic AO gradient.
fn brute_force(z: u8, center: [f64; 3], shells: &[CoulombShell]) -> [Matrix; 3] {
    let aos = gaussians::functions(shells).unwrap();
    let n = aos.len();
    let terms = so_terms(z);
    let lmax = terms.iter().map(|t| t.0).max().unwrap();
    let harmonics: Vec<_> = (0..=lmax).map(|l| ecp::harmonics(l).unwrap()).collect();
    let theta = gauss_legendre(40, -1.0, 1.0);
    let nphi = 80;
    let mut angular = Vec::new();
    for &(ct, wt) in &theta {
        let st = (1.0 - ct * ct).sqrt();
        for p in 0..nphi {
            let phi = std::f64::consts::TAU * p as f64 / nphi as f64;
            let u = [st * phi.cos(), st * phi.sin(), ct];
            let w = wt * std::f64::consts::TAU / nphi as f64;
            let y: Vec<Vec<f64>> = harmonics
                .iter()
                .map(|channel| {
                    channel
                        .iter()
                        .map(|poly| {
                            poly.iter()
                                .map(|(q, c)| {
                                    c * (0..3).map(|k| u[k].powi(q[k] as i32)).product::<f64>()
                                })
                                .sum()
                        })
                        .collect()
                })
                .collect();
            angular.push((u, w, y));
        }
    }
    let mut radial = Vec::new();
    for s in 0..28 {
        radial.extend(gauss_legendre(24, 0.5 * s as f64, 0.5 * (s + 1) as f64));
    }
    let mut out: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(n, n));
    for &(r, wr) in &radial {
        let u_l: Vec<f64> = (0..=lmax)
            .map(|l| {
                terms
                    .iter()
                    .filter(|t| t.0 == l)
                    .map(|t| t.3 * r.powi(t.1 as i32 - 2) * (-t.2 * r * r).exp())
                    .sum()
            })
            .collect();
        // Projections a_μ,lm and b^k_ν,lm at this radius.
        let mut a = vec![vec![vec![0.0; 2 * lmax + 1]; lmax + 1]; n];
        let mut b = vec![vec![vec![vec![0.0; 2 * lmax + 1]; lmax + 1]; n]; 3];
        for (u, w, y) in &angular {
            let p: [f64; 3] = std::array::from_fn(|k| center[k] + r * u[k]);
            let rel: [f64; 3] = std::array::from_fn(|k| r * u[k]);
            for (mu, ao) in aos.iter().enumerate() {
                let (value, g) = ao_value_and_gradient(ao, p);
                let rot = [
                    rel[1] * g[2] - rel[2] * g[1],
                    rel[2] * g[0] - rel[0] * g[2],
                    rel[0] * g[1] - rel[1] * g[0],
                ];
                for l in 1..=lmax {
                    for m in 0..2 * l + 1 {
                        a[mu][l][m] += w * y[l][m] * value;
                        for k in 0..3 {
                            b[k][mu][l][m] += w * y[l][m] * rot[k];
                        }
                    }
                }
            }
        }
        for k in 0..3 {
            for mu in 0..n {
                for nu in 0..n {
                    let mut sum = 0.0;
                    for l in 1..=lmax {
                        for m in 0..2 * l + 1 {
                            sum += u_l[l] * a[mu][l][m] * b[k][nu][l][m];
                        }
                    }
                    out[k][(mu, nu)] += wr * r * r * sum;
                }
            }
        }
    }
    out
}

#[test]
fn displaced_spin_orbit_matrices_match_brute_force_quadrature() {
    let c = [0.3, -0.2, 0.5];
    let shells = vec![
        shell(0, [0.0; 3], 0.45, 0),
        shell(1, [0.0; 3], 0.6, 1),
        shell(1, c, 0.35, 4),
        shell(2, [1.1, 0.4, -0.7], 0.9, 7),
        shell(2, c, 0.5, 12),
        shell(3, [-0.6, 0.8, 0.2], 0.7, 17),
    ];
    let production = ecp::spin_orbit_matrices(88, c, &shells).unwrap();
    let reference = brute_force(88, c, &shells);
    let mut error = 0f64;
    let mut scale = 0f64;
    for k in 0..3 {
        let mut d = production[k].clone();
        d.add_scaled_assign(&reference[k], -1.0).unwrap();
        error = error.max(d.max_abs());
        scale = scale.max(reference[k].max_abs());
        let mut antisymmetry = production[k].clone();
        antisymmetry
            .add_assign(&production[k].transpose())
            .unwrap();
        assert!(antisymmetry.max_abs() < 1e-14);
    }
    eprintln!("displaced Ra spin-orbit matrices: max |B| {scale:e}, max error {error:e}");
    assert!(scale > 1e-3);
    assert!(error < 1e-8, "spin-orbit integral error {error:e}");
}

#[test]
fn two_component_hamiltonian_is_hermitian_and_time_reversal_symmetric() {
    let energies = [-0.3, -0.1, 0.05, 0.2];
    let b: [Matrix; 3] = std::array::from_fn(|k| {
        let mut m = Matrix::zeros(4, 4);
        for i in 0..4 {
            for j in 0..i {
                let v = 0.01 * ((i * 7 + j * 3 + k * 5) % 11) as f64 - 0.04;
                m[(i, j)] = v;
                m[(j, i)] = -v;
            }
        }
        m
    });
    let h = hamiltonian(&energies, &b, 1.0);
    for i in 0..8 {
        for j in 0..8 {
            assert!((h[(i, j)] - h[(j, i)].conj()).norm() < 1e-15);
        }
    }
    // Θ = −iσ_y K maps (uα, uβ) to (−uβ*, uα*). ΘHΘ⁻¹ = H is H_ββ = H_αα*
    // and H_αβ = −H_βα*.
    for i in 0..4 {
        for j in 0..4 {
            assert!((h[(4 + i, 4 + j)] - h[(i, j)].conj()).norm() < 1e-15);
            assert!((h[(i, 4 + j)] + h[(4 + i, j)].conj()).norm() < 1e-15);
        }
    }
}

fn radium_fluoride(position: [[f64; 3]; 2]) -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 88,
                position: position[0],
            },
            Atom {
                atomic_number: 9,
                position: position[1],
            },
        ],
        0,
        2,
    )
    .unwrap()
}

fn options() -> IonicVirtualOptions {
    IonicVirtualOptions {
        shells: 3,
        largest_exponent: 0.75,
        ratio: 2.5,
        ..Default::default()
    }
}

fn scf() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.mixer = Some(crate::accel::MixerKind::AdiisCdiis);
    options
}

#[test]
fn zero_spin_orbit_scale_kramers_doubles_the_scalar_radium_fluoride_spectrum() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mol = radium_fluoride([[0.0; 3], [0.0, 0.0, 4.23]]);
    let spectrum = two_component_with_scale(&calc, &mol, &scf(), &options(), 6, 0.0).unwrap();
    let scalar = &spectrum.scalar_orbital_energies_hartree;
    let mut doubled: Vec<f64> = scalar.iter().flat_map(|&e| [e, e]).collect();
    doubled.sort_by(f64::total_cmp);
    let mut flat = Vec::new();
    for level in &spectrum.levels {
        flat.extend(std::iter::repeat_n(level.energy_hartree, level.degeneracy));
    }
    assert_eq!(flat.len(), doubled.len());
    let error = flat
        .iter()
        .zip(&doubled)
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max);
    assert!(error < 1e-11, "zero-scale error {error:e}");
}
