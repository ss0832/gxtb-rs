// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Sign and completeness of the complex exchange.
//!
//! `F[P]_mn = Σ_kl (mk|ln) P_kl` is linear in the density over the complex
//! numbers: the integrals of real functions are real and no density element
//! is conjugated. The energy of a real symmetric density fixes the integrals,
//! so every reference here is built from real arithmetic on symmetric
//! densities or from the real stage applied to each part.

use super::*;
use crate::calculator::GxtbCalculator;
use crate::formula::fock::{
    kfock_stage_density_adjoint_with_metrics, kfock_stage_with_metrics, kfock_unified,
};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::molecule::{Atom, Molecule};
use crate::parameters::ParameterStore;
use crate::spin::noncollinear::{
    ComplexBlock, ExchangePairing, SpinBlockDensity, noncollinear_exchange,
};

struct Case {
    name: &'static str,
    state: GeneratedScfState,
    inputs: ExchangeInputs,
    highest_l: usize,
}

/// Low-symmetry molecules: second row, third row with d functions, a
/// transition metal and a lanthanide with f functions.
fn cases() -> Vec<Case> {
    let molecules: [(&'static str, &[(u8, [f64; 3])], usize); 6] = [
        (
            "H2O",
            &[
                (8, [0.0, 0.0, 0.0]),
                (1, [1.43, 1.11, 0.1]),
                (1, [-1.5, 1.05, -0.2]),
            ],
            1,
        ),
        (
            "HBO",
            &[
                (1, [-2.2, 0.1, 0.0]),
                (5, [0.0, 0.0, 0.0]),
                (8, [2.27, 0.2, 0.1]),
            ],
            1,
        ),
        (
            "HOCl",
            &[
                (17, [0.0, 0.0, 0.0]),
                (8, [3.2, 0.3, 0.1]),
                (1, [3.7, 2.0, 0.4]),
            ],
            2,
        ),
        (
            "PH2F",
            &[
                (15, [0.0, 0.0, 0.0]),
                (9, [2.9, 0.4, 0.2]),
                (1, [-0.6, 2.6, 0.3]),
                (1, [-0.5, -0.4, 2.6]),
            ],
            2,
        ),
        (
            "ScH3",
            &[
                (21, [0.0, 0.0, 0.0]),
                (1, [3.4, 0.2, 0.3]),
                (1, [-1.5, 3.0, 0.2]),
                (1, [-1.4, -2.9, 0.9]),
            ],
            2,
        ),
        (
            "LuH3",
            &[
                (71, [0.0, 0.0, 0.0]),
                (1, [3.7, 0.2, 0.3]),
                (1, [-1.8, 3.5, 0.2]),
                (1, [-1.7, -3.4, 1.1]),
            ],
            3,
        ),
    ];
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    molecules
        .into_iter()
        .map(|(name, atoms, highest_l)| {
            let atoms = atoms
                .iter()
                .map(|&(atomic_number, position)| Atom {
                    atomic_number,
                    position,
                })
                .collect();
            let options = GeneratedScfOptions {
                include_derivative_buffers: false,
                ..GeneratedScfOptions::default()
            };
            let state = calculator
                .generate_scf_state(&Molecule::new(atoms, 0).expect("molecule"), options)
                .expect(name);
            let inputs =
                exchange_inputs(&state.scc_potential, &state.shell_charges).expect("exchange");
            let found = state
                .scc_potential
                .shells
                .iter()
                .map(|shell| shell.angular_momentum as usize)
                .max();
            assert_eq!(found, Some(highest_l), "{name}: shells of the basis");
            Case {
                name,
                state,
                inputs,
                highest_l,
            }
        })
        .collect()
}

fn random(n: usize, seed: u64) -> Matrix {
    let mut word = seed;
    let mut out = Matrix::zeros(n, n);
    for value in out.data_mut() {
        word ^= word << 13;
        word ^= word >> 7;
        word ^= word << 17;
        *value = 0.1 * (word as f64 / u64::MAX as f64 - 0.5);
    }
    out
}

/// A random matrix with a symmetric real and an antisymmetric imaginary part.
fn random_hermitian(n: usize, seed: u64) -> ComplexMatrix {
    let (a, b) = (random(n, seed), random(n, seed.wrapping_mul(7919)));
    let mut out = ComplexMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out.re[(i, j)] = 0.5 * (a[(i, j)] + a[(j, i)]);
            out.im[(i, j)] = 0.5 * (b[(i, j)] - b[(j, i)]);
        }
    }
    out
}

impl Case {
    fn n(&self) -> usize {
        self.state.scc_potential.overlap.nrows()
    }

    fn exchange(&self, density: &ComplexMatrix, overlap: &ComplexMatrix) -> ComplexExchange {
        self.exchange_with(density, overlap, &self.inputs.kernel, false)
    }

    fn exchange_with(
        &self,
        density: &ComplexMatrix,
        overlap: &ComplexMatrix,
        kernel: &UnifiedExchangeKernelInputs,
        geometry: bool,
    ) -> ComplexExchange {
        complex_unified_exchange_inner(
            density,
            overlap,
            &kernel.g_shell,
            &kernel.k_atom,
            &kernel.shell_lambda,
            &kernel.ri,
            &self.state.scc_potential.ao_shell,
            &kernel.ao_atom,
            geometry,
        )
        .expect("complex exchange")
    }

    /// `S ∘ exp(i θ)` with a phase difference of random atomic phases plus a
    /// random antisymmetric angle, so that it is not a gauge transformation.
    fn phased_overlap(&self) -> ComplexMatrix {
        let overlap = &self.state.scc_potential.overlap;
        let angle = random_hermitian(self.n(), 90_001).im;
        let mut out = ComplexMatrix::zeros(self.n(), self.n());
        for i in 0..self.n() {
            for j in 0..self.n() {
                let (sin, cos) = (6.0 * angle[(i, j)]).sin_cos();
                out.re[(i, j)] = overlap[(i, j)] * cos;
                out.im[(i, j)] = overlap[(i, j)] * sin;
            }
        }
        out
    }
}

fn largest_difference(a: &Matrix, b: &Matrix) -> f64 {
    a.sub(b).expect("shape").max_abs()
}

/// The exchange of an antisymmetric density against the matrix of the
/// integrals. With `S(mn;kl) = ½[(mk|ln) + (ml|kn)]`, the image of a symmetric
/// density in the production exchange, the symmetry of the integrals of real
/// functions gives each of them back:
/// `(mk|ln) = S(mn;kl) + S(ml;kn) − S(mk;ln)`.
/// No convention of the antisymmetric sector enters the reference.
///
/// The bond-order correction scales one placement of the density and is not of
/// this form; it is absent here, and
/// `the_complex_exchange_is_the_real_stage_on_each_part` covers it. The
/// coefficient `2l − 1` within a shell is the one of integrals for s to f.
#[test]
fn an_antisymmetric_density_meets_the_integrals_of_the_symmetric_sector() {
    for case in cases() {
        let n = case.n();
        let potential = &case.state.scc_potential;
        let kernel = &case.inputs.kernel;
        let no_bond = Matrix::zeros(kernel.k_atom.nrows(), kernel.k_atom.ncols());
        let production = |density: &Matrix| {
            kfock_unified(
                density,
                &potential.overlap,
                &kernel.g_shell,
                &no_bond,
                &kernel.shell_lambda,
                &kernel.ri,
                &potential.ao_shell,
                &kernel.ao_atom,
            )
            .expect("production exchange")
        };
        // images[k n + l][(m, nu)] = S(m nu; k l)
        let images: Vec<Matrix> = (0..n * n)
            .map(|index| {
                let mut unit = Matrix::zeros(n, n);
                unit[(index / n, index % n)] += 0.5;
                unit[(index % n, index / n)] += 0.5;
                production(&unit)
            })
            .collect();
        let s = |m: usize, nu: usize, k: usize, l: usize| images[k * n + l][(m, nu)];
        let integral = |m: usize, k: usize, l: usize, nu: usize| {
            s(m, nu, k, l) + s(m, l, k, nu) - s(m, k, l, nu)
        };

        // The integrals recovered this way are symmetric in each pair and
        // under the exchange of the pairs, and give the symmetric sector back.
        let mut largest = 0.0_f64;
        let mut worst = 0.0_f64;
        for m in 0..n {
            for k in 0..n {
                for l in 0..n {
                    for nu in 0..n {
                        let value = integral(m, k, l, nu);
                        largest = largest.max(value.abs());
                        worst = worst
                            .max((value - integral(k, m, l, nu)).abs())
                            .max((value - integral(m, k, nu, l)).abs())
                            .max((value - integral(l, nu, m, k)).abs())
                            .max((0.5 * (value + integral(m, l, k, nu)) - s(m, nu, k, l)).abs());
                    }
                }
            }
        }
        assert!(largest > 1.0e-2, "{}: no integrals", case.name);
        assert!(
            worst < 1.0e-12,
            "{}: integral symmetry {worst:e}",
            case.name
        );

        let mut density = ComplexMatrix::zeros(n, n);
        density.im = random_hermitian(n, 5_003).im;
        let mut reference = Matrix::zeros(n, n);
        for m in 0..n {
            for nu in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        reference[(m, nu)] += integral(m, k, l, nu) * density.im[(k, l)];
                    }
                }
            }
        }
        let mut kernel = kernel.clone();
        kernel.k_atom = no_bond;
        let overlap = ComplexMatrix::from_real(potential.overlap.clone());
        let image = case.exchange_with(&density, &overlap, &kernel, false).fock;
        let error = largest_difference(&image.im, &reference);
        println!(
            "{} (l <= {}): largest element {:.3e}, difference {error:.3e}",
            case.name,
            case.highest_l,
            reference.max_abs()
        );
        assert_eq!(image.re.max_abs(), 0.0, "{}: real part", case.name);
        assert!(reference.max_abs() > 1.0e-4, "{}", case.name);
        assert!(error < 1.0e-13, "{}: difference {error:e}", case.name);
    }
}

/// The complete exchange (bond-order correction included) of a complex density
/// and a complex overlap against the real production stage, expanded in the
/// real and imaginary parts of the density and of the two overlaps.
#[test]
fn the_complex_exchange_is_the_real_stage_on_each_part() {
    for case in cases() {
        let n = case.n();
        let kernel = &case.inputs.kernel;
        let ao_shell = &case.state.scc_potential.ao_shell;
        let density = random_hermitian(n, 41);
        for (label, overlap) in [
            (
                "real overlap",
                ComplexMatrix::from_real(case.state.scc_potential.overlap.clone()),
            ),
            ("phased overlap", case.phased_overlap()),
        ] {
            let mut stage = ComplexMatrix::zeros(n, n);
            for index in 0..8_usize {
                let part = |bit: usize, matrix: &ComplexMatrix| {
                    if index >> bit & 1 == 1 {
                        matrix.im.clone()
                    } else {
                        matrix.re.clone()
                    }
                };
                let term = kfock_stage_with_metrics(
                    &part(0, &density),
                    [&part(1, &overlap), &part(2, &overlap)],
                    &kernel.g_shell,
                    &kernel.k_atom,
                    &kernel.shell_lambda,
                    &kernel.ri,
                    ao_shell,
                    &kernel.ao_atom,
                )
                .expect("stage");
                match index.count_ones() {
                    0 => stage.re.add_assign(&term),
                    1 => stage.im.add_assign(&term),
                    2 => stage.re.add_assign(&term.scaled(-1.0)),
                    _ => stage.im.add_assign(&term.scaled(-1.0)),
                }
                .expect("shape");
            }
            let mut fock = stage.adjoint();
            fock.add_assign(&stage).expect("shape");
            let fock = fock.scaled(-0.125);
            let energy = 0.5 * density.trace_product_real(&fock).expect("trace");
            let exchange = case.exchange(&density, &overlap);
            let error = largest_difference(&exchange.fock.re, &fock.re)
                .max(largest_difference(&exchange.fock.im, &fock.im));
            println!("{} {label}: {error:.3e}", case.name);
            assert!(fock.im.max_abs() > 1.0e-4);
            assert!(error < 1.0e-14, "{} {label}: {error:e}", case.name);
            assert!((exchange.energy - energy).abs() < 1.0e-14 * n as f64);
        }
    }
}

/// The spinor exchange evaluates the same functional through its own route:
/// two equal spin blocks `P/2` are the closed shell of the density `P`.
#[test]
fn the_complex_exchange_agrees_with_the_spinor_exchange() {
    for case in cases() {
        let n = case.n();
        let density = random_hermitian(n, 1_237);
        let half = ComplexBlock {
            re: density.re.scaled(0.5),
            im: density.im.scaled(0.5),
        };
        let zero = ComplexBlock {
            re: Matrix::zeros(n, n),
            im: Matrix::zeros(n, n),
        };
        let spinor = noncollinear_exchange(
            &case.state.scc_potential,
            &case.state.shell_charges,
            &SpinBlockDensity {
                aa: half.clone(),
                ab: zero.clone(),
                ba: zero,
                bb: half,
            },
            ExchangePairing::ChainTrace,
        )
        .expect("spinor exchange")
        .expect("exchange enabled");
        let overlap = ComplexMatrix::from_real(case.state.scc_potential.overlap.clone());
        let exchange = case.exchange(&density, &overlap);
        assert!((exchange.energy - spinor.energy).abs() < 1.0e-14 * n as f64);
        let error = largest_difference(&exchange.fock.re, &spinor.fock.aa.re)
            .max(largest_difference(&exchange.fock.im, &spinor.fock.aa.im));
        assert!(error < 1.0e-14, "{}: {error:e}", case.name);
        let potential = exchange_lambda_response_potential(&case.inputs, &exchange);
        let mut response = Matrix::zeros(n, n);
        crate::scf::add_shell_potential_to_ao(
            &mut response,
            &case.state.scc_potential.overlap,
            &case.state.scc_potential.ao_shell,
            &potential,
        )
        .expect("shape");
        let error = largest_difference(&response, &spinor.lambda_response_fock);
        assert!(response.max_abs() > 1.0e-6);
        assert!(error < 1.0e-14, "{}: charge response {error:e}", case.name);
    }
}

/// Every returned derivative against differences of the energy. The energy is
/// quadratic in the density and in the overlap and linear in each kernel, so
/// the central difference is exact and the step may be large.
#[test]
fn every_derivative_of_the_complex_exchange_is_that_of_its_energy() {
    for case in cases() {
        let n = case.n();
        let density = random_hermitian(n, 311);
        let overlap = case.phased_overlap();
        let kernel = &case.inputs.kernel;
        let exchange = case.exchange_with(&density, &overlap, kernel, true);
        let geometry = exchange.geometry.as_ref().expect("geometry adjoints");
        let shifted = |matrix: &ComplexMatrix, direction: &ComplexMatrix, step: f64| {
            let mut out = matrix.clone();
            out.add_assign(&direction.scaled(step)).expect("shape");
            out
        };
        let direction = random_hermitian(n, 877);
        let check = |label: &str, analytic: f64, plus: f64, minus: f64| {
            let difference = 0.5 * (plus - minus);
            assert!(difference.abs() > 1.0e-7, "{} {label}: vanishes", case.name);
            assert!(
                (analytic - difference).abs() < 1.0e-12 * difference.abs().max(1.0e-2),
                "{} {label}: {analytic:e} against {difference:e}",
                case.name
            );
        };
        let energy = |density: &ComplexMatrix, overlap: &ComplexMatrix, kernel: &_| {
            case.exchange_with(density, overlap, kernel, false).energy
        };
        check(
            "density",
            exchange.fock.trace_product_real(&direction).expect("trace"),
            energy(&shifted(&density, &direction, 1.0), &overlap, kernel),
            energy(&shifted(&density, &direction, -1.0), &overlap, kernel),
        );
        check(
            "overlap",
            geometry
                .overlap
                .trace_product_real(&direction)
                .expect("trace"),
            energy(&density, &shifted(&overlap, &direction, 1.0), kernel),
            energy(&density, &shifted(&overlap, &direction, -1.0), kernel),
        );
        let symmetric = |n: usize, seed: u64| random_hermitian(n, seed).re;
        type Field = fn(&mut UnifiedExchangeKernelInputs) -> &mut Matrix;
        let tables: [(&str, &Matrix, Field); 3] = [
            ("shell kernel", &geometry.gamma, |k| &mut k.g_shell),
            ("bond-order kernel", &geometry.bocorr, |k| &mut k.k_atom),
            ("on-site kernel", &exchange.lambda_adjoint, |k| {
                &mut k.shell_lambda
            }),
        ];
        for (label, adjoint, field) in tables {
            let direction = symmetric(adjoint.nrows(), 53);
            let at = |step: f64| {
                let mut kernel = kernel.clone();
                field(&mut kernel)
                    .add_scaled_assign(&direction, step)
                    .expect("shape");
                energy(&density, &overlap, &kernel)
            };
            let analytic = adjoint.trace_product(&direction).expect("trace");
            check(label, analytic, at(1.0), at(-1.0));
        }
        let at = |step: f64| {
            let mut kernel = kernel.clone();
            for (shell, value) in kernel.ri.iter_mut().enumerate() {
                *value += step * (0.1 + 0.03 * shell as f64);
            }
            energy(&density, &overlap, &kernel)
        };
        let analytic = exchange
            .ri_adjoint
            .iter()
            .enumerate()
            .map(|(shell, value)| value * (0.1 + 0.03 * shell as f64))
            .sum();
        check("same-shell kernel", analytic, at(1.0), at(-1.0));
    }
}

/// `tr(A stage[X]) = tr(stage[A] X)` for every pair of matrices and any two
/// overlaps (theory (15.11a)): the reason why the closing `stage + stage†`
/// alone gives the derivative of the energy.
#[test]
fn the_exchange_stage_is_its_own_trace_adjoint() {
    for case in cases() {
        let n = case.n();
        let kernel = &case.inputs.kernel;
        let ao_shell = &case.state.scc_potential.ao_shell;
        let metric = random(n, 97);
        let x = random(n, 3_571);
        let stage = kfock_stage_with_metrics(
            &x,
            [&metric, &metric],
            &kernel.g_shell,
            &kernel.k_atom,
            &kernel.shell_lambda,
            &kernel.ri,
            ao_shell,
            &kernel.ao_atom,
        )
        .expect("stage");
        let adjoint = kfock_stage_density_adjoint_with_metrics(
            &x,
            [&metric, &metric],
            &kernel.g_shell,
            &kernel.k_atom,
            &kernel.shell_lambda,
            &kernel.ri,
            ao_shell,
            &kernel.ao_atom,
        )
        .expect("adjoint")
        .transpose();
        let error = largest_difference(&stage, &adjoint);
        assert!(stage.max_abs() > 1.0e-5, "{}", case.name);
        assert!(error < 1.0e-15, "{}: {error:e}", case.name);
    }
}
