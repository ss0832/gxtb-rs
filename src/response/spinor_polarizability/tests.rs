// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the spinor dynamic polarizability gates (theory §32.7) on the water cation, magnetization along
//! its C₂ axis (`z` in `data/water.xyz`).

use std::collections::BTreeMap;

use faer::c64;

use super::solver::{SpinorSystem, from_blocks};
use super::*;
use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
use crate::response::dynamic_polarizability::dynamic_polarizability_with_options;
use crate::spin::magneto_optical_response;
use crate::spin::noncollinear::{
    ComplexBlock, NoncollinearExchangeRoute, noncollinear_energy_and_focks,
    run_noncollinear_scf_with_field,
};
use crate::{GxtbCalculator, Molecule, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options
}

fn water_cation() -> Molecule {
    let water =
        Molecule::from_xyz_file("data/water.xyz", crate::CoordinateUnit::Angstrom).expect("water");
    Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).expect("H2O+")
}

fn state() -> GeneratedScfState {
    calculator()
        .generate_scf_state(&water_cation(), options())
        .expect("SCF")
}

/// A hand-entered `ζ` table: oxygen `l = 1..3` at `oxygen`, hydrogen zero.
fn table(oxygen: f64) -> ZetaModel {
    let mut values = BTreeMap::new();
    for l in 1..=3usize {
        values.insert((8usize, l), oxygen);
        values.insert((1usize, l), 0.0);
    }
    ZetaModel::Supplied {
        values,
        provenance: "the spinor dynamic polarizability gate: a hand-entered worked example, not a fitted table".to_string(),
    }
}

fn soc_options() -> SpinOrbitScfOptions {
    let mut soc = SpinOrbitScfOptions::default();
    soc.scf.max_cycles = 8000;
    soc.scf.energy_tolerance = 1.0e-13;
    soc.scf.density_tolerance = 1.0e-11;
    soc.scf.residual_tolerance = 1.0e-10;
    soc
}

fn config() -> ResponseSolverConfig {
    let mut config = ResponseSolverConfig::DEFAULT;
    config.tolerance = 1.0e-12;
    config.max_iterations = 4000;
    config
}

fn scaled(operator: &SpinBlockOperator, s: f64) -> SpinBlockOperator {
    let scale = |block: &ComplexBlock| ComplexBlock {
        re: block.re.scaled(s),
        im: block.im.scaled(s),
    };
    SpinBlockOperator {
        aa: scale(&operator.aa),
        ab: scale(&operator.ab),
        ba: scale(&operator.ba),
        bb: scale(&operator.bb),
    }
}

fn reference_at(
    generated: &mut GeneratedScfState,
    oxygen: f64,
    s: f64,
    functional: SpinorFunctional,
) -> NoncollinearScfResult {
    let operator = spin_orbit_operator(&generated.scc_potential, &table(oxygen)).expect("H_SO");
    let result = spin_orbit_spinor_reference(
        generated,
        &scaled(&operator.operator, s),
        &soc_options(),
        functional,
    )
    .expect("spinor SCF");
    assert!(
        result.converged,
        "spinor SCF at s = {s}: {:?}",
        result.warnings
    );
    result
}

fn response(
    generated: &mut GeneratedScfState,
    reference: &NoncollinearScfResult,
    omegas: &[f64],
) -> SpinorDynamicPolarizability {
    let out = spinor_dynamic_polarizability(
        generated,
        &options(),
        reference,
        omegas,
        &DynamicPolarizabilityOptions::default(),
        &config(),
    )
    .expect("spinor alpha");
    assert!(out.converged, "{:?}", out.warnings);
    out
}

/// A deterministic pseudo-random number in `[-½, ½)`.
fn next(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
}

/// A Hermitian spinor direction; `collinear` keeps only real symmetric
/// diagonal blocks.
fn hermitian_direction(n: usize, seed: &mut u64, collinear: bool) -> SpinBlockDensity {
    let mut out = SpinBlockDensity {
        aa: ComplexBlock::zeros(n),
        ab: ComplexBlock::zeros(n),
        ba: ComplexBlock::zeros(n),
        bb: ComplexBlock::zeros(n),
    };
    for block in [&mut out.aa, &mut out.bb] {
        for i in 0..n {
            for j in i..n {
                let value = next(seed);
                block.re[(i, j)] = value;
                block.re[(j, i)] = value;
                if !collinear && j > i {
                    let im = next(seed);
                    block.im[(i, j)] = im;
                    block.im[(j, i)] = -im;
                }
            }
        }
    }
    if !collinear {
        for i in 0..n {
            for j in 0..n {
                let (re, im) = (next(seed), next(seed));
                out.ab.re[(i, j)] = re;
                out.ab.im[(i, j)] = im;
                out.ba.re[(j, i)] = re;
                out.ba.im[(j, i)] = -im;
            }
        }
    }
    out
}

fn max_block_difference(a: &SpinBlockOperator, b: &SpinBlockOperator) -> (f64, f64) {
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for (x, y) in [
        (&a.aa, &b.aa),
        (&a.ab, &b.ab),
        (&a.ba, &b.ba),
        (&a.bb, &b.bb),
    ] {
        for (p, q) in x.re.data().iter().zip(y.re.data()) {
            worst = worst.max((p - q).abs());
            scale = scale.max(q.abs());
        }
        for (p, q) in x.im.data().iter().zip(y.im.data()) {
            worst = worst.max((p - q).abs());
            scale = scale.max(q.abs());
        }
    }
    (worst, scale)
}

/// `Re Tr(X† Y)` over every spin block.
fn frobenius(x: &SpinBlockDensity, y: &SpinBlockOperator) -> f64 {
    let mut total = 0.0;
    for (a, b) in [
        (&x.aa, &y.aa),
        (&x.ab, &y.ab),
        (&x.ba, &y.ba),
        (&x.bb, &y.bb),
    ] {
        for (p, q) in a.re.data().iter().zip(b.re.data()) {
            total += p * q;
        }
        for (p, q) in a.im.data().iter().zip(b.im.data()) {
            total += p * q;
        }
    }
    total
}

fn as_density(op: &SpinBlockOperator) -> SpinBlockDensity {
    SpinBlockDensity {
        aa: op.aa.clone(),
        ab: op.ab.clone(),
        ba: op.ba.clone(),
        bb: op.bb.clone(),
    }
}

/// Gate 2 and theory §32.3(c): on the collinear manifold the TD-convention
/// SCF is the covariant one BIT FOR BIT, and the stored orbitals diagonalize
/// the stored Fock in the spinor metric on both eigen routes.
#[test]
fn the_symmetric_part_functional_is_bit_identical_on_the_collinear_manifold() {
    let mut generated = state();
    let route = NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder;
    let h_core = extract_core_hamiltonian(&mut generated, route).expect("h_core");
    let alpha = generated
        .electronic_state
        .alpha_density
        .clone()
        .expect("alpha");
    let beta = generated
        .electronic_state
        .beta_density
        .clone()
        .expect("beta");
    let input = NoncollinearScfInput {
        h_core,
        overlap: generated.overlap.clone(),
        occupation: SpinorOccupation::FixedSz {
            alpha_electrons: generated
                .electronic_state
                .alpha_electron_count
                .expect("n_alpha"),
            beta_electrons: generated
                .electronic_state
                .beta_electron_count
                .expect("n_beta"),
        },
        initial: SpinBlockDensity::from_collinear(&alpha, &beta).expect("density"),
        route,
    };
    let zero = SpinBlockOperator::zeros(alpha.nrows());
    let scf = soc_options().scf;
    let covariant =
        run_noncollinear_scf_with_field(&input, &mut generated.scc_potential, &scf, &zero)
            .expect("covariant");
    let symmetric = run_noncollinear_scf_with_functional(
        &input,
        &mut generated.scc_potential,
        &scf,
        Some(&zero),
        SpinorFunctional::SymmetricPart,
    )
    .expect("symmetric part");
    assert_eq!(
        covariant.energy_electronic.to_bits(),
        symmetric.energy_electronic.to_bits(),
        "energies"
    );
    assert_eq!(covariant.cycles, symmetric.cycles);
    assert_eq!(covariant.density, symmetric.density);
    assert_eq!(covariant.orbitals, symmetric.orbitals);
    assert_eq!(symmetric.functional, SpinorFunctional::SymmetricPart);
    let aufbau = reference_at(&mut generated, 2.0e-2, 1.0, SpinorFunctional::SymmetricPart);
    for (label, result) in [("FixedSz", &symmetric), ("Aufbau + H_SO", &aufbau)] {
        let (fock, metric, density) = orbital_defects(result, &generated.overlap);
        println!(
            "[the spinor dynamic polarizability orbitals {label}] |C^H F C - eps| {fock:.3e}, |C^H (S x 1) C - 1| \
             {metric:.3e}, |C_O C_O^H - P| {density:.3e} (the SCF density tolerance)"
        );
        assert!(fock <= 1.0e-11, "{label}: {fock:.3e}");
        assert!(metric <= 1.0e-11, "{label}: {metric:.3e}");
        assert!(density <= 1.0e-8, "{label}: {density:.3e}");
    }
}

fn orbital_defects(result: &NoncollinearScfResult, overlap: &Matrix) -> (f64, f64, f64) {
    let n = overlap.nrows();
    let c = result.orbitals.to_complex();
    let ch = faer::Mat::from_fn(2 * n, 2 * n, |i, j| c[(j, i)].conj());
    let product = |a: &faer::Mat<c64>, b: &faer::Mat<c64>| {
        faer::Mat::from_fn(a.nrows(), b.ncols(), |i, j| {
            (0..a.ncols()).fold(c64::new(0.0, 0.0), |acc, k| acc + a[(i, k)] * b[(k, j)])
        })
    };
    let fock = from_blocks(&result.fock);
    let metric = faer::Mat::from_fn(2 * n, 2 * n, |row, column| {
        if row / n == column / n {
            c64::new(overlap[(row % n, column % n)], 0.0)
        } else {
            c64::new(0.0, 0.0)
        }
    });
    let fc = product(&product(&ch, &fock), &c);
    let sc = product(&product(&ch, &metric), &c);
    let mut fock_defect = 0.0f64;
    let mut metric_defect = 0.0f64;
    for i in 0..2 * n {
        for j in 0..2 * n {
            let expected_f = if i == j {
                result.orbital_energies[i]
            } else {
                0.0
            };
            let expected_s = if i == j { 1.0 } else { 0.0 };
            fock_defect = fock_defect.max((fc[(i, j)] - c64::new(expected_f, 0.0)).norm());
            metric_defect = metric_defect.max((sc[(i, j)] - c64::new(expected_s, 0.0)).norm());
        }
    }
    let carried = result.orbitals.density();
    let mut density_defect = 0.0f64;
    for (a, b) in [
        (&carried.aa, &result.density.aa),
        (&carried.ab, &result.density.ab),
        (&carried.ba, &result.density.ba),
        (&carried.bb, &result.density.bb),
    ] {
        for (p, q) in a.re.data().iter().zip(b.re.data()) {
            density_defect = density_defect.max((p - q).abs());
        }
        for (p, q) in a.im.data().iter().zip(b.im.data()) {
            density_defect = density_defect.max((p - q).abs());
        }
    }
    (fock_defect, metric_defect, density_defect)
}

/// Gate 1 (k1): on a collinear reference and a spin-diagonal real symmetric
/// direction the spinor kernel is the UCPHF kernel per channel.
#[test]
fn the_spinor_kernel_is_the_ucphf_kernel_on_a_collinear_reference() {
    let mut generated = state();
    let alpha = generated
        .electronic_state
        .alpha_density
        .clone()
        .expect("alpha");
    let beta = generated
        .electronic_state
        .beta_density
        .clone()
        .expect("beta");
    let reference = SpinBlockDensity::from_collinear(&alpha, &beta).expect("density");
    let kernel = SpinorKernel::new(
        &mut generated.scc_potential,
        &options(),
        &generated.electronic_state,
        &reference,
    )
    .expect("kernel");
    let n = alpha.nrows();
    let mut seed = 7u64;
    let direction = hermitian_direction(n, &mut seed, true);
    let spinor = kernel
        .apply(&generated.scc_potential, &direction)
        .expect("spinor kernel");
    let (ka, kb) = ucphf_analytic_kernel_apply(
        &generated.electronic_state,
        &mut generated.scc_potential,
        &options(),
        &alpha,
        &beta,
        &direction.aa.re,
        &direction.bb.re,
    )
    .expect("ucphf kernel");
    let expected = SpinBlockOperator {
        aa: ComplexBlock::real(ka),
        ab: ComplexBlock::zeros(n),
        ba: ComplexBlock::zeros(n),
        bb: ComplexBlock::real(kb),
    };
    let (worst, scale) = max_block_difference(&spinor, &expected);
    println!(
        "[the spinor dynamic polarizability kernel k1] spinor vs UCPHF kernel: {worst:.3e} on {scale:.3e}"
    );
    assert!(scale > 1.0e-2, "vacuous: {scale:.3e}");
    assert!(worst <= 1.0e-11 * scale, "{worst:.3e} on {scale:.3e}");
}

#[test]
fn a_weak_exchange_direction_retains_the_complex_spinor_response() {
    let mut generated = state();
    let reference = reference_at(&mut generated, 2.0e-2, 1.0, SpinorFunctional::SymmetricPart);
    let base = reference.orbitals.density();
    let mut seed = 17;
    let direction = hermitian_direction(base.nao(), &mut seed, false);
    let state = &generated.electronic_state;
    for kernel in [
        SpinorKernel::new(&mut generated.scc_potential, &options(), state, &base).unwrap(),
        SpinorKernel::covariant(&mut generated.scc_potential, &options(), state, &base).unwrap(),
    ] {
        let full = kernel.apply(&generated.scc_potential, &direction).unwrap();
        assert!(full.max_abs() > 1e-2);
        assert!(full.transverse_max_abs() > 1e-3);
        for step in [1e-12_f64, -1e-12, 1e-22] {
            let scale = |block: &ComplexBlock| ComplexBlock {
                re: block.re.scaled(step),
                im: block.im.scaled(step),
            };
            let weak = SpinBlockDensity {
                aa: scale(&direction.aa),
                ab: scale(&direction.ab),
                ba: scale(&direction.ba),
                bb: scale(&direction.bb),
            };
            let image = kernel.apply(&generated.scc_potential, &weak).unwrap();
            let normalized = scaled(&image, step.recip());
            let (error, maximum) = max_block_difference(&normalized, &full);
            println!("spinor kernel step {step:.2e}, error {error:.3e} on {maximum:.3e}");
            assert!(error <= 2e-12 * maximum);
        }
    }
}

/// Gate 1 (k2, k3) at a GENERAL point: the spin–orbit spinor reference on
/// `E_TD`, a complex Hermitian direction with transverse blocks. The kernel
/// is the Richardson central difference of `F_TD = Π_s F[Π_s ·]` (test-side
/// finite differences only), and self-adjoint.
#[test]
fn the_spinor_kernel_is_the_derivative_of_the_td_fock_at_a_general_point() {
    let mut generated = state();
    let reference = reference_at(&mut generated, 2.0e-2, 1.0, SpinorFunctional::SymmetricPart);
    let base = reference.orbitals.density();
    let kernel = SpinorKernel::new(
        &mut generated.scc_potential,
        &options(),
        &generated.electronic_state,
        &base,
    )
    .expect("kernel");
    let n = base.nao();
    let mut seed = 11u64;
    let direction = hermitian_direction(n, &mut seed, false);
    let analytic = kernel
        .apply(&generated.scc_potential, &direction)
        .expect("kernel");
    let route = NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder;
    let mut td_fock = |h: f64| -> SpinBlockOperator {
        let shift = |sign: f64| -> SpinBlockDensity {
            let add = |p: &ComplexBlock, d: &ComplexBlock| {
                let mut re = p.re.clone();
                re.add_scaled_assign(&d.re, sign * h).expect("re");
                let mut im = p.im.clone();
                im.add_scaled_assign(&d.im, sign * h).expect("im");
                ComplexBlock { re, im }
            };
            SpinBlockDensity {
                aa: add(&base.aa, &direction.aa),
                ab: add(&base.ab, &direction.ab),
                ba: add(&base.ba, &direction.ba),
                bb: add(&base.bb, &direction.bb),
            }
            .symmetric_part()
        };
        let plus = noncollinear_energy_and_focks(&mut generated.scc_potential, &shift(1.0), route)
            .expect("F+")
            .fock
            .symmetric_part();
        let minus =
            noncollinear_energy_and_focks(&mut generated.scc_potential, &shift(-1.0), route)
                .expect("F-")
                .fock
                .symmetric_part();
        let combine = |p: &ComplexBlock, m: &ComplexBlock| ComplexBlock {
            re: p.re.sub(&m.re).expect("re").scaled(0.5 / h),
            im: p.im.sub(&m.im).expect("im").scaled(0.5 / h),
        };
        SpinBlockOperator {
            aa: combine(&plus.aa, &minus.aa),
            ab: combine(&plus.ab, &minus.ab),
            ba: combine(&plus.ba, &minus.ba),
            bb: combine(&plus.bb, &minus.bb),
        }
    };
    let coarse = td_fock(2.0e-4);
    let fine = td_fock(1.0e-4);
    let richardson = {
        let extrapolate = |f: &ComplexBlock, c: &ComplexBlock| ComplexBlock {
            re: {
                let mut out = f.re.scaled(4.0 / 3.0);
                out.add_scaled_assign(&c.re, -1.0 / 3.0).expect("re");
                out
            },
            im: {
                let mut out = f.im.scaled(4.0 / 3.0);
                out.add_scaled_assign(&c.im, -1.0 / 3.0).expect("im");
                out
            },
        };
        SpinBlockOperator {
            aa: extrapolate(&fine.aa, &coarse.aa),
            ab: extrapolate(&fine.ab, &coarse.ab),
            ba: extrapolate(&fine.ba, &coarse.ba),
            bb: extrapolate(&fine.bb, &coarse.bb),
        }
    };
    let (coarse_error, scale) = max_block_difference(&coarse, &analytic);
    let (fine_error, _) = max_block_difference(&fine, &analytic);
    let (extrapolated, _) = max_block_difference(&richardson, &analytic);
    println!(
        "[the spinor dynamic polarizability kernel k2] |FD(2e-4) - K| {coarse_error:.3e}, |FD(1e-4) - K| {fine_error:.3e} \
         (ratio {:.3}), |Richardson - K| {extrapolated:.3e} on {scale:.3e}; transverse |K| \
         {:.3e}",
        coarse_error / fine_error,
        analytic.transverse_max_abs()
    );
    assert!(
        analytic.transverse_max_abs() > 1.0e-3,
        "no transverse kernel"
    );
    assert!(
        extrapolated <= 1.0e-8 * scale,
        "{extrapolated:.3e} on {scale:.3e}"
    );
    // k3: self-adjointness of the Hessian of the real E_TD.
    let other = hermitian_direction(n, &mut seed, false);
    let k_other = kernel
        .apply(&generated.scc_potential, &other)
        .expect("kernel");
    let left = frobenius(&direction, &k_other);
    let right = frobenius(&other, &analytic);
    println!(
        "[the spinor dynamic polarizability kernel k3] <d1, K d2> {left:+.12e}, <d2, K d1> {right:+.12e}"
    );
    assert!((left - right).abs() <= 1.0e-11 * left.abs().max(right.abs()));
    // K maps into the Π_s image: nothing antisymmetric survives.
    let projected = as_density(&analytic).symmetric_part();
    let (antisymmetric, _) = max_block_difference(
        &analytic,
        &SpinBlockOperator {
            aa: projected.aa,
            ab: projected.ab,
            ba: projected.ba,
            bb: projected.bb,
        },
    );
    assert!(antisymmetric <= 1.0e-15 * scale, "{antisymmetric:.3e}");
}

/// Gate 1 (k4): the premises of (32.16) — the covariant exchange Fock is
/// homogeneous LINEAR and its `λ(q)` response homogeneous QUADRATIC in the
/// density at fixed charges, and both are affine in the charges — measured
/// on the spin–orbit reference density.
#[test]
fn the_covariant_exchange_is_homogeneous_in_the_density_and_affine_in_the_charges() {
    use crate::spin::noncollinear::{ExchangePairing, noncollinear_exchange};
    let mut generated = state();
    let reference = reference_at(&mut generated, 2.0e-2, 1.0, SpinorFunctional::SymmetricPart);
    let base = reference.orbitals.density().symmetric_part();
    let charge = base.charge_density().expect("n");
    let q = generated
        .scc_potential
        .scc_variables_from_density(&charge)
        .expect("charges")
        .shell_charges;
    let potential = &generated.scc_potential;
    let evaluate = |charges: &[f64], density: &SpinBlockDensity| {
        noncollinear_exchange(potential, charges, density, ExchangePairing::ChainTrace)
            .expect("exchange")
            .expect("the unified exchange is on")
    };
    let twice = |density: &SpinBlockDensity| {
        let double = |block: &ComplexBlock| ComplexBlock {
            re: block.re.scaled(2.0),
            im: block.im.scaled(2.0),
        };
        SpinBlockDensity {
            aa: double(&density.aa),
            ab: double(&density.ab),
            ba: double(&density.ba),
            bb: double(&density.bb),
        }
    };
    let single = evaluate(&q, &base);
    let doubled = evaluate(&q, &twice(&base));
    let fock_scaled = SpinBlockOperator {
        aa: ComplexBlock {
            re: single.fock.aa.re.scaled(2.0),
            im: single.fock.aa.im.scaled(2.0),
        },
        ab: ComplexBlock {
            re: single.fock.ab.re.scaled(2.0),
            im: single.fock.ab.im.scaled(2.0),
        },
        ba: ComplexBlock {
            re: single.fock.ba.re.scaled(2.0),
            im: single.fock.ba.im.scaled(2.0),
        },
        bb: ComplexBlock {
            re: single.fock.bb.re.scaled(2.0),
            im: single.fock.bb.im.scaled(2.0),
        },
    };
    let (linear, fock_scale) = max_block_difference(&doubled.fock, &fock_scaled);
    let quadratic = doubled
        .lambda_response_fock
        .sub(&single.lambda_response_fock.scaled(4.0))
        .expect("resp")
        .max_abs();
    let resp_scale = doubled.lambda_response_fock.max_abs();
    // A second difference in q along a pseudo-random direction.
    let mut seed = 23u64;
    let dq: Vec<f64> = q.iter().map(|_| 0.2 * next(&mut seed)).collect();
    let shifted = |factor: f64| -> Vec<f64> {
        q.iter()
            .zip(dq.iter())
            .map(|(value, d)| value + factor * d)
            .collect()
    };
    let one = evaluate(&shifted(1.0), &base);
    let two = evaluate(&shifted(2.0), &base);
    let second_difference = |a: &Matrix, b: &Matrix, c: &Matrix| -> (f64, f64) {
        let mut out = a.clone();
        out.add_scaled_assign(b, -2.0).expect("second difference");
        out.add_assign(c).expect("second difference");
        (out.max_abs(), b.sub(c).expect("first difference").max_abs())
    };
    let mut fock_curvature = 0.0f64;
    let mut fock_slope = 0.0f64;
    for (a, b, c) in [
        (&two.fock.aa, &one.fock.aa, &single.fock.aa),
        (&two.fock.ab, &one.fock.ab, &single.fock.ab),
        (&two.fock.ba, &one.fock.ba, &single.fock.ba),
        (&two.fock.bb, &one.fock.bb, &single.fock.bb),
    ] {
        for (x, y, z) in [(&a.re, &b.re, &c.re), (&a.im, &b.im, &c.im)] {
            let (curvature, slope) = second_difference(x, y, z);
            fock_curvature = fock_curvature.max(curvature);
            fock_slope = fock_slope.max(slope);
        }
    }
    let (resp_curvature, resp_slope) = second_difference(
        &two.lambda_response_fock,
        &one.lambda_response_fock,
        &single.lambda_response_fock,
    );
    println!(
        "[the spinor dynamic polarizability kernel k4] K(2P) - 2K(P) {linear:.3e} on {fock_scale:.3e}; resp(2P) - 4resp(P) \
         {quadratic:.3e} on {resp_scale:.3e}; q second difference: Fock {fock_curvature:.3e} \
         (slope {fock_slope:.3e}), resp {resp_curvature:.3e} (slope {resp_slope:.3e})"
    );
    assert!(
        fock_scale > 1.0e-3 && resp_scale > 1.0e-6,
        "vacuous exchange"
    );
    assert!(linear <= 1.0e-13 * fock_scale, "{linear:.3e}");
    assert!(
        quadratic <= 1.0e-13 * resp_scale.max(1.0e-12),
        "{quadratic:.3e}"
    );
    assert!(
        fock_curvature <= 1.0e-12 * fock_scale,
        "{fock_curvature:.3e}"
    );
    assert!(
        resp_curvature <= 1.0e-12 * resp_scale.max(1.0e-12),
        "{resp_curvature:.3e}"
    );
}

/// Gate 3: `ζ = 0` reproduces the collinear UHF `α(ω)`.
#[test]
fn zero_spin_orbit_reproduces_the_collinear_uhf_polarizability() {
    let mut generated = state();
    let reference = reference_at(&mut generated, 0.0, 1.0, SpinorFunctional::SymmetricPart);
    let omegas = [0.0, 0.02];
    let spinor = response(&mut generated, &reference, &omegas);
    let uhf = dynamic_polarizability_with_options(
        &mut generated,
        &options(),
        &config(),
        &omegas,
        &DynamicPolarizabilityOptions::default(),
    )
    .expect("UHF alpha(omega)");
    for (index, omega) in omegas.iter().enumerate() {
        let at = &spinor.at[index];
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        let mut imaginary = 0.0f64;
        for a in 0..3 {
            for b in 0..3 {
                worst = worst.max((at.real[a][b] - uhf[index].tensor[a][b]).abs());
                scale = scale.max(uhf[index].tensor[a][b].abs());
                imaginary = imaginary.max(at.imaginary[a][b].abs());
            }
        }
        println!(
            "[the spinor dynamic polarizability zeta=0] omega {omega}: |alpha_spinor - alpha_UHF| {worst:.3e} on {scale:.3e}, \
             |Im alpha| {imaginary:.3e}, {} applications",
            at.iterations
        );
        assert!(worst <= 1.0e-8 * scale, "{worst:.3e} on {scale:.3e}");
        assert!(imaginary <= 1.0e-9 * scale, "{imaginary:.3e}");
    }
    println!(
        "[the spinor dynamic polarizability zeta=0] guard at {:.4}: {:?}; |Lambda v_J| {:.3e} (the exact Goldstone pair)",
        spinor.guard_frequency, spinor.guard_eigenvalues, spinor.rotation_residual
    );
    assert_eq!(spinor.precession_roots, 1);
    assert!(spinor.guard_eigenvalues[0] < 0.0 && spinor.guard_eigenvalues[1] > 0.0);
    assert!(
        spinor.rotation_residual <= 1.0e-7,
        "{:.3e}",
        spinor.rotation_residual
    );
}

/// Gates 4 and 6 at finite `ζ`: `Re α^A = 0`, `α(−ω) = α(ω)*`, and the
/// precession premise — one negative eigenvalue, `ω_p = O(s²)`.
#[test]
fn the_antisymmetric_part_is_imaginary_odd_in_omega_and_the_operator_is_indefinite() {
    let mut generated = state();
    let omega = 0.02;
    let reference = reference_at(&mut generated, 2.0e-2, 1.0, SpinorFunctional::SymmetricPart);
    let out = response(&mut generated, &reference, &[omega, -omega]);
    let (plus, minus) = (&out.at[0], &out.at[1]);
    let mut scale = 0.0f64;
    let mut conjugate = 0.0f64;
    let mut odd = 0.0f64;
    let mut antisymmetric_scale = 0.0f64;
    for a in 0..3 {
        for b in 0..3 {
            scale = scale.max(plus.real[a][b].abs().max(plus.imaginary[a][b].abs()));
            conjugate = conjugate.max((plus.real[a][b] - minus.real[a][b]).abs());
            conjugate = conjugate.max((plus.imaginary[a][b] + minus.imaginary[a][b]).abs());
            odd = odd.max((plus.antisymmetric[a][b] + minus.antisymmetric[a][b]).abs());
            antisymmetric_scale = antisymmetric_scale.max(plus.antisymmetric[a][b].abs());
        }
    }
    println!(
        "[the spinor dynamic polarizability identities] Hermiticity defect {:.3e} / {:.3e}; |alpha(-w) - alpha(w)*| \
         {conjugate:.3e} on {scale:.3e}; |a^A(w) + a^A(-w)| {odd:.3e} on {antisymmetric_scale:.3e}",
        plus.hermiticity_defect, minus.hermiticity_defect
    );
    assert!(
        antisymmetric_scale > 1.0e-7,
        "vacuous alpha^A: {antisymmetric_scale:.3e}"
    );
    assert!(plus.hermiticity_defect <= 1.0e-10 && minus.hermiticity_defect <= 1.0e-10);
    assert!(conjugate <= 1.0e-9 * scale, "{conjugate:.3e}");
    assert!(odd <= 1.0e-6 * antisymmetric_scale, "{odd:.3e}");
    // The precession premise (theory 32.14).
    let half = reference_at(&mut generated, 2.0e-2, 0.5, SpinorFunctional::SymmetricPart);
    let out_half = response(&mut generated, &half, &[omega]);
    let ratio = out.precession_frequency / out_half.precession_frequency;
    println!(
        "[the spinor dynamic polarizability precession] guard at {:.4}: s = 1 {:?}, s = 1/2 {:?}; omega_p(1) {:.6e}, \
         omega_p(1/2) {:.6e}, ratio {ratio:.4}; |Lambda v_J| {:.3e} / {:.3e}",
        out.guard_frequency,
        out.guard_eigenvalues,
        out_half.guard_eigenvalues,
        out.precession_frequency,
        out_half.precession_frequency,
        out.rotation_residual,
        out_half.rotation_residual
    );
    for eigenvalues in [&out.guard_eigenvalues, &out_half.guard_eigenvalues] {
        assert!(
            eigenvalues[0] < 0.0 && eigenvalues[1] > 0.0,
            "{eigenvalues:?}"
        );
    }
    assert!(
        (3.5..=4.5).contains(&ratio),
        "omega_p is not O(zeta^2): ratio {ratio:.4}"
    );
}

/// Gate 5: `α^A/ω` has a finite limit as `ω → 0` — a Richardson ratio of 4
/// on halving `ω` — at the magneto-optical response value `ζ_O = 2e-3`, whose precession root
/// (`ω_p ≈ 2e-5`) lies far below the ladder; the window is lowered to 1e-3 so
/// that `ω/4 = 5e-3` is admissible (theory §32.5). At `ζ_O = 2e-2`
/// (`ω_p = 2.06e-3`, measured) the default window refuses `ω = 0.01` by
/// name: the precession pole is inside it.
#[test]
fn the_antisymmetric_part_is_linear_in_omega_at_small_omega() {
    let mut generated = state();
    let strong = reference_at(&mut generated, 2.0e-2, 1.0, SpinorFunctional::SymmetricPart);
    let error = spinor_dynamic_polarizability(
        &mut generated,
        &options(),
        &strong,
        &[0.01],
        &DynamicPolarizabilityOptions::default(),
        &config(),
    )
    .expect_err("omega = 0.01 is within the window of the precession root at zeta_O = 2e-2");
    println!(
        "[the spinor dynamic polarizability O(omega)] zeta_O = 2e-2, omega = 0.01: refused: {error}"
    );
    assert!(error.to_string().contains("PRECESSION"), "{error}");
    let reference = reference_at(&mut generated, 2.0e-3, 1.0, SpinorFunctional::SymmetricPart);
    let omega = 0.02;
    let narrow = DynamicPolarizabilityOptions {
        near_resonance_window: 1.0e-3,
        ..DynamicPolarizabilityOptions::default()
    };
    let out = spinor_dynamic_polarizability(
        &mut generated,
        &options(),
        &reference,
        &[omega, omega / 2.0, omega / 4.0],
        &narrow,
        &config(),
    )
    .expect("the ladder at zeta_O = 2e-3");
    assert!(out.converged, "{:?}", out.warnings);
    println!(
        "[the spinor dynamic polarizability O(omega)] zeta_O = 2e-3: omega_p {:.3e}; precession certificate at {:.4e}: {:?}",
        out.precession_frequency, out.precession_guard_frequency, out.precession_guard_eigenvalues
    );
    let (mut pa, mut pb, mut best) = (0usize, 0usize, 0.0f64);
    for a in 0..3 {
        for b in 0..3 {
            if out.at[2].antisymmetric[a][b].abs() > best {
                best = out.at[2].antisymmetric[a][b].abs();
                pa = a;
                pb = b;
            }
        }
    }
    let slope = |k: usize| out.at[k].antisymmetric[pa][pb] / out.at[k].omega;
    let (s1, s2, s4) = (slope(0), slope(1), slope(2));
    let ratio = (s1 - s2) / (s2 - s4);
    println!(
        "[the spinor dynamic polarizability O(omega)] Im alpha^A[{pa}][{pb}]/omega: {s1:+.10e} {s2:+.10e} {s4:+.10e}, ratio \
         {ratio:.4}"
    );
    assert!(best > 1.0e-7, "vacuous: {best:.3e}");
    assert!((3.5..=4.5).contains(&ratio), "ratio {ratio:.4}");
}

/// The ζ-difference `D(s)` of theory (32.17) on the chosen functional.
fn zeta_differences(
    generated: &mut GeneratedScfState,
    oxygen: f64,
    omega: f64,
    functional: SpinorFunctional,
) -> Vec<[[f64; 3]; 3]> {
    let mut out = Vec::new();
    for s in [1.0, 0.5, 0.25] {
        let plus_reference = reference_at(generated, oxygen, s, functional);
        let minus_reference = reference_at(generated, oxygen, -s, functional);
        let solve = |generated: &mut GeneratedScfState, reference: &NoncollinearScfResult| {
            let result = spinor_dynamic_polarizability_inner(
                generated,
                &options(),
                reference,
                &[omega],
                &DynamicPolarizabilityOptions::default(),
                &config(),
            )
            .expect("spinor alpha");
            assert!(result.converged, "{:?}", result.warnings);
            result.at[0].antisymmetric
        };
        let plus = solve(generated, &plus_reference);
        let minus = solve(generated, &minus_reference);
        let mut d = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                d[a][b] = (plus[a][b] - minus[a][b]) / (2.0 * s);
            }
        }
        out.push(d);
    }
    out
}

/// Gate 7, THE ORACLE (theory (32.17)): the Richardson ζ-difference of the
/// spinor `α^A` equals the magneto-optical response's `α^{MO}_{ab,z}` on the same state.
#[test]
fn the_zeta_difference_of_the_spinor_antisymmetric_polarizability_is_the_mo1_tensor() {
    let mut generated = state();
    let oxygen = 2.0e-2;
    let omega = 0.02;
    let mo1 = magneto_optical_response(
        &mut generated,
        &options(),
        &table(oxygen),
        &[omega],
        &DynamicPolarizabilityOptions::default(),
        &config(),
    )
    .expect("the magneto-optical response");
    let d = zeta_differences(
        &mut generated,
        oxygen,
        omega,
        SpinorFunctional::SymmetricPart,
    );
    let (mut pa, mut pb, mut best) = (0usize, 0usize, 0.0f64);
    for a in 0..3 {
        for b in 0..3 {
            if mo1.at[0].tensor[a][b][2].abs() > best {
                best = mo1.at[0].tensor[a][b][2].abs();
                pa = a;
                pb = b;
            }
        }
    }
    let ratio = (d[0][pa][pb] - d[1][pa][pb]) / (d[1][pa][pb] - d[2][pa][pb]);
    let mut worst = 0.0f64;
    let mut extrapolated = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            extrapolated[a][b] = d[2][a][b] + (d[2][a][b] - d[1][a][b]) / 3.0;
            worst = worst.max((extrapolated[a][b] - mo1.at[0].tensor[a][b][2]).abs());
        }
    }
    println!(
        "[the spinor dynamic polarizability ORACLE] D(s)[{pa}][{pb}] at s = 1, 1/2, 1/4: {:+.10e} {:+.10e} {:+.10e}, \
         Richardson ratio {ratio:.4}, extrapolate {:+.10e}, the magneto-optical response {:+.10e}; worst component \
         {worst:.3e} on {best:.3e}",
        d[0][pa][pb], d[1][pa][pb], d[2][pa][pb], extrapolated[pa][pb], mo1.at[0].tensor[pa][pb][2]
    );
    assert!(
        best > 1.0e-6,
        "vacuous the magneto-optical response tensor: {best:.3e}"
    );
    assert!((3.5..=4.5).contains(&ratio), "Richardson ratio {ratio:.4}");
    assert!(worst <= 1.0e-4 * best, "oracle: {worst:.3e} on {best:.3e}");
}

/// Gate 7, the size of convention §32.3(b): the same `D(s)` with references
/// converged on the covariant `E` (whose exchange reaches the imaginary SOC
/// density), measured against the magneto-optical response.
#[test]
fn the_covariant_reference_misses_mo1_by_the_anti_hermitian_exchange() {
    let mut generated = state();
    let oxygen = 2.0e-2;
    let omega = 0.02;
    let mo1 = magneto_optical_response(
        &mut generated,
        &options(),
        &table(oxygen),
        &[omega],
        &DynamicPolarizabilityOptions::default(),
        &config(),
    )
    .expect("the magneto-optical response");
    let d = zeta_differences(&mut generated, oxygen, omega, SpinorFunctional::Covariant);
    let mut worst = 0.0f64;
    let mut best = 0.0f64;
    for a in 0..3 {
        for b in 0..3 {
            let extrapolated = d[2][a][b] + (d[2][a][b] - d[1][a][b]) / 3.0;
            worst = worst.max((extrapolated - mo1.at[0].tensor[a][b][2]).abs());
            best = best.max(mo1.at[0].tensor[a][b][2].abs());
        }
    }
    println!(
        "[the spinor dynamic polarizability convention] covariant references: |D_R - the magneto-optical response| {worst:.3e} on {best:.3e} \
         ({:.3} %): the anti-Hermitian exchange of the spin-orbit coupling in the spinor Fock functional in the reference",
        100.0 * worst / best
    );
    assert!(best > 1.0e-6);
    // The public entry refuses such a reference by name.
    let reference = reference_at(&mut generated, oxygen, 1.0, SpinorFunctional::Covariant);
    let error = spinor_dynamic_polarizability(
        &mut generated,
        &options(),
        &reference,
        &[omega],
        &DynamicPolarizabilityOptions::default(),
        &config(),
    )
    .expect_err("a covariant, non-symmetric reference is refused");
    assert!(error.to_string().contains("COVARIANT"), "{error}");
}

/// The MINRES solve against a dense solve of the same Hermitian system, on
/// the spin–orbit reference (small enough to build `Λ` column by column).
#[test]
fn minres_matches_the_dense_solve_of_the_indefinite_system() {
    let mut generated = state();
    let reference = reference_at(&mut generated, 2.0e-2, 1.0, SpinorFunctional::SymmetricPart);
    let base = reference.orbitals.density();
    let kernel = SpinorKernel::new(
        &mut generated.scc_potential,
        &options(),
        &generated.electronic_state,
        &base,
    )
    .expect("kernel");
    let system =
        SpinorSystem::new(&reference.orbitals, &reference.orbital_energies).expect("system");
    let field = generated
        .scc_potential
        .field_coupling_fock([0.0, 0.0, 1.0])
        .expect("h_z");
    let potential = &generated.scc_potential;
    let omega = 0.02;
    let dim = 2 * system.nocc * system.nvirt;
    let mut dense = faer::Mat::<c64>::zeros(dim, dim);
    for column in 0..dim {
        let mut unit = vec![c64::new(0.0, 0.0); dim];
        unit[column] = c64::new(1.0, 0.0);
        let image = system
            .shifted(&kernel, potential, omega, &unit)
            .expect("column");
        for row in 0..dim {
            dense[(row, column)] = image[row];
        }
    }
    let mut hermiticity = 0.0f64;
    let mut scale = 0.0f64;
    for i in 0..dim {
        for j in 0..dim {
            hermiticity = hermiticity.max((dense[(i, j)] - dense[(j, i)].conj()).norm());
            scale = scale.max(dense[(i, j)].norm());
        }
    }
    let eigen = dense
        .self_adjoint_eigen(faer::Side::Lower)
        .expect("dense eigen");
    let mut values: Vec<f64> = (0..dim).map(|k| eigen.S()[k].re).collect();
    values.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let negatives = values.iter().filter(|v| **v < 0.0).count();
    println!(
        "[the spinor dynamic polarizability dense] dimension {dim}: Hermiticity {hermiticity:.3e} on {scale:.3e}; lowest \
         eigenvalues {:?}; {negatives} negative",
        &values[..4]
    );
    assert!(hermiticity <= 1.0e-12 * scale, "{hermiticity:.3e}");
    assert_eq!(negatives, 1, "exactly the precession direction is negative");
    // The z-field solve both ways.
    let n = field.nrows();
    let spinor = faer::Mat::from_fn(2 * n, 2 * n, |row, column| {
        if row / n == column / n {
            c64::new(field[(row % n, column % n)], 0.0)
        } else {
            c64::new(0.0, 0.0)
        }
    });
    let b: Vec<c64> = system
        .project(&spinor)
        .expect("rhs")
        .iter()
        .map(|value| -*value)
        .collect();
    // The dense solve through the eigendecomposition: x = U diag(1/λ) U† b.
    let u = eigen.U();
    let mut projected = vec![c64::new(0.0, 0.0); dim];
    for k in 0..dim {
        let mut acc = c64::new(0.0, 0.0);
        for row in 0..dim {
            acc += u[(row, k)].conj() * b[row];
        }
        projected[k] = acc / eigen.S()[k].re;
    }
    let direct = faer::Mat::from_fn(dim, 1, |row, _| {
        (0..dim).fold(c64::new(0.0, 0.0), |acc, k| {
            acc + u[(row, k)] * projected[k]
        })
    });
    let precondition: Vec<f64> = system.diagonal(omega).iter().map(|d| d.abs()).collect();
    let mut apply = |v: &[c64]| system.shifted(&kernel, potential, omega, v);
    let (iterative, report) = minres(&mut apply, &b, &precondition, 1.0e-12, 4000).expect("MINRES");
    let mut worst = 0.0f64;
    let mut size = 0.0f64;
    for row in 0..dim {
        worst = worst.max((iterative[row] - direct[(row, 0)]).norm());
        size = size.max(direct[(row, 0)].norm());
    }
    println!(
        "[the spinor dynamic polarizability dense] MINRES vs LU: {worst:.3e} on {size:.3e}, residual {:.3e} after {} \
         applications",
        report.residual, report.iterations
    );
    assert!(report.converged);
    assert!(worst <= 1.0e-9 * size, "{worst:.3e}");
}


#[test]
fn spinor_minres_preserves_exact_krylov_termination_and_absolute_operator_scale() {
    use std::cell::Cell;

    let z = c64::new(0.0,0.0);
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let u = [c64::new(half,0.0),c64::new(0.0,half),z,z];
    let v = [c64::new(half,0.0),c64::new(0.0,-half),z,z];
    let multiply = |x: &[c64]| [
        -x[0]*0.75+c64::new(0.0,1.25)*x[1],
        -x[1]*0.75+c64::new(0.0,-1.25)*x[0],
        x[2]*3.0,x[3]*7.0,
    ];
    let l2 = |x: &[c64]| x.iter().fold(0.0_f64, |r, v| r.hypot(v.norm()));
    let mut solution_error = 0.0_f64;
    let mut residual_error = 0.0_f64;
    for scale in [1.0,2.0_f64.powi(-240)] {
        for admixture in [0.0,2.0_f64.powi(-20)] {
            let calls = Cell::new(0);
            let mut apply = |x: &[c64]| {
                calls.set(calls.get()+1);
                Ok(multiply(x).map(|v| v*scale).to_vec())
            };
            let source: [c64;4] = std::array::from_fn(|j| (-2.0*u[j]+admixture*v[j])*scale);
            let expected: [c64;4] = std::array::from_fn(|j| u[j]+(2.0*admixture)*v[j]);
            let (answer, report) = super::solver::minres(&mut apply,&source,&[1.0;4],1.0e-12,12).unwrap();
            let difference = answer.iter().zip(expected).map(|(a,b)| *a-b).collect::<Vec<_>>();
            solution_error=solution_error.max(l2(&difference)/l2(&expected));
            let product=multiply(&answer);
            let delta: [c64;4] = std::array::from_fn(|j| source[j]-scale*product[j]);
            let true_residual = l2(&delta)/l2(&source);
            residual_error=residual_error.max((report.residual-true_residual).abs());
            assert!(report.converged && report.residual<=1.0e-12 && true_residual<=1.0e-12);
            assert!(calls.get()<=12 && report.iterations==calls.get());
        }
    }
    let mut do_not_apply = |_: &[c64]| panic!("zero source must not call the operator");
    let (zero, report) = super::solver::minres(&mut do_not_apply,&[z;4],&[1.0;4],1.0e-12,12).unwrap();
    assert_eq!(zero,vec![z;4]);
    assert!(report.converged && report.iterations==0 && report.residual==0.0);
    assert!(solution_error<1.0e-11 && residual_error<2.0e-14);
    println!("spinor MINRES solution {solution_error:.3e}, independent residual {residual_error:.3e}");
}


#[test]
fn spinor_onsager_transpose_holds_for_an_independent_particle_pair_of_references() {
    use crate::spin::noncollinear::SpinorOrbitals;
    use faer::Mat;

    let h = std::f64::consts::FRAC_1_SQRT_2;
    let spatial = [[[0.0,1.0],[1.0,0.0]], [[1.0,0.0],[0.0,-1.0]], [[0.5,0.25],[0.25,-0.5]]];
    let fields: [Mat<c64>;3] = spatial.map(|d| Mat::from_fn(4,4,|i,j| {
        c64::new(if i/2==j/2 {d[i%2][j%2]} else {0.0},0.0)
    }));
    let base: Mat<c64> = Mat::from_fn(4,4,|row, col| {
        if row/2!=col%2 {return c64::new(0.0,0.0);}
        if row%2==0 {c64::new(h,0.0)} else {c64::new(0.0,if col<2 {-h} else {h})}
    });
    let reverse: Mat<c64> = Mat::from_fn(4,4,|row,col| {
        base[((row+2)%4,col)].conj() * if row<2 {1.0} else {-1.0}
    });
    let omega=0.0625;
    let gap=0.75;
    let active_dipoles=[c64::new(0.0,1.0),c64::new(1.0,0.0),c64::new(0.5,0.25)];
    let mut tensors=Vec::new();
    let mut response_error=0.0_f64;
    let mut density_error=0.0_f64;
    for (time_reverse, coefficients) in [(false,base),(true,reverse)] {
        let part = |imaginary| {
            let mut values=Matrix::zeros(4,4);
            for i in 0..4 {for j in 0..4 {
                let value=coefficients[(i,j)];
                values[(i,j)] = if imaginary {value.im} else {value.re};
            }}
            values
        };
        let orbitals=SpinorOrbitals {re:part(false),im:part(true),occupied:vec![0]};
        let system=SpinorSystem::new(&orbitals,&[-0.5,0.0,0.25,0.75]).unwrap();
        let sources=fields.iter().map(|field|system.project(field).unwrap()).collect::<Vec<_>>();
        let diagonal=system.diagonal(omega);
        let solutions=sources.iter().map(|source| {
            let mut operator=|x:&[c64]| Ok(x.iter().zip(&diagonal).map(|(v,d)|*v * *d).collect());
            let rhs=source.iter().map(|v|-*v).collect::<Vec<_>>();
            let (solution,report)=super::solver::minres(&mut operator,&rhs,&diagonal,1.0e-13,24).unwrap();
            assert!(report.converged && report.residual<1.0e-13);
            solution
        }).collect::<Vec<_>>();
        let tensor=spinor_polarizability_tensor(3,&sources,&solutions,omega).unwrap();
        for b in 0..3 {
            let density=system.density(&solutions[b]).unwrap();
            for a in 0..3 {
                let (d_a,d_b) = (active_dipoles[a],active_dipoles[b]);
                let forward = d_a * d_b.conj()/(gap-omega) + d_b * d_a.conj()/(gap+omega);
                let expected = if time_reverse {forward.conj()} else {forward};
                response_error=response_error.max((expected-tensor[a][b]).norm());
                assert!((tensor[a][b]-tensor[b][a].conj()).norm()<3.0e-12);
                let trace=(0..4).map(|i| (0..4).map(|j|fields[a][(i,j)]*density[(j,i)]).sum::<c64>()).sum::<c64>();
                density_error=density_error.max((trace+tensor[a][b]).norm());
            }
        }
        tensors.push(tensor);
    }
    let forward=tensors[0];
    let reversed=tensors[1];
    assert!((forward[0][0].re-384.0/143.0).abs()<3.0e-12);
    assert!((forward[1][1].re-384.0/143.0).abs()<3.0e-12);
    assert!((forward[0][1].im-32.0/143.0).abs()<3.0e-12);
    assert!(reversed[0][1].im < -0.2);
    let mut reciprocity = 0.0_f64;
    for a in 0..3 { for b in 0..3 {
        reciprocity=reciprocity.max((reversed[a][b]-forward[b][a]).norm());
    }}
    println!("spinor Onsager {reciprocity:.3e}, independent Lehmann {response_error:.3e}, AO density {density_error:.3e}");
    assert!(response_error<3.0e-12 && density_error<3.0e-12 && reciprocity<3.0e-12);
}
