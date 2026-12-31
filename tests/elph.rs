// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates for the electron-phonon route (`dfpt::elph`, design §18.4).
//!
//! Three kinds of gate, in the order a reader should trust them:
//!
//! 1. **An EXACT identity on a real crystal.** The band-diagonal vertex
//!    `g^b_nn(k, 0)` must equal, bit for bit, the deformation potential
//!    `𝔉_nn − ε_n 𝔰_nn` that [`gxtb_rs::dfpt::solve_q`]'s metallic path
//!    already computes from theory (17.5). It is the same arithmetic written
//!    twice, so it is asserted with `==` and not to a tolerance — the same
//!    discipline that caught the one-ULP complex-division defect in the
//!    crystal-IR route.
//! 2. **Analytically KNOWN references for `α²F`, `λ` and `ω_log`.** A single
//!    Einstein branch with every electron exactly on the Fermi level makes
//!    `α²F(ω) = A g_σph(ω − ω₀)` with `A = w_k|g|² δ_σF(0)²/N(E_F)` in closed
//!    form, so `λ` and `ω_log` have closed-form small-`σ_ph` expansions
//!
//!    ```text
//!      λ ω₀ / (2A) = 1 + (σ_ph/ω₀)² + 3(σ_ph/ω₀)⁴ + …
//!      −ln(ω_log/ω₀) = (3/2)(σ_ph/ω₀)² + …
//!    ```
//!
//!    so the leading coefficients (`1` and `3/2`) are MEASURED here, and the
//!    residual is arbitrated by halving `σ_ph` and demanding a Richardson
//!    ratio near 4. This is the "certified reference" pattern: the algebra is
//!    falsifiable without a production-scale run. The ELECTRONIC width is held
//!    fixed throughout, because moving both at once would mix two
//!    convergences into one curve.
//! 3. **Refusals that must stay refusals** — an acoustic or imaginary branch,
//!    a `μ*` that removes the Allen-Dynes denominator, an insulating ground
//!    state, and the typed deferral of the imaginary-axis Eliashberg solver.

use faer::c64;
use faer::mat::Mat;

use gxtb_rs::GxtbError;
use gxtb_rs::dfpt::dynmat_q::DynmatQInputs;
use gxtb_rs::dfpt::elph::{
    AllenDynesTc, BranchCoupling, CartesianVertexAtQ, ElectronPhononOptions, VertexElement,
    allen_dynes_tc, cartesian_vertex_at_q, electron_phonon_report, eliashberg_function,
    imaginary_axis_eliashberg_refusal, lambda_smearing_sweep, mode_vertex,
};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_1;

/// A dimerized lithium chain: the smallest METAL among the DFPT fixtures, and
/// the only kind of system on which an Eliashberg calculation means anything.
/// MEASURED cost of the `[2,1,1]` build: 48.3 s (design §12 (the heavy-gate backlog)).
fn lithium_chain() -> Molecule {
    let short = 2.6 * ANGSTROM;
    let long = 3.4 * ANGSTROM;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 3,
                position: [short, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("Li2")
    .with_cell(
        Lattice::new([[short + long, 0.0, 0.0], [0.0, 18.0, 0.0], [0.0, 0.0, 18.0]])
            .expect("chain"),
    )
}

fn metallic_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(0.01);
    options
}

// ---------------------------------------------------------------------------
// 1. The EXACT identity on a real crystal
// ---------------------------------------------------------------------------

/// `g^b_nn(k, 0)` must be, BIT FOR BIT, the deformation potential
/// `𝔉_nn − ε_n 𝔰_nn`.
///
/// This is what fixes the `½(ε_m + ε_n)` Pulay convention: any other choice
/// (`ε_n 𝔰`, `ε_m 𝔰`, or dropping the term) either fails this or passes it
/// vacuously while differing off-diagonal. The equality is exact because
/// `0.5 * (ε + ε)` is `ε` in IEEE-754 — so a failure here is a REAL
/// disagreement (left and right band blocks that are not the same object at
/// `q = 0`), never a rounding artefact.
#[test]
fn the_band_diagonal_vertex_is_exactly_the_deformation_potential() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let molecule = lithium_chain();
    let mut inputs = DynmatQInputs::build(&calculator, &molecule, [2, 1, 1], &metallic_options())
        .expect("DFPT inputs for the Li chain");
    let vertex = cartesian_vertex_at_q(
        &mut inputs,
        [0.0, 0.0, 0.0],
        &ResponseSolverConfig::default(),
    )
    .expect("the vertex at q = 0");
    assert!(vertex.converged, "the vertex solves must converge");

    let mut checked = 0usize;
    let mut worst_imaginary = 0.0f64;
    for (b, per_k) in vertex.vertex.iter().enumerate() {
        for (index, block) in per_k.iter().enumerate() {
            let reference = &vertex.deformation_potential[b][index];
            assert_eq!(
                reference.len(),
                block.ncols().min(block.nrows()),
                "the deformation potential must cover the band diagonal"
            );
            for (n, &expected) in reference.iter().enumerate() {
                let value = block[(n, n)];
                assert_eq!(
                    value.re.to_bits(),
                    expected.to_bits(),
                    "g^{b}_{n}{n}(k[{index}]) = {:.17e} is not the deformation potential \
                     {expected:.17e}; the two are the same arithmetic and must agree bit for \
                     bit at q = 0",
                    value.re
                );
                worst_imaginary = worst_imaginary.max(value.im.abs());
                checked += 1;
            }
        }
    }
    assert!(checked > 0, "no band diagonal was checked");
    // NOT a gate on the convention -- a measured number. The first-order Fock
    // is Hermitian at q = 0, so its band diagonal is real up to round-off;
    // this prints how real it actually was.
    eprintln!(
        "elph: {checked} band-diagonal elements agree EXACTLY with the deformation potential; \
         worst |Im g_nn| = {worst_imaginary:.3e} Eh/bohr"
    );
    assert!(
        worst_imaginary < 1.0e-8,
        "the band-diagonal vertex should be real at q = 0, worst |Im| = {worst_imaginary:.3e}"
    );
}

/// An insulating (integer-filled) ground state has no Fermi surface, and the
/// route must say so rather than integrating a Gaussian against nothing.
#[test]
fn an_integer_filled_state_has_no_fermi_surface_to_couple_to() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let molecule = lithium_chain();
    // No electronic temperature: the aufbau path, which carries no smearing.
    let mut inputs = DynmatQInputs::build(
        &calculator,
        &molecule,
        [2, 1, 1],
        &GeneratedScfOptions::default(),
    )
    .expect("DFPT inputs");
    let options = ElectronPhononOptions {
        replication: [2, 1, 1],
        q_mesh: [2, 1, 1],
        fermi_smearing: 0.01,
        phonon_smearing: 5.0e-5,
        smearing_ladder: vec![0.01],
        mu_star: 0.1,
        frequency_points: 64,
        acoustic_cutoff_cm: 10.0,
        solver: ResponseSolverConfig::default(),
    };
    let error = electron_phonon_report(&mut inputs, &molecule, &options)
        .expect_err("an integer-filled state must be refused");
    let text = format!("{error}");
    assert!(
        text.contains("Fermi surface"),
        "the refusal must name the missing Fermi surface, got: {text}"
    );
}

// ---------------------------------------------------------------------------
// 2. Analytically known references
// ---------------------------------------------------------------------------

/// One Einstein branch, every electron exactly on the Fermi level: a synthetic
/// input whose `α²F` is `A g_σ(ω − ω₀)` with `A` known in closed form.
fn einstein(frequency: f64, magnitude_squared: f64) -> Vec<BranchCoupling> {
    vec![BranchCoupling {
        q_fractional: [0.0, 0.0, 0.0],
        q_weight: 1.0,
        branch: 0,
        frequency,
        elements: vec![VertexElement {
            k: 0,
            m: 0,
            n: 0,
            magnitude_squared,
            energy_left: 0.0,
            energy_right: 0.0,
        }],
    }]
}

/// A frequency grid covering `ω₀ ± 12σ` finely enough that the trapezoid rule
/// on a Gaussian is exact to far below the effects being measured.
fn grid(frequency: f64, sigma: f64, points: usize) -> Vec<f64> {
    let low = (frequency - 12.0 * sigma).max(sigma / 16.0);
    let high = frequency + 12.0 * sigma;
    (0..points)
        .map(|index| low + (high - low) * index as f64 / (points - 1) as f64)
        .collect()
}

/// Physical moments are sums over discrete branches. The display curve retains
/// the normalised Gaussian and its finite-interval trapezoidal area.
#[test]
fn the_einstein_mode_reproduces_its_closed_form_lambda_and_omega_log() {
    use std::f64::consts::TAU;
    let soft = 0.0003;
    let hard = 0.006;
    let electronic = 0.01;
    let dos = 3.;
    // With Gaussian delta(0)^2 = 1/(2 pi sigma^2), choose the branch
    // weight A = omega/3, so the exact dimensionless coupling is 2/3.
    let square = soft / 3. * dos * TAU * electronic * electronic;
    let mut branches = einstein(soft, square);
    branches.extend(einstein(hard, 0.));
    for points in [512, 4096, 65536] {
        let steps: Vec<_> = (0..points)
            .map(|i| 0.008 * i as f64 / (points - 1) as f64)
            .collect();
        for width in [0.0001, 0.0002] {
            let result =
                eliashberg_function(&branches, &steps, 1., dos, electronic, width).unwrap();
            assert!((result.lambda - 2. / 3.).abs() < 1e-14);
            assert!((result.omega_log / soft - 1.).abs() < 1e-14);
            let mut integral = 0.;
            for (i, &w) in steps.iter().enumerate() {
                let expected =
                    soft / 3. / (TAU.sqrt() * width) * (-0.5 * ((w - soft) / width).powi(2)).exp();
                assert!((result.alpha2f[i] - expected).abs() < 1e-14);
                if i > 0 {
                    integral +=
                        (w - steps[i - 1]) * (result.alpha2f[i] + result.alpha2f[i - 1]) / 2.;
                }
            }
            assert!((result.area - integral).abs() < 1e-16);
        }
    }

    let grid = [0., 0.2, 1.];
    let single = einstein(1., 0.01);
    let result = eliashberg_function(&single, &grid, 1., dos, electronic, 0.1).unwrap();
    let area = 0.1 * (result.alpha2f[0] + result.alpha2f[1])
        + 0.4 * (result.alpha2f[1] + result.alpha2f[2]);
    assert!((result.area - area).abs() < 1e-14);
    // A coarse two-point grid isolates the formerly omitted first interval.
    let result = eliashberg_function(&single, &[0., 1.], 1., dos, electronic, 0.1).unwrap();
    assert_eq!(result.area, 0.5 * (result.alpha2f[0] + result.alpha2f[1]));
    for invalid in [
        vec![1., 0.5],
        vec![0.2, 0.2],
        vec![1.],
        vec![0., f64::NAN],
        vec![-1., 1.],
    ] {
        assert!(eliashberg_function(&single, &invalid, 1., dos, electronic, 0.1).is_err());
    }
    for invalid in [-1., f64::NAN, f64::INFINITY] {
        assert!(
            eliashberg_function(&einstein(1., invalid), &grid, 1., dos, electronic, 0.1).is_err()
        );
    }
}

/// The smearing sweep must report exactly what a direct evaluation at each
/// width reports — it is the same call, and a sweep that disagreed with it
/// would make the convergence evidence meaningless.
#[test]
fn the_smearing_sweep_is_the_same_evaluation_at_each_width() {
    let frequency = 4.0e-3;
    let branches = einstein(frequency, 2.5e-7);
    let ladder = [frequency / 20.0, frequency / 40.0, frequency / 80.0];
    let points = grid(frequency, ladder[0], 4001);
    let phonon = frequency / 40.0;
    let sweep =
        lambda_smearing_sweep(&branches, &points, 1.0, 3.0, &ladder, phonon).expect("sweep");
    assert_eq!(sweep.len(), ladder.len());
    for (point, &sigma) in sweep.iter().zip(ladder.iter()) {
        let direct =
            eliashberg_function(&branches, &points, 1.0, 3.0, sigma, phonon).expect("direct");
        assert_eq!(point.fermi_smearing.to_bits(), sigma.to_bits());
        assert_eq!(point.lambda.to_bits(), direct.lambda.to_bits());
        assert_eq!(point.omega_log.to_bits(), direct.omega_log.to_bits());
    }
    // The sweep must also SHOW something: lambda has to move with sigma, or
    // the convergence evidence is vacuous.
    let spread = (sweep[0].lambda - sweep[2].lambda).abs() / sweep[2].lambda;
    eprintln!(
        "elph sweep: lambda {:.9e} -> {:.9e} -> {:.9e} over sigma_F/omega0 = 1/20, 1/40, 1/80 \
         (relative spread {spread:.3e}) at fixed sigma_ph = omega0/40",
        sweep[0].lambda, sweep[1].lambda, sweep[2].lambda
    );
    assert!(
        spread > 1.0e-4,
        "the smearing sweep moved lambda by only {spread:.3e}: it is not exercising the \
         dependence it exists to expose"
    );
}

/// `mode_vertex` with a unit polarization on one Cartesian axis is EXACTLY
/// the Cartesian vertex divided by `√(2Mω)` — no accumulation error, because
/// the other branches contribute exact zeros.
#[test]
fn the_mode_vertex_is_exactly_the_scaled_cartesian_vertex() {
    let mut cartesian = synthetic_vertex();
    let masses = vec![12_000.0, 12_000.0, 12_000.0, 9_000.0, 9_000.0, 9_000.0];
    let frequency = 3.0e-3;
    let mut eigenvector = vec![[0.0, 0.0]; 6];
    eigenvector[4] = [1.0, 0.0];
    let blocks = mode_vertex(&cartesian, &eigenvector, &masses, frequency).expect("mode vertex");
    let amplitude = 1.0 / (2.0 * masses[4] * frequency).sqrt();
    for (index, block) in blocks.iter().enumerate() {
        let source = &cartesian.vertex[4][index];
        for m in 0..block.nrows() {
            for n in 0..block.ncols() {
                assert_eq!(
                    block[(m, n)].re.to_bits(),
                    (amplitude * source[(m, n)].re).to_bits()
                );
                assert_eq!(
                    block[(m, n)].im.to_bits(),
                    (amplitude * source[(m, n)].im).to_bits()
                );
            }
        }
    }

    // An acoustic or imaginary branch is REFUSED, never damped.
    for bad in [0.0, -1.0e-4, f64::NAN] {
        let error = mode_vertex(&cartesian, &eigenvector, &masses, bad)
            .expect_err("a non-positive frequency must be refused");
        assert!(
            format!("{error}").contains("zero-point amplitude"),
            "the refusal must name the 1/sqrt(2 M omega) that has no limit there"
        );
    }
    // A length mismatch is a dimension error, not a silent truncation.
    cartesian.vertex.pop();
    assert!(mode_vertex(&cartesian, &eigenvector, &masses, frequency).is_err());
}

/// Six Cartesian degrees of freedom on two k points, three bands each, with
/// values that are distinct so a transposition cannot hide.
fn synthetic_vertex() -> CartesianVertexAtQ {
    let nk = 2;
    let ndof = 6;
    let nband = 3;
    let mut vertex = Vec::with_capacity(ndof);
    for b in 0..ndof {
        let mut per_k = Vec::with_capacity(nk);
        for index in 0..nk {
            let mut block = Mat::<c64>::zeros(nband, nband);
            for m in 0..nband {
                for n in 0..nband {
                    let seed = (1 + b) as f64 * 1.0e-3
                        + (1 + index) as f64 * 1.0e-4
                        + (1 + m) as f64 * 1.0e-5
                        + (1 + n) as f64 * 1.0e-6;
                    block[(m, n)] = c64::new(seed, 0.5 * seed);
                }
            }
            per_k.push(block);
        }
        vertex.push(per_k);
    }
    CartesianVertexAtQ {
        q_fractional: [0.0, 0.0, 0.0],
        kpoints: vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        vertex,
        energies_left: vec![vec![-0.1, 0.0, 0.1]; nk],
        energies_right: vec![vec![-0.1, 0.0, 0.1]; nk],
        deformation_potential: vec![vec![vec![0.0; nband]; nk]; ndof],
        converged: true,
        residual: 0.0,
    }
}

// ---------------------------------------------------------------------------
// 3. The fit formula, and the refusals
// ---------------------------------------------------------------------------

/// Allen-Dynes at `λ = 1`, `ω_log = 10⁻³ Eh`, `μ* = 0.10`, against arithmetic
/// done by hand:
///
/// ```text
///   λ − μ*(1 + 0.62λ) = 1 − 0.1·1.62      = 0.838
///   −1.04(1 + λ)/0.838                    = −2.4821002386634845
///   T_c = (10⁻³/1.2)·e^{−2.48210…}        = 6.9639607832129e−5 Eh
///                                         = 21.990469617877114 K
/// ```
#[test]
fn allen_dynes_matches_hand_arithmetic_and_echoes_its_mu_star() {
    let result: AllenDynesTc = allen_dynes_tc(1.0, 1.0e-3, 0.10).expect("Allen-Dynes");
    let expected = 21.990_469_617_877_114;
    let relative = (result.tc_kelvin - expected).abs() / expected;
    eprintln!(
        "elph Allen-Dynes: T_c = {:.12} K (hand value {expected:.12} K, relative {relative:.3e})",
        result.tc_kelvin
    );
    assert!(
        relative < 1.0e-12,
        "T_c = {:.17e} K misses the hand value {expected:.17e} K by {relative:.3e}",
        result.tc_kelvin
    );
    // mu* is echoed, so a T_c can never be quoted without it.
    assert_eq!(result.mu_star.to_bits(), 0.10f64.to_bits());
    assert_eq!(result.lambda.to_bits(), 1.0f64.to_bits());
    assert_eq!(result.omega_log.to_bits(), 1.0e-3f64.to_bits());

    // Where the fit has no superconducting solution it refuses rather than
    // inventing one.
    let error = allen_dynes_tc(0.05, 1.0e-3, 0.10).expect_err("a negative denominator");
    assert!(format!("{error}").contains("no superconducting solution"));
    assert!(allen_dynes_tc(1.0, 1.0e-3, -0.01).is_err(), "mu* < 0");
    assert!(allen_dynes_tc(-1.0, 1.0e-3, 0.1).is_err(), "lambda < 0");
    assert!(allen_dynes_tc(1.0, 0.0, 0.1).is_err(), "omega_log = 0");
}

/// An acoustic or imaginary branch must be excluded by the caller; `α²F`
/// refuses to damp one, and the smearing must be a positive input.
#[test]
fn alpha2f_refuses_what_it_cannot_honestly_integrate() {
    let branches = einstein(4.0e-3, 2.5e-7);
    let points = grid(4.0e-3, 1.0e-4, 501);
    let ok = (1.0e-3, 1.0e-4);
    assert!(
        eliashberg_function(&branches, &points, 1.0, 3.0, 0.0, ok.1).is_err(),
        "sigma_F = 0"
    );
    assert!(
        eliashberg_function(&branches, &points, 1.0, 3.0, ok.0, 0.0).is_err(),
        "sigma_ph = 0"
    );
    assert!(
        eliashberg_function(&branches, &points, 0.0, 3.0, ok.0, ok.1).is_err(),
        "w_k = 0"
    );
    assert!(
        eliashberg_function(&branches, &points, 1.0, 0.0, ok.0, ok.1).is_err(),
        "N(E_F) = 0"
    );
    assert!(
        eliashberg_function(&branches, &[], 1.0, 3.0, ok.0, ok.1).is_err(),
        "empty grid"
    );

    let imaginary = einstein(-4.0e-3, 2.5e-7);
    let error = eliashberg_function(&imaginary, &points, 1.0, 3.0, ok.0, ok.1)
        .expect_err("an imaginary branch must be refused");
    assert!(
        format!("{error}").contains("EXCLUDED by the caller"),
        "the refusal must say the exclusion belongs to the caller, got: {error}"
    );
}

/// The imaginary-axis Eliashberg solver is a TYPED deferral naming what is
/// missing, and Allen-Dynes never stands in for it silently.
#[test]
fn the_imaginary_axis_solver_is_a_typed_deferral() {
    match imaginary_axis_eliashberg_refusal() {
        GxtbError::NotImplemented { feature, stage } => {
            assert!(
                feature.contains("Matsubara"),
                "the feature must name the missing object"
            );
            assert!(
                feature.contains("FIT"),
                "it must say Allen-Dynes is a fit, not a solution"
            );
            assert!(
                stage.starts_with("the Eliashberg solver"),
                "the stage must be the Eliashberg solver, got {stage}"
            );
        }
        other => panic!("expected NotImplemented, got {other}"),
    }
}


#[test]
fn degenerate_electronic_and_phonon_gauges_preserve_total_spectral_strength() {
    let z = c64::new;
    let input = [
        [[z(1.0, 0.2), z(0.3, -0.4)], [z(-0.5, 0.7), z(0.2, 0.0)]],
        [[z(0.0, 0.4), z(0.9, 0.0)], [z(0.1, 0.3), z(-0.6, 0.2)]],
    ];
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let basis_left = [[z(half, 0.0), z(0.0, half)], [z(0.0, half), z(half, 0.0)]];
    let basis_right = [[z(0.6, 0.0), z(-0.8, 0.0)], [z(0.8, 0.0), z(0.6, 0.0)]];
    let identity = [[z(1.0, 0.0), z(0.0, 0.0)], [z(0.0, 0.0), z(1.0, 0.0)]];
    let complex_modes = [[z(half, 0.0), z(0.0, -half)], [z(half, 0.0), z(0.0, half)]];
    let oscillator = [5.0, 2.5];
    let exact_total = (0..2).map(|b| oscillator[b] * oscillator[b]
        * input[b].iter().flatten().map(|v| v.norm_sqr()).sum::<f64>()).sum::<f64>();
    let omega = 0.01;
    let sigma_f = 0.02;
    let sigma_ph = 0.001;
    let frequencies = [0.008, 0.01, 0.013];
    let gaussian = |value: f64, width: f64| {
        let variance = width * width;
        (-value.powi(2) / (2.0 * variance)).exp() / (std::f64::consts::TAU * variance).sqrt()
    };
    let mut matrix_error = 0.0_f64;
    let mut strength_error = 0.0_f64;
    let mut spectral_error = 0.0_f64;
    let mut rotation_effect = 0.0_f64;
    for rotate in [false, true] {
        let (left, right, modes) = if rotate {
            (basis_left, basis_right, complex_modes)
        } else {
            (identity, identity, identity)
        };
        let gauge = |b: [[c64; 2]; 2], row: usize, col: usize| {
            b.into_iter().zip(left).map(|(v, u)| {
                u[row].conj() * (v[0] * right[0][col] + v[1] * right[1][col])
            }).sum::<c64>()
        };
        let cartesian = CartesianVertexAtQ {
            q_fractional: [0.0; 3],
            kpoints: vec![[0.0; 3]],
            vertex: input.iter().map(|&b| vec![Mat::from_fn(2, 2, |i, j| gauge(b, i, j))]).collect(),
            energies_left: vec![vec![0.0; 2]],
            energies_right: vec![vec![0.0; 2]],
            deformation_potential: vec![],
            converged: true,
            residual: 0.0,
        };
        let mut branches = Vec::new();
        let mut strength = 0.0_f64;
        for (branch, mode) in modes.into_iter().enumerate() {
            let block = mode_vertex(&cartesian, &mode.map(|v| [v.re, v.im]), &[2.0, 8.0], omega).unwrap();
            let exact = std::array::from_fn(|i| std::array::from_fn(|j| {
                mode[0] * oscillator[0] * input[0][i][j] + mode[1] * oscillator[1] * input[1][i][j]
            }));
            let mut elements = Vec::new();
            for m in 0..2 {
                for n in 0..2 {
                    let g = block[0][(m, n)];
                    matrix_error = matrix_error.max((g - gauge(exact, m, n)).norm());
                    if rotate {
                        rotation_effect = rotation_effect.max((g - input[branch][m][n] * oscillator[branch]).norm());
                    }
                    let magnitude_squared = g.norm_sqr();
                    assert!(magnitude_squared >= 0.0);
                    strength += magnitude_squared;
                    elements.push(VertexElement { k: 0, m, n, magnitude_squared, energy_left: 0.0, energy_right: 0.0 });
                }
            }
            branches.push(BranchCoupling { q_fractional: [0.0; 3], q_weight: 1.0, branch, frequency: omega, elements });
        }
        strength_error = strength_error.max((strength / exact_total - 1.0).abs());
        for swap in [false, true] {
            if swap {
                branches.reverse();
            }
            let report = eliashberg_function(&branches, &frequencies, 1.0, 1.0, sigma_f, sigma_ph).unwrap();
            for (actual, frequency) in report.alpha2f.into_iter().zip(frequencies) {
                let oracle = exact_total * gaussian(0.0, sigma_f).powi(2) * gaussian(frequency - omega, sigma_ph);
                spectral_error = spectral_error.max((actual / oracle - 1.0).abs());
                assert!(actual > 0.0);
            }
        }
    }
    println!("EPC strength {exact_total:.8}, matrix error {matrix_error:.3e}, strength {strength_error:.3e}, alpha²F {spectral_error:.3e}, largest moved element {rotation_effect:.3e}");
    assert!(rotation_effect > 1.0);
    assert!(matrix_error < 3.0e-12 && strength_error < 2.0e-12 && spectral_error < 2.0e-12);
}

#[test]
fn eliashberg_quadrature_weights_survive_q_partition_and_k_replication() {
    let q_weights = [0.25, 0.75];
    let modes = [0.01, 0.02];
    let coupling = [[0.0001, 0.0004], [0.0009, 0.0016]];
    let grid = [0.007, 0.01, 0.015, 0.02, 0.024];
    let (dos, sigma_f, sigma_ph) = (2.0, 0.003, 0.001);
    let (el, er) = (0.001, -0.002);
    let original: Vec<_> = (0..2).flat_map(|q| (0..2).map(move |b| BranchCoupling {
        q_fractional: [0.5 * q as f64, 0.0, 0.0],
        q_weight: q_weights[q],
        branch: b,
        frequency: modes[b],
        elements: (0..2).map(|k| VertexElement {
            k, m: 0, n: 0, magnitude_squared: coupling[q][b], energy_left: el, energy_right: er,
        }).collect(),
    })).collect();
    let partitioned: Vec<_> = original.iter().rev().flat_map(|record| {
        let mut term = record.clone();
        term.elements.reverse();
        if term.q_fractional[0] == 0.0 {
            vec![term]
        } else {
            term.q_weight *= 0.5;
            vec![term.clone(), term]
        }
    }).collect();
    let replicated: Vec<_> = partitioned.iter().map(|record| {
        let mut term = record.clone();
        term.elements.extend(record.elements.iter().map(|element| VertexElement { k: element.k+2, ..*element }));
        term
    }).collect();
    let dropped: Vec<_> = original.iter().filter(|record| record.branch == 0).cloned().collect();
    let gaussian = |x: f64, width: f64| ((-0.5 * (x / width).powi(2)).exp() / width)
        / std::f64::consts::TAU.sqrt();
    let mut error = 0.0_f64;
    for (records, k_weight, branches) in [
        (original, 0.5, 2), (partitioned, 0.5, 2), (replicated, 0.25, 2), (dropped, 0.5, 1)
    ] {
        let report = eliashberg_function(&records, &grid, k_weight, dos, sigma_f, sigma_ph).unwrap();
        assert_eq!(report.fermi_dos, dos);
        for (actual, omega) in report.alpha2f.into_iter().zip(grid) {
            let exact = (0..branches).map(|b| {
                (q_weights[0] * coupling[0][b] + q_weights[1] * coupling[1][b])
                    * gaussian(omega - modes[b], sigma_ph) * gaussian(el, sigma_f) * gaussian(er, sigma_f) / dos
            }).sum::<f64>();
            assert!(actual > 0.0);
            error = error.max((actual / exact - 1.0).abs());
        }
    }
    println!("Brillouin-zone measure partition and physical branch removal, max relative spectrum error {error:.3e}");
    assert!(error < 3.0e-12);
}

#[test]
fn eliashberg_rejects_negative_vertices_and_keeps_the_area_at_the_origin() {
    let branch = |squared_amplitude| BranchCoupling {
        q_fractional: [0.0; 3],
        q_weight: 1.0,
        branch: 0,
        frequency: 1.0,
        elements: vec![VertexElement {
            k: 0, m: 0, n: 0, magnitude_squared: squared_amplitude,
            energy_left: 0.0, energy_right: 0.0,
        }],
    };
    let at = |grid: &[f64], squared_amplitude: f64| {
        eliashberg_function(&[branch(squared_amplitude)], grid, 1.0, 1.0, 1.0, 0.1)
    };
    for invalid in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(at(&[0.0, 1.0], invalid), Err(gxtb_rs::GxtbError::InvalidInput(_))));
    }
    for grid in [&[1.0, 0.0][..], &[0.0, 0.0], &[0.0], &[0.0, f64::NAN]] {
        assert!(matches!(at(grid, 1.0), Err(gxtb_rs::GxtbError::InvalidInput(_))));
    }
    let empty = at(&[0.0, 1.0], 0.0).unwrap();
    assert_eq!(empty.area, 0.0);
    assert_eq!(empty.alpha2f, [0.0; 2]);
    let fixture = at(&[0.0, 1.0], 1.0).unwrap();
    let peak = 1.0 / (0.1 * std::f64::consts::TAU.powf(1.5));
    let oracle = [peak * (-50.0_f64).exp(), peak];
    assert!(fixture.alpha2f[0] > 0.0);
    for (a, b) in fixture.alpha2f.iter().zip(oracle) {
        assert!((a / b - 1.0).abs() < 3.0e-14);
    }
    assert!((fixture.area - 0.5 * (oracle[0] + oracle[1])).abs() < 1.0e-15);
    assert!((fixture.lambda - 2.0 / std::f64::consts::TAU).abs() < 1.0e-15);
    eprintln!("Displayed Eliashberg area {:.12e}, inverse-frequency coupling {:.12e}", fixture.area, fixture.lambda);
}
