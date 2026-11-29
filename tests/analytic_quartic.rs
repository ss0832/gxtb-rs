// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic QUARTIC force constants (`response::quartic_force`, theory §6 on
//! four nuclear legs): the assembled `Φ_abcd` against the Richardson
//! difference of the ANALYTIC cubic force constants (`response::cubic_force`)
//! along one coordinate, the permutation asymmetry of the non-symmetric
//! assembly (measured, never symmetrized), the translational sum rule, and
//! the typed refusals.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::error::GxtbError;
use gxtb_rs::hessian::analytic_hessian_report;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants};
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, AnalyticQuarticTensor, analytic_quartic_force_constants,
    analytic_quartic_force_constants_along, analytic_quartic_force_constants_block,
    analytic_quartic_force_constants_tensor_report,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Water with every symmetry element removed.
fn distorted_water() -> Molecule {
    let atom = |z: u8, position: [f64; 3]| Atom {
        atomic_number: z,
        position,
    };
    Molecule::new(
        vec![
            atom(8, [0.03, 0.05, 0.10]),
            atom(1, [1.45, 1.10, -0.20]),
            atom(1, [-1.52, 1.04, 0.17]),
        ],
        0,
    )
    .expect("water")
}

/// The analytic-Hessian SCF tolerances (a loose SCF puts a smooth bias into
/// every finite-difference reference).
fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

fn displaced(molecule: &Molecule, coordinate: usize, step: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += step;
    Molecule::new(atoms, 0).expect("displaced water")
}

/// Gate 1: every `Φ_abc,d` with `d` fixed and `a ≤ b ≤ c ≤ max_c` against
/// the Richardson difference of the analytic cubic tensor along `d`; the
/// slot permutation asymmetry of three quadruples re-assembled in other slot
/// orders; the translational sum rule over the fourth index.
fn quartic_column_gate(max_c: usize) {
    let calculator = calculator();
    let molecule = distorted_water();
    let scf = options();
    let ndof = 3 * molecule.len();
    let max_c = max_c.min(ndof - 1);
    let d = 4usize;
    let mut quadruples: Vec<[usize; 4]> = Vec::new();
    for a in 0..=max_c {
        for b in a..=max_c {
            for c in b..=max_c {
                quadruples.push([a, b, c, d]);
            }
        }
    }
    let base = quadruples.len();
    // Permuted re-evaluations of three quadruples (unsymmetrized), all inside
    // the `c ≤ 2` subset so both gate sizes exercise them.
    let permuted: Vec<([usize; 4], [usize; 4])> = vec![
        ([0, 1, 2, d], [d, 0, 1, 2]),
        ([1, 1, 2, d], [2, d, 1, 1]),
        ([0, 2, 2, d], [2, 0, d, 2]),
    ];
    for (_, other) in &permuted {
        quadruples.push(*other);
    }
    // The translational sum rule over the fourth index for one triple.
    let translation_triple = [0usize, 1, 2];
    let translation_start = quadruples.len();
    for coordinate in 0..ndof {
        quadruples.push([
            translation_triple[0],
            translation_triple[1],
            translation_triple[2],
            coordinate,
        ]);
    }
    let quartic_options = AnalyticQuarticOptions::default();
    let analytic = analytic_quartic_force_constants(
        &calculator,
        &molecule,
        &scf,
        &quartic_options,
        &quadruples,
    )
    .expect("analytic quartic force constants");
    assert!(analytic.converged, "a response solve did not converge");
    let scale = analytic.max_abs();
    eprintln!(
        "analytic quartic FC: {} quadruples, {} leg solves, {} pair solves, max |Φ| {scale:.6e}, \
         max residual {:.2e}",
        quadruples.len(),
        analytic.leg_solves,
        analytic.pair_solves,
        analytic.max_residual
    );
    assert!(scale > 1.0e-2, "vacuous: max |Φ| = {scale:.3e}");

    // The Richardson difference of the analytic cubic tensor along d.
    let cubic_options = AnalyticCubicOptions::default();
    let cubic_at = |step: f64| -> Vec<Vec<Vec<f64>>> {
        analytic_cubic_force_constants(
            &calculator,
            &displaced(&molecule, d, step),
            &scf,
            &cubic_options,
        )
        .expect("analytic cubic force constants")
        .cartesian
    };
    let h = 1.0e-3;
    let plus_h = cubic_at(h);
    let minus_h = cubic_at(-h);
    let plus_half = cubic_at(0.5 * h);
    let minus_half = cubic_at(-0.5 * h);
    let mut worst = 0.0_f64;
    let mut worst_quadruple = [0usize; 4];
    let mut largest = 0.0_f64;
    let mut largest_ratio = 0.0_f64;
    for (index, q) in quadruples[..base].iter().enumerate() {
        let [a, b, c, _] = *q;
        let fd_h = (plus_h[a][b][c] - minus_h[a][b][c]) / (2.0 * h);
        let fd_half = (plus_half[a][b][c] - minus_half[a][b][c]) / h;
        let richardson = (4.0 * fd_half - fd_h) / 3.0;
        let value = analytic.values[index];
        let delta = (value - richardson).abs();
        if delta > worst {
            worst = delta;
            worst_quadruple = *q;
        }
        if value.abs() > largest {
            largest = value.abs();
            largest_ratio = (value - fd_h).abs() / (value - fd_half).abs().max(1.0e-300);
        }
    }
    eprintln!(
        "analytic quartic FC vs Richardson FD of the analytic cubic along d = {d}: worst {worst:.3e} \
         at {worst_quadruple:?} on scale {scale:.3e}; Richardson ratio on the largest element \
         ({largest:.3e}) {largest_ratio:.3}"
    );
    // Permutation asymmetry (three quadruples, two slot orders each).
    let mut asymmetry = 0.0_f64;
    for (k, (original, other)) in permuted.iter().enumerate() {
        let original_index = quadruples[..base]
            .iter()
            .position(|q| q == original)
            .expect("original quadruple");
        let value = analytic.values[original_index];
        let other_value = analytic.values[base + k];
        eprintln!(
            "analytic quartic FC permutation: {original:?} {value:+.10e} vs {other:?} {other_value:+.10e}"
        );
        asymmetry = asymmetry.max((value - other_value).abs());
    }
    // The translational sum rule over the fourth index.
    let mut translation = 0.0_f64;
    for axis in 0..3 {
        let mut sum = 0.0;
        for atom in 0..molecule.len() {
            sum += analytic.values[translation_start + 3 * atom + axis];
        }
        translation = translation.max(sum.abs());
    }
    eprintln!(
        "analytic quartic FC: permutation asymmetry {asymmetry:.3e}, translational sum-rule residual \
         {translation:.3e} (scale {scale:.3e})"
    );
    assert!(
        (3.5..=4.5).contains(&largest_ratio),
        "Richardson ratio {largest_ratio:.3} outside [3.5, 4.5] on the largest element"
    );
    assert!(
        worst <= 1.0e-6 * scale,
        "Φ_abcd vs Richardson FD of the cubic: {worst:.3e} > 1e-6 × {scale:.3e}"
    );
    assert!(
        asymmetry <= 1.0e-7 * scale,
        "permutation asymmetry {asymmetry:.3e} > 1e-7 × {scale:.3e}"
    );
    assert!(
        translation <= 1.0e-7 * scale,
        "translational sum rule {translation:.3e} > 1e-7 × {scale:.3e}"
    );
}

/// The standing gate: `a ≤ b ≤ c ≤ 2` (10 quadruples with `d = 4`), the
/// three permuted re-assemblies and the translation triple — 22 quadruples,
/// ~40 min single-threaded (each quadruple is ~30 density-Jet evaluations of
/// orders 3–4, ~110 s on this box). The full column is the `#[ignore]`
/// calibration below.
#[test]
fn quartic_column_matches_the_richardson_difference_of_the_analytic_cubic() {
    quartic_column_gate(2);
}

/// The full `Φ_abc,4` column (165 quadruples) — the calibration the wave-20
/// record's numbers come from.
#[test]
#[ignore = "runtime: the full 165-quadruple column took 14895 s single-threaded (each quadruple \
            is ~30 density-Jet evaluations of orders 3-4); the standing gate runs the \
            a <= b <= c <= 2 subset"]
fn quartic_full_column_calibration() {
    quartic_column_gate(usize::MAX);
}

/// The typed refusals name their stage; malformed requests are input errors.
#[test]
fn quartic_refusals_name_their_stage() {
    let calculator = calculator();
    let scf = options();
    let quartic_options = AnalyticQuarticOptions::default();
    let molecule = distorted_water();
    let err = analytic_quartic_force_constants(&calculator, &molecule, &scf, &quartic_options, &[])
        .expect_err("empty request");
    assert!(matches!(err, GxtbError::InvalidInput(_)), "{err}");
    let err = analytic_quartic_force_constants(
        &calculator,
        &molecule,
        &scf,
        &quartic_options,
        &[[0, 1, 2, 99]],
    )
    .expect_err("out of range");
    assert!(matches!(err, GxtbError::InvalidInput(_)), "{err}");
    // An open shell is no longer refused: it routes to the per-spin engine
    // (the open-shell frozen-kernel engine, fourth increment), gated against the Richardson difference of
    // the open-shell analytic cubic in `tests/analytic_quartic_uhf.rs`.
    let err =
        analytic_quartic_force_constants_block(&calculator, &molecule, &scf, &quartic_options, &[])
            .expect_err("an empty block");
    assert!(matches!(err, GxtbError::InvalidInput(_)), "{err}");
    let err = analytic_quartic_force_constants_block(
        &calculator,
        &molecule,
        &scf,
        &quartic_options,
        &[0, 99],
    )
    .expect_err("a block coordinate outside 0..3N");
    assert!(matches!(err, GxtbError::InvalidInput(_)), "{err}");
}

/// A distorted HF: the CHEAPEST molecule on which the block route means
/// anything (two atoms, no symmetry). The quartic engine costs ~30
/// frozen-functional evaluations of orders 3–4 per quadruple, so the block
/// gate lives here rather than on water — five quadruples twice is a test,
/// fifteen twice is a coffee break.
fn distorted_hydrogen_fluoride() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 9,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.75, 0.15, 0.05],
            },
        ],
        0,
    )
    .expect("HF")
}

/// The BLOCK route IS the Cartesian request on the same coordinates.
///
/// `analytic_quartic_force_constants_block` enumerates every
/// `a ≤ b ≤ c ≤ d` quadruple within the (sorted, de-duplicated) coordinate
/// subset and reports them as COORDINATES; asking the Cartesian entry point
/// for exactly those quadruples must give exactly those numbers — BIT for
/// bit, because it is literally the same engine on the same unit patterns
/// with the same slot order.
///
/// The input is the out-of-order, duplicated list a user actually types, so
/// the sort and the de-duplication are part of the contract being asserted.
#[test]
fn the_quartic_block_is_the_cartesian_request_on_the_same_coordinates() {
    let calculator = calculator();
    let scf = options();
    let molecule = distorted_hydrogen_fluoride();
    let coordinates = [5usize, 0, 5];
    let expected: Vec<[usize; 4]> = vec![
        [0, 0, 0, 0],
        [0, 0, 0, 5],
        [0, 0, 5, 5],
        [0, 5, 5, 5],
        [5, 5, 5, 5],
    ];
    let block = analytic_quartic_force_constants_block(
        &calculator,
        &molecule,
        &scf,
        &AnalyticQuarticOptions::default(),
        &coordinates,
    )
    .expect("quartic block");
    assert_eq!(
        block.quadruples, expected,
        "the block must enumerate a <= b <= c <= d over the SORTED, de-duplicated \
         coordinates and report them as coordinates"
    );
    let cartesian = analytic_quartic_force_constants(
        &calculator,
        &molecule,
        &scf,
        &AnalyticQuarticOptions::default(),
        &expected,
    )
    .expect("cartesian quartic");
    for (q, (left, right)) in expected
        .iter()
        .zip(block.values.iter().zip(cartesian.values.iter()))
    {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "block {q:?} = {left:.17e} but the Cartesian request gives {right:.17e}"
        );
    }
    assert!(block.converged, "{:?}", block.warnings);
    assert!(
        block.max_abs() > 1.0e-4,
        "vacuous block, max |Phi| = {:.3e}",
        block.max_abs()
    );
    eprintln!(
        "QUARTIC-BLOCK {} quadruples, max |Phi| = {:.4e}, {} pair solve(s)",
        block.quadruples.len(),
        block.max_abs(),
        block.pair_solves
    );
}

/// The block route on an OPEN shell runs the per-spin engine.
///
/// One coordinate, one quadruple: this asserts the DISPATCH (the open-shell frozen-kernel engine
/// branch is chosen inside the library from the converged reference, so the
/// CLI/Python/ASE surfaces need no second name for it) and that the value is
/// finite and converged — not its accuracy, which
/// `tests/analytic_quartic_uhf.rs` gates against the Richardson difference
/// of the open-shell analytic cubic.
#[test]
fn the_quartic_block_runs_open_shell() {
    let calculator = calculator();
    let cation = Molecule::with_charge_and_multiplicity(
        distorted_hydrogen_fluoride().atoms().to_vec(),
        1,
        2,
    )
    .expect("HF cation");
    let block = analytic_quartic_force_constants_block(
        &calculator,
        &cation,
        &options(),
        &AnalyticQuarticOptions::default(),
        &[5],
    )
    .expect("open-shell quartic block");
    assert_eq!(block.quadruples, vec![[5, 5, 5, 5]]);
    assert!(block.converged, "{:?}", block.warnings);
    assert!(block.values[0].is_finite());
    eprintln!(
        "QUARTIC-BLOCK (UHF cation) Phi_5555 = {:+.6e}",
        block.values[0]
    );
}

fn compare_diatomic_quartic_to_radial_hessians(
    calculator: &GxtbCalculator,
    scf: &GeneratedScfOptions,
    bond: [f64; 3],
    tensor: &AnalyticQuarticTensor,
) {
    let radius = bond.iter().map(|x| x * x).sum::<f64>().sqrt();
    let unit = bond.map(|x| x / radius);
    let hessian = |step| {
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, radius + step],
                },
            ],
            0,
        )
        .expect("radial H2");
        let report = analytic_hessian_report(calculator, &molecule, scf).expect("H2 Hessian");
        assert!(report.converged, "{:?}", report.warnings);
        report.cartesian
    };
    let center = hessian(0.0);
    let radial_curvature = center[(5, 5)];
    let centered = |step| {
        let plus = hessian(step)[(5, 5)];
        let minus = hessian(-step)[(5, 5)];
        (
            (plus - minus) / (2.0 * step),
            (plus - 2.0 * radial_curvature + minus) / (step * step),
        )
    };
    let coarse = centered(0.004);
    let fine = centered(0.002);
    let third = (4.0 * fine.0 - coarse.0) / 3.0;
    let fourth = (4.0 * fine.1 - coarse.1) / 3.0;
    // For E(|R₂ - R₁|), Hzz = E'' and Hxx = E'/r along z.
    // Repeated application of ∂n_i/∂R_j = (δ_ij − n_i n_j)/r gives
    // the three invariant contributions to the fourth derivative below.
    let transverse = (radial_curvature - center[(3, 3)]) / (radius * radius);
    let mixed = third / radius - 3.0 * transverse;
    let longitudinal = fourth - 6.0 * mixed - 3.0 * transverse;

    let mut max_error = 0.0_f64;
    for a in 0..6 {
        for b in 0..6 {
            for c in 0..6 {
                for d in 0..6 {
                    let [i, j, k, l] = [a, b, c, d].map(|coord| coord % 3);
                    let delta = |i, j| f64::from(u8::from(i == j));
                    let [ni, nj, nk, nl] = [i, j, k, l].map(|axis| unit[axis]);
                    let deltas = delta(i, j) * delta(k, l)
                        + delta(i, k) * delta(j, l)
                        + delta(i, l) * delta(j, k);
                    let mixed_products = delta(i, j) * nk * nl
                        + delta(i, k) * nj * nl
                        + delta(i, l) * nj * nk
                        + delta(j, k) * ni * nl
                        + delta(j, l) * ni * nk
                        + delta(k, l) * ni * nj;
                    // Each derivative on atom 1 differentiates -R₁ in R₂ - R₁.
                    let sign = [a, b, c, d]
                        .into_iter()
                        .map(|coordinate| if coordinate < 3 { -1.0 } else { 1.0 })
                        .product::<f64>();
                    let reference = sign
                        * (transverse * deltas
                            + mixed * mixed_products
                            + longitudinal * ni * nj * nk * nl);
                    let actual = tensor.get(a, b, c, d);
                    let error = (actual - reference).abs();
                    assert!(error < 1e-6, "{a},{b},{c},{d}: {actual:e} vs {reference:e}");
                    max_error = max_error.max(error);
                }
            }
        }
    }
    eprintln!("H2 quartic vs radial Hessians: 1296 entries, max error {max_error:.9e} Eh/bohr^4");
}

/// The FULL Cartesian tensor (0.4.1, `--quartic-tensor`): on a tilted H2 —
/// the smallest molecule, 6 coordinates, 126 unordered quadruples — every
/// probed entry is BIT for bit the Cartesian request on its own quadruple,
/// every ordering of an evaluated quadruple holds that one value (the fill is
/// the definition of the symmetric tensor), all entries agree with an
/// independent radial-Hessian reference, both measured identities hold, and
/// the export says what it omits.
#[test]
fn the_full_quartic_tensor_is_the_cartesian_request_filled_symmetrically() {
    let calculator = calculator();
    let mut scf = options();
    scf.scf.energy_tolerance = 1.0e-12;
    scf.scf.density_tolerance = 1.0e-11;
    scf.scf.residual_tolerance = 1.0e-10;
    let bond = [0.83, 0.52, 0.91];
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: bond,
            },
        ],
        0,
    )
    .expect("H2");
    let report = analytic_quartic_force_constants_tensor_report(
        &calculator,
        &molecule,
        &scf,
        &AnalyticQuarticOptions::default(),
        2,
    )
    .expect("full quartic tensor");
    let tensor = &report.tensor;
    assert_eq!(tensor.ndof, 6);
    assert_eq!(tensor.evaluations, 126, "C(6 + 3, 4) unordered quadruples");
    assert_eq!(tensor.values.len(), 1296);
    assert_eq!(tensor.permutation_samples, 2);
    assert!(report.converged, "{:?}", report.warnings);
    compare_diatomic_quartic_to_radial_hessians(&calculator, &scf, bond, tensor);
    let probes: Vec<[usize; 4]> = vec![[0, 0, 0, 0], [0, 1, 3, 5], [2, 2, 4, 4], [1, 3, 4, 5]];
    let cartesian = analytic_quartic_force_constants(
        &calculator,
        &molecule,
        &scf,
        &AnalyticQuarticOptions::default(),
        &probes,
    )
    .expect("cartesian quartic");
    for (q, value) in probes.iter().zip(&cartesian.values) {
        assert_eq!(
            tensor.get(q[0], q[1], q[2], q[3]).to_bits(),
            value.to_bits(),
            "{q:?}: the tensor holds {:.17e}, the Cartesian request gives {value:.17e}",
            tensor.get(q[0], q[1], q[2], q[3])
        );
        for p in [[3, 2, 1, 0], [1, 3, 0, 2], [2, 0, 3, 1]] {
            assert_eq!(
                tensor.get(q[p[0]], q[p[1]], q[p[2]], q[p[3]]).to_bits(),
                value.to_bits(),
                "{q:?} in the order {p:?}"
            );
        }
    }
    let patterns = [
        vec![[1.0, 0.0, 0.0], [0.0; 3]],
        vec![[0.0, -0.3, 0.0], [0.0, 0.7, 0.0]],
        vec![[0.17, 0.25, -0.1], [-0.31, 0.21, 0.8]],
    ];
    let requests = [[0, 0, 0, 0], [0, 1, 2, 2], [1, 2, 1, 0]];
    let along = analytic_quartic_force_constants_along(
        &calculator,
        &molecule,
        &scf,
        &AnalyticQuarticOptions::default(),
        &patterns,
        &requests,
    )
    .unwrap();
    assert!(along.converged);
    for (request, value) in requests.into_iter().zip(along.values) {
        let weights = request.map(|pattern| patterns[pattern].as_flattened());
        let mut reference = 0.0;
        for a in 0..6 {
            for b in 0..6 {
                for c in 0..6 {
                    for d in 0..6 {
                        reference += tensor.get(a, b, c, d)
                            * weights[0][a]
                            * weights[1][b]
                            * weights[2][c]
                            * weights[3][d];
                    }
                }
            }
        }
        assert!(reference.abs() > 1e-4, "{request:?}: vacuous {reference:e}");
        assert!(
            (reference - value).abs() < 1e-9,
            "{request:?}: {reference:e} vs {value:e}"
        );
    }
    let scale = tensor.max_abs();
    eprintln!(
        "QUARTIC-TENSOR H2: max |Phi| {scale:.4e}, permutation asymmetry {:.3e} ({} samples), \
         translation residual {:.3e}, {} leg + {} pair solves",
        tensor.permutation_asymmetry,
        tensor.permutation_samples,
        tensor.translation_residual,
        tensor.leg_solves,
        tensor.pair_solves
    );
    assert!(scale > 1.0e-3, "vacuous tensor, max |Phi| = {scale:.3e}");
    assert!(
        tensor.permutation_asymmetry <= 1.0e-7 * scale,
        "permutation asymmetry {:.3e} > 1e-7 x {scale:.3e}",
        tensor.permutation_asymmetry
    );
    assert!(
        tensor.translation_residual <= 1.0e-7 * scale,
        "translational sum rule {:.3e} > 1e-7 x {scale:.3e}",
        tensor.translation_residual
    );
    let text = tensor.export_text(1.0e-12).expect("export");
    let data = text.lines().filter(|line| !line.starts_with('#')).count();
    let header = text
        .lines()
        .find(|line| line.starts_with("# entries:"))
        .expect("the export states what it omits");
    assert!(
        header.starts_with(&format!(
            "# entries: {data} of the 1296 ordered (a, b, c, d) written"
        )),
        "{header}"
    );
}
