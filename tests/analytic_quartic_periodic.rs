// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates of the ANALYTIC periodic quartic force constants (the periodic frozen-kernel Jet,
//! `response::quartic_force` on a closed-shell Γ cell, the frozen pair objects
//! from the periodic frozen-kernel Jet):
//!
//! (i) `Φ_abc,d` with `d` fixed on a distorted NaCl Γ cell against a
//!     Richardson-arbitrated central difference of the ANALYTIC PERIODIC cubic
//!     tensor along `d` (cell preserved; ratio in [3.5, 4.5]), with AES off
//!     (provenance `Analytic`, bar 1e-6 relative) and on (provenance
//!     `Analytic` since the periodic AES F_R ledger item closed; the bar 1e-5 set by the periodic AES F_R rows'
//!     truncation before is kept until re-measured);
//! (ii) the permutation asymmetry (two slot orders, one of them exchanging
//!     the two PAIRS of a pairing, which is the pairing identity
//!     `ρ^{(cd)}(x^{(ab)}) = ρ^{(ab)}(x^{(cd)})` inside the assembly) and the
//!     acoustic sum rule over the fourth index, both measured and bounded;
//! (iii) non-vacuity: the periodic column differs from the same atoms
//!     without the cell by far more than the gate;
//! (iv) a field slot and an open-shell cell are refused by name before any
//!     SCF.
//!
//! The distortion (Cl off its inversion centre by 0.55 bohr) is the one the
//! periodic cubic gate uses: the ideal rock-salt Γ cell zeroes many constants
//! by symmetry, which would let a wrong assembly pass.

use gxtb_rs::error::GxtbError;
use gxtb_rs::hessian::analytic_hessian_report;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants};
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, Slot, analytic_fourth_derivatives_along,
    analytic_quartic_force_constants,
};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_1;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn nacl_cell() -> Lattice {
    let h = 5.6 * ANGSTROM / 2.0;
    Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc")
}

fn distorted_nacl_atoms() -> Vec<Atom> {
    let h = 5.6 * ANGSTROM / 2.0;
    vec![
        Atom {
            atomic_number: 11,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 17,
            position: [h + 0.55, h, h],
        },
    ]
}

fn distorted_nacl() -> Molecule {
    Molecule::new(distorted_nacl_atoms(), 0)
        .expect("NaCl")
        .with_cell(nacl_cell())
}

fn options(aes: bool) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options.include_aes = aes;
    options
}

fn displaced(molecule: &Molecule, dof: usize, h: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    atoms[dof / 3].position[dof % 3] += h;
    let shifted = Molecule::new(atoms, molecule.total_charge()).expect("displaced");
    match molecule.cell() {
        Some(cell) => shifted.with_cell(cell.clone()),
        None => shifted,
    }
}

#[test]
#[ignore = "runtime: analytic quartic terms and eleven re-converged periodic Hessians"]
fn tilted_hydrogen_cell_quartic_matches_hessian_differences() {
    let cell = Lattice::new([[6.5, 0.3, 0.1], [0.4, 7.5, 0.2], [0.1, 0.8, 8.2]]).unwrap();
    let gas = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0; 3],
            },
            Atom {
                atomic_number: 1,
                position: [0.4, 0.6, 1.2],
            },
        ],
        0,
    )
    .unwrap();
    let cell_molecule = gas.clone().with_cell(cell);
    let calculator = calculator();
    let mut scf = options(true);
    scf.scf.density_tolerance = 1e-11;
    let quartic = AnalyticQuarticOptions::default();
    let indices = [[5, 5, 5, 5], [3, 3, 5, 5], [3, 4, 5, 5]];
    let fourth = |molecule| {
        analytic_quartic_force_constants(&calculator, molecule, &scf, &quartic, &indices).unwrap()
    };
    let periodic = fourth(&cell_molecule);
    let isolated = fourth(&gas);
    assert_eq!(periodic.provenance, Provenance::Analytic);
    assert!(periodic.converged, "{:?}", periodic.warnings);
    assert!(isolated.converged, "{:?}", isolated.warnings);
    assert!((periodic.values[0] - isolated.values[0]).abs() > 1e-3);

    let hessian = |step| {
        let molecule = displaced(&cell_molecule, 5, step);
        let result = analytic_hessian_report(&calculator, &molecule, &scf).unwrap();
        assert!(result.converged, "{:?}", result.warnings);
        result.cartesian
    };
    let center = hessian(0.0);
    // The second difference of the Hessian along coordinate 5 carries a
    // truncation error `c h²` and a rounding/convergence error of order
    // `δH / h²`. The pre-0.6.0 gate extrapolated its two FINEST steps and
    // reached the `δH / h²` floor there: at `h = 0.002` the successive
    // differences of `Φ_3455` turned round (ratio −1.5 instead of 4), which
    // is the floor, not the analytic value, so the gate failed by 8.9e-5 on
    // either quartic route. The step window is therefore CHOSEN from the
    // data: the finest three consecutive ladder steps whose successive
    // differences fall by the h² factor 4 (within 0.25) for every component
    // — the window where truncation dominates the noise — and the reference
    // is the two-level Richardson extrapolation over that window (h², h⁴
    // eliminated).
    //
    // Measured (12/29, both quartic routes, values equal to 1e-14): the window
    // [0.016, 0.008, 0.004] is chosen (ratios 3.9996, 4.0004, 4.0097; the
    // finest window's are 3.56, 3.24, −1.51), and the analytic `Φ_5555`,
    // `Φ_3355`, `Φ_3455` meet the extrapolation at 2.4e-6, 4.2e-7, 3.6e-7
    // Eh/bohr⁴ (scale 9.96, relative 2.4e-7).
    let steps = [0.032, 0.016, 0.008, 0.004, 0.002];
    let mut differences = [[0.0; 3]; 5];
    for (step, row) in steps.into_iter().zip(&mut differences) {
        let plus = hessian(step);
        let minus = hessian(-step);
        for ([a, b, _, _], difference) in indices.into_iter().zip(row) {
            *difference = (plus[(a, b)] - 2.0 * center[(a, b)] + minus[(a, b)]) / (step * step);
        }
    }
    eprintln!(
        "Periodic H2 FC4 response residual {:.9e}",
        periodic.max_residual
    );
    let ratio = |w: usize, i: usize| {
        (differences[w][i] - differences[w + 1][i]) / (differences[w + 1][i] - differences[w + 2][i])
    };
    for w in 0..3 {
        eprintln!(
            "window {:?}: successive-difference ratios {:?}",
            &steps[w..w + 3],
            (0..indices.len()).map(|i| ratio(w, i)).collect::<Vec<_>>()
        );
    }
    let window = (0..3)
        .rev()
        .find(|&w| (0..indices.len()).all(|i| (ratio(w, i) - 4.0).abs() <= 0.25))
        .expect("no step window in the h² regime: the ladder is noise-dominated everywhere");
    eprintln!("chosen window {:?}", &steps[window..window + 3]);
    let mut max_error = 0.0_f64;
    for (i, coordinates) in indices.into_iter().enumerate() {
        let [d1, d2, d3] = [0, 1, 2].map(|k| differences[window + k][i]);
        let r1 = (4.0 * d2 - d1) / 3.0;
        let r2 = (4.0 * d3 - d2) / 3.0;
        let reference = (16.0 * r2 - r1) / 15.0;
        let value = periodic.values[i];
        let error = (value - reference).abs();
        max_error = max_error.max(error);
        eprintln!(
            "{coordinates:?}: periodic {value:.17e}, isolated {:.17e}, differences {:?}, \
             Richardson {reference:.17e} (one level {r2:.17e}), absolute error {error:.9e} Eh/bohr^4",
            isolated.values[i],
            differences.map(|row| row[i]),
        );
    }
    assert!(
        max_error <= 1e-6 * periodic.max_abs(),
        "maximum absolute error {max_error:e}"
    );
}

/// The column gate's measured numbers.
struct ColumnGate {
    scale: f64,
    worst: f64,
    ratio: f64,
    asymmetry: f64,
    pairing: f64,
    translation: f64,
    values: Vec<f64>,
    provenance: Provenance,
    warnings: Vec<String>,
}

/// `Φ_abc,d` for `a ≤ b ≤ c` in `span` with `d` fixed, two permuted
/// re-assemblies, the fourth-index translation sum of one triple, and (when
/// `richardson`) the Richardson difference of the analytic cubic along `d`.
fn column_gate(label: &str, molecule: &Molecule, aes: bool, richardson: bool) -> ColumnGate {
    let calculator = calculator();
    let scf = options(aes);
    let ndof = 3 * molecule.len();
    let d = 3usize;
    // The first index is pinned to coordinate 0 so the cubic reference needs
    // only the triples touching it (`leading_coordinates = 1`).
    let span = [0usize, 1, 3, 5];
    let mut quadruples: Vec<[usize; 4]> = Vec::new();
    for (i, &b) in span.iter().enumerate() {
        for &c in span.iter().skip(i) {
            quadruples.push([0, b, c, d]);
        }
    }
    let base = quadruples.len();
    // The PAIR exchange (ab|cd) -> (cd|ab), which swaps the variation and leg
    // roles of every pairing functional, and a cyclic re-order.
    let original = [0usize, 1, 5, d];
    quadruples.push([5, d, 0, 1]);
    quadruples.push([1, 5, d, 0]);
    let translation_start = quadruples.len();
    for coordinate in 0..ndof {
        quadruples.push([0, 1, 5, coordinate]);
    }
    let start = std::time::Instant::now();
    let analytic = analytic_quartic_force_constants(
        &calculator,
        molecule,
        &scf,
        &AnalyticQuarticOptions::default(),
        &quadruples,
    )
    .expect("analytic quartic force constants");
    eprintln!(
        "{label}: {} quadruples, {} leg + {} pair solves, {:.1} s, provenance {:?}",
        quadruples.len(),
        analytic.leg_solves,
        analytic.pair_solves,
        start.elapsed().as_secs_f64(),
        analytic.provenance
    );
    for line in &analytic.warnings {
        eprintln!("{label}: {line}");
    }
    assert!(
        analytic.converged,
        "{label}: a response solve did not converge"
    );
    let scale = analytic.max_abs();
    let index_of = |q: [usize; 4]| {
        quadruples[..base]
            .iter()
            .position(|x| *x == q)
            .expect("quadruple in the column")
    };
    let reference = analytic.values[index_of(original)];
    let pair_exchange = analytic.values[base];
    let cyclic = analytic.values[base + 1];
    let pairing = (reference - pair_exchange).abs();
    let asymmetry = pairing.max((reference - cyclic).abs());
    let mut translation = 0.0_f64;
    for axis in 0..3 {
        let sum: f64 = (0..molecule.len())
            .map(|atom| analytic.values[translation_start + 3 * atom + axis])
            .sum();
        translation = translation.max(sum.abs());
    }
    eprintln!(
        "{label}: max |Φ| {scale:.6e}; pair-exchange (pairing identity) residual {pairing:.3e}, \
         permutation asymmetry {asymmetry:.3e}, acoustic sum rule {translation:.3e}"
    );
    let mut worst = 0.0_f64;
    let mut ratio = f64::NAN;
    if richardson {
        let cubic_at = |step: f64| -> Vec<Vec<Vec<f64>>> {
            analytic_cubic_force_constants(
                &calculator,
                &displaced(molecule, d, step),
                &scf,
                &AnalyticCubicOptions {
                    leading_coordinates: Some(1),
                    ..AnalyticCubicOptions::default()
                },
            )
            .expect("analytic periodic cubic force constants")
            .cartesian
        };
        let h = 4.0e-3;
        let (plus_h, minus_h) = (cubic_at(h), cubic_at(-h));
        let (plus_half, minus_half) = (cubic_at(0.5 * h), cubic_at(-0.5 * h));
        let mut largest = 0.0_f64;
        for (index, q) in quadruples[..base].iter().enumerate() {
            let [a, b, c, _] = *q;
            let fd_h = (plus_h[a][b][c] - minus_h[a][b][c]) / (2.0 * h);
            let fd_half = (plus_half[a][b][c] - minus_half[a][b][c]) / h;
            let extrapolated = (4.0 * fd_half - fd_h) / 3.0;
            let value = analytic.values[index];
            worst = worst.max((value - extrapolated).abs());
            if value.abs() > largest {
                largest = value.abs();
                ratio = (value - fd_h).abs() / (value - fd_half).abs().max(1.0e-300);
            }
            eprintln!(
                "{label}: Φ{q:?} {value:+.10e}; D(h) {fd_h:+.10e}, D(h/2) {fd_half:+.10e}, \
                 Richardson {extrapolated:+.10e}"
            );
        }
        eprintln!(
            "{label}: vs Richardson FD of the analytic periodic cubic along d = {d}: worst \
             {worst:.3e} (relative {:.3e}); ratio on the largest element {ratio:.3}",
            worst / scale
        );
    }
    ColumnGate {
        scale,
        worst,
        ratio,
        asymmetry,
        pairing,
        translation,
        values: analytic.values[..base].to_vec(),
        provenance: analytic.provenance,
        warnings: analytic.warnings,
    }
}

#[test]
#[ignore = "runtime: the periodic quartic column (18 quadruples) plus four analytic periodic cubic tensors; run explicitly"]
fn periodic_analytic_quartic_matches_the_periodic_cubic_difference_without_aes() {
    let gate = column_gate("NaCl Γ quartic (AES off)", &distorted_nacl(), false, true);
    assert_eq!(gate.provenance, Provenance::Analytic);
    assert!(
        !gate
            .warnings
            .iter()
            .any(|line| line.contains("[provenance]")),
        "no finite-difference row entered, none may be claimed"
    );
    assert!(gate.scale > 1.0e-3, "vacuous: max |Φ| = {:.3e}", gate.scale);
    assert!(
        (3.5..=4.5).contains(&gate.ratio),
        "Richardson ratio {:.3} outside [3.5, 4.5]",
        gate.ratio
    );
    assert!(
        gate.worst <= 1.0e-6 * gate.scale,
        "Φ vs Richardson of the periodic cubic {:.3e} > 1e-6 × {:.3e}",
        gate.worst,
        gate.scale
    );
    assert!(
        gate.asymmetry <= 1.0e-7 * gate.scale,
        "asymmetry {:.3e}",
        gate.asymmetry
    );
    assert!(
        gate.translation <= 1.0e-7 * gate.scale,
        "sum rule {:.3e}",
        gate.translation
    );
    // (iii) non-vacuity: the same atoms without the cell.
    let molecular = column_gate(
        "NaCl pair quartic (no cell, AES off)",
        &Molecule::new(distorted_nacl_atoms(), 0).expect("NaCl pair"),
        false,
        false,
    );
    let gap = gate
        .values
        .iter()
        .zip(molecular.values.iter())
        .map(|(p, m)| (p - m).abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "periodic vs no-cell column gap {gap:.3e} (gate residual {:.3e}, pairing residual {:.3e})",
        gate.worst, gate.pairing
    );
    assert!(
        gap > 1.0e2 * gate.worst.max(1.0e-12),
        "the cell changes nothing measurable"
    );
}

#[test]
#[ignore = "runtime: the periodic quartic column (18 quadruples) plus four analytic periodic cubic tensors; run explicitly"]
fn periodic_analytic_quartic_matches_the_periodic_cubic_difference_with_aes() {
    let gate = column_gate(
        "NaCl Γ quartic (default physics)",
        &distorted_nacl(),
        true,
        true,
    );
    // Ledger the periodic AES F_R closed: the legs' periodic AES F_R terms are
    // analytic, so AES on is `Analytic` too and names no FD row.
    assert_eq!(
        gate.provenance,
        Provenance::Analytic,
        "AES under PBC since the periodic AES F_R closed"
    );
    assert!(
        !gate
            .warnings
            .iter()
            .any(|line| line.contains("[provenance]")),
        "no finite-difference row entered, none may be claimed: {:?}",
        gate.warnings
    );
    assert!(gate.scale > 1.0e-3, "vacuous: max |Φ| = {:.3e}", gate.scale);
    assert!(
        (3.5..=4.5).contains(&gate.ratio),
        "Richardson ratio {:.3} outside [3.5, 4.5]",
        gate.ratio
    );
    // Until the periodic AES F_R closed both sides carried the periodic AES F_R rows (the cubic's legs and the
    // quartic's legs) and this bar was their truncation; both are analytic
    // now, and the bar is kept, not tightened, until the heavy-gate backlog run re-measures
    // it (the AES-off variant gates the assembly at 1e-6).
    assert!(
        gate.worst <= 1.0e-5 * gate.scale,
        "Φ vs Richardson of the periodic cubic {:.3e} > 1e-5 × {:.3e}",
        gate.worst,
        gate.scale
    );
    assert!(
        gate.asymmetry <= 1.0e-7 * gate.scale,
        "asymmetry {:.3e}",
        gate.asymmetry
    );
    assert!(
        gate.translation <= 1.0e-7 * gate.scale,
        "sum rule {:.3e}",
        gate.translation
    );
}

/// (iv) A field slot on a cell (the periodic electric-field response) and a STRAIN slot on an open-shell cell
/// (the periodic open-shell response, the open-shell strain response) are refused by name before any SCF
/// is paid for. (The NUCLEAR slots of an open-shell cell are carried since
/// the periodic open-shell response, gated in `tests/analytic_open_shell_periodic.rs`.)
#[test]
fn periodic_field_slots_and_open_shell_strain_slots_are_refused_by_name() {
    let calculator = calculator();
    let cell = distorted_nacl();
    let patterns = vec![vec![[1.0, 0.0, 0.0], [0.0; 3]]];
    let start = std::time::Instant::now();
    let error = analytic_fourth_derivatives_along(
        &calculator,
        &cell,
        &options(true),
        &AnalyticQuarticOptions::default(),
        &patterns,
        &[[
            Slot::Pattern(0),
            Slot::Field(0),
            Slot::Field(1),
            Slot::Field(2),
        ]],
    )
    .expect_err("a field slot on a cell");
    assert!(
        matches!(&error, GxtbError::NotImplemented { stage, .. } if stage.starts_with("the periodic electric-field response")),
        "{error}"
    );
    let radical = Molecule::with_charge_and_multiplicity(distorted_nacl_atoms(), 1, 2)
        .expect("cation")
        .with_cell(nacl_cell());
    let error = analytic_fourth_derivatives_along(
        &calculator,
        &radical,
        &options(true),
        &AnalyticQuarticOptions::default(),
        &[],
        &[[
            Slot::Strain(0),
            Slot::Strain(0),
            Slot::Strain(1),
            Slot::Strain(1),
        ]],
    )
    .expect_err("a strain slot on an open-shell cell");
    assert!(
        matches!(&error, GxtbError::NotImplemented { stage, .. } if stage.starts_with("periodic open-shell response")),
        "{error}"
    );
    assert!(
        start.elapsed().as_secs_f64() < 5.0,
        "the refusals must come before any SCF ({:.1} s)",
        start.elapsed().as_secs_f64()
    );
}

#[test]
#[ignore = "runtime: two complete periodic quartic assemblies"]
fn periodic_home_blocks_match_explicit_canonical_and_permuted_requests_in_primitive_cell() {
    verify_home_blocks([1, 1, 1]);
}

#[test]
#[ignore = "runtime: two periodic quartic assemblies on a replicated cell"]
fn periodic_home_blocks_match_explicit_canonical_and_permuted_requests_in_replicated_cell() {
    verify_home_blocks([2, 1, 1]);
}

fn verify_home_blocks(replication: [usize; 3]) {
    let calculator = calculator();
    let primitive = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.13, -0.21, 0.05],
            },
            Atom {
                atomic_number: 1,
                position: [0.31, 0.19, 1.44],
            },
        ],
        0,
    )
    .unwrap()
    .with_cell(Lattice::new([[10.0, 0.0, 0.0], [1.2, 11.0, 0.0], [0.7, 0.5, 12.0]]).unwrap());
    let scf = options(true);
    let home = 3 * primitive.len();
    let settings = AnalyticQuarticOptions::default();
    let supercell = gxtb_rs::phonon::supercell::build_supercell(&primitive, replication).unwrap();
    let n = 3 * supercell.molecule.len();
    let mut canonical = std::collections::BTreeSet::new();
    for c in 0..home {
        for d in 0..home {
            for i in 0..n {
                for j in 0..n {
                    let mut tuple = [c, d, i, j];
                    tuple.sort_unstable();
                    canonical.insert(tuple);
                }
            }
        }
    }
    let mut requests: Vec<_> = canonical.iter().copied().collect();
    let reordered: Vec<_> = requests
        .iter()
        .filter(|q| q[0] < q[1] && q[1] < q[2] && q[2] < q[3])
        .take(3)
        .map(|q| [q[2], q[3], q[0], q[1]])
        .collect();
    requests.extend(&reordered);
    let explicit = analytic_quartic_force_constants(
        &calculator,
        &supercell.molecule,
        &scf,
        &settings,
        &requests,
    )
    .unwrap();
    let reference: std::collections::BTreeMap<_, _> =
        requests.iter().copied().zip(explicit.values).collect();
    let actual = gxtb_rs::phonon::quartic::periodic_quartic_force_constants_analytic(
        &calculator,
        &primitive,
        replication,
        &scf,
        &settings,
        3,
    )
    .unwrap();
    assert!(actual.converged && explicit.converged);
    assert_eq!(actual.provenance, explicit.provenance);
    assert_eq!(actual.quadruple_evaluations, requests.len());
    assert_eq!(actual.constants.len(), home);
    assert!(actual.magnitude() > 1e-3);
    for (c, row) in actual.constants.iter().enumerate() {
        assert_eq!(row.len(), home);
        for (d, block) in row.iter().enumerate() {
            assert_eq!((block.nrows(), block.ncols()), (n, n));
            for i in 0..n {
                for j in 0..n {
                    let mut key = [c, d, i, j];
                    key.sort_unstable();
                    assert_eq!(block[(i, j)].to_bits(), reference[&key].to_bits());
                }
            }
        }
    }
    let asymmetry = reordered.iter().fold(0.0_f64, |max, q| {
        let mut key = *q;
        key.sort_unstable();
        max.max((reference[q] - reference[&key]).abs())
    });
    assert_eq!(actual.permutation_residual.to_bits(), asymmetry.to_bits());
    eprintln!(
        "{replication:?}: {} home entries, {} quadruples, permutation {:.3e}, acoustic {:.3e}",
        home * home * n * n,
        actual.quadruple_evaluations,
        asymmetry,
        actual.acoustic_residual
    );
}
