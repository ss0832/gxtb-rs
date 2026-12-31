// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Strain derivatives of an OPEN-SHELL cell with the shear components in the
//! comparison: the clamped-ion and the relaxed-ion elastic tensor, the
//! internal strain and the mixed third derivative `Φ(R,ε,ε)` of the NH2
//! radical in a compact triclinic cell.
//!
//! # References
//!
//! The second derivatives are compared with differences of the periodic
//! STRESS, which reads no response solve and no Jet of the frozen functional.
//! `Φ(R,ε,ε)` is compared with the Richardson difference of the clamped-ion
//! tensor times the volume along one displacement pattern `d₀` that moves every atom along every
//! axis. A strain slot is the deformation `r = (1 + Σ v_I ε_I) r⁰ + Σ s_a d_a`,
//! so moving the reference by `h d₀` adds `h v_I ε_I d₀` to the positions and
//!
//! ```text
//!   d/dh Φ_n(S)|₀ = Φ_{n+1}(d₀, S) + Σ_{strain slots k} Φ_n(ε_k d₀, S∖k)
//! ```
//!
//! # What a comparison asserts
//!
//! `compare` groups the entries by the number of shear slots and holds every
//! group to its OWN scale: the shear entries of this cell are smaller than the
//! normal ones, and one common scale would leave a wrong factor of two in the
//! `CONV-VOIGT` shear weight room to hide. Each group must be non-zero.

use gxtb_rs::elastic::internal_strain::InternalStrainOptions;
use gxtb_rs::elastic::{ElasticOptions, analytic_elastic_constants, strained_molecule, voigt_strain};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_third_derivatives_along};
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::response::quartic_force::Slot;
use gxtb_rs::response::strain_frame::MixedDerivativeFrame;
use gxtb_rs::response::strain_response::analytic_internal_strain;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

type Pattern = Vec<[f64; 3]>;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// The NH2 radical in the triclinic cell of `tests/analytic_open_shell_strain.rs`.
fn radical() -> Molecule {
    let atom = |atomic_number, position| Atom { atomic_number, position };
    Molecule::with_charge_and_multiplicity(
        vec![
            atom(7, [0.0, 0.0, 0.0]),
            atom(1, [1.50, 0.05, 1.20]),
            atom(1, [-1.46, 0.10, 1.25]),
        ],
        0,
        2,
    )
    .expect("NH2")
    .with_cell(
        Lattice::new([[7.5, 0.0, 0.0], [0.3, 7.6, 0.0], [-0.2, 0.25, 7.4]]).expect("cell"),
    )
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

/// The strain step of the stress differences, and its half.
const STRAIN_STEP: f64 = 4.0e-3;

/// The differenced displacement pattern: every atom, every axis.
fn d0() -> Pattern {
    vec![[0.31, -0.42, 0.27], [-0.55, 0.38, 0.49], [0.44, 0.61, -0.36]]
}

fn unit(coordinate: usize) -> Pattern {
    let mut pattern = vec![[0.0; 3]; 3];
    pattern[coordinate / 3][coordinate % 3] = 1.0;
    pattern
}

fn units() -> Vec<Pattern> {
    (0..9).map(unit).collect()
}

fn displaced(h: f64) -> Molecule {
    displaced_along(&d0(), h)
}

fn displaced_along(pattern: &Pattern, h: f64) -> Molecule {
    let base = radical();
    let mut atoms = base.atoms().to_vec();
    for (atom, d) in atoms.iter_mut().zip(pattern) {
        for axis in 0..3 {
            atom.position[axis] += h * d[axis];
        }
    }
    Molecule::with_charge_and_multiplicity(atoms, base.total_charge(), base.spin_multiplicity())
        .expect("displaced")
        .with_cell(base.cell().expect("cell").clone())
}

/// `ε_I d₀`, the frame pattern of a strain slot.
fn frame_pattern(voigt: usize) -> Pattern {
    let strain = voigt_strain(voigt, 1.0).expect("unit strain");
    d0().iter()
        .map(|d| std::array::from_fn(|a| (0..3).map(|b| strain[a][b] * d[b]).sum()))
        .collect()
}

/// `(4 D(h/2) − D(h)) / 3` and the two one-level central differences of a
/// vector-valued function.
struct Ladder {
    coarse: Vec<f64>,
    fine: Vec<f64>,
}

impl Ladder {
    fn along(h: f64, f: &dyn Fn(f64) -> Vec<f64>) -> Self {
        let central = |step: f64| -> Vec<f64> {
            f(step).iter().zip(f(-step)).map(|(p, m)| (p - m) / (2.0 * step)).collect()
        };
        Self { coarse: central(h), fine: central(0.5 * h) }
    }

    fn minus(mut self, frame: &[f64]) -> Self {
        assert_eq!(self.coarse.len(), frame.len());
        for (index, value) in frame.iter().enumerate() {
            self.coarse[index] -= value;
            self.fine[index] -= value;
        }
        self
    }
}

/// `analytic` against the extrapolated ladder, group by group (module docs):
/// `worst ≤ tolerance · scale` in every group, a non-zero scale in every
/// group, and over all entries the `O(h²)` ratio of the one-level errors.
fn compare(label: &str, group: &[usize], analytic: &[f64], ladder: &Ladder, tolerance: f64) {
    assert_eq!(analytic.len(), ladder.fine.len());
    assert_eq!(analytic.len(), group.len());
    let (mut error_h, mut error_half) = (0.0, 0.0);
    let groups: std::collections::BTreeSet<usize> = group.iter().copied().collect();
    let mut failures = Vec::new();
    for &g in &groups {
        let (mut scale, mut worst, mut count) = (0.0_f64, 0.0_f64, 0usize);
        for index in (0..analytic.len()).filter(|&i| group[i] == g) {
            let extrapolated = (4.0 * ladder.fine[index] - ladder.coarse[index]) / 3.0;
            scale = scale.max(analytic[index].abs());
            worst = worst.max((analytic[index] - extrapolated).abs());
            error_h += (analytic[index] - ladder.coarse[index]).powi(2);
            error_half += (analytic[index] - ladder.fine[index]).powi(2);
            count += 1;
        }
        eprintln!(
            "{label}, {g} shear slot(s): {count} entries, scale {scale:.4e}, worst {worst:.3e} \
             ({:.2e} relative)",
            worst / scale
        );
        if !(scale > 1.0e-4) {
            failures.push(format!("group {g} is vacuous ({scale:.3e})"));
        }
        if !(worst <= tolerance * scale) {
            failures.push(format!("group {g}: {worst:.3e} > {tolerance:.0e} x {scale:.3e}"));
        }
    }
    let ratio = (error_h / error_half).sqrt();
    eprintln!("{label}: one-level error ratio {ratio:.3}");
    if !(3.5..=4.5).contains(&ratio) {
        failures.push(format!("ratio {ratio:.3} outside [3.5, 4.5]"));
    }
    assert!(failures.is_empty(), "{label}: {}", failures.join("; "));
}

fn shear(voigt: usize) -> usize {
    usize::from(voigt >= 3)
}

/// `Φ(R_c, ε_I)` with the displacement added AFTER the strain, `[c][I]`.
fn lambda(molecule: &Molecule) -> Vec<[f64; 6]> {
    let report = analytic_internal_strain(
        &calculator(),
        molecule,
        &options(),
        &InternalStrainOptions {
            frame: MixedDerivativeFrame::PostStrainCartesian,
            ..InternalStrainOptions::default()
        },
    )
    .expect("internal strain");
    assert!(report.converged, "{:?}", report.warnings);
    report.lambda
}

fn third(molecule: &Molecule, patterns: &[Pattern], triples: &[[Slot; 3]]) -> Vec<f64> {
    let result = analytic_third_derivatives_along(
        &calculator(),
        molecule,
        &options(),
        &AnalyticCubicOptions::default(),
        patterns,
        triples,
    )
    .expect("third derivatives");
    assert!(result.converged, "{:?}", result.warnings);
    assert_eq!(result.provenance, Provenance::Analytic);
    result.values
}

/// `V C_IJ`, clamped ions, row-major (Eh).
fn second(molecule: &Molecule) -> Vec<f64> {
    let report = analytic_elastic_constants(
        &calculator(),
        molecule,
        &options(),
        &ElasticOptions::default(),
    )
    .expect("clamped-ion tensor");
    assert!(report.converged, "{:?}", report.warnings);
    let volume = molecule.cell().expect("cell").volume();
    report.clamped.iter().flatten().map(|value| value * volume).collect()
}

/// `Φ(d₀, ε_I, ε_J)` for all 36 ordered strain pairs.
///
/// Measured: 3.9e-9, 2.3e-8 and 4.3e-9 relative with zero, one and two shear
/// slots, ratio 4.000.
#[test]
#[ignore = "runtime: four open-shell clamped-ion tensors and one mixed cubic run; run explicitly"]
fn two_strain_cubic_matches_the_nuclear_difference_of_the_elastic_tensor() {
    let entries: Vec<(usize, usize)> = (0..6).flat_map(|i| (0..6).map(move |j| (i, j))).collect();
    let triples: Vec<[Slot; 3]> = entries
        .iter()
        .map(|&(i, j)| [Slot::Pattern(0), Slot::Strain(i), Slot::Strain(j)])
        .collect();
    let analytic = third(&radical(), &[d0()], &triples);
    let lambda = lambda(&radical());
    let along = |pattern: &Pattern, voigt: usize| -> f64 {
        (0..9).map(|c| pattern[c / 3][c % 3] * lambda[c][voigt]).sum()
    };
    let frame: Vec<f64> = entries
        .iter()
        .map(|&(i, j)| along(&frame_pattern(i), j) + along(&frame_pattern(j), i))
        .collect();
    let ladder = Ladder::along(1.0e-2, &|h| second(&displaced(h))).minus(&frame);
    let group: Vec<usize> = entries.iter().map(|&(i, j)| shear(i) + shear(j)).collect();
    compare("Phi(R,e,e)", &group, &analytic, &ladder, 1.0e-6);
}

/// The energy gradient and the minimum along the internal coordinates at a
/// fixed cell: Newton steps with ONE pseudo-inverse Hessian (the reference's),
/// until the largest force is below `3e-10` Eh/bohr. The threshold is tight
/// because the softest internal mode divides what is left of the force by its
/// force constant. The step rule only decides how fast the minimum is reached,
/// not where it is.
fn relaxed_at_fixed_cell(start: &Molecule, inverse: &[Vec<f64>]) -> Molecule {
    let calculator = calculator();
    let mut scf = options();
    scf.include_derivative_buffers = true;
    scf.scf.energy_tolerance = 1.0e-13;
    scf.scf.density_tolerance = 1.0e-11;
    scf.scf.residual_tolerance = 1.0e-11;
    let mut molecule = start.clone();
    let mut last = f64::INFINITY;
    for _ in 0..40 {
        let point = calculator
            .calculate_with_generated_scf(&molecule, scf.clone())
            .expect("gradient");
        let gradient: Vec<f64> = point.gradient.iter().flatten().copied().collect();
        let worst = gradient.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
        if worst < 3.0e-10 {
            return molecule;
        }
        last = worst;
        let mut atoms = molecule.atoms().to_vec();
        for (c, row) in inverse.iter().enumerate() {
            let step: f64 = row.iter().zip(&gradient).map(|(a, g)| a * g).sum();
            atoms[c / 3].position[c % 3] -= step;
        }
        molecule = Molecule::with_charge_and_multiplicity(
            atoms,
            start.total_charge(),
            start.spin_multiplicity(),
        )
        .expect("step")
        .with_cell(start.cell().expect("cell").clone());
    }
    panic!("the internal coordinates did not relax: {last:.3e} Eh/bohr");
}

/// The inverse of `Φ` on the complement of the three rigid translations:
/// `(Φ + Σ t tᵀ)⁻¹ − Σ t tᵀ` with `t` the unit translations.
fn inverse_without_translations(phi: &gxtb_rs::matrix::Matrix) -> Vec<Vec<f64>> {
    let n = phi.nrows();
    let translation = |i: usize, j: usize| if i % 3 == j % 3 { 3.0 / n as f64 } else { 0.0 };
    let mut rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let left = (0..n).map(|j| 0.5 * (phi[(i, j)] + phi[(j, i)]) + translation(i, j));
            left.chain((0..n).map(|j| f64::from(u8::from(i == j)))).collect()
        })
        .collect();
    for pivot in 0..n {
        let best = (pivot..n)
            .max_by(|&a, &b| rows[a][pivot].abs().total_cmp(&rows[b][pivot].abs()))
            .expect("rows");
        rows.swap(pivot, best);
        let head = rows[pivot][pivot];
        assert!(head.abs() > 1.0e-6, "a soft internal mode: pivot {head:.3e}");
        rows[pivot].iter_mut().for_each(|value| *value /= head);
        let line = rows[pivot].clone();
        for (index, row) in rows.iter_mut().enumerate() {
            let factor = row[pivot];
            if index != pivot {
                row.iter_mut().zip(&line).for_each(|(value, l)| *value -= factor * l);
            }
        }
    }
    (0..n).map(|i| (0..n).map(|j| rows[i][n + j] - translation(i, j)).collect()).collect()
}

/// `(1/V₀) ∂E/∂ε_I` of the additive strain about the reference, from the
/// stress of the strained cell: `G = det(F) σ F⁻ᵀ`, shears averaged
/// (`elastic::third_order`, module header).
fn reference_stress(molecule: &Molecule, strain: &[[f64; 3]; 3]) -> [f64; 6] {
    let sigma = gxtb_rs::calculator::periodic_stress(&calculator(), molecule, &options(), 1.0e-4)
        .expect("stress");
    let mut f = *strain;
    for (axis, row) in f.iter_mut().enumerate() {
        row[axis] += 1.0;
    }
    // The cofactor matrix is det(F) F⁻ᵀ.
    let cofactor: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let (a, b) = ((i + 1) % 3, (i + 2) % 3);
            let (c, d) = ((j + 1) % 3, (j + 2) % 3);
            f[a][c] * f[b][d] - f[a][d] * f[b][c]
        })
    });
    let g = |i: usize, j: usize| -> f64 { (0..3).map(|k| sigma[i][k] * cofactor[k][j]).sum() };
    [
        g(0, 0),
        g(1, 1),
        g(2, 2),
        0.5 * (g(1, 2) + g(2, 1)),
        0.5 * (g(0, 2) + g(2, 0)),
        0.5 * (g(0, 1) + g(1, 0)),
    ]
}

/// The CLAMPED-ion tensor of the public entry, all 36 components, against
/// strain differences of the stress at fixed fractional coordinates.
#[test]
#[ignore = "runtime: 24 open-shell stresses and one analytic tensor; run explicitly"]
fn the_clamped_ion_tensor_matches_the_stress_of_strained_cells() {
    let molecule = radical();
    let report = analytic_elastic_constants(
        &calculator(),
        &molecule,
        &options(),
        &ElasticOptions::default(),
    )
    .expect("clamped-ion tensor");
    assert!(report.converged, "{:?}", report.warnings);
    assert_eq!(report.provenance, Provenance::Analytic);
    let volume = molecule.cell().expect("cell").volume();
    let ladder = stress_ladder(&molecule, &|cell| cell);
    let analytic: Vec<f64> = report.constants.voigt.iter().flatten().map(|c| c * volume).collect();
    compare("clamped-ion V C", &tensor_groups(), &analytic, &ladder, 1.0e-4);
}

/// `Λ(R_c, ε_I)`, all 54 entries, against differences of `V σ` at fixed cell
/// under the displacement of one coordinate (the pre-strain affine frame, in
/// which the displaced position is carried by the strain).
#[test]
#[ignore = "runtime: 36 open-shell stresses and one internal strain; run explicitly"]
fn the_internal_strain_matches_the_stress_of_displaced_atoms() {
    let molecule = radical();
    let report = analytic_internal_strain(
        &calculator(),
        &molecule,
        &options(),
        &InternalStrainOptions::default(),
    )
    .expect("internal strain");
    assert!(report.converged, "{:?}", report.warnings);
    let volume = molecule.cell().expect("cell").volume();
    let (mut coarse, mut fine) = (Vec::new(), Vec::new());
    for coordinate in 0..9 {
        let pattern = unit(coordinate);
        let ladder = Ladder::along(1.0e-2, &|h| {
            let moved = displaced_along(&pattern, h);
            reference_stress(&moved, &[[0.0; 3]; 3]).iter().map(|s| s * volume).collect()
        });
        coarse.extend(ladder.coarse);
        fine.extend(ladder.fine);
    }
    let group: Vec<usize> = (0..54).map(|index| shear(index % 6)).collect();
    let analytic = report.lambda.concat();
    compare("internal strain", &group, &analytic, &Ladder { coarse, fine }, 1.0e-4);
}

/// The number of shear indices of the 36 row-major tensor entries.
fn tensor_groups() -> Vec<usize> {
    (0..36).map(|index| shear(index / 6) + shear(index % 6)).collect()
}

/// `V₀ ∂T_I/∂ε_J` (row-major) from the stress of strained cells, each first
/// passed through `prepare` (the relaxation of the atoms, or nothing).
fn stress_ladder(reference: &Molecule, prepare: &dyn Fn(Molecule) -> Molecule) -> Ladder {
    let volume = reference.cell().expect("cell").volume();
    let level = |h: f64| -> Vec<f64> {
        let mut columns = vec![0.0; 36];
        for component in 0..6 {
            let probe = |amplitude: f64| {
                let strain = voigt_strain(component, amplitude).expect("strain");
                let cell = strained_molecule(reference, &strain).expect("strained");
                reference_stress(&prepare(cell), &strain)
            };
            let (plus, minus) = (probe(h), probe(-h));
            for row in 0..6 {
                columns[6 * row + component] = volume * (plus[row] - minus[row]) / (2.0 * h);
            }
        }
        columns
    };
    Ladder { coarse: level(STRAIN_STEP), fine: level(0.5 * STRAIN_STEP) }
}

/// The radical with its atoms at the minimum of the fixed cell, and the step
/// rule `relaxed_at_fixed_cell` takes from its Hessian.
fn relaxed_reference() -> (Molecule, Vec<Vec<f64>>) {
    let calculator = calculator();
    let mut scf = options();
    scf.include_derivative_buffers = true;
    let start = gxtb_rs::optimize_molecule(
        &radical(),
        &gxtb_rs::LbfgsOptions { gradient_rms_tolerance: 1.0e-6, ..Default::default() },
        |trial| {
            let point = calculator.calculate_with_generated_scf(trial, scf.clone())?;
            Ok((point.energy.total(), point.gradient.clone()))
        },
    )
    .expect("reference relaxation");
    assert!(start.converged, "{} iterations", start.iterations);
    let hessian = gxtb_rs::hessian::analytic_hessian_report(&calculator, &start.molecule, &options())
        .expect("Hessian")
        .cartesian;
    let inverse = inverse_without_translations(&hessian);
    (relaxed_at_fixed_cell(&start.molecule, &inverse), inverse)
}

/// The RELAXED-ion tensor of the public entry, all 36 components, against
/// strain differences of the stress with the atoms relaxed at every strained
/// cell. The reference reads forces and stresses only: no internal strain, no
/// response solve; the Hessian enters as the step rule of the relaxation.
#[test]
#[ignore = "runtime: 24 fixed-cell relaxations and stresses, two analytic tensors; run explicitly"]
fn the_relaxed_ion_tensor_matches_the_stress_of_relaxed_strained_cells() {
    let calculator = calculator();
    let relax = ElasticOptions { relax_ions: true, ..ElasticOptions::default() };
    let (reference, inverse) = relaxed_reference();
    let report = analytic_elastic_constants(&calculator, &reference, &options(), &relax)
        .expect("relaxed-ion tensor");
    assert!(report.converged, "{:?}", report.warnings);
    assert!(report.constants.relaxed_ions);
    assert_eq!(report.provenance, Provenance::Analytic);
    let relaxation = report.relaxation.as_ref().expect("relaxation");
    assert_eq!(relaxation.modes_kept, 6);
    let volume = reference.cell().expect("cell").volume();
    let ladder = stress_ladder(&reference, &|cell| relaxed_at_fixed_cell(&cell, &inverse));
    let scaled = |rows: &[[f64; 6]; 6]| rows.iter().flatten().map(|c| c * volume).collect::<Vec<_>>();
    let analytic = scaled(&report.constants.voigt);
    let clamped = scaled(&report.clamped);
    let moved = analytic.iter().zip(&clamped).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("relaxed-ion C: V |C(relaxed) - C(clamped)| up to {moved:.3e} Eh");
    assert!(moved > 1.0e-3, "the relaxation does not move this tensor ({moved:.3e})");
    compare("relaxed-ion V C", &tensor_groups(), &analytic, &ladder, 1.0e-4);
}

/// The values `python/tests/test_open_shell_strain.py` compares the Python
/// entries with: `kind`, indices, value, tab-separated. The elastic tensors are
/// in Eh/bohr³, `Λ` in Eh/bohr, the third derivatives in Eh per unit slot.
const STORED: &str = "tests/fixtures/open_shell_strain_values.tsv";

/// The stored values are the computed ones, block by block as in `compare`.
/// `WRITE_OPEN_SHELL_STRAIN_VALUES=1` writes the file, relaxing the atoms;
/// otherwise the stored relaxed positions are read back.
#[test]
#[ignore = "runtime: two analytic elastic tensors and one mixed cubic run (about 4 min); run explicitly"]
fn the_stored_open_shell_values_are_the_computed_ones() {
    let calculator = calculator();
    let write = std::env::var_os("WRITE_OPEN_SHELL_STRAIN_VALUES").is_some();
    let stored: Vec<(String, f64)> = std::fs::read_to_string(STORED)
        .unwrap_or_default()
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let (key, value) = line.rsplit_once('\t').expect("a tab");
            (key.to_string(), value.parse().expect("a number"))
        })
        .collect();
    let relaxed = if write {
        relaxed_reference().0
    } else {
        let base = radical();
        let mut atoms = base.atoms().to_vec();
        for (index, atom) in atoms.iter_mut().enumerate() {
            for axis in 0..3 {
                let key = format!("relaxed-positions\t{index}\t{axis}");
                atom.position[axis] = stored.iter().find(|(k, _)| *k == key).expect("position").1;
            }
        }
        Molecule::with_charge_and_multiplicity(atoms, 0, 2)
            .expect("NH2")
            .with_cell(base.cell().expect("cell").clone())
    };
    let mut rows: Vec<(String, String, f64)> = Vec::new();
    for (kind, molecule) in [("start", radical()), ("relaxed-positions", relaxed.clone())] {
        for (index, atom) in molecule.atoms().iter().enumerate() {
            for (axis, value) in atom.position.iter().enumerate() {
                rows.push((kind.to_string(), format!("{kind}\t{index}\t{axis}"), *value));
            }
        }
    }
    let mut table = |kind: &str, values: &[[f64; 6]], voigt_rows: bool| {
        for (i, row) in values.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                let block = format!("{kind} {} {}", voigt_rows && i >= 3, j >= 3);
                rows.push((block, format!("{kind}\t{i}\t{j}"), *value));
            }
        }
    };
    let clamped = analytic_elastic_constants(
        &calculator,
        &radical(),
        &options(),
        &ElasticOptions::default(),
    )
    .expect("clamped-ion tensor");
    table("clamped", &clamped.constants.voigt, true);
    let report = analytic_elastic_constants(
        &calculator,
        &relaxed,
        &options(),
        &ElasticOptions { relax_ions: true, ..ElasticOptions::default() },
    )
    .expect("relaxed-ion tensor");
    table("relaxed", &report.constants.voigt, true);
    table("lambda", &report.relaxation.expect("relaxation").internal_strain.lambda, false);
    let tuples: Vec<[usize; 3]> =
        vec![[1, 4, 0], [0, 3, 1], [5, 5, 2], [1, 5, 3], [0, 8, 4], [3, 7, 5]];
    let triples: Vec<[Slot; 3]> = tuples
        .iter()
        .map(|&[a, b, v]| [Slot::Pattern(a), Slot::Pattern(b), Slot::Strain(v)])
        .collect();
    for ([a, b, v], value) in tuples.iter().zip(third(&radical(), &units(), &triples)) {
        rows.push((format!("third {v}"), format!("third\tc{a}\tc{b}\te{v}"), value));
    }
    if write {
        let mut text = String::from(
            "# Open-shell strain derivatives of the NH2 radical cell; see \
             tests/open_shell_strain_orders.rs.\n",
        );
        for (_, key, value) in &rows {
            text.push_str(&format!("{key}\t{value:.12e}\n"));
        }
        std::fs::write(STORED, text).expect("write");
        return;
    }
    assert_eq!(stored.len(), rows.len());
    for (block, key, value) in &rows {
        let expected = stored.iter().find(|(k, _)| k == key).unwrap_or_else(|| panic!("{key}")).1;
        let scale = rows.iter().filter(|r| r.0 == *block).fold(0.0_f64, |m, r| m.max(r.2.abs()));
        assert!((value - expected).abs() <= 1.0e-7 * scale, "{key}: {value:e} vs {expected:e}");
    }
}
