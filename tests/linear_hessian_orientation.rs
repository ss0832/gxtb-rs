// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The analytic Hessian of linear and nearly linear molecules with a partly
//! filled π shell (`response::axial_null`, `response::soft_reference`).
//!
//! The rotation of such a shell about the molecular axis is free when the
//! molecule is linear and almost free when it is nearly linear, and an SCF
//! started from another orientation's density (a scan, a geometry step,
//! `--stab-follow`) stops at an arbitrary orientation of the shell. Before
//! the fix the Hessian then depended on the orientation of the molecule in
//! space and on the starting density: it failed in about half of the
//! orientations, and for a bend of 1e-6 Å returned a bending frequency
//! between those of the two symmetric states (655 cm⁻¹ against 567.5 and
//! 668.2) with no warning.
//!
//! What these tests hold the code to:
//! - linear molecules (seven radicals, triplets and singlets, restricted and
//!   unrestricted, plus linear NCO): one Hessian in every orientation, cold
//!   and warm, with no warning;
//! - nearly linear NCO, every stage of a bend ladder: a cold start gives the
//!   lower state with the near-degeneracy note; a warm start gives one of
//!   the two symmetric states with that note, or a result flagged not
//!   converged with the "RESULT LIKELY WRONG" warning, or (only when a
//!   response solve stops on negative curvature and there is no value) a
//!   named error. A converged result with a mixed bending frequency is the
//!   failure this file exists for;
//! - the Hessian is the derivative of the analytic gradient;
//! - molecules without the soft direction get no warning.
use gxtb_rs::hessian::{analytic_hessian_report, mass_weighted_frequencies};
use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM: f64 = 1.0 / 0.529177210544;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Orientation `k`: 0 the axis along z, 1 and 2 turned 90° about x and y
/// (the axis along y and x), 3 turned 2e-6 rad off z (nearly parallel), the
/// rest generic.
fn turn(k: usize) -> [[f64; 3]; 3] {
    let q: [f64; 4] = match k {
        0 => [1.0, 0.0, 0.0, 0.0],
        1 => [1.0, 1.0, 0.0, 0.0],
        2 => [1.0, 0.0, 1.0, 0.0],
        3 => [1.0, 1e-6, 0.0, 0.0],
        _ => std::array::from_fn(|i| {
            (((k * 37 + i * 11 + 5) as f64) * [0.754877_f64, 0.569840, 0.430159, 0.324717][i])
                .fract()
                - 0.5
        }),
    };
    let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    let [w, x, y, z] = q.map(|v| v / n);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

struct Case {
    name: &'static str,
    charge: i32,
    multiplicity: u8,
    force_unrestricted: bool,
    /// (atomic number, position along the axis in Å).
    atoms: Vec<(u8, f64)>,
}

fn case(name: &'static str, multiplicity: u8, force_unrestricted: bool, atoms: &[(u8, f64)]) -> Case {
    Case { name, charge: 0, multiplicity, force_unrestricted, atoms: atoms.to_vec() }
}

fn cation(name: &'static str, multiplicity: u8, atoms: &[(u8, f64)]) -> Case {
    Case { charge: 1, ..case(name, multiplicity, false, atoms) }
}

fn nco() -> Case {
    case("NCO", 2, false, &[(7, 0.0), (6, 1.22), (8, 2.40)])
}

/// `c` placed in orientation `k`, its last atom shifted by `bend` Å
/// perpendicular to the axis.
fn place(c: &Case, k: usize, bend: f64) -> Molecule {
    let r = turn(k);
    let last = c.atoms.len() - 1;
    let atoms: Vec<Atom> = c
        .atoms
        .iter()
        .enumerate()
        .map(|(i, &(z, t))| {
            let local = [if i == last { bend } else { 0.0 }, 0.0, t];
            Atom {
                atomic_number: z,
                position: std::array::from_fn(|row| {
                    ANGSTROM * (r[row][0] * local[0] + r[row][1] * local[1] + r[row][2] * local[2])
                }),
            }
        })
        .collect();
    Molecule::with_charge_and_multiplicity(atoms, c.charge, c.multiplicity).expect("molecule")
}

/// The densities a warm start carries to the next geometry.
#[derive(Clone, Default)]
struct Seed {
    spin: Option<(Matrix, Matrix)>,
    restricted: Option<Matrix>,
}

struct Outcome {
    result: Result<gxtb_rs::hessian::HessianReport, String>,
    seed: Seed,
    molecule: Molecule,
}

fn run(calc: &GxtbCalculator, c: &Case, k: usize, bend: f64, seed: Option<&Seed>) -> Outcome {
    let molecule = place(c, k, bend);
    let mut options = GeneratedScfOptions::default();
    options.force_unrestricted = c.force_unrestricted;
    if let Some(seed) = seed {
        options.initial_spin_density = seed.spin.clone();
        options.initial_density = seed.restricted.clone();
    }
    let state = match calc.generate_scf_state(&molecule, options.clone()) {
        Ok(state) => state,
        Err(e) => {
            return Outcome { result: Err(format!("SCF: {e}")), seed: Seed::default(), molecule };
        }
    };
    let es = &state.electronic_state;
    let next = Seed {
        spin: es.alpha_density.clone().zip(es.beta_density.clone()),
        restricted: es.density.clone(),
    };
    let result = analytic_hessian_report(calc, &molecule, &options).map_err(|e| e.to_string());
    if std::env::var_os("OUTCOMES").is_some() {
        let what = match &result {
            Ok(r) if r.converged => "value".to_string(),
            Ok(_) => "flagged".to_string(),
            Err(e) => format!("error {}", e.chars().take(40).collect::<String>()),
        };
        eprintln!("OUTCOME {} bend {bend:e} k {k} warm {}: {what}", c.name, seed.is_some());
    }
    Outcome { result, seed: next, molecule }
}

fn reference_warnings(report: &gxtb_rs::hessian::HessianReport) -> Vec<&String> {
    report.warnings.iter().filter(|w| w.contains("[reference]")).collect()
}

/// The vibrational frequencies above 100 cm⁻¹ (the rigid-body and projected
/// rotations removed).
fn vibrations(report: &gxtb_rs::hessian::HessianReport, molecule: &Molecule) -> Vec<f64> {
    mass_weighted_frequencies(&report.cartesian, molecule)
        .expect("frequencies")
        .into_iter()
        .filter(|f| *f > 100.0)
        .collect()
}

/// Rotation invariants of a Cartesian Hessian: its trace and Frobenius norm.
fn invariants(h: &Matrix) -> (f64, f64) {
    let n = h.nrows();
    let trace = (0..n).map(|i| h[(i, i)]).sum();
    let frobenius = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| h[(i, j)].powi(2)).sum::<f64>().sqrt();
    (trace, frobenius)
}

const ORIENTATIONS: usize = 7;

/// Linear molecules, every case × every orientation × cold and warm: one
/// Hessian (rotation invariants and frequencies), converged, no warning.
#[test]
fn linear_partly_filled_shells_give_one_hessian_in_every_orientation() {
    let calc = calculator();
    let cases = [
        case("OH doublet", 2, false, &[(8, 0.0), (1, 0.97)]),
        case("NO doublet", 2, false, &[(7, 0.0), (8, 1.15)]),
        case("CN doublet", 2, false, &[(6, 0.0), (7, 1.17)]),
        case("O2 triplet", 3, false, &[(8, 0.0), (8, 1.21)]),
        case("O2 singlet restricted", 1, false, &[(8, 0.0), (8, 1.21)]),
        case("O2 singlet unrestricted", 1, true, &[(8, 0.0), (8, 1.21)]),
        case("NH singlet restricted", 1, false, &[(7, 0.0), (1, 1.04)]),
        nco(),
    ];
    let mut failures = Vec::new();
    for c in &cases {
        let mut reference: Option<(Vec<f64>, (f64, f64))> = None;
        for warm in [false, true] {
            let mut seed: Option<Seed> = None;
            for k in 0..ORIENTATIONS {
                let out = run(&calc, c, k, 0.0, if warm { seed.as_ref() } else { None });
                if warm {
                    seed = Some(out.seed.clone());
                }
                let label = format!("{} orientation {k} warm {warm}", c.name);
                let report = match &out.result {
                    Ok(report) => report,
                    Err(e) => {
                        failures.push(format!("{label}: error {e}"));
                        continue;
                    }
                };
                if !report.converged {
                    failures.push(format!("{label}: not converged {:?}", report.warnings));
                }
                if !reference_warnings(report).is_empty() {
                    failures.push(format!("{label}: unexpected warning {:?}", reference_warnings(report)));
                }
                let f = vibrations(report, &out.molecule);
                let inv = invariants(&report.cartesian);
                let (f0, inv0) = reference.get_or_insert_with(|| (f.clone(), inv)).clone();
                let df = if f.len() == f0.len() {
                    f.iter().zip(&f0).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
                } else {
                    f64::INFINITY
                };
                let scale = inv0.1.max(1.0);
                let dinv = (inv.0 - inv0.0).abs().max((inv.1 - inv0.1).abs()) / scale;
                // The warm SCF stops at an orbital gradient of ~3e-6 (the cold
                // one at ~4e-6 from another side), which moves the Hessian by
                // ~3e-5 relative; the failure this guards against was an error
                // or an eigenvalue off by up to 1.5 Eh/bohr².
                if df > 0.1 || dinv > 1.0e-4 {
                    failures.push(format!(
                        "{label}: frequencies {f:?} against {f0:?} (max diff {df:.3e} cm-1), \
                         invariants differ by {dinv:.3e} relative"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The analytic Hessian against a Richardson-extrapolated central difference
/// of the analytic gradient (each displaced SCF started from the reference
/// density, which the SCF entry put on the ground orientation of its π
/// shell, so it stays on the Hessian's state): every Cartesian column for the OH radical and
/// the restricted O2 singlet in generic orientations and for NCO, CO₂⁺ and
/// HCCH⁺ bent by 1e-2 Å (the oriented ground states); for linear NCO, the
/// displacements along the axis (see below).
#[test]
fn the_hessian_is_the_derivative_of_the_gradient_for_linear_and_nearly_linear_shells() {
    let calc = calculator();
    let cases: Vec<(Case, usize, f64)> = vec![
        (case("OH doublet", 2, false, &[(8, 0.0), (1, 0.97)]), 5, 0.0),
        (case("O2 singlet restricted", 1, false, &[(8, 0.0), (8, 1.21)]), 4, 0.0),
        (nco(), 5, 0.0),
        (nco(), 4, 1e-2),
        (cation("CO2+", 2, &[(8, 0.0), (6, 1.18), (8, 2.36)]), 4, 1e-2),
        (cation("HCCH+", 2, &[(1, 0.0), (6, 1.07), (6, 2.30), (1, 3.37)]), 5, 1e-2),
    ];
    let h: f64 = 2.0e-3;
    let mut failures = Vec::new();
    for (c, k, bend) in &cases {
        let molecule = place(c, *k, *bend);
        let mut options = GeneratedScfOptions::default();
        options.force_unrestricted = c.force_unrestricted;
        options.include_derivative_buffers = true;
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options.scf.residual_tolerance = 1.0e-9;
        // The default mixer stalls above these tolerances on a displaced
        // NCO (the π turn is nearly free); CDIIS reaches them.
        options.scf.mixer = Some(gxtb_rs::accel::MixerKind::Cdiis);
        // The SCF entry puts the reference on the ground orientation of the
        // π shell where it applies (a plain SCF of bent HCCH⁺ stops on the
        // upper one), and the displaced SCFs start from it.
        let (_, state) = calc.calculate_with_generated_state(&molecule, options.clone()).expect("reference");
        let es = &state.electronic_state;
        let mut seeded = options.clone();
        seeded.initial_spin_density = es.alpha_density.clone().zip(es.beta_density.clone());
        seeded.initial_density = es.density.clone();
        let report = analytic_hessian_report(&calc, &molecule, &options).expect("hessian");
        let n = 3 * molecule.len();
        // The displacement directions. A perpendicular displacement of
        // linear NCO bends it, and the displaced SCF, converged tightly,
        // turns its π shell to the symmetric orientation of the new bending
        // plane: a different branch, so the difference is not the Hessian's
        // there (it is the Renner–Teller point). Its perpendicular block is
        // held by the orientation test and by bent NCO below; here only its
        // displacements along the axis.
        let axis_only = c.atoms.len() > 2 && *bend == 0.0;
        let directions: Vec<Vec<f64>> = if axis_only {
            let r = turn(*k);
            let axis = [r[0][2], r[1][2], r[2][2]];
            (0..molecule.len())
                .map(|i| {
                    let mut d = vec![0.0; n];
                    d[3 * i..3 * i + 3].copy_from_slice(&axis);
                    d
                })
                .collect()
        } else {
            (0..n)
                .map(|b| {
                    let mut d = vec![0.0; n];
                    d[b] = 1.0;
                    d
                })
                .collect()
        };
        let gradient_at = |direction: &[f64], delta: f64| -> Vec<f64> {
            let atoms: Vec<Atom> = molecule
                .atoms()
                .iter()
                .enumerate()
                .map(|(i, atom)| Atom {
                    atomic_number: atom.atomic_number,
                    position: std::array::from_fn(|m| atom.position[m] + delta * direction[3 * i + m]),
                })
                .collect();
            let displaced =
                Molecule::with_charge_and_multiplicity(atoms, c.charge, c.multiplicity).expect("displaced");
            let (result, _) = calc.calculate_with_generated_state(&displaced, seeded.clone()).expect("displaced");
            result.gradient.iter().flatten().copied().collect()
        };
        let mut worst = 0.0f64;
        let mut at = (0, 0, 0.0, 0.0);
        let scale = invariants(&report.cartesian).1.max(1.0);
        // Richardson-extrapolated central difference: the gradient of bent
        // HCCH⁺ is strongly anharmonic on the scale of its 0.019 bohr bend
        // (plain differences: 1.2e-2 at h = 4e-3, 6.5e-3, 1.2e-3, 3.2e-4 at
        // h = 5e-4, falling as h²), so the h² term is removed.
        // The bend's own size is the radius of the Taylor series (the two
        // orientations meet at the linear geometry), so the step stays well
        // inside it.
        let h = if *bend > 0.0 { h.min(*bend * ANGSTROM / 20.0) } else { h };
        let central = |d: &[f64], step: f64| -> Vec<f64> {
            let plus = gradient_at(d, step);
            let minus = gradient_at(d, -step);
            plus.iter().zip(&minus).map(|(p, m)| (p - m) / (2.0 * step)).collect()
        };
        for (column, d) in directions.iter().enumerate() {
            let coarse = central(d, h);
            let fine = central(d, 0.5 * h);
            for a in 0..n {
                let fd = (4.0 * fine[a] - coarse[a]) / 3.0;
                let analytic: f64 = (0..n).map(|b| report.cartesian[(a, b)] * d[b]).sum();
                if (fd - analytic).abs() > worst {
                    worst = (fd - analytic).abs();
                    at = (a, column, analytic, fd);
                }
            }
        }
        eprintln!(
            "{} bend {bend:e}{}: max |H - dG/dx| = {worst:.3e} (scale {scale:.3e}) at row {} direction {}: {:.6e} against {:.6e}",
            c.name,
            if axis_only { " (along the axis)" } else { "" },
            at.0, at.1, at.2, at.3
        );
        if worst > 2.0e-5 * scale {
            failures.push(format!("{} bend {bend:e}: max |H - dG/dx| = {worst:.3e} against bound {:.3e}", c.name, 2.0e-5 * scale));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Molecules without a partly filled π shell, linear and not, closed and
/// open shell: no warning from the soft-rotation machinery, converged, and
/// the same frequencies in two orientations.
#[test]
fn molecules_without_the_soft_direction_get_no_warning() {
    let calc = calculator();
    let a = ANGSTROM;
    let molecules: Vec<(&str, Vec<Atom>, u8)> = vec![
        (
            "water",
            vec![
                Atom { atomic_number: 8, position: [0.0, 0.0, 0.1173 * a] },
                Atom { atomic_number: 1, position: [0.0, 0.7572 * a, -0.4692 * a] },
                Atom { atomic_number: 1, position: [0.0, -0.7572 * a, -0.4692 * a] },
            ],
            1,
        ),
        (
            "HCN (linear, closed shell)",
            vec![
                Atom { atomic_number: 1, position: [0.0, 0.0, -1.066 * a] },
                Atom { atomic_number: 6, position: [0.0, 0.0, 0.0] },
                Atom { atomic_number: 7, position: [0.0, 0.0, 1.156 * a] },
            ],
            1,
        ),
        (
            "CO2 (linear, closed shell)",
            vec![
                Atom { atomic_number: 8, position: [0.0, 0.0, -1.16 * a] },
                Atom { atomic_number: 6, position: [0.0, 0.0, 0.0] },
                Atom { atomic_number: 8, position: [0.0, 0.0, 1.16 * a] },
            ],
            1,
        ),
        (
            "CH3 (planar radical)",
            vec![
                Atom { atomic_number: 6, position: [0.0, 0.0, 0.0] },
                Atom { atomic_number: 1, position: [1.079 * a, 0.0, 0.0] },
                Atom { atomic_number: 1, position: [-0.5395 * a, 0.9344 * a, 0.0] },
                Atom { atomic_number: 1, position: [-0.5395 * a, -0.9344 * a, 0.0] },
            ],
            2,
        ),
    ];
    let mut failures = Vec::new();
    for (name, atoms, multiplicity) in molecules {
        let mut reference: Option<Vec<f64>> = None;
        for k in [0usize, 5] {
            let r = turn(k);
            let turned: Vec<Atom> = atoms
                .iter()
                .map(|atom| Atom {
                    atomic_number: atom.atomic_number,
                    position: std::array::from_fn(|row| (0..3).map(|col| r[row][col] * atom.position[col]).sum()),
                })
                .collect();
            let molecule = Molecule::with_charge_and_multiplicity(turned, 0, multiplicity).expect("molecule");
            let report = analytic_hessian_report(&calc, &molecule, &GeneratedScfOptions::default()).expect("hessian");
            if !report.converged || !reference_warnings(&report).is_empty() {
                failures.push(format!("{name} orientation {k}: converged {}, warnings {:?}", report.converged, report.warnings));
            }
            let f = vibrations(&report, &molecule);
            let f0 = reference.get_or_insert_with(|| f.clone()).clone();
            let df = f.iter().zip(&f0).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            if f.len() != f0.len() || df > 1e-3 {
                failures.push(format!("{name} orientation {k}: {f:?} against {f0:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The bend ladder: 0, 1e-8, 1e-7 (linear to the vibrational analysis),
/// 1e-6, 1e-5, 1e-4, 1e-3 and 1e-2 Å (bent), every stage, not only the
/// ends, because the regimes change in between (linear projection; an
/// orientation the SCF cannot resolve; one it resolves).
const LADDER: [f64; 10] = [0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1];

/// Up to this bend (Å) the warm start of each orientation is the density of
/// the PREVIOUS orientation, unrotated: a π shell left turned at an arbitrary
/// angle to the new bending plane, the hardest start for the orientation.
/// Beyond it, that scrambled start no longer converges in the SCF's 500
/// cycles for some orientations (NCO, CO₂⁺, NCS, HCCH⁺ at 0.1 Å, before the
/// fix as after it: a limit of the SCF from an unphysical guess, not of the
/// Hessian), and the warm start is the one an optimizer or ASE uses: the
/// same orientation's density from the previous, smaller bend.
const SCRAMBLED_WARM_UP_TO: f64 = 3e-2;

/// One molecule up the ladder, in every orientation, cold and warm (each
/// warm start from the previous orientation's density): every result must
/// be converged, carry no "likely wrong" flag, and give the frequencies of
/// the stage's first result (0.1 cm⁻¹). An SCF reference that is an orbital
/// saddle is refused, as before the fix, and counted. Returns, per stage,
/// the frequencies and the number of refusals.
fn ladder(calc: &GxtbCalculator, c: &Case, failures: &mut Vec<String>) -> Vec<Stage> {
    let mut stages = Vec::new();
    // The cold density of each orientation at the previous stage.
    let mut previous: Vec<Option<Seed>> = vec![None; ORIENTATIONS];
    for &bend in &LADDER {
        let linear = bend < 1e-6;
        let mut reference: Option<Vec<f64>> = None;
        let mut refused = 0usize;
        let mut flagged = 0usize;
        let mut cold_seeds: Vec<Option<Seed>> = vec![None; ORIENTATIONS];
        for warm in [false, true] {
            let mut seed: Option<Seed> = None;
            for k in 0..ORIENTATIONS {
                let start = if !warm {
                    None
                } else if bend <= SCRAMBLED_WARM_UP_TO {
                    seed.as_ref()
                } else {
                    previous[k].as_ref()
                };
                // (The first scrambled warm start has nothing before it and
                // is a cold start.)
                if warm && start.is_none() && bend > SCRAMBLED_WARM_UP_TO {
                    failures.push(format!("{} bend {bend:e} Å orientation {k}: no warm start", c.name));
                    continue;
                }
                let out = run(calc, c, k, bend, start);
                if warm {
                    seed = Some(out.seed.clone());
                } else {
                    cold_seeds[k] = Some(out.seed.clone());
                }
                let label = format!("{} bend {bend:e} Å orientation {k} warm {warm}", c.name);
                let report = match &out.result {
                    Ok(report) => report,
                    Err(e) if e.contains("is not positive definite") => {
                        refused += 1;
                        continue;
                    }
                    Err(e) => {
                        failures.push(format!("{label}: error {e}"));
                        continue;
                    }
                };
                let f = vibrations(report, &out.molecule);
                let notes = reference_warnings(report);
                if !report.converged || !notes.is_empty() {
                    // At 1e-6 and 1e-5 Å the turn's curvature (3e-15 and
                    // 3.5e-13 Eh with the others relaxed) is below what the
                    // SCF resolves, and on four or more atoms the out-of-plane
                    // bends couple to it: the result there is flagged, as it
                    // must be.
                    if c.atoms.len() >= 4 && (bend == 1e-6 || bend == 1e-5) && !report.converged && !notes.is_empty() {
                        flagged += 1;
                        continue;
                    }
                    failures.push(format!("{label}: converged {}, warnings {:?}", report.converged, notes));
                }
                let expected = if linear { 3 * c.atoms.len() - 5 } else { 3 * c.atoms.len() - 6 };
                // Modes under 100 cm⁻¹ are not counted by `vibrations`.
                if f.len() > expected {
                    failures.push(format!("{label}: {} vibrations, expected at most {expected}", f.len()));
                }
                let first = reference.get_or_insert_with(|| f.clone()).clone();
                let same = f.len() == first.len() && f.iter().zip(&first).all(|(x, y)| (x - y).abs() < 0.1);
                if !same {
                    failures.push(format!("{label}: frequencies {f:?} against the stage's {first:?}"));
                }
            }
        }
        stages.push((bend, reference, refused, flagged));
        previous = cold_seeds;
    }
    stages
}

/// One stage of the ladder: the bend (Å), the frequencies every unflagged
/// result there gave, and how many results were refused and flagged.
type Stage = (f64, Option<Vec<f64>>, usize, usize);

/// The bent stages must join up: a bend changes the frequencies as its
/// square, so every frequency of every bent stage up to 1e-2 Å is within
/// 0.5 cm⁻¹ of the 1e-2 Å stage's (one stage computed on the wrong state, or
/// with a dropped contribution, stands out: HCCH⁺ gave 728 cm⁻¹ at 1e-3 Å
/// against 563 at 1e-2 Å), and the 3e-2 and 1e-1 Å stages within 3% of it. Every stage is compared, not only the first and the last.
fn check_continuity(name: &str, stages: &[Stage], failures: &mut Vec<String>) {
    let Some(anchor) = stages.iter().find(|(bend, ..)| *bend == 1e-2).and_then(|(_, f, ..)| f.clone()) else {
        failures.push(format!("{name}: no 1e-2 Å stage to compare with"));
        return;
    };
    for (bend, frequencies, refused, flagged) in stages {
        if *bend < 1e-6 {
            continue;
        }
        let Some(f) = frequencies else {
            // Every result of the stage flagged or refused: nothing to join
            // (the callers judge flags and refusals).
            if *flagged > 0 || *refused > 0 {
                continue;
            }
            failures.push(format!("{name} bend {bend:e} Å: no frequencies"));
            continue;
        };
        // Relative beyond 1e-2 Å, where the stretches move too (1.3% for
        // NCO's 1967 cm⁻¹ at 0.1 Å).
        let bound = |y: f64| if *bend <= 1e-2 { 0.5 } else { 0.03 * y };
        let off = f.len() != anchor.len()
            || f.iter().zip(&anchor).any(|(x, y)| (x - y).abs() > bound(*y));
        if off {
            failures.push(format!(
                "{name} bend {bend:e} Å: frequencies {f:?} do not join the 1e-2 Å stage's {anchor:?}"
            ));
        }
    }
}

/// NCO, every stage of the ladder: one Hessian whatever the orientation and
/// the starting density, and the right one. The linear stages give the
/// split bending pair of the linear radical (567.5 and 668.2 cm⁻¹, one per
/// orientation of the shell). The bent stages give the bend of the LOWER
/// state, the one continuous with the linear radical's lower component: 567.5
/// up to 1e-3 Å (567.6 at 1e-2 Å), then rising slowly with the bend, every
/// stage at or above the one before and far below the upper 668.2. Which
/// state is lower is checked from the energies by
/// `the_orientation_step_keeps_the_lower_state`. Before the fix this
/// returned errors in about half of the orientations, and at 1e-6 Å a mixed
/// 655 cm⁻¹ with no warning.
#[test]
fn nearly_linear_nco_gives_the_ground_state_hessian_from_any_start() {
    let calc = calculator();
    let mut failures = Vec::new();
    let stages = ladder(&calc, &nco(), &mut failures);
    check_continuity("NCO", &stages, &mut failures);
    let mut last_bent: Option<f64> = None;
    for (bend, frequencies, refused, _) in &stages {
        let f = frequencies.clone().unwrap_or_default();
        let ok = if *bend < 1e-6 {
            f.len() == 4 && (f[0] - 567.5).abs() < 0.2 && (f[1] - 668.2).abs() < 0.2
        } else if *bend <= 1e-2 {
            f.len() == 3 && (f[0] - 567.5).abs() < 0.2
        } else {
            f.len() == 3 && last_bent.is_some_and(|last| f[0] >= last - 0.05) && f[0] < 600.0
        };
        if f.len() == 3 {
            last_bent = Some(f[0]);
        }
        if !ok || *refused > 0 {
            failures.push(format!("NCO bend {bend:e} Å: frequencies {f:?}, {refused} refusals"));
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The orientation step keeps the state of lower energy: for each radical
/// and bend, the energies of the two symmetric states (or, where the SCF
/// cannot tell them apart, of the same two states on a geometry bent further
/// in the same plane) put the kept one lower, by more than the resolution,
/// and the kept state is never above the plain cold SCF's state.
#[test]
fn the_orientation_step_keeps_the_lower_state() {
    let calc = calculator();
    let cases = [
        nco(),
        cation("CO2+", 2, &[(8, 0.0), (6, 1.18), (8, 2.36)]),
        cation("N2O+", 2, &[(7, 0.0), (7, 1.15), (8, 2.33)]),
        case("NCS", 2, false, &[(7, 0.0), (6, 1.17), (16, 2.80)]),
        cation("HCCH+", 2, &[(1, 0.0), (6, 1.07), (6, 2.30), (1, 3.37)]),
    ];
    let mut failures = Vec::new();
    for c in &cases {
        for bend in [1e-6, 1e-4, 1e-2, 1e-1] {
            let molecule = place(c, 3, bend);
            // The plain SCF, without the entry's own orientation step.
            let mut options = GeneratedScfOptions::default();
            options.settle_degenerate_shell = false;
            let state = calc.generate_scf_state(&molecule, options.clone()).expect("SCF");
            let cold = state.scf.energy_electronic;
            let (oriented, report) =
                gxtb_rs::response::pi_orientation::orient_pi_shell(&calc, &molecule, &options, state)
                    .expect("orientation");
            // Never above the plain SCF's own state (which may be the upper
            // orientation, or a mixture).
            if oriented.scf.energy_electronic > cold + 1e-9 {
                failures.push(format!(
                    "{} bend {bend:e}: kept {:.12} above the cold SCF's {cold:.12}",
                    c.name, oriented.scf.energy_electronic
                ));
            }
            let Some(report) = report else {
                failures.push(format!("{} bend {bend:e}: the step did not run", c.name));
                continue;
            };
            let e = report.probe_energies.unwrap_or(report.energies);
            let kept = e[report.chosen];
            let other = e[1 - report.chosen];
            eprintln!("{} bend {bend:e}: kept {} by {:.3e} Eh", c.name, report.chosen, other - kept);
            if report.degenerate || !(other - kept > gxtb_rs::response::pi_orientation::ENERGY_RESOLUTION) {
                failures.push(format!("{} bend {bend:e}: {report:?}", c.name));
            }
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The same ladder for other π radicals: CO₂⁺, N₂O⁺ and NCS (triatomic) and
/// HCCH⁺ and NCCN⁺ (tetratomic). NCCN⁺ is the case where the cold SCF stops
/// at an orbital saddle (curvature −1.99 Eh along a rotation other than the
/// π turn), which the Hessian refuses, before the fix and after it: there
/// the rule is that every result is refused or every result is the same.
#[test]
fn nearly_linear_pi_radicals_give_one_hessian_from_any_start() {
    let calc = calculator();
    let cases = [
        cation("CO2+", 2, &[(8, 0.0), (6, 1.18), (8, 2.36)]),
        cation("N2O+", 2, &[(7, 0.0), (7, 1.15), (8, 2.33)]),
        case("NCS", 2, false, &[(7, 0.0), (6, 1.17), (16, 2.80)]),
        cation("HCCH+", 2, &[(1, 0.0), (6, 1.07), (6, 2.30), (1, 3.37)]),
        cation("NCCN+", 2, &[(7, 0.0), (6, 1.16), (6, 2.54), (7, 3.70)]),
    ];
    let mut failures = Vec::new();
    for c in &cases {
        let stages = ladder(&calc, c, &mut failures);
        check_continuity(c.name, &stages, &mut failures);
        let summary: Vec<String> = stages
            .iter()
            .map(|(bend, f, refused, flagged)| {
                format!("{bend:e}: {:?} refused {refused} flagged {flagged}", f.as_ref().map(|v| v.first().copied()))
            })
            .collect();
        eprintln!("{}: {}", c.name, summary.join("; "));
        if c.name != "NCCN+" && stages.iter().any(|(_, _, refused, _)| *refused > 0) {
            failures.push(format!("{}: refusals {summary:?}", c.name));
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// Rotation invariants of a symmetric 3×3 tensor: trace and Frobenius norm.
fn tensor_invariants(t: &[[f64; 3]; 3]) -> (f64, f64) {
    let trace = t[0][0] + t[1][1] + t[2][2];
    let norm = t.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
    (trace, norm)
}

/// The energy, the gradient and the static polarizability go through the
/// same SCF entry, so they too are the ground orientation's whatever the
/// start: for NCO, CO₂⁺ and HCCH⁺ at seven bends from 1e-6 to 1e-1 Å, in
/// every orientation, cold and warm (scrambled up to 3e-2 Å, the previous
/// bend's density beyond, as in the ladder), the energy agrees within 1e-8
/// Eh, each atom's gradient length within 1e-6 Eh/bohr and the
/// polarizability's trace and norm within 1e-4 relative; the polarizability
/// is unflagged from 1e-4 Å on, its trace within 1e-3 of the 1e-2 Å one
/// at every such bend up to 1e-2 Å (2e-2 beyond, where the geometry itself
/// moves it), and flagged where the turn is not resolved. The two orientations' polarizabilities
/// differ by far more (the in-plane and perpendicular π shells are polarized
/// differently), so a mixed or upper state would fail.
#[test]
fn energy_gradient_and_polarizability_are_the_ground_state_s_from_any_start() {
    let calc = calculator();
    let cases = [
        nco(),
        cation("CO2+", 2, &[(8, 0.0), (6, 1.18), (8, 2.36)]),
        cation("HCCH+", 2, &[(1, 0.0), (6, 1.07), (6, 2.30), (1, 3.37)]),
    ];
    let mut failures = Vec::new();
    for c in &cases {
        let mut previous: Vec<Option<Seed>> = vec![None; ORIENTATIONS];
        let mut traces: Vec<(f64, f64)> = Vec::new();
        for bend in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1] {
            type Values = (f64, Vec<f64>, (f64, f64));
            let mut reference: Option<Values> = None;
            let mut cold_seeds: Vec<Option<Seed>> = vec![None; ORIENTATIONS];
            for warm in [false, true] {
                let mut seed: Option<Seed> = None;
                for k in 0..ORIENTATIONS {
                    let molecule = place(c, k, bend);
                    let mut options = GeneratedScfOptions::default();
                    let start = if !warm {
                        None
                    } else if bend <= SCRAMBLED_WARM_UP_TO {
                        seed.clone()
                    } else {
                        previous[k].clone()
                    };
                    if let Some(s) = &start {
                        options.initial_spin_density = s.spin.clone();
                        options.initial_density = s.restricted.clone();
                    }
                    let label = format!("{} bend {bend:e} Å orientation {k} warm {warm}", c.name);
                    let (result, state) = match calc.calculate_with_generated_state(&molecule, options.clone()) {
                        Ok(out) => out,
                        Err(e) => {
                            failures.push(format!("{label}: {e}"));
                            continue;
                        }
                    };
                    let es = &state.electronic_state;
                    let next = Seed {
                        spin: es.alpha_density.clone().zip(es.beta_density.clone()),
                        restricted: es.density.clone(),
                    };
                    if warm {
                        seed = Some(next);
                    } else {
                        cold_seeds[k] = Some(next);
                    }
                    let alpha = match gxtb_rs::response::polarizability::static_polarizability(&calc, &molecule, &options) {
                        Ok(p) => p,
                        Err(e) => {
                            failures.push(format!("{label}: polarizability {e}"));
                            continue;
                        }
                    };
                    if !alpha.converged {
                        // Below 1e-4 Å the turn's curvature is not resolved,
                        // and a field couples to it at every bend (what it
                        // adds does not shrink with the bend: 41.19 against
                        // 41.36 bohr³ for NCO's trace): flagged, as it must be.
                        let says = alpha.warnings.iter().any(|w| w.contains("RESULT LIKELY WRONG"));
                        if !(bend <= 1e-5 && says) {
                            failures.push(format!("{label}: polarizability flagged: {:?}", alpha.warnings));
                        }
                        continue;
                    }
                    let lengths: Vec<f64> =
                        result.gradient.iter().map(|g| g.iter().map(|x| x * x).sum::<f64>().sqrt()).collect();
                    let values = (result.energy.total(), lengths, tensor_invariants(&alpha.tensor));
                    let first = reference.get_or_insert_with(|| values.clone()).clone();
                    let de = (values.0 - first.0).abs();
                    let dg = values.1.iter().zip(&first.1).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                    let da = ((values.2.0 - first.2.0).abs() / first.2.0.abs())
                        .max((values.2.1 - first.2.1).abs() / first.2.1.abs());
                    if de > 1e-8 || dg > 1e-6 || !(da < 1e-4) {
                        failures.push(format!(
                            "{label}: energy {:.10} ({de:.1e} off), gradient lengths {dg:.1e} off, \
                             polarizability trace {:.4} norm {:.4} ({da:.1e} off)",
                            values.0, values.2.0, values.2.1
                        ));
                    }
                }
            }
            if let Some(values) = &reference {
                traces.push((bend, values.2.0));
            }
            previous = cold_seeds;
        }
        // The unflagged polarizabilities join up across the bends (every
        // stage against the 1e-2 Å one, not only the ends).
        let anchor = traces.iter().find(|(b, _)| *b == 1e-2).map(|(_, t)| *t);
        for (bend, trace) in &traces {
            let bound = if *bend <= 1e-2 { 1e-3 } else { 2e-2 };
            if let Some(anchor) = anchor
                && (trace - anchor).abs() > bound * anchor.abs()
            {
                failures.push(format!(
                    "{} bend {bend:e} Å: polarizability trace {trace:.4} against {anchor:.4} at 1e-2 Å",
                    c.name
                ));
            }
        }
        if anchor.is_none() {
            failures.push(format!("{}: no unflagged polarizability at 1e-2 Å", c.name));
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
#[ignore = "diagnostic probe"]
fn zz_polarizability_probe() {
    let calc = calculator();
    let only = std::env::var("ONLY").unwrap_or_default();
    let cases = [
        nco(),
        cation("CO2+", 2, &[(8, 0.0), (6, 1.18), (8, 2.36)]),
        cation("HCCH+", 2, &[(1, 0.0), (6, 1.07), (6, 2.30), (1, 3.37)]),
    ];
    for c in &cases {
        if !only.is_empty() && !only.split(',').any(|o| o == c.name) {
            continue;
        }
        for bend in [0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2] {
            let mut line = format!("{} bend {bend:e}:", c.name);
            for k in 0..ORIENTATIONS {
                let molecule = place(c, k, bend);
                let options = GeneratedScfOptions::default();
                match gxtb_rs::response::polarizability::static_polarizability(&calc, &molecule, &options) {
                    Ok(p) => {
                        let (t, n) = tensor_invariants(&p.tensor);
                        line += &format!(" {t:.4}/{n:.4}{}", if p.converged { "" } else { "!" });
                    }
                    Err(e) => line += &format!(" ERR({})", e.to_string().chars().take(50).collect::<String>()),
                }
            }
            eprintln!("{line}");
        }
    }
}
