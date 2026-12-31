// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Open-shell molecules whose unrestricted state breaks a discrete symmetry
//! of their geometry on a degenerate shell (`response::degenerate_shell`).
//!
//! Before the fix, CH₃O (C₃ᵥ), C₅H₅ (D₅ₕ), C₆H₆⁺ (D₆ₕ) and CH₄⁺ (T_d) gave
//! a different state in different orientations and from different starts:
//! some landed on a saddle in the orbital rotations and the Hessian and the
//! polarizability were refused; those that landed on a minimum were
//! converged too loosely for the soft turn between the shell's components,
//! and the CH₃O polarizability came out between 3566 and 8894 bohr³ (and
//! 199215 once) with no warning.
//!
//! What these tests hold the code to:
//! - at the symmetric geometry, in four orientations, cold, warm from the
//!   state at a geometry 0.01 Å away (whichever shell component, saddle or
//!   minimum, the SCF fell into there) and with the atoms in reverse order: one energy,
//!   one set of gradient lengths, one set of frequencies and one
//!   polarizability, none refused and none flagged;
//! - the same off the symmetry, on a ladder of distortions from 1e-6 to
//!   5e-2 Å;
//! - the gradient is the derivative of the energy and the Hessian that of
//!   the gradient on the settled state, off the symmetry (at the symmetric
//!   geometry the lower sheet has a cusp and neither derivative exists as a
//!   limit);
//! - molecules whose state does not break a symmetry (NO₂, CH₃ and NH₃⁺ at
//!   and off their symmetric geometries, the closed-shell benzene) are not
//!   touched: no report and the same energy, to the bit, as with the step
//!   switched off;
//! - with the step switched off, a state chosen on purpose stays where it is.
use gxtb_rs::hessian::{analytic_hessian_report, mass_weighted_frequencies};
use gxtb_rs::integrals::GeneratedScfState;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::response::polarizability::static_polarizability;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM: f64 = 1.0 / 0.529177210544;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// The identity and three rotations far from one another and from the
/// axes of the frames below.
fn turn(k: usize) -> [[f64; 3]; 3] {
    let q: [f64; 4] = match k {
        0 => [1.0, 0.0, 0.0, 0.0],
        1 => [0.83, 0.31, -0.42, 0.19],
        2 => [0.12, -0.71, 0.35, 0.60],
        _ => [-0.44, 0.27, 0.69, -0.51],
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
    /// (Z, position in Å).
    atoms: Vec<(u8, [f64; 3])>,
}

fn ring(z: u8, radius: f64, count: usize) -> Vec<(u8, [f64; 3])> {
    (0..count)
        .map(|i| {
            let t = 2.0 * std::f64::consts::PI * i as f64 / count as f64;
            (z, [radius * t.cos(), radius * t.sin(), 0.0])
        })
        .collect()
}

fn ch3o() -> Case {
    let (s, c) = (110f64.to_radians().sin(), 110f64.to_radians().cos());
    let mut atoms = vec![(6, [0.0, 0.0, 0.0]), (8, [0.0, 0.0, 1.37])];
    atoms.extend((0..3).map(|i| {
        let p = 2.0 * std::f64::consts::PI * i as f64 / 3.0;
        (1u8, [1.10 * s * p.cos(), 1.10 * s * p.sin(), 1.10 * c])
    }));
    Case { name: "CH3O", charge: 0, multiplicity: 2, atoms }
}

fn c5h5() -> Case {
    let mut atoms = ring(6, 1.20, 5);
    atoms.extend(ring(1, 2.28, 5));
    Case { name: "C5H5", charge: 0, multiplicity: 2, atoms }
}

fn c6h6_cation() -> Case {
    let mut atoms = ring(6, 1.40, 6);
    atoms.extend(ring(1, 2.48, 6));
    Case { name: "C6H6+", charge: 1, multiplicity: 2, atoms }
}

fn ch4_cation() -> Case {
    let t = 1.09 / 3f64.sqrt();
    Case {
        name: "CH4+",
        charge: 1,
        multiplicity: 2,
        atoms: vec![
            (6, [0.0, 0.0, 0.0]),
            (1, [t, t, t]),
            (1, [-t, -t, t]),
            (1, [-t, t, -t]),
            (1, [t, -t, -t]),
        ],
    }
}

/// A fixed direction for the distortions (unit length over all atoms).
fn distorted(case: &Case, size: f64) -> Vec<(u8, [f64; 3])> {
    let raw: Vec<[f64; 3]> = (0..case.atoms.len())
        .map(|i| std::array::from_fn(|k| ((i * 7 + k * 3 + 1) as f64 * 0.618034).fract() - 0.5))
        .collect();
    let n = raw.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
    case.atoms
        .iter()
        .zip(&raw)
        .map(|(&(z, p), d)| (z, std::array::from_fn(|k| p[k] + size * d[k] / n)))
        .collect()
}

fn place(case: &Case, atoms: &[(u8, [f64; 3])], k: usize, reverse: bool) -> Molecule {
    let r = turn(k);
    let mut list: Vec<Atom> = atoms
        .iter()
        .map(|&(z, p)| Atom {
            atomic_number: z,
            position: std::array::from_fn(|row| {
                ANGSTROM * (r[row][0] * p[0] + r[row][1] * p[1] + r[row][2] * p[2])
            }),
        })
        .collect();
    if reverse {
        list.reverse();
    }
    Molecule::with_charge_and_multiplicity(list, case.charge, case.multiplicity).expect("molecule")
}

/// What is compared between runs: the energy, the sorted gradient lengths,
/// the sorted frequencies above 50 cm⁻¹ in magnitude (imaginary ones
/// negative), the polarizability's trace and norm.
#[derive(Clone, Debug)]
struct Values {
    energy: f64,
    gradient: Vec<f64>,
    frequencies: Vec<f64>,
    polarizability: (f64, f64),
}

fn warm(options: &mut GeneratedScfOptions, seed: &GeneratedScfState) {
    let es = &seed.electronic_state;
    options.initial_spin_density = es.alpha_density.clone().zip(es.beta_density.clone());
    options.initial_density = es.density.clone();
}

fn values(calc: &GxtbCalculator, molecule: &Molecule, options: &GeneratedScfOptions) -> Result<(Values, GeneratedScfState), String> {
    let (result, state) = calc.calculate_with_generated_state(molecule, options.clone()).map_err(|e| format!("SCF: {e}"))?;
    let report = state.degenerate_shell.as_ref().ok_or("no settling report")?;
    if !report.settled || !report.warnings.is_empty() {
        return Err(format!("not settled: {report:?}"));
    }
    let hessian = analytic_hessian_report(calc, molecule, options).map_err(|e| format!("Hessian: {e}"))?;
    if !hessian.converged || hessian.warnings.iter().any(|w| w.contains("RESULT LIKELY WRONG")) {
        return Err(format!("Hessian flagged: {:?}", hessian.warnings));
    }
    let alpha = static_polarizability(calc, molecule, options).map_err(|e| format!("polarizability: {e}"))?;
    if !alpha.converged {
        return Err(format!("polarizability flagged: {:?}", alpha.warnings));
    }
    let mut gradient: Vec<f64> = result.gradient.iter().map(|g| g.iter().map(|x| x * x).sum::<f64>().sqrt()).collect();
    gradient.sort_by(f64::total_cmp);
    let mut frequencies: Vec<f64> = mass_weighted_frequencies(&hessian.cartesian, molecule)
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter(|f| f.abs() > 50.0)
        .collect();
    frequencies.sort_by(f64::total_cmp);
    let t = &alpha.tensor;
    let polarizability = (
        t[0][0] + t[1][1] + t[2][2],
        t.iter().flatten().map(|x| x * x).sum::<f64>().sqrt(),
    );
    Ok((Values { energy: result.energy.total(), gradient, frequencies, polarizability }, state))
}

fn differs(a: &Values, b: &Values) -> Option<String> {
    let de = (a.energy - b.energy).abs();
    let dg = a.gradient.iter().zip(&b.gradient).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    let df = if a.frequencies.len() == b.frequencies.len() {
        a.frequencies.iter().zip(&b.frequencies).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
    } else {
        f64::INFINITY
    };
    let da = ((a.polarizability.0 - b.polarizability.0) / b.polarizability.0)
        .abs()
        .max(((a.polarizability.1 - b.polarizability.1) / b.polarizability.1).abs());
    (de > 1e-8 || dg > 1e-6 || !(df < 0.5) || !(da < 1e-4)).then(|| {
        format!("energy {de:.1e} gradient {dg:.1e} frequencies {df:.2} cm-1 polarizability {da:.1e}")
    })
}

/// A second fixed direction, for the nearby geometry of the warm starts.
fn nudged(atoms: &[(u8, [f64; 3])], size: f64) -> Vec<(u8, [f64; 3])> {
    let raw: Vec<[f64; 3]> = (0..atoms.len())
        .map(|i| std::array::from_fn(|k| ((i * 5 + k * 11 + 2) as f64 * 0.754878).fract() - 0.5))
        .collect();
    let n = raw.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
    atoms.iter().zip(&raw).map(|(&(z, p), d)| (z, std::array::from_fn(|k| p[k] + size * d[k] / n))).collect()
}

/// Four orientations cold; the same four warm from the state the SCF finds
/// (with the step off) at a geometry 0.01 Å away, as a scan or an
/// optimisation step starts — that state is whichever shell component the
/// SCF fell into, a saddle as often as not; and the reversed atom order
/// cold. Every run is compared with the first.
fn invariance(calc: &GxtbCalculator, case: &Case, atoms: &[(u8, [f64; 3])], label: &str, failures: &mut Vec<String>) {
    let mut reference: Option<Values> = None;
    let runs: Vec<(usize, bool, bool)> =
        (0..4).map(|k| (k, false, false)).chain((0..4).map(|k| (k, true, false))).chain([(2, false, true)]).collect();
    for (k, warm_start, reverse) in runs {
        let molecule = place(case, atoms, k, reverse);
        let mut options = GeneratedScfOptions::default();
        let what = format!("{} {label} orientation {k} warm {warm_start} reversed {reverse}", case.name);
        if warm_start {
            let mut off = GeneratedScfOptions::default();
            off.settle_degenerate_shell = false;
            let near = place(case, &nudged(atoms, 1e-2), k, false);
            // The default mixer can fail to converge on these molecules (the
            // step's own fallback is off here); direct minimisation then
            // gives the seed.
            let seed = calc.generate_scf_state(&near, off.clone()).or_else(|_| {
                let mut gdm = off.clone();
                gdm.scf.mixer = Some(gxtb_rs::accel::MixerKind::Gdm);
                calc.generate_scf_state(&near, gdm)
            });
            match seed {
                Ok(seed) => warm(&mut options, &seed),
                Err(e) => {
                    failures.push(format!("{what}: the nearby geometry's SCF: {e}"));
                    continue;
                }
            }
        }
        match values(calc, &molecule, &options) {
            Err(e) => failures.push(format!("{what}: {e}")),
            Ok((v, _)) => {
                let first = reference.get_or_insert_with(|| v.clone());
                if let Some(d) = differs(&v, first) {
                    failures.push(format!("{what}: {d}; values {v:?} against {first:?}"));
                }
            }
        }
    }
}

#[test]
fn degenerate_radicals_give_one_state_from_any_start() {
    let calc = calculator();
    let mut failures = Vec::new();
    for case in [ch3o(), c5h5(), c6h6_cation(), ch4_cation()] {
        invariance(&calc, &case, &case.atoms, "symmetric", &mut failures);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Off the symmetry the minima are no longer images of one another; the
/// lowest is kept whatever the start, on a ladder of five distortions.
#[test]
fn distorted_degenerate_radicals_give_one_state_from_any_start() {
    let calc = calculator();
    let mut failures = Vec::new();
    for case in [ch3o(), c5h5()] {
        for size in [1e-6, 1e-4, 1e-3, 1e-2, 5e-2] {
            let atoms = distorted(&case, size);
            invariance(&calc, &case, &atoms, &format!("distorted {size:e} Å"), &mut failures);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// On the settled state 0.03 Å off the symmetry (CH3O and C5H5), three
/// coordinates of the gradient match central differences of the energy, and
/// the three Hessian columns of those coordinates match central differences
/// of the gradient. The other coordinates and other distortions are not
/// differenced here.
#[test]
fn three_gradient_entries_and_hessian_columns_match_differences_on_the_settled_state() {
    let calc = calculator();
    let h = 2.0e-4;
    let mut failures = Vec::new();
    for case in [ch3o(), c5h5()] {
        let atoms = distorted(&case, 3e-2);
        let molecule = place(&case, &atoms, 1, false);
        let options = GeneratedScfOptions::default();
        let (result, state) = calc.calculate_with_generated_state(&molecule, options.clone()).expect("SCF");
        assert!(state.degenerate_shell.as_ref().is_some_and(|r| r.settled), "{}: not settled", case.name);
        let hessian = analytic_hessian_report(&calc, &molecule, &options).expect("Hessian");
        let n = molecule.atoms().len();
        for coordinate in [0, 4, 3 * n - 1] {
            let (atom, axis) = (coordinate / 3, coordinate % 3);
            let shifted = |step: f64| {
                let mut list = molecule.atoms().to_vec();
                list[atom].position[axis] += step;
                Molecule::with_charge_and_multiplicity(list, case.charge, case.multiplicity).expect("molecule")
            };
            let (plus, minus) = (shifted(h), shifted(-h));
            let (rp, _) = calc.calculate_with_generated_state(&plus, options.clone()).expect("SCF +");
            let (rm, _) = calc.calculate_with_generated_state(&minus, options.clone()).expect("SCF −");
            let fd = (rp.energy.total() - rm.energy.total()) / (2.0 * h);
            let analytic = result.gradient[atom][axis];
            if (fd - analytic).abs() > 2e-6 {
                failures.push(format!("{} gradient {coordinate}: analytic {analytic:.8} difference {fd:.8}", case.name));
            }
            for other in 0..3 * n {
                let fd = (rp.gradient[other / 3][other % 3] - rm.gradient[other / 3][other % 3]) / (2.0 * h);
                let analytic = hessian.cartesian[(other, coordinate)];
                if (fd - analytic).abs() > 2e-4 * analytic.abs().max(1.0) {
                    failures.push(format!(
                        "{} Hessian ({other}, {coordinate}): analytic {analytic:.6} difference {fd:.6}",
                        case.name
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// States that break no symmetry are not touched: no report, and the same
/// energy to the bit as with the step switched off, at and off the
/// symmetric geometry.
#[test]
fn molecules_that_break_no_symmetry_are_not_touched() {
    let calc = calculator();
    let (s, c) = (110f64.to_radians().sin(), 110f64.to_radians().cos());
    let pyramid = |z: u8, length: f64, height: f64| -> Vec<(u8, [f64; 3])> {
        let mut atoms = vec![(z, [0.0, 0.0, 0.0])];
        atoms.extend((0..3).map(|i| {
            let p = 2.0 * std::f64::consts::PI * i as f64 / 3.0;
            (1u8, [length * p.cos(), length * p.sin(), height])
        }));
        atoms
    };
    let _ = (s, c);
    let mut benzene = ring(6, 1.39, 6);
    benzene.extend(ring(1, 2.47, 6));
    let cases = [
        Case { name: "NO2", charge: 0, multiplicity: 2, atoms: vec![(7, [0.0, 0.0, 0.0]), (8, [1.10, 0.46, 0.0]), (8, [-1.10, 0.46, 0.0])] },
        Case { name: "CH3", charge: 0, multiplicity: 2, atoms: pyramid(6, 1.08, 0.0) },
        Case { name: "NH3+", charge: 1, multiplicity: 2, atoms: pyramid(7, 0.95, -0.35) },
        Case { name: "benzene", charge: 0, multiplicity: 1, atoms: benzene },
    ];
    let mut failures = Vec::new();
    for case in &cases {
        for size in [0.0, 1e-3, 1e-2, 5e-2, 1e-1] {
            let atoms = distorted(case, size);
            for k in [0, 2] {
                let molecule = place(case, &atoms, k, false);
                let on = calc.generate_scf_state(&molecule, GeneratedScfOptions::default()).expect("SCF");
                let mut off_options = GeneratedScfOptions::default();
                off_options.settle_degenerate_shell = false;
                let off = calc.generate_scf_state(&molecule, off_options).expect("SCF");
                if on.degenerate_shell.is_some() || on.scf.energy_electronic.to_bits() != off.scf.energy_electronic.to_bits() {
                    failures.push(format!(
                        "{} distorted {size:e} Å orientation {k}: report {:?}, energy {} against {}",
                        case.name, on.degenerate_shell, on.scf.energy_electronic, off.scf.energy_electronic
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Switched off, the step leaves a state where the SCF put it: CH₃O started
/// from a saddle (found with the step off) stays on it, and with the step
/// on the same start goes down to the minimum.
#[test]
fn a_state_chosen_on_purpose_is_kept_when_asked() {
    let calc = calculator();
    let case = ch3o();
    let mut off = GeneratedScfOptions::default();
    off.settle_degenerate_shell = false;
    // Find a start whose state is higher than the settled one.
    let settled = calc.generate_scf_state(&place(&case, &case.atoms, 0, false), GeneratedScfOptions::default()).expect("SCF");
    let lowest = settled.scf.energy_electronic;
    let mut found = None;
    for k in 0..4 {
        let molecule = place(&case, &case.atoms, k, false);
        let state = calc.generate_scf_state(&molecule, off.clone()).expect("SCF");
        if state.scf.energy_electronic > lowest + 1e-8 {
            found = Some((k, state));
            break;
        }
    }
    let (k, saddle) = found.expect("one orientation lands above the minimum with the step off");
    let molecule = place(&case, &case.atoms, k, false);
    let mut keep = off.clone();
    warm(&mut keep, &saddle);
    let kept = calc.generate_scf_state(&molecule, keep).expect("SCF");
    assert!((kept.scf.energy_electronic - saddle.scf.energy_electronic).abs() < 1e-9, "the chosen state moved");
    assert!(kept.degenerate_shell.is_none());
    let mut settle = GeneratedScfOptions::default();
    warm(&mut settle, &saddle);
    let down = calc.generate_scf_state(&molecule, settle).expect("SCF");
    let report = down.degenerate_shell.expect("report");
    assert!(report.settled && report.curvature > 0.0, "{report:?}");
    assert!((report.initial_energy - saddle.scf.energy_electronic).abs() < 1e-9, "{report:?}");
    assert!(report.initial_energy > down.scf.energy_electronic + 1e-8, "it did not go down: {report:?}");
    assert!((down.scf.energy_electronic - lowest).abs() < 1e-8);
}

