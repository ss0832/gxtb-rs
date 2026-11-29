// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The 15-molecule validation of the spinor dynamic polarizability (stage
//! The spinor dynamic polarizability; every property of v0.4.0 is computed on
//! 15 systems and searched for BUG signatures before it counts as done).
//!
//! Doublets and triplets, magnetization along a symmetry-stationary axis
//! (`z`: the C₂ / C₃ axis, the molecular axis of the linear triplets, the
//! mirror normal of HO₂), heavier elements included. `ζ` is a hand-entered
//! table of rough atomic `np` spin–orbit constants (a worked example for a
//! bug hunt, not a fitted table; `l ≥ 2` shells at zero). Per molecule:
//!
//! * the spinor SCF of `E_TD + H_SO` converged;
//! * `α(±ω)` converged and finite, the inertia certificate with exactly one
//!   negative eigenvalue (the precession pair) and a positive next one;
//! * `Re α^A = 0` (the Hermitian solve), `α(−ω) = α(ω)*`, `α^A` odd in `ω`;
//! * `ζ = 0` reproduces the collinear UHF `α(ω)`, with `Im α = 0`;
//! * the central `ζ`-difference `Im[α^A(ζ) − α^A(−ζ)]/2` against the magneto-optical response within
//!   1 % (`1 + O(ζ²)`; the Richardson oracle proper is the gate of
//!   `tests.rs`);
//! * reported beside: `|α^A|`, the one-sided slope `Im α^A / the magneto-optical response` (`1 +
//!   O(ζ)` — a one-sided deviation the central difference does not share is
//!   the model's nonlinearity in `ζ`, not a defect), the precession
//!   frequency, the smallest gap.

use std::collections::BTreeMap;

use super::*;
use crate::molecule::{Atom, Molecule};
use crate::response::dynamic_polarizability::dynamic_polarizability_with_options;
use crate::spin::magneto_optical_response;
use crate::{GxtbCalculator, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options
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
    config.tolerance = 1.0e-11;
    config.max_iterations = 4000;
    config
}

/// Rough atomic `np` spin–orbit constants (Eh), `l ≥ 2` at zero.
fn table() -> ZetaModel {
    let np: [(usize, f64); 12] = [
        (1, 0.0),
        (6, 1.3e-4),
        (7, 3.5e-4),
        (8, 7.0e-4),
        (14, 7.0e-4),
        (15, 1.1e-3),
        (16, 1.7e-3),
        (32, 4.3e-3),
        (33, 5.5e-3),
        (34, 7.7e-3),
        (50, 1.07e-2),
        (52, 1.6e-2),
    ];
    let mut values = BTreeMap::new();
    for (z, zeta) in np {
        values.insert((z, 1usize), zeta);
        values.insert((z, 2usize), 0.0);
        values.insert((z, 3usize), 0.0);
    }
    ZetaModel::Supplied {
        values,
        provenance: "the spinor dynamic polarizability validation: rough atomic np spin-orbit constants typed by hand for a \
                     bug hunt (l >= 2 at zero), not a fitted table"
            .to_string(),
    }
}

fn a(z: u8, x: f64, y: f64, zc: f64) -> Atom {
    Atom {
        atomic_number: z,
        position: [x, y, zc],
    }
}

/// A bent `XH2` in the xz plane, C₂ along z (bond in Å, angle in degrees).
fn bent(x: u8, bond: f64, angle: f64) -> Vec<Atom> {
    let r = bond * 1.889_726_124_626_1;
    let half = 0.5 * angle.to_radians();
    vec![
        a(x, 0.0, 0.0, 0.0),
        a(1, r * half.sin(), 0.0, r * half.cos()),
        a(1, -r * half.sin(), 0.0, r * half.cos()),
    ]
}

/// A pyramidal `XH3`, C₃ along z (bond in Å, H–X–z angle in degrees).
fn pyramidal(x: u8, bond: f64, tilt: f64) -> Vec<Atom> {
    let r = bond * 1.889_726_124_626_1;
    let t = tilt.to_radians();
    let mut atoms = vec![a(x, 0.0, 0.0, 0.0)];
    for k in 0..3 {
        let phi = (k as f64) * 2.0 * std::f64::consts::PI / 3.0;
        atoms.push(a(
            1,
            r * t.sin() * phi.cos(),
            r * t.sin() * phi.sin(),
            r * t.cos(),
        ));
    }
    atoms
}

/// A diatomic along z (bond in Å).
fn diatomic(z1: u8, z2: u8, bond: f64) -> Vec<Atom> {
    let r = bond * 1.889_726_124_626_1;
    vec![a(z1, 0.0, 0.0, -0.5 * r), a(z2, 0.0, 0.0, 0.5 * r)]
}

fn molecules() -> Vec<(&'static str, Vec<Atom>, i32, u8)> {
    let bohr = 1.889_726_124_626_1;
    vec![
        ("H2O+ (2B1)", bent(8, 1.00, 109.0), 1, 2),
        ("NH2 (2B1)", bent(7, 1.024, 103.0), 0, 2),
        ("CH3 (2A2'')", pyramidal(6, 1.079, 90.0), 0, 2),
        (
            "HO2 (2A'', xy plane)",
            vec![
                a(8, 0.0, 0.0, 0.0),
                a(8, 1.33 * bohr, 0.0, 0.0),
                a(1, -0.97 * bohr * 0.2419, 0.97 * bohr * 0.9703, 0.0),
            ],
            0,
            2,
        ),
        ("H2S+ (2B1)", bent(16, 1.36, 93.0), 1, 2),
        ("PH2 (2B1)", bent(15, 1.42, 92.0), 0, 2),
        ("AsH2 (2B1)", bent(33, 1.52, 91.0), 0, 2),
        ("H2Se+ (2B1)", bent(34, 1.48, 91.0), 1, 2),
        ("GeH3 (2A1)", pyramidal(32, 1.53, 108.0), 0, 2),
        ("SnH3 (2A1)", pyramidal(50, 1.72, 108.0), 0, 2),
        ("CH2 (3B1)", bent(6, 1.08, 134.0), 0, 3),
        ("NH (3Sigma-)", diatomic(7, 1, 1.036), 0, 3),
        ("O2 (3Sigma-g)", diatomic(8, 8, 1.208), 0, 3),
        ("S2 (3Sigma-g)", diatomic(16, 16, 1.889), 0, 3),
        ("AsH (3Sigma-)", diatomic(33, 1, 1.523), 0, 3),
    ]
}

fn max3(t: &[[f64; 3]; 3]) -> f64 {
    t.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()))
}

/// The 15-molecule validation of the spinor dynamic polarizability. `#[ignore]`: two spinor SCFs,
/// nine MINRES solves, two inertia certificates, the UHF `α(ω)` and the magneto-optical response per
/// molecule; run with `--ignored`.
#[test]
#[ignore]
fn fifteen_molecule_validation_of_the_spinor_polarizability() {
    let calc = calculator();
    let omega = 0.02;
    let zeta = table();
    let dynamic = DynamicPolarizabilityOptions::default();
    let mut rows: Vec<String> = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    for (name, atoms, charge, multiplicity) in molecules() {
        let started = std::time::Instant::now();
        let molecule = match Molecule::with_charge_and_multiplicity(atoms, charge, multiplicity) {
            Ok(molecule) => molecule,
            Err(error) => {
                failures.push(format!("{name}: {error}"));
                continue;
            }
        };
        let mut generated = match calc.generate_scf_state(&molecule, options()) {
            Ok(state) => state,
            Err(error) => {
                failures.push(format!("{name}: UHF SCF refused: {error}"));
                rows.push(format!("| {name} | UHF SCF REFUSED: {error} |"));
                continue;
            }
        };
        let run = |generated: &mut GeneratedScfState,
                   scale: f64,
                   omegas: &[f64]|
         -> Result<(NoncollinearScfResult, SpinorDynamicPolarizability)> {
            let operator = spin_orbit_operator(&generated.scc_potential, &zeta)?;
            let field = SpinBlockOperator {
                aa: crate::spin::noncollinear::ComplexBlock {
                    re: operator.operator.aa.re.scaled(scale),
                    im: operator.operator.aa.im.scaled(scale),
                },
                ab: crate::spin::noncollinear::ComplexBlock {
                    re: operator.operator.ab.re.scaled(scale),
                    im: operator.operator.ab.im.scaled(scale),
                },
                ba: crate::spin::noncollinear::ComplexBlock {
                    re: operator.operator.ba.re.scaled(scale),
                    im: operator.operator.ba.im.scaled(scale),
                },
                bb: crate::spin::noncollinear::ComplexBlock {
                    re: operator.operator.bb.re.scaled(scale),
                    im: operator.operator.bb.im.scaled(scale),
                },
            };
            let reference = spin_orbit_spinor_reference(
                generated,
                &field,
                &soc_options(),
                SpinorFunctional::SymmetricPart,
            )?;
            let alpha = spinor_dynamic_polarizability(
                generated,
                &options(),
                &reference,
                omegas,
                &dynamic,
                &config(),
            )?;
            Ok((reference, alpha))
        };
        let with_soc = run(&mut generated, 1.0, &[omega, -omega]);
        let (reference, alpha) = match with_soc {
            Ok(pair) => pair,
            Err(error) => {
                failures.push(format!("{name}: spinor response refused: {error}"));
                rows.push(format!("| {name} | spinor response REFUSED: {error} |"));
                continue;
            }
        };
        let (plus, minus) = (&alpha.at[0], &alpha.at[1]);
        let scale = max3(&plus.real).max(max3(&plus.imaginary));
        let mut conjugate = 0.0f64;
        let mut odd = 0.0f64;
        for i in 0..3 {
            for j in 0..3 {
                conjugate = conjugate.max((plus.real[i][j] - minus.real[i][j]).abs());
                conjugate = conjugate.max((plus.imaginary[i][j] + minus.imaginary[i][j]).abs());
                odd = odd.max((plus.antisymmetric[i][j] + minus.antisymmetric[i][j]).abs());
            }
        }
        let antisymmetric = max3(&plus.antisymmetric);
        let finite = [plus, minus].iter().all(|at| {
            at.real
                .iter()
                .flatten()
                .chain(at.imaginary.iter().flatten())
                .all(|v| v.is_finite())
        });
        // ζ = 0 against the collinear UHF α(ω).
        let (zero_gap, zero_imaginary, zero_scale) = match run(&mut generated, 0.0, &[omega]) {
            Ok((_, zero)) => {
                let uhf = dynamic_polarizability_with_options(
                    &mut generated,
                    &options(),
                    &config(),
                    &[omega],
                    &dynamic,
                );
                match uhf {
                    Ok(uhf) => {
                        let mut gap = 0.0f64;
                        for i in 0..3 {
                            for j in 0..3 {
                                gap = gap.max((zero.at[0].real[i][j] - uhf[0].tensor[i][j]).abs());
                            }
                        }
                        (gap, max3(&zero.at[0].imaginary), max3(&uhf[0].tensor))
                    }
                    Err(error) => {
                        failures.push(format!("{name}: UHF alpha(omega) refused: {error}"));
                        (f64::NAN, f64::NAN, f64::NAN)
                    }
                }
            }
            Err(error) => {
                failures.push(format!("{name}: zeta = 0 spinor response refused: {error}"));
                (f64::NAN, f64::NAN, f64::NAN)
            }
        };
        // The central ζ-difference at ±ζ (theory (32.17) at s = 1): it removes
        // every even power of ζ, so a one-sided deviation from the magneto-optical response that the
        // central difference does not share is the model's nonlinearity in ζ,
        // not an implementation defect (information, the attribution column).
        let minus_zeta = run(&mut generated, -1.0, &[omega]).ok();
        // The magneto-optical response beside it: the one-sided slope (information).
        let mo1_ratio = match magneto_optical_response(
            &mut generated,
            &options(),
            &zeta,
            &[omega],
            &dynamic,
            &config(),
        ) {
            Ok(mo1) => {
                let t = &mo1.at[0].tensor;
                let (mut pa, mut pb, mut best) = (0usize, 0usize, 0.0f64);
                for i in 0..3 {
                    for j in 0..3 {
                        if t[i][j][2].abs() > best {
                            best = t[i][j][2].abs();
                            pa = i;
                            pb = j;
                        }
                    }
                }
                if best > 0.0 {
                    let central = minus_zeta
                        .as_ref()
                        .map(|(_, minus)| {
                            0.5 * (plus.antisymmetric[pa][pb] - minus.at[0].antisymmetric[pa][pb])
                                / t[pa][pb][2]
                        })
                        .unwrap_or(f64::NAN);
                    (plus.antisymmetric[pa][pb] / t[pa][pb][2], central)
                } else {
                    (f64::NAN, f64::NAN)
                }
            }
            Err(_) => (f64::NAN, f64::NAN),
        };
        let (mo1_ratio, central_ratio) = mo1_ratio;
        let negatives = alpha.guard_eigenvalues.iter().filter(|v| **v < 0.0).count();
        let checks = [
            ("reference converged", reference.converged),
            ("solves converged", alpha.converged),
            ("finite", finite),
            (
                "inertia",
                negatives == 1 && alpha.guard_eigenvalues.get(1).copied().unwrap_or(-1.0) > 0.0,
            ),
            (
                "Re alpha^A = 0",
                plus.hermiticity_defect <= 1.0e-9 && minus.hermiticity_defect <= 1.0e-9,
            ),
            ("alpha(-w) = alpha(w)*", conjugate <= 1.0e-8 * scale),
            ("alpha^A odd", odd <= 1.0e-6 * antisymmetric.max(1.0e-12)),
            ("zeta = 0 is UHF", zero_gap <= 1.0e-7 * zero_scale),
            ("zeta = 0 Im", zero_imaginary <= 1.0e-9 * zero_scale),
            ("non-vacuous", antisymmetric > 1.0e-10),
            (
                "central zeta-difference is the magneto-optical response",
                (central_ratio - 1.0).abs() <= 1.0e-2,
            ),
        ];
        let failed: Vec<&str> = checks
            .iter()
            .filter(|(_, ok)| !ok)
            .map(|(label, _)| *label)
            .collect();
        if !failed.is_empty() {
            failures.push(format!("{name}: {failed:?}"));
        }
        rows.push(format!(
            "| {name} | 2S+1 = {multiplicity} | {} cycles | |m| {:.4} | {:.4e} | {:.3e} | \
             {:.2e} | {:.2e} | {:.2e} | {:.2e} | {:.2e} | {:.4} | {:.6} | {:?} | {:.3e} | {:.4} | \
             {:.0} s | {} |",
            reference.cycles,
            (alpha.magnetization[0].powi(2)
                + alpha.magnetization[1].powi(2)
                + alpha.magnetization[2].powi(2))
            .sqrt(),
            scale,
            antisymmetric,
            plus.hermiticity_defect.max(minus.hermiticity_defect),
            conjugate,
            odd,
            zero_gap,
            zero_imaginary,
            mo1_ratio,
            central_ratio,
            alpha
                .guard_eigenvalues
                .iter()
                .map(|v| format!("{v:.3e}"))
                .collect::<Vec<_>>(),
            alpha.precession_frequency,
            alpha.min_gap,
            started.elapsed().as_secs_f64(),
            if failed.is_empty() {
                "pass".to_string()
            } else {
                format!("FAIL {failed:?}")
            }
        ));
    }
    eprintln!(
        "the spinor dynamic polarizability 15-molecule validation (omega = {omega} Eh):\n| molecule | multiplicity | SCF | net \
         moment | max |alpha| | max |Im alpha^A| | Re alpha^A defect | |alpha(-w) - alpha(w)*| | \
         |a^A(w) + a^A(-w)| | zeta=0 vs UHF | zeta=0 |Im| | Im alpha^A / the magneto-optical response (1 + O(zeta)) | \
         central zeta-difference / the magneto-optical response (1 + O(zeta^2)) | guard eigenvalues | omega_p | min gap | \
         time | verdict |"
    );
    for row in &rows {
        eprintln!("{row}");
    }
    assert!(
        failures.is_empty(),
        "the spinor dynamic polarizability validation failures: {failures:#?}"
    );
}
