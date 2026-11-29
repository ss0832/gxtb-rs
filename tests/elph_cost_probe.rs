// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! COST PROBE (not a gate) for the electron-phonon vertex: what ONE `q`
//! costs before any mesh is committed to.
//!
//! `g_{mn}^{ν}(k, q)` needs the self-consistent first-order potential at `q`,
//! which is exactly the `3N` per-`(κ, β)` response solves
//! [`dfpt::dynmat_q::dynamical_matrix_q`] already runs; the band projection
//! afterwards is dense linear algebra on `nao × nao` blocks and is not the
//! cost. So the honest per-`q` number is the cost of that call, and this probe
//! measures it on the smallest periodic fixtures in the repository — the one
//! the phonon and dielectric routes use, and a metallic chain, because the
//! Fermi-surface double delta an Eliashberg calculation needs only exists for
//! a metal.
//!
//! It prints and asserts only that the numbers exist. The mesh size is then an
//! arithmetic consequence, recorded in design §12 (the heavy-gate backlog) rather than guessed.

use gxtb_rs::dfpt::dynmat_q::{DynmatQInputs, dynamical_matrix_q};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_1;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// The two-atom rock-salt cell the phonon, elastic and dielectric routes all
/// use — an insulator, so no Fermi surface, but the cheapest periodic DFPT.
fn nacl() -> Molecule {
    let h = 5.6 * ANGSTROM / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h, h, h],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

/// A dimerized lithium chain: the smallest METAL in the repository's own DFPT
/// fixtures, and the only kind of system an Eliashberg calculation means
/// anything on.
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

/// The first probe inverted the expectation: the per-`q` solve is ~0.1 s and
/// the BUILD is the cost. So the mesh is sized by how the build scales with
/// the BvK replication — which is also what sets how many commensurate `q`
/// exist, since an off-grid `k+q` is refused.
#[test]
#[ignore = "cost probe; run explicitly"]
fn the_build_cost_sets_the_mesh() {
    let calculator = calculator();
    let config = ResponseSolverConfig::default();
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(0.01);
    for n in [2usize, 4, 6] {
        let replication = [n, 1, 1];
        let molecule = lithium_chain();
        let start = std::time::Instant::now();
        let built = DynmatQInputs::build(&calculator, &molecule, replication, &options);
        let build_time = start.elapsed().as_secs_f64();
        let mut inputs = match built {
            Ok(inputs) => inputs,
            Err(error) => {
                eprintln!("elph mesh [{n}x1x1]: build REFUSED after {build_time:.2} s: {error}");
                continue;
            }
        };
        // Every commensurate q of this torus along the replicated axis.
        let mut per_q = Vec::new();
        let mut refused = Vec::new();
        for index in 0..n {
            let q = [index as f64 / n as f64, 0.0, 0.0];
            let start = std::time::Instant::now();
            match dynamical_matrix_q(&mut inputs, q, &config) {
                Ok(_) => per_q.push(start.elapsed().as_secs_f64()),
                Err(error) => refused.push((q[0], format!("{error}"))),
            }
        }
        let total: f64 = per_q.iter().sum();
        eprintln!(
            "elph mesh [{n}x1x1] ({} atoms): build {build_time:.2} s, {} of {n} commensurate q \
             solved in {total:.3} s total ({:.3} s each); {} refused{}",
            molecule.len() * n,
            per_q.len(),
            if per_q.is_empty() {
                0.0
            } else {
                total / per_q.len() as f64
            },
            refused.len(),
            refused
                .first()
                .map(|(q, why)| format!(" (first: q = {q:.4}, {})", &why[..why.len().min(120)]))
                .unwrap_or_default()
        );
    }
}

/// The WHOLE route end to end on the smallest metal in the repository, so the
/// CLI and Python surfaces are documented against what actually happens rather
/// than against what the formulas would do on an ideal fixture.
#[test]
#[ignore = "cost probe; run explicitly"]
fn the_full_route_on_the_smallest_metal() {
    use gxtb_rs::dfpt::elph::{ElectronPhononOptions, electron_phonon_report};

    let calculator = calculator();
    let molecule = lithium_chain();
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(0.01);
    let start = std::time::Instant::now();
    let mut inputs = DynmatQInputs::build(&calculator, &molecule, [2, 1, 1], &options)
        .expect("DFPT inputs for the Li chain");
    let build = start.elapsed().as_secs_f64();
    for mesh in [[1usize, 1, 1], [2, 1, 1]] {
        let elph = ElectronPhononOptions {
            replication: [2, 1, 1],
            q_mesh: mesh,
            fermi_smearing: 0.01,
            phonon_smearing: 5.0e-5,
            smearing_ladder: vec![0.02, 0.01, 0.005],
            mu_star: 0.10,
            frequency_points: 256,
            acoustic_cutoff_cm: 10.0,
            solver: ResponseSolverConfig::default(),
        };
        let start = std::time::Instant::now();
        let report = electron_phonon_report(&mut inputs, &molecule, &elph)
            .expect("the electron-phonon report");
        eprintln!(
            "elph route [2x1x1], q mesh {mesh:?}: build {build:.2} s, report {:.2} s; E_F = {:.6} Eh, \
         N(E_F) = {:.6} Eh^-1, converged {}, worst residual {:.3e}, provenance {:?}",
            start.elapsed().as_secs_f64(),
            report.fermi_level,
            report.fermi_dos,
            report.converged,
            report.residual,
            report.provenance
        );
        for point in &report.q_points {
            eprintln!(
                "  q = {:?}: frequencies {:?} cm^-1, excluded {:?}{}",
                point.q_fractional,
                point
                    .frequencies_cm
                    .iter()
                    .map(|value| format!("{value:.2}"))
                    .collect::<Vec<_>>(),
                point.excluded,
                point
                    .refusal
                    .as_ref()
                    .map(|why| format!(", REFUSED: {}", &why[..why.len().min(200)]))
                    .unwrap_or_default()
            );
        }
        match (&report.spectrum, &report.blocked) {
            (Some(spectrum), _) => {
                eprintln!(
                    "  lambda = {:.6}, omega_log = {:.6e} Eh, area = {:.6e}, sigma_ph/omega_max = {:.4}, T_c = {}",
                    spectrum.lambda,
                    spectrum.omega_log,
                    spectrum.area,
                    spectrum.phonon_resolution,
                    report
                        .tc
                        .map(|tc| format!("{:.4} K at mu* = {:.3}", tc.tc_kelvin, tc.mu_star))
                        .unwrap_or_else(
                            || "NONE (the fit has no superconducting solution)".to_string()
                        )
                )
            }
            (None, Some(why)) => eprintln!("  NO spectrum: {why}"),
            (None, None) => unreachable!("no spectrum and no reason"),
        }
    }
}

#[test]
#[ignore = "cost probe; run explicitly"]
fn one_q_costs_this_much() {
    let calculator = calculator();
    let config = ResponseSolverConfig::default();
    for (label, molecule, replication, kt) in [
        ("NaCl fcc (insulator)", nacl(), [1usize, 1, 1], 0.0),
        ("Li2 chain (metal)", lithium_chain(), [2usize, 1, 1], 0.01),
    ] {
        let mut options = GeneratedScfOptions::default();
        if kt > 0.0 {
            options.scf.electronic_kt = Some(kt);
        }
        let start = std::time::Instant::now();
        let built = DynmatQInputs::build(&calculator, &molecule, replication, &options);
        let build_time = start.elapsed().as_secs_f64();
        let mut inputs = match built {
            Ok(inputs) => inputs,
            Err(error) => {
                eprintln!(
                    "elph cost [{label}]: DFPT inputs REFUSED after {build_time:.2} s: {error}"
                );
                continue;
            }
        };
        for q in [[0.0f64, 0.0, 0.0], [0.5, 0.0, 0.0]] {
            let start = std::time::Instant::now();
            match dynamical_matrix_q(&mut inputs, q, &config) {
                Ok(result) => eprintln!(
                    "elph cost [{label}] q = {q:?}: {:.2} s for {} response solve(s) (build \
                     {build_time:.2} s); converged {}, worst residual {:.3e}, hermiticity \
                     {:.3e}",
                    start.elapsed().as_secs_f64(),
                    3 * molecule.len(),
                    result.converged,
                    result.residual,
                    result.hermiticity
                ),
                Err(error) => eprintln!(
                    "elph cost [{label}] q = {q:?}: REFUSED after {:.2} s: {error}",
                    start.elapsed().as_secs_f64()
                ),
            }
        }
    }
}
