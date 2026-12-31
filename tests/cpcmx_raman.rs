// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic Raman and mixed nuclear and field derivatives in implicit
//! solvents against displaced and biased calculations.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::cubic_force::analytic_third_derivatives_along;
use gxtb_rs::response::polarizability::static_polarizability;
use gxtb_rs::response::quartic_force::Slot;
use gxtb_rs::response::raman::analytic_raman_tensor;
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::solvation::cpcmx::CpcmxMode;

const PARAMETERS: &str = "data/parameters";
const PATTERN: [[f64; 3]; 3] = [[0.3, -0.2, 0.5], [0.1, 0.4, -0.3], [-0.6, 0.2, 0.1]];
const PAIRS: [[usize; 2]; 6] = [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]];

fn molecule(central: u8, multiplicity: usize, step: f64) -> Molecule {
    let atoms = [central, 1, 1]
        .into_iter()
        .zip([
            [0.03, 0.07, -0.143],
            [0.08, 1.489, 1.136],
            [-0.04, -1.43, 1.10],
        ])
        .zip(PATTERN)
        .map(|((atomic_number, position), shift)| Atom {
            atomic_number,
            position: std::array::from_fn(|axis| position[axis] + step * shift[axis]),
        })
        .collect();
    Molecule::with_charge_and_multiplicity(atoms, 0, multiplicity as _).unwrap()
}

fn options(request: SolvationRequest) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.solvation = Some(request);
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

/// Central differences extrapolated twice, with the change of the last
/// extrapolation. The restoring free energy varies on a short scale in the
/// charges, so its polarizability needs small steps.
fn slope(largest: f64, f: impl Fn(f64) -> Vec<f64>) -> (Vec<f64>, f64) {
    let [a, b, c, d] = [1.0, 0.5, 0.25, 0.125].map(|factor| {
        let h = largest * factor;
        f(h).iter().zip(f(-h)).map(|(p, m)| (p - m) / (2.0 * h)).collect::<Vec<f64>>()
    });
    let refine = |weight: f64, coarse: &[f64], fine: &[f64]| -> Vec<f64> {
        coarse.iter().zip(fine).map(|(c, f)| (weight * f - c) / (weight - 1.0)).collect()
    };
    let (ab, bc, cd) = (refine(4.0, &a, &b), refine(4.0, &b, &c), refine(4.0, &c, &d));
    let (first, second) = (refine(16.0, &ab, &bc), refine(16.0, &bc, &cd));
    let spread = first.iter().zip(&second).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    (second, spread)
}

fn compare(label: &str, analytic: &[f64], reference: (Vec<f64>, f64)) {
    let (values, spread) = reference;
    let size = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let error = analytic.iter().zip(&values).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("{label}: error {error:.3e}, step spread {spread:.3e}, size {size:.3e}");
    assert!(size > 1.0e-2);
    assert!(spread < 1.0e-5 * size, "{label}: the reference did not settle");
    assert!(error < 2.0e-6 * size + 5.0 * spread, "{label}");
}

fn raman_follows_the_displaced_polarizability(
    label: &str,
    central: u8,
    multiplicity: usize,
    request: SolvationRequest,
) {
    raman_at(label, central, multiplicity, 0.0, request);
}

fn raman_at(
    label: &str,
    central: u8,
    multiplicity: usize,
    kelvin: f64,
    request: SolvationRequest,
) {
    let step = if request.cpcmx.is_some() { 2.0e-3 } else { 1.0e-2 };
    let calculator = GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).unwrap());
    let mut options = options(request);
    if kelvin > 0.0 {
        options.scf.electronic_kt = Some(kelvin * gxtb_rs::scf::KT_PER_KELVIN);
    }
    let raman =
        analytic_raman_tensor(&calculator, &molecule(central, multiplicity, 0.0), &options)
            .unwrap();
    assert!(raman.converged);
    let analytic: Vec<f64> = PAIRS
        .iter()
        .map(|&[a, b]| {
            PATTERN
                .iter()
                .flatten()
                .zip(&raman.dalpha_dr)
                .map(|(step, tensor)| step * tensor[a][b])
                .sum()
        })
        .collect();
    let reference = slope(step, |step| {
        let alpha =
            static_polarizability(&calculator, &molecule(central, multiplicity, step), &options)
                .unwrap();
        assert!(alpha.converged);
        PAIRS.iter().map(|&[a, b]| alpha.tensor[a][b]).collect()
    });
    compare(label, &analytic, reference);
}

fn cpcmx(mode: CpcmxMode) -> SolvationRequest {
    SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", mode).unwrap()
}

fn cpcm() -> SolvationRequest {
    SolvationRequest::cpcm_from_solvent_name(PARAMETERS, "water").unwrap()
}

#[test]
fn raman_in_cpcm() {
    raman_follows_the_displaced_polarizability("CPCM", 8, 1, cpcm());
}

#[test]
fn raman_in_self_consistent_cpcmx() {
    let request = cpcmx(CpcmxMode::SelfConsistent);
    raman_follows_the_displaced_polarizability("CPCM-X SCF", 8, 1, request);
}

#[test]
fn raman_in_post_scf_cpcmx() {
    let request = cpcmx(CpcmxMode::PostScf);
    raman_follows_the_displaced_polarizability("CPCM-X post-SCF", 8, 1, request);
}

#[test]
fn raman_of_a_doublet_in_alpb() {
    let request = SolvationRequest::from_solvent_name(PARAMETERS, "water").unwrap();
    raman_follows_the_displaced_polarizability("doublet ALPB", 7, 2, request);
}

#[test]
fn raman_of_a_doublet_in_self_consistent_cpcmx() {
    let request = cpcmx(CpcmxMode::SelfConsistent);
    raman_follows_the_displaced_polarizability("doublet CPCM-X SCF", 7, 2, request);
}

/// `∂³E/∂R∂F∂F` of an open shell in post-SCF CPCM-X, the reference that has
/// no closed Raman assembly.
#[test]
fn mixed_derivatives_of_a_doublet_in_post_scf_cpcmx() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).unwrap());
    let options = options(cpcmx(CpcmxMode::PostScf));
    let triples = PAIRS.map(|[a, b]| [Slot::Pattern(0), Slot::Field(a), Slot::Field(b)]);
    let mixed = analytic_third_derivatives_along(
        &calculator,
        &molecule(7, 2, 0.0),
        &options,
        &Default::default(),
        &[PATTERN.to_vec()],
        &triples,
    )
    .unwrap();
    assert!(mixed.converged);
    let analytic: Vec<f64> = mixed.values.iter().map(|value| -value).collect();
    let reference = slope(2.0e-3, |step| {
        let alpha = static_polarizability(&calculator, &molecule(7, 2, step), &options).unwrap();
        PAIRS.iter().map(|&[a, b]| alpha.tensor[a][b]).collect()
    });
    compare("doublet post-SCF", &analytic, reference);
}

#[test]
fn raman_tensor_of_a_doublet_in_post_scf_cpcmx() {
    let request = cpcmx(CpcmxMode::PostScf);
    raman_follows_the_displaced_polarizability("doublet post-SCF tensor", 7, 2, request);
}

#[test]
fn raman_of_a_thermal_ensemble_in_post_scf_cpcmx() {
    raman_at("15000 K post-SCF", 8, 1, 15000.0, cpcmx(CpcmxMode::PostScf));
}
