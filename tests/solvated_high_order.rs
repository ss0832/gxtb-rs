// This file is part of gxtb-rs.
//! Independent Hessian differences gate joint geometry/density solvent Jets.
use gxtb_rs::hessian::analytic_hessian;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants_along};
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, analytic_quartic_force_constants_along,
};
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn gate(mut request: SolvationRequest, h: f64) {
    request.grid_size = 110;
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut scf = GeneratedScfOptions::default();
    scf.solvation = Some(request);
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.density_tolerance = 1e-11;
    scf.scf.residual_tolerance = 1e-11;
    let molecule = |dx| {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 9,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.75 + dx, 0.15, 0.05],
                },
            ],
            0,
        )
        .unwrap()
    };
    let patterns = vec![vec![[0.0; 3], [1.0, 0.0, 0.0]]];
    let cubic = analytic_cubic_force_constants_along(
        &calculator,
        &molecule(0.0),
        &scf,
        &AnalyticCubicOptions::default(),
        &patterns,
        &[[0, 0, 0]],
    )
    .unwrap()
    .values[0];
    let quartic = analytic_quartic_force_constants_along(
        &calculator,
        &molecule(0.0),
        &scf,
        &AnalyticQuarticOptions::default(),
        &patterns,
        &[[0, 0, 0, 0]],
    )
    .unwrap()
    .values[0];
    // The smooth COSMO-RS hydrogen-bond hinges have a narrow charge width;
    // arbitrate truncation with two steps rather than treating a coarse
    // difference across the hinge as an exact high-order derivative. The
    // CPCM-X restoring correction's hinges are narrower than the default
    // 2e-4 step resolves (measured: the analytic d3/d4 agree with
    // the h/2 difference to 1e-6 while the h difference sits across a kink,
    // so the Richardson extrapolation does not hold there), hence the smaller
    // step for the CPCM-X modes.
    let at = |dx| analytic_hessian(&calculator, &molecule(dx), &scf).unwrap()[(3, 3)];
    let (minus, center, plus) = (at(-h), at(0.0), at(h));
    let (minus_half, plus_half) = (at(-h / 2.0), at(h / 2.0));
    let coarse3 = (plus - minus) / (2.0 * h);
    let coarse4 = (plus - 2.0 * center + minus) / (h * h);
    let half3 = (plus_half - minus_half) / h;
    let half4 = (plus_half - 2.0 * center + minus_half) / (h * h / 4.0);
    let fd3 = (4.0 * half3 - coarse3) / 3.0;
    let fd4 = (4.0 * half4 - coarse4) / 3.0;
    eprintln!(
        "solvated d3 {cubic:e} vs {fd3:e} (h {h:e}, coarse {coarse3:e}, half {half3:e}); d4 {quartic:e} vs {fd4:e} (coarse {coarse4:e}, half {half4:e})"
    );
    assert!((cubic - fd3).abs() < 2e-4 * cubic.abs().max(1.0));
    assert!((quartic - fd4).abs() < 2e-3 * quartic.abs().max(1.0));
}

#[test]
fn alpb_cubic_quartic_match_hessian_differences() {
    gate(
        SolvationRequest::from_solvent_name("data/parameters", "water").unwrap(),
        0.0002,
    );
}

#[test]
fn cpcm_cubic_quartic_match_hessian_differences() {
    gate(
        SolvationRequest::cpcm_from_solvent_name("data/parameters", "water").unwrap(),
        0.0002,
    );
}

#[test]
fn cpcmx_post_scf_cubic_quartic_match_hessian_differences() {
    gate(
        SolvationRequest::cpcmx_from_solvent_name(
            "data/parameters",
            "water",
            gxtb_rs::solvation::cpcmx::CpcmxMode::PostScf,
        )
        .unwrap(),
        0.00005,
    );
}

#[test]
fn cpcmx_scf_cubic_quartic_match_hessian_differences() {
    gate(
        SolvationRequest::cpcmx_from_solvent_name(
            "data/parameters",
            "water",
            gxtb_rs::solvation::cpcmx::CpcmxMode::SelfConsistent,
        )
        .unwrap(),
        0.00005,
    );
}
