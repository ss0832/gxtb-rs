// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The direct-minimization SCF mixers (theory §29): every one of `gdm`,
//! `soscf`, `adiis-cdiis-soscf` and `adiis-gdm` converges to the energy of
//! the production mixer (gate (b) of §29.8) on a closed shell, an open shell
//! and a stretched geometry, with the iteration counts reported; the last
//! residuals are printed so SOSCF's quadratic signature (gate (c)) is on the
//! record; the typed refusals (gate (d)).

use gxtb_rs::accel::MixerKind;
use gxtb_rs::dc::{PartitionOptions, run_dc};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
    Atom {
        atomic_number,
        position,
    }
}

fn water(stretch: f64) -> Molecule {
    Molecule::new(
        vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [0.13 * stretch, 1.43 * stretch, 1.06 * stretch]),
            atom(1, [-0.17, -1.40, 1.05]),
        ],
        0,
    )
    .expect("water")
}

fn methyl() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            atom(6, [0.0, 0.0, 0.0]),
            atom(1, [2.04, 0.0, 0.0]),
            atom(1, [-1.02, 1.767, 0.0]),
            atom(1, [-1.02, -1.767, 0.1]),
        ],
        0,
        2,
    )
    .expect("methyl radical")
}

/// A COLD start: one SCF from the initial guess on the fixed EEQ basis
/// charges and no final derivative pass. The default q-vSZP outer iteration
/// would report only its last pass, warm-started from the previous converged
/// density (two cycles for every mixer), which says nothing about the
/// minimizer.
fn options(mixer: Option<MixerKind>) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.iterate_qvszp_basis_charges = false;
    options.include_derivative_buffers = false;
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-8;
    options.scf.max_cycles = 300;
    options.scf.mixer = mixer;
    options
}

const KINDS: [MixerKind; 4] = [
    MixerKind::Gdm,
    MixerKind::Soscf,
    MixerKind::AdiisCdiisSoscf,
    MixerKind::AdiisGdm,
];

fn compare(label: &str, molecule: &Molecule) {
    let calculator = calculator();
    let reference = calculator
        .generate_scf_state(molecule, options(None))
        .expect("the production mixer");
    let e_ref = reference.scf.energy_electronic;
    eprintln!(
        "DM {label}: production mixer {e_ref:+.12e} in {} cycles",
        reference.scf.cycles
    );
    for kind in KINDS {
        let state = calculator
            .generate_scf_state(molecule, options(Some(kind)))
            .unwrap_or_else(|e| panic!("{label} {}: {e}", kind.label()));
        let e = state.scf.energy_electronic;
        let tail: Vec<String> = state
            .scf
            .history
            .iter()
            .rev()
            .take(8)
            .rev()
            .map(|info| format!("{:.2e}", info.residual_rms))
            .collect();
        eprintln!(
            "DM {label} {}: {e:+.12e} in {} cycles (|dE| {:.3e}); last residuals {}",
            kind.label(),
            state.scf.cycles,
            (e - e_ref).abs(),
            tail.join(" ")
        );
        assert!(
            state.scf.converged,
            "{label} {}: not converged",
            kind.label()
        );
        assert!(
            (e - e_ref).abs() < 1.0e-9,
            "{label} {}: {e} vs {e_ref}",
            kind.label()
        );
    }
}

#[test]
fn every_minimizer_reaches_the_production_energy_on_water() {
    compare("water", &water(1.0));
}

#[test]
fn every_minimizer_reaches_the_production_energy_on_the_methyl_radical() {
    compare("methyl", &methyl());
}

#[test]
fn every_minimizer_reaches_the_production_energy_on_stretched_water() {
    compare("stretched water", &water(1.8));
}

/// Theory §29.9: a smeared state (kT = 3e-3 Eh) on the auxiliary engine,
/// closed and open shell, against the production mixer at the same kT.
#[test]
fn every_minimizer_reaches_the_production_energy_on_smeared_states() {
    let calculator = calculator();
    for (label, molecule) in [("smeared water", water(1.0)), ("smeared methyl", methyl())] {
        let smeared = |mixer: Option<MixerKind>| {
            let mut o = options(mixer);
            o.scf.electronic_kt = Some(3.0e-3);
            o
        };
        let reference = calculator
            .generate_scf_state(&molecule, smeared(None))
            .expect("the production mixer at kT > 0");
        let e_ref = reference.scf.energy_electronic;
        for kind in KINDS {
            let state = calculator
                .generate_scf_state(&molecule, smeared(Some(kind)))
                .unwrap_or_else(|e| panic!("{label} {}: {e}", kind.label()));
            let e = state.scf.energy_electronic;
            eprintln!(
                "DM {label} {}: {e:+.12e} in {} cycles (|dE| {:.3e}; production {} cycles)",
                kind.label(),
                state.scf.cycles,
                (e - e_ref).abs(),
                reference.scf.cycles
            );
            assert!(
                state.scf.converged,
                "{label} {}: not converged",
                kind.label()
            );
            assert!(
                (e - e_ref).abs() < 1.0e-9,
                "{label} {}: {e} vs {e_ref}",
                kind.label()
            );
        }
    }
}

/// Theory §29.12: the SCC-variable (Broyden) mixer as the warm-up.
#[test]
fn every_minimizer_accepts_the_scc_variable_warmup() {
    let calculator = calculator();
    let reference = calculator
        .generate_scf_state(&water(1.0), options(None))
        .expect("the production mixer");
    let e_ref = reference.scf.energy_electronic;
    for kind in KINDS {
        let mut o = options(Some(kind));
        o.use_scc_variable_mixer = true;
        let state = calculator
            .generate_scf_state(&water(1.0), o)
            .unwrap_or_else(|e| panic!("broyden + {}: {e}", kind.label()));
        let e = state.scf.energy_electronic;
        eprintln!(
            "DM broyden + {}: {e:+.12e} in {} cycles (|dE| {:.3e})",
            kind.label(),
            state.scf.cycles,
            (e - e_ref).abs()
        );
        assert!(state.scf.converged);
        assert!((e - e_ref).abs() < 1.0e-9);
    }
}

/// Theory §29.10: the k-point SCF (the compact water crystal's BvK 2x1x1
/// supercell with the matching grid) on the auxiliary engine.
#[test]
fn every_minimizer_reaches_the_production_energy_on_a_kpoint_cell() {
    let calculator = calculator();
    let crystal = water(1.0).with_cell(
        Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).expect("cell"),
    );
    let supercell = gxtb_rs::periodic::supercell(&crystal, [2, 1, 1]).expect("supercell");
    let with_grid = |mixer: Option<MixerKind>| {
        let mut o = options(mixer);
        o.kpoint_grid = Some([2, 1, 1]);
        o
    };
    let reference = calculator
        .generate_scf_state(&supercell, with_grid(None))
        .expect("the production k-point SCF");
    let e_ref = reference.scf.energy_electronic;
    for kind in KINDS {
        let state = calculator
            .generate_scf_state(&supercell, with_grid(Some(kind)))
            .unwrap_or_else(|e| panic!("k points {}: {e}", kind.label()));
        let e = state.scf.energy_electronic;
        eprintln!(
            "DM k points {}: {e:+.12e} in {} cycles (|dE| {:.3e}; production {} cycles)",
            kind.label(),
            state.scf.cycles,
            (e - e_ref).abs(),
            reference.scf.cycles
        );
        assert!(state.scf.converged);
        assert!((e - e_ref).abs() < 1.0e-9);
    }
}

/// Gate (d) of theory §29.8, the typed refusals. The exact kernel
/// (`hessian::cpscf`) carries the UNIFIED exchange only. With the OFX channel
/// on and the MFX / BOCORR tables off the SCF still builds its Fock (the
/// split exchange path), but the unified components the kernel reads do not
/// exist. SOSCF must then refuse by type, not panic mid-SCF.
#[test]
fn soscf_refuses_the_split_exchange_variant_by_type() {
    let calculator = calculator();
    let mut o = options(Some(MixerKind::Soscf));
    o.include_mfx_bocorr = false;
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        calculator.generate_scf_state(&water(1.0), o)
    }));
    let result = outcome.expect("the exact SCF kernel PANICKED on the split exchange variant");
    match result {
        Err(gxtb_rs::GxtbError::NotImplemented { feature, stage }) => {
            eprintln!("DM split exchange: refused, stage {stage}: {feature}");
            assert!(feature.contains("exchange"), "{feature}");
        }
        Err(other) => panic!("expected a typed NotImplemented, got {other}"),
        Ok(_) => panic!("SOSCF converged with a kernel that does not cover this exchange variant"),
    }
}

/// Theory §29.11: divide and conquer (a partitioned water chain at 300 K)
/// on the auxiliary engine's residual minimization, against the production
/// DC mixer, compared on the DC free energy.
#[test]
fn every_minimizer_reaches_the_dc_fixed_point() {
    let calculator = calculator();
    let mut atoms = Vec::new();
    for index in 0..6 {
        let shift = index as f64 * 5.7;
        atoms.push(atom(8, [shift, 0.0, -0.143225]));
        atoms.push(atom(1, [shift, 1.489554, 1.136548]));
        atoms.push(atom(1, [shift, -1.489554, 1.136548]));
    }
    let chain = Molecule::new(atoms, 0).expect("water chain");
    let kt = 300.0 * 3.166_811_563e-6;
    let partition = PartitionOptions::default();
    let dc_options = |mixer: Option<MixerKind>| {
        let mut o = options(mixer);
        o.scf.electronic_kt = Some(kt);
        o
    };
    let reference = run_dc(&calculator, &chain, dc_options(None), &partition, kt)
        .expect("the production DC run");
    let a_ref = reference.free_energy();
    for kind in KINDS {
        let dc = run_dc(&calculator, &chain, dc_options(Some(kind)), &partition, kt)
            .unwrap_or_else(|e| panic!("DC {}: {e}", kind.label()));
        let a = dc.free_energy();
        eprintln!(
            "DM DC {}: A {a:+.12e} (|dA| {:.3e})",
            kind.label(),
            (a - a_ref).abs()
        );
        assert!(
            (a - a_ref).abs() < 1.0e-8,
            "DC {}: {a} vs {a_ref}",
            kind.label()
        );
    }
}
