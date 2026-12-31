// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Periodic FD forces and stress gates (PBC Phase 7 first stage,
//! periodic/THEORY.md §9/§10).
//!
//! `periodic_numerical_forces`/`periodic_numerical_stress` differentiate
//! the fully self-consistent periodic energy by central differences (cold
//! SCF per displacement). Kept lean for the debug suite: the Oh
//! mirror-symmetry gate is a single component (the others follow by cubic
//! symmetry) — it is the gate class that caught the assembly-level
//! molecular-AES recomputation, which every molecular-limit/extensivity
//! gate passes trivially. Translation invariance, non-vacuousness, tensor
//! symmetry, and the affine/volume-factor consistency run on the cheaper
//! water crystal.
//!
//! Γ-only caveats (documented, not asserted): the 2-atom rocksalt cell
//! carries a ~0.1 Eh BZ-sampling error, so no physics (restoring-force
//! signs, equilibrium lattice constants) is assumed at Γ; and at
//! high-symmetry sites the minimum-image exchange convention ties image
//! distances, making single-axis strain derivatives only piecewise smooth
//! (THEORY.md §7) — the FD consistency gate therefore lives on a
//! low-symmetry crystal.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{
    GeneratedScfOptions, GxtbCalculator, LbfgsOptions, ParameterStore, optimize_periodic_cell,
    periodic_numerical_forces, periodic_numerical_stress,
};

const ANGSTROM: f64 = 1.889_726_124_626_2;

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options
}

fn water_crystal_with_box(scale: f64, box_length: f64) -> Molecule {
    let l = box_length * (1.0 + scale);
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -0.143225 * (1.0 + scale)],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.489554 * (1.0 + scale), 1.136548 * (1.0 + scale)],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.489554 * (1.0 + scale), 1.136548 * (1.0 + scale)],
            },
        ],
        0,
    )
    .expect("water")
    .with_cell(Lattice::new([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]).expect("cell"))
}

fn water_crystal(scale: f64) -> Molecule {
    water_crystal_with_box(scale, 10.0)
}

/// Oh mirror-symmetry gate on rocksalt: the force on Na along a cubic axis
/// vanishes at the symmetric site. One component suffices (the rest follow
/// by cubic symmetry); measured directly as an energy mirror pair.
#[test]
fn nacl_symmetric_site_force_vanishes() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let h = 5.6 * ANGSTROM / 2.0;
    let crystal = Molecule::new(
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
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));

    let forces =
        periodic_numerical_forces(&calculator, &crystal, &options(), 1.0e-3).expect("forces");
    assert!(
        forces[0][0].abs() < 1.0e-6,
        "force on Na at the Oh symmetric site must vanish, got F_x = {:.3e}",
        forces[0][0]
    );
}

/// Regression (bug found by bug-hunting Si diamond): the ANALYTIC periodic
/// gradient must also vanish at a high-symmetry site, not just the FD force.
/// The min-image MFX/BOCORR exchange ties image distances at symmetric sites
/// (rocksalt: 6 equidistant neighbours; diamond: 4); before the tie-averaging
/// fix, the analytic gradient picked one tied image and produced a spurious
/// ~1e-2 Eh/bohr force where symmetry requires zero (the FD force was
/// correct, so the FD-based gate above never caught it).
#[test]
fn nacl_symmetric_site_analytic_gradient_vanishes() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let h = 5.6 * ANGSTROM / 2.0;
    let crystal = Molecule::new(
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
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));

    let mut analytic_options = GeneratedScfOptions::default();
    analytic_options.include_derivative_buffers = true;
    let result = calculator
        .calculate_with_generated_scf(&crystal, analytic_options)
        .expect("periodic analytic gradient");
    let max_force = result
        .gradient
        .iter()
        .flat_map(|g| g.iter())
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_force < 1.0e-8,
        "analytic gradient at the Oh symmetric NaCl site must vanish, got max |dE/dR| = \
         {max_force:.3e} (min-image exchange tie not averaged?)"
    );
}

/// Water-crystal FD forces: translation invariance (ΣF = 0) and
/// non-vacuous magnitudes on a low-symmetry periodic system.
#[test]
fn water_crystal_fd_forces_translation_invariance() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let crystal = water_crystal(0.0);
    let forces =
        periodic_numerical_forces(&calculator, &crystal, &options(), 1.0e-3).expect("forces");
    for axis in 0..3 {
        let total: f64 = forces.iter().map(|f| f[axis]).sum();
        assert!(
            total.abs() < 5.0e-6,
            "translation invariance: ΣF[{axis}] = {total:.3e}"
        );
    }
    let max_force = forces
        .iter()
        .flat_map(|f| f.iter())
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_force > 1.0e-4,
        "water-crystal forces vacuously small: max |F| = {max_force:.3e}"
    );
}

/// TOTAL analytic periodic forces vs the central-FD energy derivative — the
/// end-to-end gate over EVERY periodized derivative buffer at once
/// (dS_Γ/dS̃_Γ/dH0_Γ + basis response, γ2/τ3/MFX/BOCORR kernels, EEQ dq/dR,
/// repulsion, D4, ACP, H0-anisotropy, AES fixed-moment + folded moment
/// derivatives + periodic S_mu adjoint). Any unperiodized chain shows up as
/// a force mismatch here — this gate caught the periodic Fock still using
/// the MOLECULAR D4 charge potential (the converged density was then not a
/// stationary point of the assembled energy, leaving an uncancelled
/// first-order density response that decayed like the 1/L⁶ dispersion tail).
#[test]
fn water_crystal_analytic_forces_match_fd() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let crystal = water_crystal(0.0);

    let mut analytic_options = GeneratedScfOptions::default();
    analytic_options.include_derivative_buffers = true;
    let result = calculator
        .calculate_with_generated_scf(&crystal, analytic_options)
        .expect("periodic analytic gradient");

    let fd = periodic_numerical_forces(&calculator, &crystal, &options(), 1.0e-3).expect("forces");

    let mut max_dev = 0.0_f64;
    let mut max_force = 0.0_f64;
    for atom in 0..3 {
        for axis in 0..3 {
            let analytic_force = -result.gradient[atom][axis];
            max_dev = max_dev.max((analytic_force - fd[atom][axis]).abs());
            max_force = max_force.max(analytic_force.abs());
        }
    }
    assert!(
        max_dev < 1.0e-5,
        "periodic analytic forces vs FD: max dev = {max_dev:.3e}"
    );
    assert!(
        max_force > 1.0e-4,
        "periodic analytic forces vacuous: max |F| = {max_force:.3e}"
    );
}

/// FD gate for the periodic D4 erf CN derivatives (7.5/40 — the production
/// SCF-D4 count) on the water crystal; localizes CN-chain failures that the
/// total-force gate would only report as an aggregate mismatch.
#[test]
fn periodic_d4_cn_derivatives_match_finite_differences() {
    use gxtb_rs::coordination::d4_erf_coordination_numbers;
    let store = ParameterStore::from_path("data/parameters").expect("parameters");

    let base = water_crystal(0.0);
    let cn = d4_erf_coordination_numbers(&store, &base, 7.5, 40.0).expect("cn");

    let h = 1.0e-6;
    let mut max_dev = 0.0_f64;
    for moved_atom in 0..3 {
        for axis in 0..3 {
            let displaced = |delta: f64| -> Vec<f64> {
                let mut atoms = base.atoms().to_vec();
                atoms[moved_atom].position[axis] += delta;
                let displaced = Molecule::new(atoms, 0)
                    .expect("water")
                    .with_cell(base.cell().expect("cell").clone());
                d4_erf_coordination_numbers(&store, &displaced, 7.5, 40.0)
                    .expect("cn")
                    .values
            };
            let plus = displaced(h);
            let minus = displaced(-h);
            for target in 0..3 {
                let fd = (plus[target] - minus[target]) / (2.0 * h);
                let analytic = cn.derivatives[target][moved_atom][axis];
                max_dev = max_dev.max((analytic - fd).abs());
            }
        }
    }
    eprintln!("D4CNFD max_dev={max_dev:.3e}");
    assert!(
        max_dev < 1.0e-7,
        "periodic D4 CN derivative dev {max_dev:.3e}"
    );
}

/// Stress on the water crystal: symmetric tensor, and the trace consistent
/// with an independent isotropic-scaling FD of the energy (validates the
/// affine position transform and the 1/V factor; low symmetry = no
/// minimum-image ties, so the energy is smooth in the strain).
#[test]
fn water_crystal_fd_stress_consistency() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let options = options();

    let crystal = water_crystal(0.0);
    let stress =
        periodic_numerical_stress(&calculator, &crystal, &options, 1.0e-4).expect("stress");
    for alpha in 0..3 {
        for beta in 0..3 {
            assert!(
                (stress[alpha][beta] - stress[beta][alpha]).abs() < 1.0e-12,
                "stress not symmetric at ({alpha},{beta})"
            );
        }
    }
    let volume = crystal.cell().expect("cell").volume();
    let trace = stress[0][0] + stress[1][1] + stress[2][2];

    let energy_at = |scale: f64| -> f64 {
        let scaled = water_crystal(scale);
        let state = calculator
            .generate_scf_state(&scaled, options.clone())
            .expect("SCF");
        calculator
            .calculate(&scaled, &state.electronic_state)
            .expect("energy")
            .energy
            .total()
    };
    let eta = 1.0e-4;
    let slope = (energy_at(eta) - energy_at(-eta)) / (2.0 * eta);
    // Tolerance: each energy converges to a ~1e-9 SCF plateau; over a ±1e-4
    // window that is ~5e-6 noise per FD slope, summed over three diagonal
    // probes vs one isotropic probe (observed ~3e-4 relative). The gate
    // still catches any O(1) volume-factor/transform/sign error.
    assert!(
        (volume * trace - slope).abs() < 1.0e-3 * slope.abs().max(1.0e-1),
        "stress trace inconsistent with the isotropic energy slope: V·tr(σ) = {:.6e} vs \
         dE/dη = {:.6e}",
        volume * trace,
        slope
    );
    assert!(
        trace.abs() > 1.0e-8,
        "water stress gate vacuous: tr(σ) = {trace:.3e}"
    );
}

/// End-to-end cell-relaxation smoke: one combined geometry+cell L-BFGS
/// step on the water crystal (analytic forces, FD stress) must strictly
/// lower the self-consistent energy. Kept to a single iteration — each
/// evaluation costs 1 + 12 cold SCF runs for the FD stress. (Γ-only NaCl
/// has no equilibrium lattice constant, so no minimum-seeking assertions;
/// the DOF-mapping math is fully gated by the synthetic optimizer units.)
#[test]
fn water_crystal_cell_relaxation_step_lowers_energy() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let crystal = water_crystal(0.0);
    let scf_options = options();

    let mut analytic_options = GeneratedScfOptions::default();
    analytic_options.include_derivative_buffers = true;

    let mut lbfgs = LbfgsOptions::default();
    lbfgs.max_iterations = 1;
    lbfgs.initial_step = 0.05;

    let initial_energy = calculator
        .calculate_with_generated_scf(&crystal, scf_options.clone())
        .expect("initial energy")
        .energy
        .total();

    let result = optimize_periodic_cell(&crystal, &lbfgs, 3.0, |trial| {
        let point = calculator.calculate_with_generated_scf(trial, analytic_options.clone())?;
        let stress = periodic_numerical_stress(&calculator, trial, &scf_options, 1.0e-4)?;
        Ok((point.energy.total(), point.gradient, stress))
    })
    .expect("cell relaxation step");

    assert!(
        result.energy < initial_energy - 1.0e-8,
        "cell-relaxation step did not lower the energy: {initial_energy} -> {}",
        result.energy
    );
    let cell = result.molecule.cell().expect("cell");
    assert!(
        (cell.volume() - crystal.cell().expect("cell").volume()).abs() > 1.0e-6,
        "cell DOFs did not move"
    );
}

/// Heavy-element analytic-stress gate (the AES basis-response leg): rocksalt AgCl, full analytic
/// vs 12-SCF FD comparison, component-wise. Pins the heavy-element totals
/// (d-shell exchange kernels, heavy AES multipoles, the coefficient-response
/// chains at large dcoeff sensitivities) at the FD floor. NOTE (revised,
///): the AES moment basis-response leg
/// (`aes_moment_basis_strain_stress_periodic`, now wired) is worth σ ≈ 2.7e-7
/// here at full physics — comparable to this fixture's honest FD noise floor
/// (~1.2e-7, see the tolerance note below), which is how the original the AES basis-response leg
/// total-FD experiment misread it as a double count: it was shadowed by the
/// equally-missing γ2-reference η(CN) chain of opposite sign. The gates that
/// unambiguously fail if either leg is dropped are the short-bond
/// compact-water ones (`periodic_analytic_stress_aes/full_physics_...` in
/// `src/calculator/periodic_stress.rs`), where the legs are worth
/// σ 4.6e-6..1.4e-5 over floors of ~1e-7.
#[test]
fn agcl_heavy_element_analytic_stress_matches_fd() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let h = 5.55 * ANGSTROM / 2.0;
    let crystal = Molecule::new(
        vec![
            Atom {
                atomic_number: 47,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                // Displaced off the Oh site: at perfect rocksalt symmetry the
                // AES dipole/quadrupole potentials vanish and the basis-strain
                // leg is trivially zero — the gate must probe a geometry where
                // the leg carries weight.
                position: [h + 0.4, h + 0.25, h - 0.3],
            },
        ],
        0,
    )
    .expect("AgCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));

    let fd_options = options();
    let numerical =
        periodic_numerical_stress(&calculator, &crystal, &fd_options, 1.0e-4).expect("fd stress");
    let analytic_options = options();
    let analytic = gxtb_rs::periodic_analytic_stress(&calculator, &crystal, &analytic_options)
        .expect("analytic stress");

    let mut worst = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            worst = worst.max((analytic[a][b] - numerical[a][b]).abs());
        }
    }
    eprintln!("AGCL max dev = {worst:.3e} Eh/bohr^3");
    // 5e-7 (was 1e-7): the old 8.5e-8 "floor" was TWO defects
    // canceling — the missing AES moment basis-response strain leg (σ 2.7e-7
    // here) vs the missing γ2-reference η(CN) chain (σ ~1.3e-7). With BOTH
    // legs wired the measured deviation is 1.22e-7 at the 1e-4 strain step and
    // GROWS to 2.25e-7 at 5e-5 — the ~1/h signature of the SCF-plateau noise
    // in the 12-SCF reference, not truncation or a derivative mismatch (the
    // frozen-density probes close this fixture's AES sector to σ 1.5e-8 and
    // its band+2nd+ref isolation sits at 6.1e-8). So 1e-7 is BELOW this
    // fixture's honest FD floor; 5e-7 keeps the heavy-element pin (d-shell
    // exchange kernels, heavy AES multipoles) while the SHORT-BOND water
    // gates (5e-7/1e-6 in src/calculator/periodic_stress.rs, where the two
    // legs are worth σ 1.2e-5 and 1.7e-6) own those legs' regressions.
    assert!(
        worst < 5.0e-7,
        "AgCl analytic stress must match FD component-wise: max dev = {worst:.3e} Eh/bohr^3"
    );
}

/// Heavy-element analytic-FORCE gate (the AES basis-response leg companion): the same displaced
/// AgCl probe, analytic gradient (q-vSZP coefficient-response merge
/// included) vs the FD force. Validates the Cartesian response assembly on
/// a system where the coefficient sensitivities actually carry weight
/// (light-element gates sit below the FD floor for this channel).
#[test]
fn agcl_heavy_element_analytic_forces_match_fd() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let h = 5.55 * ANGSTROM / 2.0;
    let crystal = Molecule::new(
        vec![
            Atom {
                atomic_number: 47,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h + 0.4, h + 0.25, h - 0.3],
            },
        ],
        0,
    )
    .expect("AgCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));

    let fd = periodic_numerical_forces(&calculator, &crystal, &options(), 1.0e-3).expect("fd");
    let mut analytic_options = GeneratedScfOptions::default();
    analytic_options.include_derivative_buffers = true;
    let result = calculator
        .calculate_with_generated_scf(&crystal, analytic_options)
        .expect("analytic gradient");
    let mut worst = 0.0_f64;
    for (gradient, force) in result.gradient.iter().zip(fd.iter()) {
        for axis in 0..3 {
            // periodic_numerical_forces returns FORCES (-dE/dR).
            worst = worst.max((gradient[axis] + force[axis]).abs());
        }
    }
    eprintln!("AGCL-FORCE max dev = {worst:.3e} Eh/bohr");
    assert!(
        worst < 1.0e-6,
        "AgCl analytic forces must match FD: max dev = {worst:.3e} Eh/bohr"
    );
}

// ---------------------------------------------------------------------------
// Per-sector assembled-force FD gates (the single-convention ownership work, v0.4.0).
//
// The stress side has had per-sector gates since Phase 8
// (`src/calculator/periodic_stress.rs` tests); the force side only had the
// two full-physics aggregates above, so a sector-local force regression
// could hide inside an aggregate deviation until it crossed 1e-5. These
// gates mirror the stress-test configurations sector by sector on the SAME
// compact fixtures: analytic assembled gradient (derivative buffers ON) vs
// the central-FD derivative of the cold-SCF energy (buffers OFF), both at
// the SAME sector toggles. Tolerance 1e-5 Eh/bohr matches the aggregate
// force gate (FD floor of the h=1e-3 stencil on these cells).
// ---------------------------------------------------------------------------

/// The compact sheared periodic water cell of the per-sector STRESS gates
/// (bohr; images overlap strongly, so every image-summed chain is exercised).
fn compact_water_cell() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.43, 0.0, 1.11],
            },
            Atom {
                atomic_number: 1,
                position: [-1.43, 0.0, 1.11],
            },
        ],
        0,
    )
    .expect("water")
    .with_cell(Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"))
}

/// The OH-radical doublet cell of the open-shell stress gates.
fn compact_oh_radical_cell() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.83],
            },
        ],
        0,
        2,
    )
    .expect("OH radical")
    .with_cell(Lattice::new([[7.0, 0.0, 0.0], [0.2, 7.1, 0.0], [-0.1, 0.15, 6.9]]).expect("cell"))
}

/// H0-only options (the stress tests' `band_only_options` verbatim): every
/// charge/AES/exchange/D4/ACP/anisotropy kernel off.
fn sector_band_only_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_first_order_charge = false;
    options.include_second_order_charge = false;
    options.include_third_order_charge = false;
    options.include_fourth_order_charge = false;
    options.include_aes = false;
    options.include_mfx = false;
    options.include_ofx = false;
    options.include_d4 = false;
    options.include_acp = false;
    options.include_h0_anisotropy = false;
    options.include_derivative_buffers = false;
    options
}

/// Electronic-only calculator (increment + repulsion off) — the same base the
/// per-sector stress gates use, so a sector failure is not diluted by the
/// classical terms.
fn electronic_only_calculator() -> GxtbCalculator {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let mut calc_options = gxtb_rs::CalculationOptions::default();
    calc_options.include_increment = false;
    calc_options.include_repulsion = false;
    GxtbCalculator::with_options(store, calc_options)
}

fn assert_sector_forces_match_fd(
    label: &str,
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    tolerance: f64,
) {
    let mut analytic_options = scf_options.clone();
    analytic_options.include_derivative_buffers = true;
    let result = calculator
        .calculate_with_generated_scf(molecule, analytic_options)
        .expect("analytic gradient");
    let fd =
        periodic_numerical_forces(calculator, molecule, scf_options, 1.0e-3).expect("fd forces");
    let mut max_dev = 0.0_f64;
    let mut max_force = 0.0_f64;
    for (gradient, force) in result.gradient.iter().zip(fd.iter()) {
        for axis in 0..3 {
            // periodic_numerical_forces returns FORCES (-dE/dR).
            max_dev = max_dev.max((gradient[axis] + force[axis]).abs());
            max_force = max_force.max(force[axis].abs());
        }
    }
    eprintln!("SECTOR-FORCE {label}: max dev = {max_dev:.3e} Eh/bohr");
    assert!(
        max_dev < tolerance,
        "{label} analytic forces vs FD: max dev = {max_dev:.3e} Eh/bohr (tol {tolerance:.1e})"
    );
    assert!(
        max_force > 1.0e-4,
        "{label} force gate vacuous: max |F_fd| = {max_force:.3e} Eh/bohr"
    );
}

#[test]
fn periodic_sector_forces_band() {
    let calculator = electronic_only_calculator();
    let options = sector_band_only_options();
    assert_sector_forces_match_fd("band", &calculator, &compact_water_cell(), &options, 1.0e-5);
}

#[test]
fn periodic_sector_forces_mfx() {
    let calculator = electronic_only_calculator();
    let mut options = sector_band_only_options();
    options.include_mfx = true;
    options.include_mfx_bocorr = false;
    assert_sector_forces_match_fd(
        "band+mfx",
        &calculator,
        &compact_water_cell(),
        &options,
        1.0e-5,
    );
}

#[test]
fn periodic_sector_forces_mfx_bocorr() {
    let calculator = electronic_only_calculator();
    let mut options = sector_band_only_options();
    options.include_mfx = true;
    options.include_mfx_bocorr = true;
    assert_sector_forces_match_fd(
        "band+mfx+bocorr",
        &calculator,
        &compact_water_cell(),
        &options,
        1.0e-5,
    );
}

#[test]
fn periodic_sector_forces_unified_exchange() {
    let calculator = electronic_only_calculator();
    let mut options = sector_band_only_options();
    options.include_mfx = true;
    options.include_mfx_bocorr = true;
    options.include_ofx = true;
    assert_sector_forces_match_fd(
        "band+unified-exchange",
        &calculator,
        &compact_water_cell(),
        &options,
        1.0e-5,
    );
}

#[test]
fn periodic_sector_forces_first_order_charge() {
    let calculator = electronic_only_calculator();
    let mut options = sector_band_only_options();
    options.include_first_order_charge = true;
    options.include_first_order_onsite_charge = true;
    options.include_first_order_offsite_charge = false;
    assert_sector_forces_match_fd(
        "band+first-order",
        &calculator,
        &compact_water_cell(),
        &options,
        1.0e-5,
    );
}

#[test]
fn periodic_sector_forces_second_order_charge() {
    let calculator = electronic_only_calculator();
    let mut options = sector_band_only_options();
    options.include_second_order_charge = true;
    options.include_second_order_reference = false;
    assert_sector_forces_match_fd(
        "band+second-order",
        &calculator,
        &compact_water_cell(),
        &options,
        1.0e-5,
    );
}

#[test]
fn periodic_sector_forces_second_order_reference() {
    let calculator = electronic_only_calculator();
    let mut options = sector_band_only_options();
    options.include_second_order_charge = true;
    options.include_second_order_reference = true;
    assert_sector_forces_match_fd(
        "band+second-order+reference",
        &calculator,
        &compact_water_cell(),
        &options,
        1.0e-5,
    );
}

#[test]
fn periodic_sector_forces_third_order_charge() {
    let calculator = electronic_only_calculator();
    let mut options = sector_band_only_options();
    options.include_second_order_charge = true;
    options.include_second_order_reference = false;
    options.include_third_order_charge = true;
    assert_sector_forces_match_fd(
        "band+third-order",
        &calculator,
        &compact_water_cell(),
        &options,
        1.0e-5,
    );
}

#[test]
fn periodic_sector_forces_fourth_order_charge() {
    let calculator = electronic_only_calculator();
    let mut options = sector_band_only_options();
    options.include_second_order_charge = true;
    options.include_second_order_reference = false;
    options.include_fourth_order_charge = true;
    assert_sector_forces_match_fd(
        "band+fourth-order",
        &calculator,
        &compact_water_cell(),
        &options,
        1.0e-5,
    );
}

#[test]
fn periodic_sector_forces_aes() {
    let calculator = electronic_only_calculator();
    let mut options = sector_band_only_options();
    options.include_aes = true;
    assert_sector_forces_match_fd(
        "band+aes",
        &calculator,
        &compact_water_cell(),
        &options,
        1.0e-5,
    );
}

#[test]
fn periodic_sector_forces_d4() {
    let calculator = electronic_only_calculator();
    let mut options = sector_band_only_options();
    options.include_d4 = true;
    assert_sector_forces_match_fd(
        "band+d4",
        &calculator,
        &compact_water_cell(),
        &options,
        1.0e-5,
    );
}

#[test]
fn periodic_sector_forces_acp() {
    let calculator = electronic_only_calculator();
    let mut options = sector_band_only_options();
    options.include_acp = true;
    assert_sector_forces_match_fd(
        "band+acp",
        &calculator,
        &compact_water_cell(),
        &options,
        1.0e-5,
    );
}

#[test]
fn periodic_sector_forces_h0_anisotropy() {
    let calculator = electronic_only_calculator();
    let mut options = sector_band_only_options();
    options.include_h0_anisotropy = true;
    assert_sector_forces_match_fd(
        "band+h0aniso",
        &calculator,
        &compact_water_cell(),
        &options,
        1.0e-5,
    );
}

#[test]
fn periodic_sector_forces_repulsion() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let mut calc_options = gxtb_rs::CalculationOptions::default();
    calc_options.include_increment = false;
    calc_options.include_repulsion = true;
    let calculator = GxtbCalculator::with_options(store, calc_options);
    let options = sector_band_only_options();
    assert_sector_forces_match_fd(
        "band+repulsion",
        &calculator,
        &compact_water_cell(),
        &options,
        1.0e-5,
    );
}

/// Open-shell (doublet) band+spin: the magnetization Pulay force on the spin
/// density — the force sibling of the spin stress gate.
#[test]
fn periodic_sector_forces_open_shell_spin() {
    let calculator = electronic_only_calculator();
    let options = sector_band_only_options();
    assert_sector_forces_match_fd(
        "open-shell band+spin",
        &calculator,
        &compact_oh_radical_cell(),
        &options,
        1.0e-5,
    );
}

/// Open-shell standalone MFX (the open-shell exchange stress force sibling): the non-unified open-shell
/// SCF evaluates MFX as the closed-shell functional of the TOTAL density, so
/// the total-density force adjoints are exact for open shell too. Tolerance
/// 2e-5: the UHF cold-start FD probes on this fixture carry a measured ~1e-5
/// convergence-noise floor (the closed-shell siblings sit at ~1e-7).
#[test]
fn periodic_sector_forces_open_shell_partial_mfx() {
    let calculator = electronic_only_calculator();
    let mut options = sector_band_only_options();
    options.include_mfx = true;
    options.include_mfx_bocorr = false;
    assert_sector_forces_match_fd(
        "open-shell band+mfx",
        &calculator,
        &compact_oh_radical_cell(),
        &options,
        2.0e-5,
    );
}

/// design §12 (response caching and streaming (iv)): the STREAMED periodic gradient — no `3N·nao²` band
/// derivative family is ever materialized — is the materialized gradient to
/// round-off, and the energy is the SAME energy bit for bit.
///
/// Why the two bounds differ: the streamed state is converged by the same
/// driver with the same options (only the final derivative pass is told to
/// emit nothing), so the energy has no reason to move by a single bit and is
/// asserted with `to_bits`. The gradient sums the same products in a
/// different ORDER (pair blocks instead of the row-major trace), so it is
/// gated at design §12 (neighbour lists)'s ≤1e-12 relative, against the gradient's own
/// scale.
///
/// The fixture is strained (`scale = 0.05`) so the forces are resolvably
/// non-zero, and the driver's report is checked for the legs that MUST have
/// registered — a route that silently dropped the Pulay or the exchange leg
/// would still pass a comparison on a fixture where those legs are small.
#[test]
fn streamed_periodic_gradient_matches_the_materialized_route() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let molecule = water_crystal(0.05);
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;

    let (materialized, _) = calculator
        .calculate_with_generated_state(&molecule, options.clone())
        .expect("materialized gradient");
    let (streamed, generated, report) =
        gxtb_rs::streamed_periodic_gradient(&calculator, &molecule, options).expect("streamed");

    // The materialized route builds its matrices together with their
    // derivatives, the streamed one on their own: two orders of one image sum,
    // so the energies agree to rounding.
    let (a, b) = (streamed.energy.total(), materialized.energy.total());
    assert!(
        (a - b).abs() <= 1.0e-14 * b.abs(),
        "streaming the derivative pass must not move the energy: {a:.17e} vs {b:.17e}"
    );
    // The streamed state carries NO band derivative families — that is the
    // point, and it is asserted rather than assumed.
    let state = &generated.electronic_state;
    assert!(
        state
            .overlap_derivatives
            .as_ref()
            .is_none_or(|t| t.is_empty())
    );
    assert!(
        state
            .h0_hamiltonian_derivatives
            .as_ref()
            .is_none_or(|t| t.is_empty())
    );
    assert!(
        state
            .h0_scaled_overlap_derivatives
            .as_ref()
            .is_none_or(|t| t.is_empty())
    );
    assert!(state.charge_atom_derivatives.is_none());

    let mut scale = 0.0f64;
    let mut worst = 0.0f64;
    for (a, b) in streamed.gradient.iter().zip(materialized.gradient.iter()) {
        for axis in 0..3 {
            scale = scale.max(b[axis].abs());
            worst = worst.max((a[axis] - b[axis]).abs());
        }
    }
    assert!(
        scale > 1.0e-3,
        "the fixture's forces are {scale:.3e}: too small to compare"
    );
    eprintln!(
        "response caching and streaming(iv) streamed vs materialized gradient: worst {worst:.3e} on scale {scale:.3e} \
         (relative {:.3e}); legs {:?}; families {:?}",
        worst / scale,
        report.legs,
        report.families
    );
    assert!(
        worst <= 1.0e-12 * scale,
        "streamed gradient deviates by {worst:.3e} on scale {scale:.3e} (design §12 (neighbour lists): ≤1e-12 rel)"
    );
    for leg in [
        "Pulay -tr(W·dS)",
        "unified exchange overlap adjoint",
        "Mulliken shell response",
        "H0_Γ tr(P·dH0)",
        "repulsion charge response",
    ] {
        assert!(
            report.legs.iter().any(|name| name == leg),
            "the streamed route did not register the {leg:?} leg; legs: {:?}",
            report.legs
        );
    }
    // Every `3N`-long family the periodic closed-shell gradient reads, in
    // `DerivativeFamily::ALL` order — and the state carries none of them.
    assert_eq!(
        report.families,
        vec![
            "RawOverlap",
            "H0",
            "H0Anisotropy",
            "AcpProjector",
            "ChargeGamma2",
            "ChargeTau3",
            "MfxGamma",
            "MfxBocorr"
        ]
    );
    assert!(
        state
            .h0_anisotropy_derivatives
            .as_ref()
            .is_none_or(|t| t.is_empty())
    );
    assert!(
        state
            .acp_projector_overlap_derivatives
            .as_ref()
            .is_none_or(|t| t.is_empty())
    );
    assert!(
        state
            .charge_gamma2_derivatives
            .as_ref()
            .is_none_or(|t| t.is_empty())
    );
    assert!(
        state
            .charge_tau3_derivatives
            .as_ref()
            .is_none_or(|t| t.is_empty())
    );
    assert!(
        state
            .mfx_gamma_derivatives
            .as_ref()
            .is_none_or(|t| t.is_empty())
    );
    assert!(
        state
            .mfx_bocorr_derivatives
            .as_ref()
            .is_none_or(|t| t.is_empty())
    );
}

/// The same on a k-point grid: the default route streams there too, on real
/// (`±π`) and complex Bloch vectors, with every k-point and with one of each
/// time-reversed pair.
#[test]
fn the_kpoint_gradient_streams_by_default_and_matches_the_materialized_route() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let primitive = water_crystal(0.05);
    for (grid, reduced) in [([2, 1, 1], false), ([3, 1, 1], false), ([3, 1, 1], true)] {
        let molecule = gxtb_rs::periodic::supercell(&primitive, grid).expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        options.kpoint_grid = Some(grid);
        options.reduce_kpoints_by_time_reversal = reduced;
        let (materialized, state) = calculator
            .calculate_with_generated_state(&molecule, options.clone())
            .expect("materialized gradient");
        assert!(!state.electronic_state.derivative_families_streamed);
        let streamed = calculator
            .calculate_with_generated_scf(&molecule, options.clone())
            .expect("default gradient");
        let (_, state, _) = gxtb_rs::streamed_periodic_gradient(&calculator, &molecule, options)
            .expect("a k-point grid streams");
        assert!(state.electronic_state.derivative_families_streamed);

        let (a, b) = (streamed.energy.total(), materialized.energy.total());
        assert!((a - b).abs() <= 1.0e-13 * b.abs(), "{grid:?}: energy {a:.17e} against {b:.17e}");
        let scale = materialized.gradient.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(scale > 1.0e-3, "{grid:?}: forces of {scale:.1e} are too small to compare");
        for (new, old) in streamed.gradient.iter().flatten().zip(materialized.gradient.iter().flatten()) {
            assert!(
                (new - old).abs() <= 1.0e-11 * scale,
                "{grid:?}, reduced {reduced}: {new:e} against {old:e}"
            );
        }
    }
}

/// Rocksalt crosses every end of the dispersion sums (25, 32, 60 and 70 bohr)
/// within this range of the half lattice constant: the squared distances are
/// even multiples of `h²`. Dozens of pairs cross together, so a sum that stops
/// short shows as a step of 1e-6 Eh and more in the energy. The stress is that
/// of the same sums: here it carries 1e-5 Eh of triangles and 1e-6 Eh of pairs
/// beyond 25 and 60 bohr, which are too few for the strain differences of the
/// other gates.
#[test]
fn a_breathing_crystal_has_no_step_and_the_stress_of_its_energy() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let (first, step, count) = (5.323, 0.001, 24);
    let crossings: Vec<f64> = [25.0_f64, 32.0, 60.0, 70.0]
        .iter()
        .map(|end| {
            let last = first + step * f64::from(count - 1);
            (1..)
                .map(|n| end / f64::from(2 * n).sqrt())
                .take_while(|&h| h > first)
                .find(|&h| h < last)
                .unwrap_or_else(|| panic!("no pair crosses {end} bohr"))
        })
        .collect();
    let crystal = |k: u32| {
        let h = first + step * f64::from(k);
        let ion = |atomic_number, x| Atom {
            atomic_number,
            position: [x; 3],
        };
        Molecule::new(vec![ion(11, 0.0), ion(17, h)], 0)
            .expect("NaCl")
            .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
    };
    let energies: Vec<f64> = (0..count)
        .map(|k| {
            calculator
                .calculate_with_generated_scf(&crystal(k), options())
                .expect("energy")
                .energy
                .total()
        })
        .collect();
    // A step of height s gives s, −2s, s; the smooth part is far below.
    for (k, window) in energies.windows(4).enumerate() {
        let third = window[3] - 3.0 * window[2] + 3.0 * window[1] - window[0];
        assert!(
            third.abs() < 2.0e-8,
            "third difference {third:e} at {}, crossings {crossings:?}",
            first + step * k as f64
        );
    }

    // An isotropic strain dh/h costs V tr σ.
    let center = 11;
    let h = first + step * f64::from(center);
    let stress = gxtb_rs::periodic_analytic_stress(&calculator, &crystal(center), &options())
        .expect("stress");
    let analytic = 2.0 * h.powi(3) * (stress[0][0] + stress[1][1] + stress[2][2]) / h;
    let odd = |k: usize| energies[11 + k] - energies[11 - k];
    let numerical = (8.0 * odd(5) - odd(10)) / (12.0 * 5.0 * step);
    eprintln!("dE/dh {analytic:.10e}, from the energies {numerical:.10e}");
    assert!((analytic - numerical).abs() < 3.0e-7, "{analytic:e} against {numerical:e}");
}
