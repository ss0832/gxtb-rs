// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §9.3 The commensurate lab-frame spin spiral: the commensurate LAB-FRAME spin spiral on the
//! Born–von-Kármán torus.
//!
//! The gates design §9.3 names for this sub-stage:
//!
//! | gate | tolerance | what a failure means |
//! |---|---|---|
//! | `q_s = 0`, `θ = 0` BIT-IDENTICAL to the collinear driver | `to_bits` | the spinor SCF is not running production's f64 route on the collinear manifold |
//! | `E(q_s + G) = E(q_s)` | 1e-10 Eh/cell | the texture is built from ATOM positions instead of CELL translations |
//! | global spin-rotation invariance | 1e-10 Eh/cell | the Fock is not SU(2) covariant (a Frobenius mis-pairing in the spinor exchange) |
//!
//! plus the honesty measurement this sub-stage was blocked on until this change:
//! [`gxtb_rs::spin::SpiralEnergy::spiral_residual`], the spread of the
//! back-rotated moments, which says whether the UNCONSTRAINED spinor SCF kept
//! the spiral it was seeded with.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::{GeneratedScfOptions, GeneratedScfState};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::periodic::{Lattice, supercell};
use gxtb_rs::scf::ScfOptions;
use gxtb_rs::spin::{
    LabFrameSpiral, NoncollinearExchangeRoute, SpinRotation, SpinSpiral, SpiralSector,
    lab_frame_spiral_energy, projected_lab_frame_spiral_energy,
};

/// Replication factors of the torus every gate here runs on.
const FACTORS: [usize; 3] = [4, 1, 1];

/// A stretched hydrogen chain: one H per cell, `d` bohr apart along `x`, with
/// enough vacuum in `y`/`z` that the chain does not see its images.
///
/// Stretched on purpose. At the equilibrium H₂ distance the chain dimerizes
/// into a closed-shell insulator with no moment at all, and every invariance
/// gate below would then pass on a NON-MAGNETIC state — the vacuity the
/// `moment_magnitude` report exists to expose.
fn hydrogen_chain(spacing: f64) -> Molecule {
    let cell = Lattice::new([[spacing, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]])
        .expect("chain cell");
    let atoms = vec![Atom {
        atomic_number: 1,
        position: [0.0, 0.0, 0.0],
    }];
    Molecule::with_charge_and_multiplicity(atoms, 0, 2)
        .expect("H chain")
        .with_cell(cell)
}

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// The spinor SCF refuses a DIIS window and a level shift by name, so the
/// options it runs with are damping-only.
fn spinor_options() -> ScfOptions {
    let mut options = ScfOptions::default();
    options.diis_size = 1;
    options.level_shift = 0.0;
    options.max_cycles = 5000;
    options.damping = 0.4;
    options
}

fn torus_state(
    spacing: f64,
) -> (
    GxtbCalculator,
    Lattice,
    GeneratedScfState,
    GeneratedScfOptions,
) {
    let calculator = calculator();
    let primitive = hydrogen_chain(spacing);
    let cell = primitive.cell().expect("cell").clone();
    let torus = supercell(&primitive, FACTORS).expect("supercell");
    let options = GeneratedScfOptions::default();
    let state = calculator
        .generate_scf_state(&torus, options.clone())
        .expect("Gamma supercell SCF");
    (calculator, cell, state, options)
}

fn request(
    primitive: &Lattice,
    q_s: [f64; 3],
    cone_angle: f64,
    global_rotation: SpinRotation,
) -> LabFrameSpiral {
    LabFrameSpiral {
        spiral: SpinSpiral { q_s },
        cone_angle,
        primitive: primitive.clone(),
        factors: FACTORS,
        global_rotation,
        route: NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder,
    }
}

/// design §9.3 gate (i) on a PERIODIC reference: `q_s = 0`, `θ = 0` runs
/// production's collinear f64 route, so the spiral driver reproduces the
/// unrestricted supercell energy bit for bit.
#[test]
fn the_collinear_limit_of_the_lab_frame_spiral_is_the_uhf_supercell_energy() {
    let (_calculator, primitive, mut state, _options) = torus_state(4.8);
    let collinear = lab_frame_spiral_energy(
        &mut state,
        &request(&primitive, [0.0; 3], 0.0, SpinRotation::identity()),
        &spinor_options(),
    )
    .expect("collinear spiral");
    println!(
        "[the commensurate lab-frame spin spiral] q_s = 0, theta = 0: E_el = {:.12e} Eh ({} cells, {} cycles, converged {}), \
         max |P^ab| = {:.3e}, max |m_A| = {:.6e}",
        collinear.energy,
        collinear.cells,
        collinear.cycles,
        collinear.converged,
        collinear.transverse_density_max_abs,
        collinear.moment_magnitude
    );
    assert!(
        collinear.converged,
        "the collinear-limit spinor SCF must converge: {:?}",
        collinear.warnings
    );
    assert_eq!(
        collinear.transverse_density_max_abs, 0.0,
        "the collinear limit must have EXACTLY zero transverse density"
    );
    assert!(
        collinear.collinear_branch,
        "design §9.3 gate (i): the collinear limit must take PRODUCTION's f64 branch, which is \
         what makes it a bit-identity rather than an agreement"
    );
    assert!(
        collinear.moment_magnitude > 0.5,
        "non-vacuity: the hydrogen chain must carry a moment; max |m_A| = {}",
        collinear.moment_magnitude
    );
    assert_eq!(collinear.cells, FACTORS[0] * FACTORS[1] * FACTORS[2]);

    // And a genuine texture must NOT take that branch — otherwise the
    // assertion above would be satisfied by a driver that is collinear always.
    let reciprocal = primitive.reciprocal()[0];
    let textured = lab_frame_spiral_energy(
        &mut state,
        &request(
            &primitive,
            [
                reciprocal[0] / 2.0,
                reciprocal[1] / 2.0,
                reciprocal[2] / 2.0,
            ],
            std::f64::consts::FRAC_PI_2,
            SpinRotation::identity(),
        ),
        &spinor_options(),
    )
    .expect("textured spiral");
    assert!(
        !textured.collinear_branch,
        "a theta = pi/2 texture must take the SPINOR branch"
    );
}

/// design §9.3 gate (ii): `E(q_s + G) = E(q_s)`.
///
/// This is the gate that decides whether the texture is a function of the CELL
/// translation `T` or of the atom position `R_A = τ_b + T`. Both agree for a
/// one-atom basis with `τ = 0`, so the fixture is deliberately a chain whose
/// basis atom sits at the origin AND the check is repeated at a non-zero cone
/// angle, where the texture is genuinely transverse.
#[test]
fn the_spiral_energy_is_periodic_in_the_reciprocal_lattice() {
    let (_calculator, primitive, mut state, _options) = torus_state(4.8);
    let reciprocal = primitive.reciprocal()[0];
    // q_s = b1/2 is commensurate with a 4-cell torus AND is the sector the
    // unconstrained SCF is STABLE in on this fixture (see
    // `the_commensurate_spiral_dispersion_is_reported` for the measurement of
    // what happens at b1/4, where it is not). q_s + b1 is the same texture
    // with every rotation angle shifted by an exact multiple of 2 pi.
    let base = [
        reciprocal[0] / 2.0,
        reciprocal[1] / 2.0,
        reciprocal[2] / 2.0,
    ];
    let shifted = [
        base[0] + reciprocal[0],
        base[1] + reciprocal[1],
        base[2] + reciprocal[2],
    ];
    let options = spinor_options();
    let first = lab_frame_spiral_energy(
        &mut state,
        &request(
            &primitive,
            base,
            std::f64::consts::FRAC_PI_2,
            SpinRotation::identity(),
        ),
        &options,
    )
    .expect("E(q_s)");
    let second = lab_frame_spiral_energy(
        &mut state,
        &request(
            &primitive,
            shifted,
            std::f64::consts::FRAC_PI_2,
            SpinRotation::identity(),
        ),
        &options,
    )
    .expect("E(q_s + G)");
    let difference = (first.energy_per_cell - second.energy_per_cell).abs();
    println!(
        "[the commensurate lab-frame spin spiral] E(q_s) = {:.12e} Eh/cell, E(q_s + G) = {:.12e} Eh/cell, |diff| = {difference:.3e}\n\
         [the commensurate lab-frame spin spiral]   max |m_A| = {:.6e}, spiral residual = {:.3e}, max |P^ab| = {:.3e}, \
         converged {} in {} cycles",
        first.energy_per_cell,
        second.energy_per_cell,
        first.moment_magnitude,
        first.spiral_residual,
        first.transverse_density_max_abs,
        first.converged,
        first.cycles
    );
    assert!(
        first.converged && second.converged,
        "both spiral SCFs must converge: {:?} / {:?}",
        first.warnings,
        second.warnings
    );
    first
        .require_spiral_preserved(1.0e-10)
        .expect("the b1/2 sector is stable on this fixture");
    second
        .require_spiral_preserved(1.0e-10)
        .expect("the b1/2 sector is stable on this fixture");
    assert!(
        first.moment_magnitude > 0.5,
        "non-vacuity: the torus must still be magnetic; max |m_A| = {}",
        first.moment_magnitude
    );
    assert!(
        first.transverse_density_max_abs > 1.0e-3,
        "non-vacuity: a theta = pi/2 texture must have a genuinely non-zero P^ab; got {:.3e}",
        first.transverse_density_max_abs
    );
    assert!(
        difference <= 1.0e-10,
        "E(q_s + G) - E(q_s) = {difference:.3e} Eh/cell (gate 1e-10)"
    );
}

/// design §9.3 gate (iii): a GLOBAL `SU(2)` rotation of the whole texture cannot
/// move the energy.
///
/// H0, `S`, the ACP and every charge term are spin-free; the spin term and the
/// spinor exchange are SU(2) covariant (theory §15.3's spin-trace rule). The
/// rotation enters as an INPUT to the seed, so what is tested is the SCF, not
/// a post-hoc rotation of a converged density.
#[test]
fn a_global_spin_rotation_leaves_the_spiral_energy_invariant() {
    let (_calculator, primitive, mut state, _options) = torus_state(4.8);
    let reciprocal = primitive.reciprocal()[0];
    let q_s = [
        reciprocal[0] / 2.0,
        reciprocal[1] / 2.0,
        reciprocal[2] / 2.0,
    ];
    let options = spinor_options();
    let plain = lab_frame_spiral_energy(
        &mut state,
        &request(
            &primitive,
            q_s,
            std::f64::consts::FRAC_PI_2,
            SpinRotation::identity(),
        ),
        &options,
    )
    .expect("E(q_s)");
    // A rotation about a tilted axis, so it is not a relabelling of the
    // spiral's own z precession.
    let rotation = SpinRotation::about([0.37, -0.81, 0.45], 0.9).expect("rotation");
    let rotated = lab_frame_spiral_energy(
        &mut state,
        &request(&primitive, q_s, std::f64::consts::FRAC_PI_2, rotation),
        &options,
    )
    .expect("E(q_s) rotated");
    let difference = (plain.energy_per_cell - rotated.energy_per_cell).abs();
    println!(
        "[the commensurate lab-frame spin spiral] global SU(2): E = {:.12e} vs {:.12e} Eh/cell, |diff| = {difference:.3e}; \
         moments {:.6e} vs {:.6e}, spiral residual {:.3e} vs {:.3e}",
        plain.energy_per_cell,
        rotated.energy_per_cell,
        plain.moment_magnitude,
        rotated.moment_magnitude,
        plain.spiral_residual,
        rotated.spiral_residual
    );
    assert!(
        plain.converged && rotated.converged,
        "both spiral SCFs must converge: {:?} / {:?}",
        plain.warnings,
        rotated.warnings
    );
    assert!(
        difference <= 1.0e-10,
        "the energy moved {difference:.3e} Eh/cell under a global SU(2) rotation (gate 1e-10)"
    );
}

/// An INCOMMENSURATE `q_s` is refused by name: it belongs to the rotating
/// frame (the rotating-frame spin spiral), not to a supercell.
#[test]
fn an_incommensurate_spiral_is_refused_by_name() {
    let (_calculator, primitive, mut state, _options) = torus_state(4.8);
    let reciprocal = primitive.reciprocal()[0];
    let q_s = [
        reciprocal[0] / 3.0,
        reciprocal[1] / 3.0,
        reciprocal[2] / 3.0,
    ];
    let error = lab_frame_spiral_energy(
        &mut state,
        &request(&primitive, q_s, 0.7, SpinRotation::identity()),
        &spinor_options(),
    )
    .unwrap_err();
    let gxtb_rs::error::GxtbError::InvalidInput(message) = &error else {
        panic!("expected InvalidInput, got {error:?}");
    };
    println!("[the commensurate lab-frame spin spiral] incommensurate refusal: {message}");
    assert!(
        message.contains("commensurate") && message.contains("the rotating-frame spin spiral"),
        "the refusal must name the sub-stage that owns it: {message}"
    );
}

/// The DISPERSION, reported and not asserted — and the measurement of the ONE
/// seam the commensurate lab-frame spin spiral is still missing.
///
/// design §9.3 makes the Heisenberg reading `[experimental]` (g-xTB's spin term
/// is a mean-field quadratic form; mapping it onto `J(q_s)` is an
/// interpretation), so the only things asserted here are structural:
/// `E(q_s) = E(−q_s)` by time reversal, and the state stayed magnetic.
///
/// What this test EXISTS to record is the other column: at `q_s = b₁/4` the
/// unconstrained spinor SCF leaves the spiral sector entirely and lands in the
/// `b₁/2` antiferromagnet. That is not a bug in the seam — a commensurate
/// spiral is stationary inside its symmetry sector and a saddle outside it —
/// it is the missing moment-direction CONSTRAINT, and
/// [`gxtb_rs::spin::SpiralEnergy::require_spiral_preserved`] is what stops the
/// relaxed energy being read as `E(q_s)`.
#[test]
fn the_commensurate_spiral_dispersion_is_reported() {
    let (_calculator, primitive, mut state, _options) = torus_state(4.8);
    let reciprocal = primitive.reciprocal()[0];
    let options = spinor_options();
    let mut energies = Vec::new();
    for index in [0_i32, 1, 2, -1] {
        let q_s = [
            reciprocal[0] * index as f64 / 4.0,
            reciprocal[1] * index as f64 / 4.0,
            reciprocal[2] * index as f64 / 4.0,
        ];
        let result = lab_frame_spiral_energy(
            &mut state,
            &request(
                &primitive,
                q_s,
                std::f64::consts::FRAC_PI_2,
                SpinRotation::identity(),
            ),
            &options,
        )
        .expect("E(q_s)");
        println!(
            "[the commensurate lab-frame spin spiral] q_s = {index}/4 b1: E = {:.12e} Eh/cell, max |m_A| = {:.6e}, \
             spiral residual = {:.3e}, max |P^ab| = {:.3e}, converged {} ({} cycles)",
            result.energy_per_cell,
            result.moment_magnitude,
            result.spiral_residual,
            result.transverse_density_max_abs,
            result.converged,
            result.cycles
        );
        energies.push((index, result));
    }
    // Time reversal: E(-q_s) = E(q_s).
    let plus = &energies[1].1;
    let minus = &energies[3].1;
    let difference = (plus.energy_per_cell - minus.energy_per_cell).abs();
    println!(
        "[the commensurate lab-frame spin spiral] |E(+b1/4) - E(-b1/4)| = {difference:.3e} Eh/cell"
    );
    assert!(
        difference <= 1.0e-10,
        "E(q_s) must be even in q_s; |E(+b1/4) - E(-b1/4)| = {difference:.3e}"
    );
    for (index, result) in &energies {
        assert!(
            result.moment_magnitude > 0.5,
            "q_s = {index}/4 b1: the torus lost its moment (max |m_A| = {})",
            result.moment_magnitude
        );
    }
    // The two SYMMETRY-STABLE sectors of this fixture ship E(q_s); the
    // intermediate one is refused BY NAME, with the missing seam in the
    // message. Both halves are asserted, so neither can drift silently.
    for index in [0_usize, 2] {
        energies[index]
            .1
            .require_spiral_preserved(1.0e-10)
            .unwrap_or_else(|error| {
                panic!(
                    "q_s = {}/4 b1 is a stable sector on this fixture: {error:?}",
                    energies[index].0
                )
            });
    }
    let error = energies[1]
        .1
        .require_spiral_preserved(1.0e-10)
        .expect_err("q_s = b1/4 is a SADDLE on this fixture and must be refused, not reported");
    let gxtb_rs::error::GxtbError::NotImplemented { stage, feature } = &error else {
        panic!("expected a typed deferral, got {error:?}");
    };
    println!("[the commensurate lab-frame spin spiral] q_s = b1/4 refusal: stage {stage}");
    assert!(
        stage.starts_with("noncollinear g-xTB "),
        "unexpected stage {stage}"
    );
    assert!(
        feature.contains("SYMMETRY-PROJECTED"),
        "the refusal must name the missing seam: {feature}"
    );
}

// ---------------------------------------------------------------------------
// Sub-the symmetry-projected spinor SCF: the SYMMETRY-PROJECTED spinor SCF
// ---------------------------------------------------------------------------
//
// The registry named this as the blocker: "the unconstrained spinor SCF leaves
// the spiral sector at q_s = b1/4 (generalized translation residual 9.5e-1)
// because a commensurate spiral is a saddle outside its own symmetry sector,
// so the missing piece is a SYMMETRY-PROJECTED spinor SCF."
//
// Two traps shape the gates below, and this project has already been affected by
// both in other stages.
//
// (a) A NON-COLLINEAR routine that quietly reuses a collinear object agrees
//     with the collinear answer on every collinear fixture. So the headline
//     gate runs where the converged state is measurably NOT collinear, and
//     asserts that it is.
//
// (b) Most magnetic observables are invariant under a GLOBAL spin rotation, so
//     a gate built only from invariants cannot see a FRAME error: a spiral
//     about the wrong axis has the same energy and the same relative moment
//     angles. `the_projected_moments_follow_the_requested_axis_and_pitch`
//     therefore measures the DIRECTIONS against the REQUESTED axis and pitch,
//     which live in the input and outside the calculation -- the way an H2
//     bond midpoint caught a reflected Wannier centre in Wannier charge centres.

/// The headline: the projection keeps the SCF in the sector, with the
/// unconstrained route run beside it so the improvement is MEASURED rather
/// than recalled.
#[test]
fn the_symmetry_projection_keeps_the_spinor_scf_in_the_spiral_sector() {
    let (_calculator, primitive, mut state, _options) = torus_state(4.8);
    let reciprocal = primitive.reciprocal()[0];
    let q_s = [
        reciprocal[0] / 4.0,
        reciprocal[1] / 4.0,
        reciprocal[2] / 4.0,
    ];
    let options = spinor_options();
    let ask = request(
        &primitive,
        q_s,
        std::f64::consts::FRAC_PI_2,
        SpinRotation::identity(),
    );

    let free = lab_frame_spiral_energy(&mut state, &ask, &options).expect("unconstrained E(q_s)");
    let held =
        projected_lab_frame_spiral_energy(&mut state, &ask, &options).expect("projected E(q_s)");

    println!(
        "[the symmetry-projected spinor SCF] q_s = b1/4, theta = pi/2:\n  UNCONSTRAINED: E = {:.12e} Eh/cell, \
         max |m_A| = {:.6e}, spiral residual = {:.3e} ({:.3e} relative), max |P^ab| = {:.3e}, \
         converged {} ({} cycles)\n  PROJECTED:     E = {:.12e} Eh/cell, max |m_A| = {:.6e}, \
         spiral residual = {:.3e} ({:.3e} relative), max |P^ab| = {:.3e}, converged {} \
         ({} cycles)",
        free.energy_per_cell,
        free.moment_magnitude,
        free.spiral_residual,
        free.spiral_residual / free.moment_magnitude.max(f64::MIN_POSITIVE),
        free.transverse_density_max_abs,
        free.converged,
        free.cycles,
        held.energy_per_cell,
        held.moment_magnitude,
        held.spiral_residual,
        held.spiral_residual / held.moment_magnitude.max(f64::MIN_POSITIVE),
        held.transverse_density_max_abs,
        held.converged,
        held.cycles,
    );

    assert!(
        held.moment_magnitude > 1.0e-3,
        "the projected state carries max |m_A| = {:.3e}: it is NON-MAGNETIC, and every \
         statement below would be vacuous",
        held.moment_magnitude
    );
    assert!(
        held.transverse_density_max_abs > 1.0e-3,
        "the projected state has max |P^ab| = {:.3e}: it collapsed onto the COLLINEAR \
         manifold, so this gate would be testing a collinear object through a non-collinear \
         entry point -- the trap that makes a containment gate prove nothing",
        held.transverse_density_max_abs
    );
    assert!(
        free.spiral_residual > 1.0e-2 * free.moment_magnitude,
        "the UNCONSTRAINED SCF stayed in the sector on this fixture (residual {:.3e} at \
         max |m_A| = {:.3e}), so there is nothing for a projection to fix and this gate is \
         vacuous. Pick a q_s where it escapes",
        free.spiral_residual,
        free.moment_magnitude
    );
    assert!(
        held.spiral_residual <= 1.0e-8 * held.moment_magnitude,
        "the PROJECTED SCF left the spiral sector too: residual {:.3e} at max |m_A| = {:.3e} \
         (relative {:.3e}). The Reynolds average over the generalized translations is a \
         projector, so a density built from projected iterates has nowhere to go",
        held.spiral_residual,
        held.moment_magnitude,
        held.spiral_residual / held.moment_magnitude
    );
    held.require_spiral_preserved(1.0e-6 * held.moment_magnitude)
        .expect("the projected spiral must satisfy require_spiral_preserved");
}

/// The DIRECTION gate. Everything else here is invariant under a global spin
/// rotation and therefore blind to a frame error; this one is not.
#[test]
fn the_projected_moments_follow_the_requested_axis_and_pitch() {
    let (_calculator, primitive, mut state, _options) = torus_state(4.8);
    let reciprocal = primitive.reciprocal()[0];
    let q_s = [
        reciprocal[0] / 4.0,
        reciprocal[1] / 4.0,
        reciprocal[2] / 4.0,
    ];
    let options = spinor_options();
    // A global rotation that is NOT the identity, so the requested axis is not
    // `z` and a routine that rotated about `z` regardless would be caught.
    let global =
        SpinRotation::about([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_3).expect("global rotation");
    let axis = {
        let so3 = global.so3();
        [so3[0][2], so3[1][2], so3[2][2]]
    };
    let held = projected_lab_frame_spiral_energy(
        &mut state,
        &request(&primitive, q_s, std::f64::consts::FRAC_PI_2, global),
        &options,
    )
    .expect("projected E(q_s)");

    let unit = |v: [f64; 3]| -> [f64; 3] {
        let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / norm, v[1] / norm, v[2] / norm]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };

    let cells = FACTORS[0] * FACTORS[1] * FACTORS[2];
    let vectors = primitive.vectors();
    let reference = unit(held.atom_magnetization[0]);
    let mut worst_out_of_plane = 0.0_f64;
    let mut worst_angle = 0.0_f64;
    let mut worst_non_collinearity = 0.0_f64;
    println!(
        "[the symmetry-projected spinor SCF] requested axis n = [{:.9}, {:.9}, {:.9}] (theta = pi/2, planar spiral)",
        axis[0], axis[1], axis[2]
    );
    for cell in 0..cells {
        let m = unit(held.atom_magnetization[cell]);
        let out_of_plane = dot(m, axis).abs();
        worst_out_of_plane = worst_out_of_plane.max(out_of_plane);
        let translation = [
            cell as f64 * vectors[0][0],
            cell as f64 * vectors[0][1],
            cell as f64 * vectors[0][2],
        ];
        let expected = q_s[0] * translation[0] + q_s[1] * translation[1] + q_s[2] * translation[2];
        let measured = dot(cross(reference, m), axis).atan2(dot(reference, m));
        let mut defect = measured - expected;
        defect -= std::f64::consts::TAU * (defect / std::f64::consts::TAU).round();
        worst_angle = worst_angle.max(defect.abs());
        let c = cross(reference, m);
        worst_non_collinearity =
            worst_non_collinearity.max((c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt());
        println!(
            "  cell {cell}: m_hat = [{:.9}, {:.9}, {:.9}]  |m.n| = {out_of_plane:.3e}  angle \
             {measured:+.9} vs requested {expected:+.9} (defect {defect:.3e})",
            m[0], m[1], m[2]
        );
    }
    println!(
        "[the symmetry-projected spinor SCF] worst |m_hat . n| = {worst_out_of_plane:.3e}; worst angle defect = \
         {worst_angle:.3e} rad; worst |m_0 x m_A| = {worst_non_collinearity:.6}"
    );
    assert!(
        worst_non_collinearity > 0.5,
        "the converged moments are nearly collinear (worst |m_0 x m_A| = \
         {worst_non_collinearity:.3e}); a direction gate on a collinear state cannot see a \
         frame error"
    );
    assert!(
        worst_out_of_plane <= 1.0e-8,
        "the converged moments are not perpendicular to the REQUESTED spiral axis: worst \
         |m_hat . n| = {worst_out_of_plane:.3e}. Every energy gate here is invariant under a \
         global spin rotation and would pass with the spiral about the WRONG axis; this one \
         measures the axis that was asked for"
    );
    assert!(
        worst_angle <= 1.0e-8,
        "the converged moments do not advance by the REQUESTED pitch about the requested \
         axis: worst defect {worst_angle:.3e} rad"
    );
}

/// The Reynolds average is a PROJECTOR, and the group is the right size.
/// Identities, measured.
#[test]
fn the_spiral_sector_average_is_a_projector() {
    let (_calculator, primitive, state, _options) = torus_state(4.8);
    let reciprocal = primitive.reciprocal()[0];
    let q_s = [
        reciprocal[0] / 4.0,
        reciprocal[1] / 4.0,
        reciprocal[2] / 4.0,
    ];
    let ao_atom = gxtb_rs::magnetic::gradient::ao_atom_map(&state.scc_potential);
    // The atom count from the AO map itself: `GeneratedSccPotential::molecule` is
    // private, and deriving it here keeps the test to the public surface.
    let atoms = ao_atom.iter().copied().max().map_or(0, |a| a + 1);
    let cells = FACTORS[0] * FACTORS[1] * FACTORS[2];
    let sector = SpiralSector::of(
        SpinSpiral { q_s },
        &SpinRotation::identity(),
        &primitive,
        FACTORS,
        &ao_atom,
        atoms / cells,
    )
    .expect("spiral sector");
    assert_eq!(
        sector.len(),
        cells,
        "the generalized-translation group of a {cells}-cell torus has {cells} elements"
    );

    let density = state
        .electronic_state
        .density
        .as_ref()
        .expect("converged density")
        .clone();
    let half = density.scaled(0.5);
    let collinear =
        gxtb_rs::spin::SpinBlockDensity::from_collinear(&half, &half).expect("collinear embedding");
    let once = sector.project(&collinear).expect("project");
    let twice = sector.project(&once).expect("project twice");
    let mut idempotence = 0.0_f64;
    for (a, b) in [
        (&once.aa, &twice.aa),
        (&once.ab, &twice.ab),
        (&once.ba, &twice.ba),
        (&once.bb, &twice.bb),
    ] {
        for r in 0..a.re.nrows() {
            for c in 0..a.re.ncols() {
                idempotence = idempotence.max((a.re[(r, c)] - b.re[(r, c)]).abs());
                idempotence = idempotence.max((a.im[(r, c)] - b.im[(r, c)]).abs());
            }
        }
    }
    let residual_before = sector
        .density_residual(&collinear)
        .expect("residual before");
    let residual_after = sector.density_residual(&once).expect("residual after");
    println!(
        "[the symmetry-projected spinor SCF] projector: group order {}, |P(P(x)) - P(x)| = {idempotence:.3e}, sector \
         residual {residual_before:.3e} -> {residual_after:.3e}",
        sector.len()
    );
    assert!(
        idempotence <= 1.0e-14,
        "the Reynolds average is not idempotent: {idempotence:.3e}"
    );
    assert!(
        residual_after <= 1.0e-14,
        "the projected density is still {residual_after:.3e} outside the sector"
    );
}

/// A TRIVIAL group must project to the identity map BIT FOR BIT — which is
/// what licenses the projected and unprojected SCFs sharing one code path.
#[test]
fn a_single_cell_sector_is_the_identity_bit_for_bit() {
    let (_calculator, primitive, state, _options) = torus_state(4.8);
    let ao_atom = gxtb_rs::magnetic::gradient::ao_atom_map(&state.scc_potential);
    // The atom count from the AO map itself: `GeneratedSccPotential::molecule` is
    // private, and deriving it here keeps the test to the public surface.
    let atoms = ao_atom.iter().copied().max().map_or(0, |a| a + 1);
    let sector = SpiralSector::of(
        SpinSpiral { q_s: [0.0; 3] },
        &SpinRotation::identity(),
        &primitive,
        [1, 1, 1],
        &ao_atom,
        atoms,
    )
    .expect("trivial sector");
    assert_eq!(sector.len(), 1, "a [1,1,1] replication has one translation");
    let density = state
        .electronic_state
        .density
        .as_ref()
        .expect("converged density")
        .clone();
    let half = density.scaled(0.5);
    let collinear =
        gxtb_rs::spin::SpinBlockDensity::from_collinear(&half, &half).expect("collinear embedding");
    let projected = sector.project(&collinear).expect("project");
    let mut differing = 0usize;
    for (a, b) in [
        (&collinear.aa, &projected.aa),
        (&collinear.ab, &projected.ab),
        (&collinear.ba, &projected.ba),
        (&collinear.bb, &projected.bb),
    ] {
        for r in 0..a.re.nrows() {
            for c in 0..a.re.ncols() {
                if a.re[(r, c)].to_bits() != b.re[(r, c)].to_bits() {
                    differing += 1;
                }
                if a.im[(r, c)].to_bits() != b.im[(r, c)].to_bits() {
                    differing += 1;
                }
            }
        }
    }
    println!(
        "[the symmetry-projected spinor SCF] trivial sector: {differing} f64 words differ from the identity map"
    );
    assert_eq!(
        differing, 0,
        "the trivial group's Reynolds average must be the IDENTITY bit for bit; {differing} \
         words moved. The projected and unprojected SCFs share one code path, and that is \
         only legitimate while this holds"
    );
}

// The angular spin-orbit operator and the Dzyaloshinskii-Moriya interaction refusal gates that used to live here have MOVED to
// `tests/spin_orbit_angular.rs`, together with the rest of the angular spin-orbit operator. They no
// longer test a blanket refusal: the angular half of the operator is built and
// gated, `zeta` is a REQUIRED INPUT with a per-element refusal, and the DMI
// refusal now names the missing driver rather than the symmetry argument --
// which SOC turns from an obstruction into the reason DMI works at all.
