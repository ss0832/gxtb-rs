// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! periodic open-shell response: the PBC electric-field response on a COLLINEAR OPEN-SHELL
//! reference (`dfpt::field_unrestricted`, design §6 (the periodic electric-field response)).
//!
//! `dfpt::field` used to refuse an open shell by name — "the k stack would
//! need per-spin `KPair` blocks and the coupled per-spin kernel". This file is
//! the gate set for the two pieces that replaced that refusal.
//!
//! # The three gates, and what each one can catch
//!
//! 1. **Containment.** A CLOSED-SHELL cell converged on the UNRESTRICTED path
//!    (`force_unrestricted`, `α = β`) and run through the unrestricted field
//!    response must reproduce the restricted `ε∞` and `Z*`. This is NOT
//!    bit-identical and is not claimed to be: the two routes run different
//!    kernels (`cpscf_analytic_kernel_apply` vs
//!    `ucphf_analytic_kernel_apply`, whose exchange swap is an algebraic
//!    re-expansion with a different operation order) and therefore different
//!    Krylov trajectories. The tolerance is stated below and MEASURED.
//!    What it catches: a wrong `f_max`, a dropped spin channel, a mis-scaled
//!    metric density, the two channels swapped, a kernel image folded back on
//!    the wrong spin.
//!
//! 2. **An FD oracle for `Z*` on a genuinely open-shell cell.** The reference
//!    is a Richardson-extrapolated central difference of the OPEN-SHELL Berry
//!    polarization, `(4 D_{h/2} − D_h)/3`, with the Richardson ratio of the
//!    two raw differences ARBITRATED into `[3.5, 4.5]` before the comparison
//!    is allowed to mean anything. It shares nothing with the `d/dk` route
//!    but the SCF.
//!
//!    **Why the oracle is a displacement difference and not a field
//!    difference.** design §8.9 states that no finite-field (electric-enthalpy)
//!    SCF exists under PBC — that is a finite electric field under PBC and it is not built —
//!    and the SCF driver enforces it: `generate_qvszp_scf_state` REFUSES
//!    `electric_field` under a cell, because a uniform field couples through
//!    the position operator. So a finite-FIELD difference of the periodic
//!    polarization cannot be taken in this crate at all. The difference that
//!    CAN be taken is the one in the other slot of the same mixed second
//!    derivative: `Z* = ∂(V P)/∂u`, a finite DISPLACEMENT difference of the
//!    periodic polarization. That is design §6's own reference route
//!    (`berry::born_charge_column`), here on the open-shell polarization.
//!
//! 3. **The acoustic sum rule on `Z*`, measured, not imposed.** `Σ_κ Z*_κ = 0`
//!    is a consequence of translation invariance; the residual is reported
//!    and asserted, and nothing anywhere subtracts it off.
//!
//! A fourth gate covers `ε∞`, for which no periodic FD oracle exists (see
//! above): the BIG-BOX limit against the independently-gated MOLECULAR
//! open-shell polarizability of the same radical.

use gxtb_rs::dfpt::berry::{
    BerryPolarization, born_charge_column, unrestricted_berry_polarization,
};
use gxtb_rs::dfpt::dk_sternheimer::BlochImages;
use gxtb_rs::dfpt::field::{
    BornCharges, aes_field_channel, born_effective_charges, dielectric_response,
    primitive_ao_positions,
};
use gxtb_rs::dfpt::field_unrestricted::{
    unrestricted_born_effective_charges, unrestricted_dielectric_response,
};
use gxtb_rs::dfpt::ground_state::{BlochGroundState, ReferenceChannel};
use gxtb_rs::error::GxtbError;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::response::polarizability::static_polarizability;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const BOHR: f64 = 0.52917721067;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// H2 in a 3.2 Å cubic box (`tests/dfpt_report_surface.rs`'s fixture) — the
/// CLOSED-SHELL cell the containment gate forces onto the unrestricted path.
fn hydrogen_cell() -> Molecule {
    let atoms = vec![
        Atom {
            atomic_number: 1,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [0.0, 0.0, 0.90 / BOHR],
        },
    ];
    let a = 3.2 / BOHR;
    Molecule::new(atoms, 0)
        .expect("H2")
        .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cell"))
}

/// An H3 chain: a bound H2 plus a radical H, NEUTRAL and a doublet, so the
/// SCF runs unrestricted on its own (2 α, 1 β electrons per cell). Vacuum
/// along `y` and `z`, periodic along `x` — the open-shell analogue of the H4
/// chain `dfpt::field`'s own Berry gate uses.
fn hydrogen_trimer(displacement: [f64; 3], atom_index: usize) -> Molecule {
    let a = 8.7_f64;
    let vacuum = 16.0_f64;
    let mut atoms: Vec<Atom> = [0.0_f64, 1.45, 4.35]
        .iter()
        .map(|&x| Atom {
            atomic_number: 1,
            position: [x, 0.0, 0.0],
        })
        .collect();
    for axis in 0..3 {
        atoms[atom_index].position[axis] += displacement[axis];
    }
    Molecule::with_charge_and_multiplicity(atoms, 0, 2)
        .expect("H3 chain")
        .with_cell(
            Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
                .expect("orthorhombic"),
        )
}

/// The same radical as an ISOLATED molecule (no cell) — the molecular limit
/// the big-box gate compares against.
fn hydrogen_trimer_molecule() -> Molecule {
    let atoms: Vec<Atom> = [0.0_f64, 1.45, 4.35]
        .iter()
        .map(|&x| Atom {
            atomic_number: 1,
            position: [x, 0.0, 0.0],
        })
        .collect();
    Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("H3 molecule")
}

fn base_options(force_unrestricted: bool) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options.force_unrestricted = force_unrestricted;
    options
}

/// The same, with the SCF converged far past its production tolerances.
///
/// The production defaults are energy `1e-6`, density `2e-5`, residual
/// `1e-5`. Two SCFs that reach the same fixed point by DIFFERENT routes — a
/// restricted loop and a forced-unrestricted one — stop at points that differ
/// by about that much, and the response of a Hamiltonian built from those two
/// densities differs by the same relative amount. That is an input
/// difference, not a containment failure, so the containment gates converge
/// both SCFs tightly and MEASURE the residual density difference that is
/// left.
fn tight_options(force_unrestricted: bool) -> GeneratedScfOptions {
    let mut options = base_options(force_unrestricted);
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options.scf.max_cycles = options.scf.max_cycles.max(400);
    options.scc_charge_tolerance = 1.0e-10;
    options.scc_max_cycles = options.scc_max_cycles.max(200);
    options
}

/// `max |P_restricted − (P_α + P_β)|` — how far apart the two SCFs stopped.
fn density_difference(
    restricted: &gxtb_rs::integrals::GeneratedScfState,
    unrestricted: &gxtb_rs::integrals::GeneratedScfState,
) -> f64 {
    let p = restricted
        .electronic_state
        .density
        .as_ref()
        .expect("restricted density");
    let a = unrestricted
        .electronic_state
        .alpha_density
        .as_ref()
        .expect("alpha density");
    let b = unrestricted
        .electronic_state
        .beta_density
        .as_ref()
        .expect("beta density");
    let mut worst = 0.0f64;
    for row in 0..p.nrows() {
        for col in 0..p.ncols() {
            worst = worst.max((p[(row, col)] - a[(row, col)] - b[(row, col)]).abs());
        }
    }
    worst
}

/// Build the BvK supercell state a field response runs on.
fn supercell_state(
    primitive: &Molecule,
    replication: [usize; 3],
    force_unrestricted: bool,
) -> (
    Molecule,
    gxtb_rs::integrals::GeneratedScfState,
    GeneratedScfOptions,
) {
    supercell_state_with(primitive, replication, base_options(force_unrestricted))
}

/// [`supercell_state`] with an explicit option set.
fn supercell_state_with(
    primitive: &Molecule,
    replication: [usize; 3],
    options: GeneratedScfOptions,
) -> (
    Molecule,
    gxtb_rs::integrals::GeneratedScfState,
    GeneratedScfOptions,
) {
    let calc = calculator();
    let supercell =
        gxtb_rs::phonon::supercell::build_supercell(primitive, replication).expect("supercell");
    let state = calc
        .generate_scf_state(&supercell.molecule, options.clone())
        .expect("supercell SCF");
    (supercell.molecule, state, options)
}

/// The OPEN-SHELL Berry polarization of one geometry, and the primitive-cell
/// volume it is normalized by.
fn open_shell_polarization(
    primitive: &Molecule,
    replication: [usize; 3],
) -> (BerryPolarization, f64) {
    // TIGHT SCF: the oracle is a difference of two converged polarizations,
    // so the SCF's own stopping noise is the floor on the smallest usable
    // step.
    let (molecule, mut state, _) =
        supercell_state_with(primitive, replication, tight_options(false));
    let alpha_ground = BlochGroundState::from_supercell_state_for_spin(
        &state,
        &molecule,
        replication,
        ReferenceChannel::Alpha,
    )
    .expect("alpha ground state");
    let beta_ground = BlochGroundState::from_supercell_state_for_spin(
        &state,
        &molecule,
        replication,
        ReferenceChannel::Beta,
    )
    .expect("beta ground state");
    let ao_position =
        primitive_ao_positions(&state, &molecule, alpha_ground.nao_primitive).expect("AO centres");
    let alpha_images = BlochImages::of(&alpha_ground, &ao_position).expect("alpha images");
    let beta_images = BlochImages::of(&beta_ground, &ao_position).expect("beta images");
    let aes = aes_field_channel(&mut state, &molecule).expect("AES field channel");
    let cells: usize = replication.iter().product();
    let volume = molecule.cell().expect("cell").volume() / cells as f64;
    let polarization = unrestricted_berry_polarization(
        (&alpha_images, &alpha_ground),
        (&beta_images, &beta_ground),
        &state,
        &molecule,
        &ao_position,
        &aes,
    )
    .expect("open-shell Berry polarization");
    (polarization, volume)
}

/// One RAW central difference `D_h` of the open-shell polarization.
fn berry_column_raw(atom: usize, replication: [usize; 3], step: f64) -> [f64; 3] {
    let mut ends = Vec::new();
    let mut volume = 0.0;
    for sign in [-1.0f64, 1.0] {
        let (polarization, v) =
            open_shell_polarization(&hydrogen_trimer([sign * step, 0.0, 0.0], atom), replication);
        volume = v;
        ends.push(polarization);
    }
    let (column, determined) =
        born_charge_column(&ends[0], &ends[1], step, volume).expect("Berry Born column");
    assert!(
        determined[0],
        "P_x is not determined on this chain, so the FD oracle is vacuous"
    );
    column
}

/// The Born-charge column `Z*_{κ,·x}` by Richardson extrapolation of the open-
/// shell Berry difference, together with the ARBITRATION ratio.
///
/// The ratio is `|D_h − D_{h/2}| / |D_{h/2} − D_{h/4}|`, which is `4` for a
/// clean `O(h²)` central difference. Outside `[3.5, 4.5]` the comparison is
/// REJECTED — the reference is then not in its convergence regime and cannot
/// arbitrate anything.
fn berry_column_richardson(atom: usize, replication: [usize; 3], step: f64) -> ([f64; 3], f64) {
    let coarse = berry_column_raw(atom, replication, step);
    let middle = berry_column_raw(atom, replication, 0.5 * step);
    let fine = berry_column_raw(atom, replication, 0.25 * step);
    // The arbitration runs on the component the chain actually determines.
    let first = (coarse[0] - middle[0]).abs();
    let second = (middle[0] - fine[0]).abs();
    let ratio = if second > 0.0 {
        first / second
    } else {
        f64::INFINITY
    };
    let mut extrapolated = [0.0f64; 3];
    for axis in 0..3 {
        extrapolated[axis] = (4.0 * fine[axis] - middle[axis]) / 3.0;
    }
    eprintln!(
        "periodic open-shell response Z* ORACLE LADDER [h = {step:.4}, {:.4}, {:.4}]: D_x = {:.10}, {:.10}, {:.10}; \
         |D_h - D_h/2| {first:.3e}, |D_h/2 - D_h/4| {second:.3e}, ratio {ratio:.4}; \
         Richardson {:.10}",
        0.5 * step,
        0.25 * step,
        coarse[0],
        middle[0],
        fine[0],
        extrapolated[0],
    );
    (extrapolated, ratio)
}

/// `Z*` through the UNRESTRICTED `d/dk` route.
fn unrestricted_born(primitive: &Molecule, replication: [usize; 3]) -> BornCharges {
    let calc = calculator();
    let (molecule, mut state, options) = supercell_state(primitive, replication, false);
    unrestricted_born_effective_charges(
        &calc,
        &mut state,
        &molecule,
        replication,
        &options,
        &ResponseSolverConfig::default(),
        None,
    )
    .expect("unrestricted Born charges")
}

// ---------------------------------------------------------------------------
// Gate (a): containment
// ---------------------------------------------------------------------------

/// A closed-shell cell converged on the UNRESTRICTED path reproduces the
/// restricted `ε∞`.
///
/// The two routes are NOT the same code path (different kernel, therefore a
/// different Krylov trajectory), so this is a stated TOLERANCE and not
/// bit-identity. The number printed is the measured one.
#[test]
fn the_unrestricted_path_reproduces_the_restricted_dielectric_tensor() {
    let cell = hydrogen_cell();
    let replication = [1, 1, 1];
    let config = ResponseSolverConfig::default();

    let (molecule, mut restricted_state, restricted_options) =
        supercell_state(&cell, replication, false);
    let restricted = dielectric_response(
        &mut restricted_state,
        &molecule,
        replication,
        &restricted_options,
        &config,
        None,
    )
    .expect("restricted dielectric response");

    let (molecule_u, mut unrestricted_state, unrestricted_options) =
        supercell_state(&cell, replication, true);
    assert!(
        unrestricted_state.electronic_state.alpha_density.is_some(),
        "force_unrestricted did not produce a spin-resolved state"
    );
    let unrestricted = unrestricted_dielectric_response(
        &mut unrestricted_state,
        &molecule_u,
        replication,
        &unrestricted_options,
        &config,
        None,
    )
    .expect("unrestricted dielectric response");

    let mut worst_alpha = 0.0f64;
    let mut worst_epsilon = 0.0f64;
    let mut scale = 0.0f64;
    for a in 0..3 {
        for b in 0..3 {
            worst_alpha = worst_alpha
                .max((restricted.polarizability[a][b] - unrestricted.polarizability[a][b]).abs());
            worst_epsilon = worst_epsilon.max(
                (restricted.epsilon_infinity[a][b] - unrestricted.epsilon_infinity[a][b]).abs(),
            );
            scale = scale.max(restricted.polarizability[a][b].abs());
        }
    }
    eprintln!(
        "periodic open-shell response CONTAINMENT [H2, 3.2 A box, (1,1,1)]: restricted alpha^cell_zz {:.10}, \
         unrestricted {:.10}; worst |d alpha| {:.3e} (scale {:.3e}, relative {:.3e}), \
         worst |d eps| {:.3e}; |Omega - Omega^H| {:.3e} / {:.3e}; Im b(T) {:.3e} / {:.3e}",
        restricted.polarizability[2][2],
        unrestricted.polarizability[2][2],
        worst_alpha,
        scale,
        worst_alpha / scale.max(1.0e-30),
        worst_epsilon,
        restricted.operator_hermiticity,
        unrestricted.operator_hermiticity,
        restricted.real_space_imaginary,
        unrestricted.real_space_imaginary,
    );
    assert!(restricted.converged && unrestricted.converged);
    // NOT bit-identity: the unrestricted route runs the UCPHF kernel, whose
    // exchange swap is an algebraic re-expansion of the closed-shell one with
    // a different operation order, so the Krylov iterates differ in the last
    // bits and the solve stops at a slightly different point. The tolerance
    // is the solver's own convergence scale, not machine epsilon.
    assert!(
        worst_alpha / scale.max(1.0e-30) <= 1.0e-6,
        "the unrestricted route does not contain the restricted one: worst |dalpha| {worst_alpha:.3e} \
         on a scale of {scale:.3e}"
    );
}

/// A POLAR closed-shell chain: H4 with unequal spacings, so `Z*` is NOT zero
/// by symmetry and the containment gate on it has something to contain.
///
/// The homonuclear H2 box has `Z* = 0` exactly, which makes the `Z*`
/// containment gate on it vacuous in magnitude; this fixture is the
/// non-vacuity partner.
fn hydrogen_tetramer_chain() -> Molecule {
    let a = 8.7_f64;
    let vacuum = 16.0_f64;
    let atoms: Vec<Atom> = [0.0_f64, 1.45, 4.05, 5.6]
        .iter()
        .map(|&x| Atom {
            atomic_number: 1,
            position: [x, 0.0, 0.0],
        })
        .collect();
    Molecule::new(atoms, 0).expect("H4 chain").with_cell(
        Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
            .expect("orthorhombic"),
    )
}

/// The `Z*` containment statement on the POLAR fixture, where `Z*` is not
/// zero by symmetry.
#[test]
#[ignore = "expensive: 12 displacement solves through each of the two routes"]
fn the_unrestricted_path_reproduces_the_restricted_born_charges_on_a_polar_chain() {
    let cell = hydrogen_tetramer_chain();
    let replication = [1, 1, 1];
    let config = ResponseSolverConfig::default();
    let calc = calculator();

    let (molecule, mut restricted_state, restricted_options) =
        supercell_state_with(&cell, replication, tight_options(false));
    let restricted = born_effective_charges(
        &calc,
        &mut restricted_state,
        &molecule,
        replication,
        &restricted_options,
        &config,
        None,
    )
    .expect("restricted Born charges");

    let (molecule_u, mut unrestricted_state, unrestricted_options) =
        supercell_state_with(&cell, replication, tight_options(true));
    let input_difference = density_difference(&restricted_state, &unrestricted_state);
    let unrestricted = unrestricted_born_effective_charges(
        &calc,
        &mut unrestricted_state,
        &molecule_u,
        replication,
        &unrestricted_options,
        &config,
        None,
    )
    .expect("unrestricted Born charges");

    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for (r, u) in restricted.tensors.iter().zip(unrestricted.tensors.iter()) {
        for a in 0..3 {
            for b in 0..3 {
                worst = worst.max((r[a][b] - u[a][b]).abs());
                scale = scale.max(r[a][b].abs());
            }
        }
    }
    eprintln!(
        "periodic open-shell response CONTAINMENT Z* [H4 polar chain, (1,1,1), tight SCF]: restricted Z*_xx per atom \
         = [{:.6}, {:.6}, {:.6}, {:.6}]; worst |dZ*| {:.3e} on a scale of {:.3e} (relative \
         {:.3e}); the two SCFs' own input difference max|P - (Pa+Pb)| = {:.3e}; ASR \
         {:.3e} / {:.3e}",
        restricted.tensors[0][0][0],
        restricted.tensors[1][0][0],
        restricted.tensors[2][0][0],
        restricted.tensors[3][0][0],
        worst,
        scale,
        worst / scale.max(1.0e-30),
        input_difference,
        restricted.sum_rule_residual,
        unrestricted.sum_rule_residual,
    );
    assert!(
        scale > 1.0e-3,
        "the polar fixture must have a NON-ZERO Z* or the containment gate is vacuous \
         (scale {scale:.3e})"
    );
    // The two routes are fed by two SEPARATE SCFs, and whatever those two
    // disagree about at the density level propagates into `Z*`. The
    // containment claim is therefore bounded by the INPUT difference, which is
    // measured here rather than assumed away.
    assert!(
        worst <= 1.0e4 * input_difference.max(1.0e-14),
        "the unrestricted Z* differs from the restricted one by {worst:.3e}, far more than \
         the {input_difference:.3e} the two SCFs' own densities differ by: that is a \
         containment failure, not an input difference"
    );
    assert!(
        worst / scale.max(1.0e-30) <= 1.0e-6,
        "the unrestricted Z* does not contain the restricted one on the polar chain: worst \
         |dZ*| {worst:.3e} on a scale of {scale:.3e} (SCF input difference \
         {input_difference:.3e})"
    );
}

/// The same containment statement for `Z*`.
#[test]
fn the_unrestricted_path_reproduces_the_restricted_born_charges() {
    let cell = hydrogen_cell();
    let replication = [1, 1, 1];
    let config = ResponseSolverConfig::default();
    let calc = calculator();

    let (molecule, mut restricted_state, restricted_options) =
        supercell_state(&cell, replication, false);
    let restricted = born_effective_charges(
        &calc,
        &mut restricted_state,
        &molecule,
        replication,
        &restricted_options,
        &config,
        None,
    )
    .expect("restricted Born charges");

    let (molecule_u, mut unrestricted_state, unrestricted_options) =
        supercell_state(&cell, replication, true);
    let unrestricted = unrestricted_born_effective_charges(
        &calc,
        &mut unrestricted_state,
        &molecule_u,
        replication,
        &unrestricted_options,
        &config,
        None,
    )
    .expect("unrestricted Born charges");

    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for (r, u) in restricted.tensors.iter().zip(unrestricted.tensors.iter()) {
        for a in 0..3 {
            for b in 0..3 {
                worst = worst.max((r[a][b] - u[a][b]).abs());
                scale = scale.max(r[a][b].abs());
            }
        }
    }
    eprintln!(
        "periodic open-shell response CONTAINMENT Z* [H2, 3.2 A box, (1,1,1)]: restricted Z*_xx {:.10}, unrestricted \
         {:.10}; worst |dZ*| {:.3e} (scale {:.3e}); ASR {:.3e} / {:.3e}",
        restricted.tensors[0][0][0],
        unrestricted.tensors[0][0][0],
        worst,
        scale,
        restricted.sum_rule_residual,
        unrestricted.sum_rule_residual,
    );
    assert!(
        worst <= 1.0e-6,
        "the unrestricted Z* does not contain the restricted one: worst |dZ*| {worst:.3e}"
    );
}

// ---------------------------------------------------------------------------
// Gate (b): an FD oracle on a genuinely open-shell cell
// ---------------------------------------------------------------------------

/// A two-level Richardson extrapolation of the Berry difference in the
/// DISPLACEMENT step, at one string length.
fn berry_column_in_h(atom: usize, replication: [usize; 3], step: f64) -> [f64; 3] {
    let coarse = berry_column_raw(atom, replication, step);
    let fine = berry_column_raw(atom, replication, 0.5 * step);
    let mut out = [0.0f64; 3];
    for axis in 0..3 {
        out[axis] = (4.0 * fine[axis] - coarse[axis]) / 3.0;
    }
    out
}

/// Fit `v(N) = a + b/N² + c/N⁴` through three string lengths and return `a` —
/// the `N → ∞` limit of a Wilson loop whose leading error is `O(Δk²)`.
/// Cramer's rule on the 3×3; the same construction `dfpt::field`'s own
/// restricted Berry gate uses.
fn wilson_loop_limit(ns: [usize; 3], values: [f64; 3]) -> f64 {
    let rows: Vec<[f64; 3]> = ns
        .iter()
        .map(|&n| {
            let x = 1.0 / (n as f64 * n as f64);
            [1.0, x, x * x]
        })
        .collect();
    let det3 = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let matrix = [rows[0], rows[1], rows[2]];
    let mut replaced = matrix;
    for (row, &value) in replaced.iter_mut().zip(values.iter()) {
        row[0] = value;
    }
    det3(&replaced) / det3(&matrix)
}

/// `Z*` on the open-shell H3 chain against a Richardson-arbitrated central
/// difference of the OPEN-SHELL Berry polarization, EXTRAPOLATED in the
/// string length.
///
/// # Why the reference is extrapolated in `N` and not read off at one `N`
///
/// This is not a tolerance being loosened; it is the comparison being made
/// between the right two objects, and `dfpt::field`'s own RESTRICTED Berry
/// gate makes it the same way for the same measured reason. The `d/dk` route
/// is a trapezoidal sum of a smooth periodic integrand and converges
/// EXPONENTIALLY in the BvK length. The Wilson loop converges as `O(Δk²)`,
/// i.e. `O(1/N²)`. A direct comparison at any affordable `N` therefore
/// measures the REFERENCE's discretization rather than the derivative — and
/// that is exactly what the first cut of this gate measured: at `N = 3` the
/// two routes differed by **2.243e-3 e** with the step ladder perfectly
/// clean (Richardson ratio 4.2442, so `O(h²)` was confirmed), which is the
/// signature of a converged reference at the wrong `N`, not of a wrong
/// derivative.
///
/// The gate therefore does three things, each of which can fail on its own:
///
/// 1. the step ladder is arbitrated at ONE string length — the ratio
///    `|D_h − D_{h/2}| / |D_{h/2} − D_{h/4}|` must land in `[3.5, 4.5]`, or
///    the reference is not in its `O(h²)` regime and cannot arbitrate
///    anything;
/// 2. the `1/N²` scaling of the Wilson loop is asserted BEFORE its limit is
///    fitted, because extrapolating something that is not `1/N²` is
///    meaningless;
/// 3. the `d/dk` value's own DRIFT in `N` is asserted small, so the gate
///    cannot be satisfied by two routes drifting together.
///
/// # What this gate caught, and what the defect was
///
/// This comparison FAILED when it was first built, at **5.624e-3 e**, with
/// both arbitrations clean (step ratio `4.2442`, `1/N²` scaling `1.777`
/// against an expected `1.778`) and a `d/dk` drift of only `5.966e-4 e`. Two
/// routes each converging cleanly to DIFFERENT numbers is a disagreement, not
/// a discretization artefact, and it was tracked down rather than tolerated.
///
/// The localisation came from the containment gates: the response at
/// `α = β` is contained at `2.460e-18` relative (`ε∞`) and `7.084e-10` e
/// (polar `Z*`, itself bounded by the two SCFs' own `7.395e-11` density
/// difference), and the two-channel Berry assembly at `1.659e-15` on a scale
/// of `7.802e-3` e/bohr². So the defect had to VANISH at `α = β` — which
/// excluded the k stack, the metric and the Berry reference, and pointed at
/// whatever carries a spin ASYMMETRY.
///
/// It was the DISPLACEMENT leg, not the kernel. `unrestricted_born_effective_charges`
/// was consuming `dfpt::field::DisplacementColumns` — ONE `F_R` column set,
/// built from the TOTAL density by the CLOSED-SHELL assembly — and projecting
/// the same columns into both channels. The production per-spin Fock
///
/// ```text
///   F^s = h_core + G[P_tot] − K_uni[P_tot] + 2 K_direct[P_s]
///         + 2 (resp[P_α] + resp[P_β]) + spin^s(m)
/// ```
///
/// has a spin-dependent explicit `R` derivative through the per-spin direct
/// exchange at `P_s` and through the spin-polarization channel, whose
/// potential is linear in the shell magnetization `m = Tr_sh((P_α − P_β) S)`
/// and enters the two channels with OPPOSITE sign. Both vanish identically at
/// `P_α = P_β`, which is why every containment gate passed over the defect.
/// The fix is `dfpt::field_unrestricted::SpinDisplacementColumns`, built from
/// `hessian::fock_geometry::analytic_spin_fock_geometry_derivatives` — the
/// same production object the open-shell periodic Hessian and gradient
/// already use, not a second assembly.
///
/// Measured after the fix, on the same fixture and the same ladder:
/// `Z*_xx(d/dk, N = 5) = -0.29218047 e` against the UNCHANGED extrapolated
/// Berry limit `-0.29224444 e` — **6.397e-5 e**, an 88x improvement, below
/// design §6 gate (ii)'s `1e-4` and a tenth of what the RESTRICTED route
/// manages on the H4 chain through this same ladder (`6.895e-4 e`). The
/// reference did not move by one digit, which is the confirmation that it was
/// never the thing at fault. Every containment number above is bit-for-bit
/// what it was before the fix, which is the confirmation that the per-spin
/// columns reduce to the closed-shell ones at `α = β`.
///
/// The residue is string-length convergence, not disagreement: the `d/dk`
/// route's own drift `N = 4 -> 5` is `4.775e-4 e`, seven times the gap.
#[test]
#[ignore = "expensive: 3 string lengths x 2 displacement steps x 2 endpoints of open-shell \
            supercell SCF, plus 2 d/dk solves and a 3-level step ladder"]
fn the_unrestricted_born_charges_match_a_richardson_arbitrated_berry_difference() {
    let atom = 0usize;
    // (1) The step ladder, arbitrated at the cheapest string length.
    //
    // It starts at 0.16 bohr, not the 0.02 the restricted route's own Berry
    // gate uses. At 0.02 the two endpoints of the difference are separated by
    // less than the SCF's own convergence noise and the ladder measured a
    // Richardson ratio of 0.4545 — round-off dominated, so the reference
    // could not arbitrate anything. The same lesson design §8.2 records for the
    // finite-`B` oracle: the arbitration is taken where the signal is, not at
    // the smallest step available.
    let (_, step_ratio) = berry_column_richardson(atom, [3, 1, 1], 0.16);
    assert!(
        (3.5..=4.5).contains(&step_ratio),
        "the Berry finite difference is NOT in its O(h^2) regime (Richardson ratio \
         {step_ratio:.4} outside [3.5, 4.5]); the comparison is rejected rather than passed \
         loosely"
    );

    // (2) The Wilson loop at three string lengths, each already extrapolated
    // in the displacement step.
    let ns = [3usize, 4, 5];
    let mut berry = [0.0f64; 3];
    for (slot, &n) in ns.iter().enumerate() {
        berry[slot] = berry_column_in_h(atom, [n, 1, 1], 0.16)[0];
    }
    let limit = wilson_loop_limit(ns, berry);
    let scaling = (berry[0] - limit) / (berry[1] - limit);
    let expected_scaling = (ns[1] as f64 / ns[0] as f64).powi(2);
    eprintln!(
        "periodic open-shell response Z* ORACLE (Berry, N sweep) [H3 chain]: Z*_xx = {:.8} / {:.8} / {:.8} e at \
         N = {ns:?}, fitted N -> infinity limit {limit:.8} e; deviation ratio N{}->N{} = \
         {scaling:.3} (1/N^2 would be {expected_scaling:.3})",
        berry[0], berry[1], berry[2], ns[0], ns[1]
    );
    assert!(
        (0.6 * expected_scaling..=1.6 * expected_scaling).contains(&scaling),
        "the open-shell Berry route's deviations do not scale as 1/N^2 (ratio \
         {scaling:.3}, expected about {expected_scaling:.3}): the extrapolation would be \
         meaningless"
    );

    // (3) The d/dk route at two string lengths — its own drift is the check
    // that the two routes are not converging together.
    let mut analytic = Vec::new();
    for &n in &[4usize, 5] {
        let charges = unrestricted_born(&hydrogen_trimer([0.0; 3], atom), [n, 1, 1]);
        assert!(
            charges.converged,
            "a displacement solve did not converge: {:?}",
            charges.warnings
        );
        analytic.push(charges);
    }
    let drift = (analytic[1].tensors[atom][0][0] - analytic[0].tensors[atom][0][0]).abs();
    let value = analytic[1].tensors[atom][0][0];
    let difference = (value - limit).abs();
    eprintln!(
        "periodic open-shell response Z* ORACLE [H3 chain]: Z*_xx(d/dk, N=5) = {value:.8} e (N=4: {:.8}, drift \
         {drift:.3e}) vs the extrapolated open-shell Berry limit {limit:.8} e; \
         |difference| {difference:.3e} e; ASR {:.3e}",
        analytic[0].tensors[atom][0][0], analytic[1].sum_rule_residual,
    );
    assert!(
        drift <= 5.0e-3,
        "the unrestricted d/dk Born charge is not converged in the string length: drift \
         {drift:.3e} e"
    );
    assert!(
        difference <= 1.0e-4,
        "the unrestricted d/dk Born charge misses the extrapolated open-shell Berry \
         reference by {difference:.3e} e. The bar is design §6 gate (ii)'s 1e-4 and it is \
         MET (measured 6.397e-5 e), so it is not relaxed to the 6.895e-4 e the RESTRICTED \
         route manages on the H4 chain through this same ladder. A regression here means \
         the per-spin F_R columns (SpinDisplacementColumns) have stopped being per-spin: \
         the closed-shell column set missed this by 5.624e-3 e"
    );
}

/// The RESTRICTED Berry polarization of a closed-shell cell, and the same
/// cell's polarization through the UNRESTRICTED (two-channel) assembly.
fn polarization_both_routes(
    primitive: &Molecule,
    replication: [usize; 3],
) -> (BerryPolarization, BerryPolarization) {
    use gxtb_rs::dfpt::berry::berry_polarization;

    let (molecule, mut state, _) =
        supercell_state_with(primitive, replication, tight_options(false));
    let ground = BlochGroundState::from_supercell_state(&state, &molecule, replication)
        .expect("restricted ground state");
    let ao_position =
        primitive_ao_positions(&state, &molecule, ground.nao_primitive).expect("AO centres");
    let images = BlochImages::of(&ground, &ao_position).expect("images");
    let aes = aes_field_channel(&mut state, &molecule).expect("AES field channel");
    let restricted = berry_polarization(&images, &ground, &state, &molecule, &ao_position, &aes)
        .expect("restricted Berry polarization");

    let (molecule_u, mut state_u, _) =
        supercell_state_with(primitive, replication, tight_options(true));
    let alpha = BlochGroundState::from_supercell_state_for_spin(
        &state_u,
        &molecule_u,
        replication,
        ReferenceChannel::Alpha,
    )
    .expect("alpha ground state");
    let beta = BlochGroundState::from_supercell_state_for_spin(
        &state_u,
        &molecule_u,
        replication,
        ReferenceChannel::Beta,
    )
    .expect("beta ground state");
    let ao_position_u =
        primitive_ao_positions(&state_u, &molecule_u, alpha.nao_primitive).expect("AO centres");
    let alpha_images = BlochImages::of(&alpha, &ao_position_u).expect("alpha images");
    let beta_images = BlochImages::of(&beta, &ao_position_u).expect("beta images");
    let aes_u = aes_field_channel(&mut state_u, &molecule_u).expect("AES field channel");
    let unrestricted = unrestricted_berry_polarization(
        (&alpha_images, &alpha),
        (&beta_images, &beta),
        &state_u,
        &molecule_u,
        &ao_position_u,
        &aes_u,
    )
    .expect("unrestricted Berry polarization");
    (restricted, unrestricted)
}

/// CONTAINMENT for the OPEN-SHELL Berry assembly itself.
///
/// This is the gate that separates "the two-channel Wilson loop is wrong"
/// from "the two-channel RESPONSE is wrong" when the `Z*` oracle disagrees: a
/// closed-shell cell converged on the unrestricted path has `alpha = beta`,
/// so its TWO Wilson loops at `f = 1` must add up to the one restricted loop
/// at `f = 2`, term by term.
#[test]
#[ignore = "expensive: two [3,1,1] supercell SCFs at tight tolerances"]
fn the_unrestricted_berry_polarization_contains_the_restricted_one() {
    let replication = [3, 1, 1];
    let (restricted, unrestricted) =
        polarization_both_routes(&hydrogen_tetramer_chain(), replication);
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for (name, a, b) in [
        (
            "electronic  ",
            restricted.electronic,
            unrestricted.electronic,
        ),
        ("ionic       ", restricted.ionic, unrestricted.ionic),
        (
            "atomic_dip. ",
            restricted.atomic_dipole,
            unrestricted.atomic_dipole,
        ),
        ("TOTAL       ", restricted.total, unrestricted.total),
    ] {
        for axis in 0..3 {
            worst = worst.max((a[axis] - b[axis]).abs());
            scale = scale.max(a[axis].abs());
        }
        eprintln!(
            "periodic open-shell response BERRY CONTAINMENT [H4 polar chain, (3,1,1)] {name}: restricted \
             [{:.10}, {:.10}, {:.10}] vs unrestricted [{:.10}, {:.10}, {:.10}]",
            a[0], a[1], a[2], b[0], b[1], b[2]
        );
    }
    eprintln!(
        "periodic open-shell response BERRY CONTAINMENT: worst |dP| {worst:.3e} on a scale of {scale:.3e} e/bohr^2; \
         restricted phase {:?}, unrestricted (alpha) phase {:?}",
        restricted.phase, unrestricted.phase
    );
    assert!(
        scale > 1.0e-4,
        "the fixture's polarization is numerically zero ({scale:.3e}), so the containment \
         gate is vacuous"
    );
    assert!(
        worst <= 1.0e-6 * scale.max(1.0),
        "the two-channel Berry assembly does not contain the restricted one: worst |dP| \
         {worst:.3e} on a scale of {scale:.3e}. Each channel carries f = 1 and the two must \
         add up to the restricted f = 2"
    );
}

/// The RESTRICTED `d/dk` vs RESTRICTED Berry comparison on the CLOSED-SHELL
/// H4 chain, run exactly like the open-shell one above.
///
/// # Why this exists: it is the "bug or fixture" discriminator
///
/// The open-shell gate above measured a `5.624e-3 e` gap between the two
/// routes with BOTH ladders clean (step ratio 4.2442, `1/N²` scaling 1.777
/// against an expected 1.778). Two routes that each converge cleanly to
/// different numbers is not a discretization story, so the question is
/// whether the two-channel code is wrong or whether an H-only chain in this
/// minimal basis is a fixture on which the two routes disagree at that scale
/// anyway. `dfpt::field`'s own restricted gate reaches `≤1e-4` — but on a
/// LiH chain, a different system. This runs the SAME ladder, the SAME
/// tolerances and the SAME chain geometry through the RESTRICTED route, where
/// no code of this change is involved at all.
///
/// It asserts nothing about agreement. It MEASURES, and the number it prints
/// is what the open-shell gate has to be read against.
#[test]
#[ignore = "diagnostic: 12 restricted supercell SCFs plus 2 d/dk Born solves"]
fn the_restricted_route_on_the_same_chain_family_measures_the_fixtures_own_gap() {
    use gxtb_rs::dfpt::berry::berry_polarization;

    let atom = 0usize;
    // The restricted Berry polarization of one displaced H4 geometry.
    let polarization_of = |primitive: &Molecule, replication: [usize; 3]| {
        let (molecule, mut state, _) =
            supercell_state_with(primitive, replication, tight_options(false));
        let ground = BlochGroundState::from_supercell_state(&state, &molecule, replication)
            .expect("ground state");
        let ao_position =
            primitive_ao_positions(&state, &molecule, ground.nao_primitive).expect("AO centres");
        let images = BlochImages::of(&ground, &ao_position).expect("images");
        let aes = aes_field_channel(&mut state, &molecule).expect("AES field channel");
        let cells: usize = replication.iter().product();
        let volume = molecule.cell().expect("cell").volume() / cells as f64;
        let polarization =
            berry_polarization(&images, &ground, &state, &molecule, &ao_position, &aes)
                .expect("Berry polarization");
        (polarization, volume)
    };
    let displaced = |delta: f64| -> Molecule {
        let a = 8.7_f64;
        let vacuum = 16.0_f64;
        let mut atoms: Vec<Atom> = [0.0_f64, 1.45, 4.05, 5.6]
            .iter()
            .map(|&x| Atom {
                atomic_number: 1,
                position: [x, 0.0, 0.0],
            })
            .collect();
        atoms[atom].position[0] += delta;
        Molecule::new(atoms, 0).expect("H4 chain").with_cell(
            Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
                .expect("orthorhombic"),
        )
    };
    let column_raw = |replication: [usize; 3], step: f64| -> f64 {
        let (minus, volume) = polarization_of(&displaced(-step), replication);
        let (plus, _) = polarization_of(&displaced(step), replication);
        let (column, determined) =
            born_charge_column(&minus, &plus, step, volume).expect("Berry Born column");
        assert!(determined[0], "P_x is not determined on this chain");
        column[0]
    };
    let column_in_h = |replication: [usize; 3], step: f64| -> f64 {
        let coarse = column_raw(replication, step);
        let fine = column_raw(replication, 0.5 * step);
        (4.0 * fine - coarse) / 3.0
    };

    let ns = [3usize, 4, 5];
    let mut berry = [0.0f64; 3];
    for (slot, &n) in ns.iter().enumerate() {
        berry[slot] = column_in_h([n, 1, 1], 0.16);
    }
    let limit = wilson_loop_limit(ns, berry);
    let scaling = (berry[0] - limit) / (berry[1] - limit);
    let expected_scaling = (ns[1] as f64 / ns[0] as f64).powi(2);

    let calc = calculator();
    let mut analytic = Vec::new();
    for &n in &[4usize, 5] {
        let (molecule, mut state, options) =
            supercell_state_with(&displaced(0.0), [n, 1, 1], tight_options(false));
        let charges = born_effective_charges(
            &calc,
            &mut state,
            &molecule,
            [n, 1, 1],
            &options,
            &ResponseSolverConfig::default(),
            None,
        )
        .expect("restricted Born charges");
        analytic.push(charges);
    }
    let drift = (analytic[1].tensors[atom][0][0] - analytic[0].tensors[atom][0][0]).abs();
    let value = analytic[1].tensors[atom][0][0];
    eprintln!(
        "periodic open-shell response DISCRIMINATOR (RESTRICTED route, H4 chain, SAME ladder): Berry Z*_xx = \
         {:.8} / {:.8} / {:.8} e at N = {ns:?}, N -> infinity limit {limit:.8} e, \
         1/N^2 scaling {scaling:.3} (expected {expected_scaling:.3}); d/dk Z*_xx(N=5) = \
         {value:.8} e (N=4 {:.8}, drift {drift:.3e}); |difference| {:.3e} e; ASR {:.3e}",
        berry[0],
        berry[1],
        berry[2],
        analytic[0].tensors[atom][0][0],
        (value - limit).abs(),
        analytic[1].sum_rule_residual,
    );
    // No agreement assertion: this test's product is the NUMBER, read against
    // the open-shell gate's. What IS asserted is that the measurement is
    // meaningful — the reference must be in its `1/N^2` regime, or the two
    // numbers are not comparable at all.
    assert!(
        (0.6 * expected_scaling..=1.6 * expected_scaling).contains(&scaling),
        "the RESTRICTED Berry route's deviations do not scale as 1/N^2 on this chain \
         (ratio {scaling:.3}): the discriminator cannot discriminate"
    );
}

/// The acoustic sum rule on the open-shell `Z*`, MEASURED.
#[test]
#[ignore = "expensive: a [3,1,1] UHF supercell SCF plus 9 displacement response solves"]
fn the_unrestricted_born_charge_acoustic_sum_rule_is_measured() {
    let replication = [3, 1, 1];
    let charges = unrestricted_born(&hydrogen_trimer([0.0; 3], 0), replication);
    let mut sums = [[0.0f64; 3]; 3];
    for tensor in charges.tensors.iter() {
        for a in 0..3 {
            for b in 0..3 {
                sums[a][b] += tensor[a][b];
            }
        }
    }
    eprintln!(
        "periodic open-shell response Z* ASR [H3 chain, (3,1,1)]: Sum_kappa Z*_xx = {:.3e}, Sum Z*_yy = {:.3e}, \
         Sum Z*_zz = {:.3e}; reported residual {:.3e}; Z*_xx per atom = [{:.6}, {:.6}, {:.6}]",
        sums[0][0],
        sums[1][1],
        sums[2][2],
        charges.sum_rule_residual,
        charges.tensors[0][0][0],
        charges.tensors[1][0][0],
        charges.tensors[2][0][0],
    );
    // Nothing anywhere subtracts the residual off; this asserts the value the
    // assembly produced.
    assert!(
        charges.sum_rule_residual <= 5.0e-3,
        "the acoustic sum rule on the open-shell Z* is violated by {:.3e}",
        charges.sum_rule_residual
    );
}

/// `ε∞` on the open-shell chain: the big-box limit against the MOLECULAR
/// open-shell polarizability.
///
/// There is no periodic finite-FIELD oracle (see the module docs), so this is
/// the non-vacuity gate for the scalar of the open-shell field operator —
/// exactly the role `the_big_box_limit_reproduces_the_molecular_polarizability`
/// plays for the restricted route.
#[test]
#[ignore = "expensive: a large-box UHF SCF plus three field solves"]
fn the_open_shell_big_box_limit_reproduces_the_molecular_polarizability() {
    let calc = calculator();
    let molecular = static_polarizability(
        &calc,
        &hydrogen_trimer_molecule(),
        &GeneratedScfOptions::default(),
    )
    .expect("molecular open-shell polarizability");

    let a = 30.0_f64;
    let big_box =
        Molecule::with_charge_and_multiplicity(hydrogen_trimer_molecule().atoms().to_vec(), 0, 2)
            .expect("H3")
            .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cubic"));
    let replication = [1, 1, 1];
    let (molecule, mut state, options) = supercell_state(&big_box, replication, false);
    let periodic = unrestricted_dielectric_response(
        &mut state,
        &molecule,
        replication,
        &options,
        &ResponseSolverConfig::default(),
        None,
    )
    .expect("open-shell periodic dielectric response");

    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for a in 0..3 {
        for b in 0..3 {
            worst = worst.max((periodic.polarizability[a][b] - molecular.tensor[a][b]).abs());
            scale = scale.max(molecular.tensor[a][b].abs());
        }
    }
    eprintln!(
        "periodic open-shell response BIG BOX [H3 radical, 30 bohr cube]: molecular alpha_xx {:.6}, periodic \
         alpha^cell_xx {:.6}; worst |d alpha| {:.3e} on a scale of {:.3e} (relative {:.3e}); \
         eps_inf_xx {:.6}",
        molecular.tensor[0][0],
        periodic.polarizability[0][0],
        worst,
        scale,
        worst / scale.max(1.0e-30),
        periodic.epsilon_infinity[0][0],
    );
    assert!(
        worst / scale.max(1.0e-30) <= 5.0e-2,
        "the open-shell big-box polarizability misses the molecular one by {:.3e} relative",
        worst / scale.max(1.0e-30)
    );
}

// ---------------------------------------------------------------------------
// The refusals, by name
// ---------------------------------------------------------------------------

/// A CLOSED-SHELL state handed to the unrestricted entry is refused by name
/// rather than silently treated as `α = β`.
#[test]
fn a_closed_shell_state_is_refused_by_the_unrestricted_entry() {
    let replication = [1, 1, 1];
    let (molecule, mut state, options) = supercell_state(&hydrogen_cell(), replication, false);
    let error = unrestricted_dielectric_response(
        &mut state,
        &molecule,
        replication,
        &options,
        &ResponseSolverConfig::default(),
        None,
    )
    .expect_err("a closed-shell state must be refused here");
    let message = error.to_string();
    assert!(
        message.contains("open-shell") && message.contains("force_unrestricted"),
        "the refusal must name what is missing and how to get it: {message}"
    );
}

/// A SMEARED open-shell state is a typed open-shell metallic DFPT deferral, not a silently
/// aufbau-filled run.
#[test]
fn a_smeared_open_shell_state_is_refused_as_open_shell_metallic_dfpt() {
    let replication = [1, 1, 1];
    let (molecule, mut state, mut options) =
        supercell_state(&hydrogen_trimer([0.0; 3], 0), replication, false);
    options.scf.electronic_kt = Some(5.0e-3);
    let error = unrestricted_dielectric_response(
        &mut state,
        &molecule,
        replication,
        &options,
        &ResponseSolverConfig::default(),
        None,
    )
    .expect_err("a smeared state must be refused");
    match error {
        GxtbError::NotImplemented { stage, feature } => {
            assert!(
                stage.starts_with("open-shell metallic DFPT"),
                "the deferral must name its stage: {stage}"
            );
            assert!(
                feature.contains("chemical potential"),
                "the deferral must say WHY it is not per-channel: {feature}"
            );
        }
        other => panic!("expected a typed deferral, got {other}"),
    }
}
