// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The periodic frozen-kernel Jet gates: the frozen-kernel Jet on a closed-shell Γ cell, mirroring the
//! molecular gates of the parent module on two compact cells — a distorted
//! rock-salt NaCl (Cl off its inversion centre, so no constant is zero by
//! symmetry) and the triclinic water crystal of
//! `hessian::periodic::coverage_probe`.
//!
//! (a) the `s¹` slot at the base geometry is the production periodic
//!     `cpscf_analytic_kernel_apply`;
//! (b) the `[1,0]` frozen slot is the periodic analytic `F_R` column, channel
//!     group by channel group, the AES pair included since the periodic AES F_R ledger item closed
//!     (the periodic AES F_R gate G4: Jet vs production ≤ 1e-10 × scale); the retired the periodic AES F_R
//!     finite-difference row is re-run as a falsifier that must sit far off
//!     both, and the AES channel itself is gated against a Richardson
//!     difference of the production periodic AES Fock at frozen density;
//! (c) `frozen_triple` against the density-Jet frozen functional on the cell;
//! (d) the `[1,1]` frozen slot and the `[1,0]` density slot contracted with a
//!     density against the functional's mixed coefficients;
//! (e) the `s²` slot against `restricted_g_bilinear` and the functional.
//!
//! Non-vacuity: every gate asserts that the periodic value differs from the
//! same atoms WITHOUT the cell (the molecular-form engine on its own SCF) by
//! far more than the gate's own residual.

use super::*;
use crate::hessian::cpscf::cpscf_analytic_kernel_apply;
use crate::hessian::fock_geometry::{
    FOCK_GEOMETRY_FALLBACK_FD_STEP, analytic_fock_geometry_terms,
    fallback_channel_fock_geometry_term,
};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::jet::seed::Direction;
use crate::molecule::{Atom, Molecule};
use crate::parameters::ParameterStore;
use crate::periodic::Lattice;
use crate::response::strain_frozen::FrozenContext;
use crate::response::third_derivative::restricted_g_bilinear;

const ANGSTROM: f64 = 1.889_726_124_626_1;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// The fcc rock-salt cell `h = 2.8 Å` with Cl displaced by 0.55 bohr along x.
fn nacl_atoms() -> Vec<Atom> {
    let h = 5.6 * ANGSTROM / 2.0;
    vec![
        Atom {
            atomic_number: 11,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 17,
            position: [h + 0.55, h, h],
        },
    ]
}

fn nacl_cell() -> Molecule {
    let h = 5.6 * ANGSTROM / 2.0;
    Molecule::new(nacl_atoms(), 0)
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

/// The triclinic water crystal of `hessian::periodic::coverage_probe` (bohr).
fn water_atoms() -> Vec<Atom> {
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
    ]
}

fn water_crystal() -> Molecule {
    Molecule::new(water_atoms(), 0).expect("water").with_cell(
        Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"),
    )
}

/// The same atoms without the cell (the non-vacuity partner).
fn without_cell(molecule: &Molecule) -> Molecule {
    Molecule::new(molecule.atoms().to_vec(), molecule.total_charge()).expect("no-cell partner")
}

/// The tight SCF of the periodic cubic gates, derivative buffers on.
fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options.include_derivative_buffers = true;
    options
}

fn converged(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> (GeneratedScfState, Matrix) {
    let generated = calculator
        .generate_scf_state(molecule, options.clone())
        .expect("SCF");
    let density = generated.electronic_state.density.clone().expect("density");
    (generated, density)
}

/// A deterministic symmetric direction of unit max-norm.
fn direction(n: usize, seed: u64) -> Matrix {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut x = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let value = next();
            x[(i, j)] = value;
            x[(j, i)] = value;
        }
    }
    let scale = x.max_abs();
    x.scaled(1.0 / scale)
}

fn max_diff(a: &Matrix, b: &Matrix) -> f64 {
    let mut worst = 0.0_f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            worst = worst.max((a[(i, j)] - b[(i, j)]).abs());
        }
    }
    worst
}

fn asymmetry(a: &Matrix) -> f64 {
    let mut worst = 0.0_f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            worst = worst.max((a[(i, j)] - a[(j, i)]).abs());
        }
    }
    worst
}

fn symmetrized(a: &Matrix) -> Matrix {
    let mut out = a.clone();
    out.symmetrize();
    out
}

fn unit(nat: usize, dof: usize) -> Vec<[f64; 3]> {
    let mut pattern = vec![[0.0; 3]; nat];
    pattern[dof / 3][dof % 3] = 1.0;
    pattern
}

// ---------------------------------------------------------------------------
// (a) the s¹ slot at the base geometry
// ---------------------------------------------------------------------------

/// Returns `(worst, scale)` and the `[0,0]` s¹ matrix.
fn kernel_action_gate(molecule: &Molecule, label: &str) -> (f64, f64, Matrix) {
    let calculator = calculator();
    let options = options();
    let (mut generated, density) = converged(&calculator, molecule, &options);
    let nao = density.nrows();
    let x = direction(nao, 7);
    let reference = cpscf_analytic_kernel_apply(
        &generated.electronic_state,
        &mut generated.scc_potential,
        &options,
        &x,
    )
    .expect("production kernel");
    let engine = FrozenKernelJet::new(&calculator, molecule, &options, &generated, &density);
    let result = engine.fock_p_coordinates(0, 4, &x).expect("fock_p");
    let value = result.derivative([0, 0]).expect("[0,0]").clone();
    let scale = reference.max_abs();
    let worst = max_diff(&value, &reference);
    eprintln!(
        "the periodic frozen-kernel Jet (a) {label}: s-slot vs production K[X]: max |Δ| = {worst:.3e} on scale {scale:.3e} \
         (relative {:.3e})",
        worst / scale
    );
    for channel in &result.channels {
        let largest = channel
            .derivatives
            .iter()
            .map(Matrix::max_abs)
            .fold(0.0_f64, f64::max);
        match channel.status {
            ChannelStatus::Computed => {
                assert!(largest > 0.0, "{label} {}: computed but zero", channel.id)
            }
            _ => assert_eq!(largest, 0.0, "{label} {}: must be exactly zero", channel.id),
        }
    }
    (worst, scale, value)
}

#[test]
fn periodic_s_slot_is_the_production_periodic_kernel_action() {
    for (label, cell) in [("NaCl Γ", nacl_cell()), ("water crystal", water_crystal())] {
        let (worst, scale, periodic) = kernel_action_gate(&cell, label);
        assert!(scale > 1.0e-3, "{label}: vacuous |K[X]| = {scale:.3e}");
        assert!(
            worst <= 1.0e-12 * scale,
            "{label}: s-slot vs production periodic K[X]: {worst:.3e} > 1e-12 × {scale:.3e}"
        );
        let (_, _, molecular) =
            kernel_action_gate(&without_cell(&cell), &format!("{label} (no cell)"));
        let gap = max_diff(&periodic, &molecular);
        eprintln!(
            "the periodic frozen-kernel Jet (a) {label}: periodic vs no-cell K[X] gap {gap:.3e}"
        );
        assert!(
            gap > 1.0e3 * worst.max(1.0e-15),
            "{label}: the cell changes K[X] by {gap:.3e} only — the gate proves nothing"
        );
    }
}

// ---------------------------------------------------------------------------
// (b) the [1,0] frozen slot vs the periodic analytic F_R
// ---------------------------------------------------------------------------

/// Channel groups: the engine's registry ids against `analytic_fock_geometry_terms`'
/// term names (the second-order reference branch rides `charge.second` there).
const GROUPS: &[(&str, &[&str], &[&str])] = &[
    ("h0", &["eht_h0"], &["h0"]),
    ("h0 anisotropy", &["eht_h0.anisotropy"], &["h0_anisotropy"]),
    ("acp", &["acp"], &["acp"]),
    (
        "first onsite",
        &["charge.first_onsite"],
        &["charge.first_onsite"],
    ),
    (
        "first offsite",
        &["charge.first_offsite"],
        &["charge.first_offsite"],
    ),
    (
        "second (+reference)",
        &["charge.second", "charge.second_reference"],
        &["charge.second"],
    ),
    (
        "third onsite",
        &["charge.third_onsite"],
        &["charge.third_onsite"],
    ),
    (
        "third twobody",
        &["charge.third_twobody"],
        &["charge.third_twobody"],
    ),
    ("fourth", &["charge.fourth"], &["charge.fourth"]),
    ("repulsion", &["repulsion.charge"], &["charge.repulsion"]),
    ("d4", &["dispersion.d4_scf"], &["charge.d4"]),
    (
        "exchange direct",
        &["exchange.unified"],
        &["exchange.direct"],
    ),
    ("exchange vsh", &["exchange.vsh"], &["exchange.vsh"]),
    ("aes", &["aes"], &["aes_mult", "charge.aes"]),
];

struct FrGate {
    /// Worst non-AES group residual.
    non_aes: f64,
    /// Worst AES group residual `|sym(J_aes) − sym(aes_mult + charge.aes)|`.
    aes: f64,
    /// Worst `|sym(J_tot) − F_R|`.
    total_gap: f64,
    /// Worst truncation of the retired the periodic AES F_R row, `|sym(J_aes) − sym(FD_aes(1e-3))|`
    /// (the falsifier: the production terms must be far from it).
    a4_truncation: f64,
    scale: f64,
    frozen_first: Vec<Matrix>,
}

fn frozen_first_order_gate(molecule: &Molecule, label: &str, aes_fd: bool) -> FrGate {
    let calculator = calculator();
    let options = options();
    let (generated, density) = converged(&calculator, molecule, &options);
    let nao = density.nrows();
    let ndof = 3 * molecule.len();
    let x = direction(nao, 7);
    let engine = FrozenKernelJet::new(&calculator, molecule, &options, &generated, &density);
    let mut gate = FrGate {
        non_aes: 0.0,
        aes: 0.0,
        total_gap: 0.0,
        a4_truncation: 0.0,
        scale: 0.0,
        frozen_first: Vec::with_capacity(ndof),
    };
    let periodic = molecule.cell().is_some();
    let mut coordinate = 0usize;
    while coordinate < ndof {
        let partner = (coordinate + 1).min(ndof - 1);
        let fp = engine
            .fock_p_coordinates(coordinate, partner, &x)
            .expect("fock_p");
        for (slot, dof) in [([1u8, 0u8], coordinate), ([0u8, 1u8], partner)] {
            if dof == partner && partner == coordinate && slot == [0, 1] {
                continue;
            }
            let index = fp
                .multi_index
                .iter()
                .position(|a| *a == slot)
                .expect("slot");
            let jet_total = fp.frozen_fock(slot).expect("frozen slot").clone();
            gate.frozen_first.push(jet_total.clone());
            if !periodic {
                continue;
            }
            let terms = analytic_fock_geometry_terms(
                &calculator,
                molecule,
                &options,
                &generated,
                &density,
                dof,
                None,
            )
            .expect("F_R terms");
            for (name, _) in &terms {
                assert!(
                    GROUPS.iter().any(|(_, _, fr)| fr.contains(name)),
                    "{label}: F_R term {name:?} is in no channel group"
                );
            }
            for channel in &fp.channels {
                if channel.frozen[index].max_abs() > 0.0 {
                    assert!(
                        GROUPS.iter().any(|(_, ids, _)| ids.contains(&channel.id)),
                        "{label}: engine channel {:?} is in no channel group",
                        channel.id
                    );
                }
            }
            let mut f_r = Matrix::zeros(nao, nao);
            for (_, term) in &terms {
                f_r.add_assign(term).expect("shape");
            }
            f_r.symmetrize();
            let scale = f_r.max_abs();
            gate.scale = gate.scale.max(scale);
            let mut line = String::new();
            let mut jet_aes = Matrix::zeros(nao, nao);
            for (group, ids, names) in GROUPS {
                let mut jet = Matrix::zeros(nao, nao);
                for id in *ids {
                    if let Some(channel) = fp.channel(id) {
                        jet.add_assign(&channel.frozen[index]).expect("shape");
                    }
                }
                let mut production = Matrix::zeros(nao, nao);
                for (name, term) in &terms {
                    if names.contains(name) {
                        production.add_assign(term).expect("shape");
                    }
                }
                let residual = max_diff(&symmetrized(&jet), &symmetrized(&production));
                line += &format!(" {group}={residual:.2e}/{:.2e}", production.max_abs());
                if *group == "aes" {
                    jet_aes = jet;
                    gate.aes = gate.aes.max(residual);
                } else {
                    gate.non_aes = gate.non_aes.max(residual);
                }
            }
            let jet_sym = symmetrized(&jet_total);
            let total_gap = max_diff(&jet_sym, &f_r);
            gate.total_gap = gate.total_gap.max(total_gap);
            eprintln!(
                "the periodic frozen-kernel Jet (b) {label} dof {dof}: F_R scale {scale:.3e}; total gap {total_gap:.3e}; \
                 [1,0] asymmetry {:.3e}; per group |Δ|/scale:{line}",
                asymmetry(&jet_total)
            );
            if generated.scc_potential.aes_enabled {
                // Falsifier: the retired the periodic AES F_R row (same step, same channels)
                // must sit off the analytic terms by its own truncation.
                let mut fd = Matrix::zeros(nao, nao);
                for channel in ["aes_mult", "charge.aes"] {
                    fd.add_assign(
                        &fallback_channel_fock_geometry_term(
                            &calculator,
                            molecule,
                            &options,
                            &density,
                            dof,
                            FOCK_GEOMETRY_FALLBACK_FD_STEP,
                            channel,
                        )
                        .expect("the periodic AES F_R row"),
                    )
                    .expect("shape");
                }
                let truncation = symmetrized(&jet_aes).sub(&symmetrized(&fd)).expect("shape");
                gate.a4_truncation = gate.a4_truncation.max(truncation.max_abs());
                eprintln!(
                    "the periodic frozen-kernel Jet (b) {label} dof {dof}: retired the periodic AES F_R row truncation (J_aes − FD_aes(h = \
                     {FOCK_GEOMETRY_FALLBACK_FD_STEP:.0e})) {:.3e}; total gap {total_gap:.3e}",
                    truncation.max_abs()
                );
                if aes_fd && dof == 3 {
                    // The AES channel against a Richardson-arbitrated central
                    // difference of the production periodic AES Fock at
                    // frozen density.
                    let d = |step: f64| -> Matrix {
                        let mut sum = Matrix::zeros(nao, nao);
                        for channel in ["aes_mult", "charge.aes"] {
                            sum.add_assign(
                                &fallback_channel_fock_geometry_term(
                                    &calculator,
                                    molecule,
                                    &options,
                                    &density,
                                    dof,
                                    step,
                                    channel,
                                )
                                .expect("AES FD"),
                            )
                            .expect("shape");
                        }
                        symmetrized(&sum)
                    };
                    let h = 1.0e-2;
                    let (d1, d2, d4) = (d(h), d(0.5 * h), d(0.25 * h));
                    let ratio = max_diff(&d1, &d2) / max_diff(&d2, &d4);
                    let mut richardson = d2.scaled(4.0);
                    richardson.add_scaled_assign(&d1, -1.0).expect("shape");
                    let richardson = richardson.scaled(1.0 / 3.0);
                    let jet = symmetrized(&jet_aes);
                    let residual = max_diff(&jet, &richardson);
                    let aes_scale = jet.max_abs();
                    eprintln!(
                        "the periodic frozen-kernel Jet (b) {label} dof {dof}: AES channel vs Richardson FD (h = {h:.0e}): \
                         ratio {ratio:.4}, |J − R| {residual:.3e} on scale {aes_scale:.3e} \
                         (relative {:.3e}); |J − D(h)| {:.3e}, |J − D(h/4)| {:.3e}",
                        residual / aes_scale,
                        max_diff(&jet, &d1),
                        max_diff(&jet, &d4)
                    );
                    assert!(
                        aes_scale > 1.0e-4,
                        "{label}: vacuous AES channel {aes_scale:.3e}"
                    );
                    assert!(
                        (3.5..=4.5).contains(&ratio),
                        "{label}: AES Richardson ratio {ratio:.4} outside [3.5, 4.5]"
                    );
                    assert!(
                        residual <= 1.0e-6 * aes_scale,
                        "{label}: AES channel vs Richardson {residual:.3e} > 1e-6 × {aes_scale:.3e}"
                    );
                }
            }
        }
        coordinate += 2;
    }
    gate
}

#[test]
#[ignore = "runtime: the periodic frozen-kernel Jet [1,0] gate (the periodic AES F_R G4) re-runs the retired the periodic AES F_R rows and a Richardson ladder (12 + 6 displaced SCFs) on two cells; run explicitly"]
fn periodic_frozen_first_order_slot_is_the_periodic_fock_geometry_column() {
    for (label, cell, aes_fd) in [
        ("NaCl Γ", nacl_cell(), true),
        ("water crystal", water_crystal(), false),
    ] {
        let gate = frozen_first_order_gate(&cell, label, aes_fd);
        eprintln!(
            "the periodic frozen-kernel Jet (b) {label}: worst non-AES group residual {:.3e}, AES group residual {:.3e}, \
             total gap {:.3e}, retired the periodic AES F_R row truncation {:.3e}, F_R scale {:.3e}",
            gate.non_aes, gate.aes, gate.total_gap, gate.a4_truncation, gate.scale
        );
        assert!(
            gate.scale > 1.0e-2,
            "{label}: vacuous F_R scale {:.3e}",
            gate.scale
        );
        assert!(
            gate.non_aes <= 1.0e-10 * gate.scale,
            "{label}: a non-AES channel group misses F_R by {:.3e} > 1e-10 × {:.3e}",
            gate.non_aes,
            gate.scale
        );
        // the periodic AES F_R G4: the analytic periodic AES terms ARE the Jet's AES channel.
        assert!(
            gate.aes <= 1.0e-10 * gate.scale && gate.total_gap <= 1.0e-10 * gate.scale,
            "{label}: the AES group misses F_R by {:.3e} (total gap {:.3e}) > 1e-10 × {:.3e}",
            gate.aes,
            gate.total_gap,
            gate.scale
        );
        assert!(
            gate.a4_truncation > 1.0e2 * gate.total_gap.max(1.0e-16),
            "{label}: the retired the periodic AES F_R row ({:.3e}) is not resolved from the analytic terms",
            gate.a4_truncation
        );
        let molecular =
            frozen_first_order_gate(&without_cell(&cell), &format!("{label} (no cell)"), false);
        let gap = gate
            .frozen_first
            .iter()
            .zip(molecular.frozen_first.iter())
            .map(|(a, b)| max_diff(a, b))
            .fold(0.0_f64, f64::max);
        eprintln!(
            "the periodic frozen-kernel Jet (b) {label}: periodic vs no-cell frozen [1,0] gap {gap:.3e}"
        );
        assert!(
            gap > 1.0e3 * gate.total_gap.max(gate.non_aes).max(1.0e-15),
            "{label}: the cell changes F_R by {gap:.3e} only"
        );
    }
}

// ---------------------------------------------------------------------------
// (c), (d), (e): the density-Jet functional on the cell
// ---------------------------------------------------------------------------

/// The molecular-form partner values of (c), (d), (e) for non-vacuity.
struct FunctionalValues {
    triple: f64,
    hessian_slot: f64,
    density_slot: f64,
    g_value: Matrix,
    g_geometry: f64,
}

fn functional_gates(
    molecule: &Molecule,
    label: &str,
    assert_gates: bool,
) -> (FunctionalValues, f64) {
    let calculator = calculator();
    let options = options();
    let (generated, density) = converged(&calculator, molecule, &options);
    let nao = density.nrows();
    let nat = molecule.len();
    let x = direction(nao, 7);
    let y = direction(nao, 19);
    let w = direction(nao, 13);
    let engine = FrozenKernelJet::new(&calculator, molecule, &options, &generated, &density);
    let context = FrozenContext::gather(&calculator, molecule, &options, &generated, &density)
        .expect("frozen context");
    let cartesian = |dof: usize| Direction::Cartesian(unit(nat, dof));
    let (a, b, c) = (1usize, 3usize, 5usize.min(3 * nat - 1));
    let mut worst_relative = 0.0_f64;
    let mut check = |what: &str, jet: f64, functional: f64, bar: f64| {
        let relative = (jet - functional).abs() / functional.abs().max(1.0e-300);
        eprintln!(
            "the periodic frozen-kernel Jet {label} {what}: engine {jet:+.12e} vs density-Jet functional {functional:+.12e} \
             (relative {relative:.3e})"
        );
        if assert_gates {
            assert!(
                functional.abs() > 1.0e-8,
                "{label} {what}: vacuous {functional:.3e}"
            );
            assert!(
                (jet - functional).abs() <= bar * functional.abs(),
                "{label} {what}: {jet:+.12e} vs {functional:+.12e}"
            );
        }
        worst_relative = worst_relative.max(relative);
    };

    // (c) ⟨X, F^(abc)⟩ and −Tr(W S^(abc)).
    let triple = engine
        .frozen_triple(&unit(nat, a), &unit(nat, b), &unit(nat, c))
        .expect("F^(abc)");
    let triple_value = x.trace_product(&triple.fock).expect("shape");
    let geometry4 = context
        .seed()
        .seed_route_a::<4, 4, 70>(
            &JetDirections::new(
                vec![
                    cartesian(a),
                    cartesian(b),
                    cartesian(c),
                    Direction::Field([0.0; 3]),
                ],
                4,
            )
            .expect("dirs"),
        )
        .expect("Route-A seed");
    let density4 = context
        .density_jet::<4, 4, 70>(&[(3, &x)])
        .expect("density Jet");
    let frozen4 = context
        .on_seed_with_density(&geometry4, &density4)
        .expect("functional");
    check(
        "(c) ⟨X, F^(abc)⟩",
        triple_value,
        frozen4.total.derivative(&[1, 1, 1, 1]).expect("(1,1,1,1)"),
        1.0e-8,
    );
    let weighted = crate::hessian::hessian_energy_weighted_density(&generated.electronic_state)
        .expect("W")
        .expect("W");
    let pulay = frozen4
        .sectors
        .iter()
        .find(|sector| sector.name == "overlap.pulay")
        .expect("Pulay sector")
        .energy
        .derivative(&[1, 1, 1, 0])
        .expect("(1,1,1,0)");
    check(
        "(c) −Tr(W S^(abc))",
        -weighted.trace_product(&triple.overlap).expect("shape"),
        pulay,
        1.0e-8,
    );

    // (d) ⟨Y, F^(ab)_frozen⟩ = [t_a t_b s_Y] and ⟨Y, F^(a)_P[X]⟩ = [t_a s_X u_Y].
    let fp = engine.fock_p_coordinates(a, b, &x).expect("fock_p");
    let hessian_slot = y
        .trace_product(fp.frozen_fock([1, 1]).expect("[1,1]"))
        .expect("shape");
    let geometry_ab = context
        .seed()
        .seed_route_a::<3, 3, 20>(
            &JetDirections::new(
                vec![cartesian(a), cartesian(b), Direction::Field([0.0; 3])],
                3,
            )
            .expect("dirs"),
        )
        .expect("Route-A seed");
    let density_ab = context
        .density_jet::<3, 3, 20>(&[(2, &y)])
        .expect("density Jet");
    check(
        "(d) ⟨Y, F^(ab)_frozen⟩",
        hessian_slot,
        context
            .on_seed_with_density(&geometry_ab, &density_ab)
            .expect("functional")
            .total
            .derivative(&[1, 1, 1])
            .expect("(1,1,1)"),
        1.0e-9,
    );
    let asym = asymmetry(fp.frozen_fock([1, 1]).expect("[1,1]"));
    if assert_gates {
        assert!(
            asym <= 1.0e-12 * fp.frozen_fock([1, 1]).expect("[1,1]").max_abs(),
            "{label}: [1,1] frozen slot asymmetry {asym:.3e}"
        );
    }
    let density_slot = y
        .trace_product(fp.derivative([1, 0]).expect("[1,0]"))
        .expect("shape");
    let geometry_a = context
        .seed()
        .seed_route_a::<3, 3, 20>(
            &JetDirections::new(
                vec![
                    cartesian(a),
                    Direction::Field([0.0; 3]),
                    Direction::Field([0.0; 3]),
                ],
                3,
            )
            .expect("dirs"),
        )
        .expect("Route-A seed");
    let density_a = context
        .density_jet::<3, 3, 20>(&[(1, &x), (2, &y)])
        .expect("density Jet");
    check(
        "(d) ⟨Y, F^(a)_P[X]⟩",
        density_slot,
        context
            .on_seed_with_density(&geometry_a, &density_a)
            .expect("functional")
            .total
            .derivative(&[1, 1, 1])
            .expect("(1,1,1)"),
        1.0e-9,
    );

    // (e) g[X, X] and ⟨W, g^(a)[X, X]⟩ = [t_a s_W u_X²].
    let fa = engine.fock_p_coordinates(a, a, &x).expect("fock_p");
    let g_ref = restricted_g_bilinear(
        &generated.electronic_state,
        &generated.scc_potential,
        &options,
        &x,
        &x,
    )
    .expect("g[X,X]");
    let g_value = fa.g_geometry([0, 0]).expect("[0,0] s²").clone();
    let g_scale = g_ref.max_abs();
    let g_worst = max_diff(&g_value, &g_ref);
    eprintln!(
        "the periodic frozen-kernel Jet {label} (e) g[X,X] (s² slot) vs restricted_g_bilinear: {g_worst:.3e} on scale \
         {g_scale:.3e}"
    );
    if assert_gates {
        assert!(g_scale > 1.0e-6, "{label}: vacuous g[X,X]");
        assert!(
            g_worst <= 1.0e-10 * g_scale,
            "{label}: g[X,X] {g_worst:.3e}"
        );
    }
    let g_geometry = w
        .trace_product(fa.g_geometry([1, 0]).expect("[1,0] s²"))
        .expect("shape");
    let geometry_g = context
        .seed()
        .seed_route_a::<3, 4, 35>(
            &JetDirections::new(
                vec![
                    cartesian(a),
                    Direction::Field([0.0; 3]),
                    Direction::Field([0.0; 3]),
                ],
                4,
            )
            .expect("dirs"),
        )
        .expect("Route-A seed");
    let density_g = context
        .density_jet::<3, 4, 35>(&[(1, &w), (2, &x)])
        .expect("density Jet");
    check(
        "(e) ⟨W, g^(a)[X,X]⟩",
        g_geometry,
        context
            .on_seed_with_density(&geometry_g, &density_g)
            .expect("functional")
            .total
            .derivative(&[1, 1, 2])
            .expect("(1,1,2)"),
        1.0e-9,
    );
    worst_relative = worst_relative.max(g_worst / g_scale);
    (
        FunctionalValues {
            triple: triple_value,
            hessian_slot,
            density_slot,
            g_value,
            g_geometry,
        },
        worst_relative,
    )
}

#[test]
#[ignore = "runtime: order-3/4 density-Jet functionals on two cells; run explicitly"]
fn periodic_frozen_slots_match_the_density_jet_functional_on_the_cell() {
    for (label, cell) in [("NaCl Γ", nacl_cell()), ("water crystal", water_crystal())] {
        let (periodic, worst) = functional_gates(&cell, label, true);
        let (molecular, _) =
            functional_gates(&without_cell(&cell), &format!("{label} (no cell)"), false);
        let relative_gap = |p: f64, m: f64| (p - m).abs() / p.abs().max(1.0e-300);
        let gaps = [
            ("triple", relative_gap(periodic.triple, molecular.triple)),
            (
                "hessian slot",
                relative_gap(periodic.hessian_slot, molecular.hessian_slot),
            ),
            (
                "density slot",
                relative_gap(periodic.density_slot, molecular.density_slot),
            ),
            (
                "g[X,X]",
                max_diff(&periodic.g_value, &molecular.g_value) / periodic.g_value.max_abs(),
            ),
            (
                "g geometry",
                relative_gap(periodic.g_geometry, molecular.g_geometry),
            ),
        ];
        for (what, gap) in gaps {
            eprintln!(
                "the periodic frozen-kernel Jet {label}: periodic vs no-cell {what} relative gap {gap:.3e} (worst gate \
                 relative residual {worst:.3e})"
            );
            assert!(
                gap > 1.0e3 * worst.max(1.0e-15),
                "{label}: the cell changes the {what} by {gap:.3e} only"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// (f) the periodic open-shell response: the per-spin entry on an OPEN-SHELL cell
// ---------------------------------------------------------------------------

/// The distorted NH₂ doublet of `hessian::periodic::open_shell` in its
/// COMPACT sheared cell (~7.5 bohr; nearest image N–H contacts ~5.5 bohr),
/// off every symmetry element.
fn nh2_cell() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 7,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.50, 0.05, 1.20],
            },
            Atom {
                atomic_number: 1,
                position: [-1.46, 0.10, 1.25],
            },
        ],
        0,
        2,
    )
    .expect("NH2 radical")
    .with_cell(
        Lattice::new([[7.5, 0.0, 0.0], [0.3, 7.6, 0.0], [-0.2, 0.25, 7.4]]).expect("compact cell"),
    )
}

/// the periodic open-shell response: the per-spin pair object on an OPEN-SHELL Γ cell against three
/// independent references on the SAME cell — (i) the `[0,0]` density slot
/// per spin is the production periodic coupled UCPHF kernel
/// `K^σ[X^α, X^β]`; (ii) the frozen `[0,0]` slots are the converged spin
/// Focks and the frozen `[1,0]` slots the production periodic per-spin
/// `F_R^σ` column (AES off, so the production column is analytic and the
/// comparison is not the ledger-row truncation); (iii) `Σ_σ⟨Y^σ, F^{(a)}_P[X]^σ⟩`
/// and (iv) `Σ_σ⟨X^σ, F^{(ab)σ}_frozen⟩` against the open-shell density-Jet
/// frozen functional's `(1,1,1)` coefficients on the cell. Non-vacuity: the
/// cell's kernel action differs from the same atoms without the cell by far
/// more than the gate.
#[test]
fn the_per_spin_pair_object_on_an_open_shell_cell_matches_three_references() {
    use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
    use crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives;
    use crate::jet::builder::JetDirections;
    let calculator = calculator();
    let mut options = options();
    options.include_aes = false;
    let cell = nh2_cell();
    let run = |molecule: &Molecule| -> (Matrix, Matrix, f64, f64, f64, f64, f64, f64) {
        let mut generated = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("UHF SCF");
        let p_alpha = generated.electronic_state.alpha_density.clone().expect("α");
        let p_beta = generated.electronic_state.beta_density.clone().expect("β");
        let f_alpha = generated.electronic_state.alpha_fock.clone().expect("F^α");
        let f_beta = generated.electronic_state.beta_fock.clone().expect("F^β");
        let mut total = p_alpha.clone();
        total.add_assign(&p_beta).expect("shape");
        let nao = total.nrows();
        let nat = molecule.len();
        let x_alpha = direction(nao, 7);
        let x_beta = direction(nao, 13);
        let y_alpha = direction(nao, 21);
        let y_beta = direction(nao, 29);
        let (a, b) = (1usize, 5usize);
        let (k_alpha, k_beta) = ucphf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            &options,
            &p_alpha,
            &p_beta,
            &x_alpha,
            &x_beta,
        )
        .expect("UCPHF kernel");
        let engine = FrozenKernelJet::new(&calculator, molecule, &options, &generated, &total);
        let (out_alpha, out_beta) = engine
            .fock_p_directions_unrestricted(&unit(nat, a), &unit(nat, b), &x_alpha, &x_beta)
            .expect("open-shell pair object");
        let k_scale = k_alpha.max_abs().max(k_beta.max_abs());
        let d_kernel = max_diff(out_alpha.derivative([0, 0]).expect("[0,0]"), &k_alpha).max(
            max_diff(out_beta.derivative([0, 0]).expect("[0,0]"), &k_beta),
        ) / k_scale;
        let f_scale = f_alpha.max_abs().max(f_beta.max_abs());
        let d_fock = max_diff(out_alpha.frozen_fock([0, 0]).expect("[0,0]"), &f_alpha).max(
            max_diff(out_beta.frozen_fock([0, 0]).expect("[0,0]"), &f_beta),
        ) / f_scale;
        let (fr_alpha, fr_beta) = analytic_spin_fock_geometry_derivatives(
            &calculator,
            molecule,
            &options,
            &generated,
            &p_alpha,
            &p_beta,
            a,
        )
        .expect("spin F_R");
        let r_scale = fr_alpha.max_abs().max(fr_beta.max_abs());
        let d_geometry = max_diff(out_alpha.frozen_fock([1, 0]).expect("[1,0]"), &fr_alpha).max(
            max_diff(out_beta.frozen_fock([1, 0]).expect("[1,0]"), &fr_beta),
        ) / r_scale;
        let context = FrozenContext::gather(&calculator, molecule, &options, &generated, &total)
            .expect("open-shell frozen context");
        let jet_value = y_alpha
            .trace_product(out_alpha.derivative([1, 0]).expect("[1,0]"))
            .expect("shape")
            + y_beta
                .trace_product(out_beta.derivative([1, 0]).expect("[1,0]"))
                .expect("shape");
        let dirs = JetDirections::new(
            vec![
                Direction::Cartesian(unit(nat, a)),
                Direction::Field([0.0; 3]),
                Direction::Field([0.0; 3]),
            ],
            3,
        )
        .expect("dirs");
        let geometry = context
            .seed()
            .seed_route_a::<3, 3, 20>(&dirs)
            .expect("Route-A seed");
        let (alpha_jet, beta_jet) = context
            .spin_density_jets::<3, 3, 20>(&[(1, &x_alpha, &x_beta), (2, &y_alpha, &y_beta)])
            .expect("spin density Jets");
        let functional = context
            .on_seed_with_spin_densities(&geometry, &alpha_jet, &beta_jet)
            .expect("open-shell functional")
            .total
            .derivative(&[1, 1, 1])
            .expect("(1,1,1)");
        let d_functional = (jet_value - functional).abs() / functional.abs().max(1.0e-300);
        let jet_ab = x_alpha
            .trace_product(out_alpha.frozen_fock([1, 1]).expect("[1,1]"))
            .expect("shape")
            + x_beta
                .trace_product(out_beta.frozen_fock([1, 1]).expect("[1,1]"))
                .expect("shape");
        let dirs_ab = JetDirections::new(
            vec![
                Direction::Cartesian(unit(nat, a)),
                Direction::Cartesian(unit(nat, b)),
                Direction::Field([0.0; 3]),
            ],
            3,
        )
        .expect("dirs");
        let geometry_ab = context
            .seed()
            .seed_route_a::<3, 3, 20>(&dirs_ab)
            .expect("Route-A seed");
        let (alpha_ab, beta_ab) = context
            .spin_density_jets::<3, 3, 20>(&[(2, &x_alpha, &x_beta)])
            .expect("spin density Jets");
        let functional_ab = context
            .on_seed_with_spin_densities(&geometry_ab, &alpha_ab, &beta_ab)
            .expect("open-shell functional")
            .total
            .derivative(&[1, 1, 1])
            .expect("(1,1,1)");
        let d_functional_ab = (jet_ab - functional_ab).abs() / functional_ab.abs().max(1.0e-300);
        (
            out_alpha.derivative([0, 0]).expect("[0,0]").clone(),
            k_alpha,
            d_kernel,
            d_fock,
            d_geometry,
            d_functional,
            d_functional_ab,
            functional.abs().min(functional_ab.abs()),
        )
    };
    let (cell_kernel, _, d_kernel, d_fock, d_geometry, d_functional, d_functional_ab, size) =
        run(&cell);
    eprintln!(
        "periodic open-shell response (f) NH2 cell, per-spin pair object: [0,0] vs periodic UCPHF kernel {d_kernel:.3e}; \
         frozen [0,0] vs spin Focks {d_fock:.3e}; frozen [1,0] vs periodic spin F_R \
         {d_geometry:.3e}; [1,0] density slot vs the open-shell functional {d_functional:.3e}; \
         frozen [1,1] vs the functional {d_functional_ab:.3e} (all relative)"
    );
    assert!(
        size > 1.0e-6,
        "vacuous functional coefficients ({size:.3e})"
    );
    assert!(
        d_kernel <= 1.0e-10,
        "[0,0] vs the periodic UCPHF kernel: {d_kernel:.3e}"
    );
    assert!(
        d_fock <= 1.0e-11,
        "frozen [0,0] vs the spin Focks: {d_fock:.3e}"
    );
    assert!(
        d_geometry <= 1.0e-10,
        "frozen [1,0] vs the periodic spin F_R: {d_geometry:.3e}"
    );
    assert!(
        d_functional <= 1.0e-9,
        "[1,0] vs the functional: {d_functional:.3e}"
    );
    assert!(
        d_functional_ab <= 1.0e-9,
        "[1,1] vs the functional: {d_functional_ab:.3e}"
    );
    // Non-vacuity: the same atoms without the cell.
    let molecule = Molecule::with_charge_and_multiplicity(cell.atoms().to_vec(), 0, 2)
        .expect("NH2 radical without the cell");
    let (molecular_kernel, ..) = run(&molecule);
    let separation = max_diff(&cell_kernel, &molecular_kernel) / cell_kernel.max_abs();
    eprintln!(
        "periodic open-shell response (f) NH2: the cell's kernel action differs from the molecule's by {separation:.3e}"
    );
    assert!(
        separation > 1.0e3 * d_kernel.max(1.0e-14),
        "the periodic images do not reach the per-spin engine ({separation:.3e})"
    );
}

/// the periodic open-shell response, gradient: on the open-shell NH2 cell and on the same atoms without
/// the cell, the first geometric coefficient of the open-shell density-Jet
/// functional — at SCF stationarity the analytic gradient, Pulay sector
/// included — equals the production gradient to round-off, and both equal a
/// Richardson difference (`h`, `h/2`) of the production energy, on every
/// coordinate. Measured: functional vs production ≤ 4.0e-16,
/// either vs the energy difference ≤ 1.6e-10 on the cell and ≤ 2.1e-11 on the
/// molecule (the SCF energy tolerance over the step).
#[test]
#[ignore = "runtime: 36 displaced SCFs per system (NH2 cell and molecule)"]
fn open_shell_cell_gradient_is_the_functional_coefficient_and_the_energy_difference() {
    use crate::jet::builder::JetDirections;
    let calculator = calculator();
    let mut options = options();
    options.include_aes = false;
    options.scf.energy_tolerance = 1.0e-13;
    let cell = nh2_cell();
    let bare = Molecule::with_charge_and_multiplicity(cell.atoms().to_vec(), 0, 2)
        .expect("NH2 radical without the cell");
    for (label, molecule) in [("cell", &cell), ("molecule", &bare)] {
        let (result, generated) = calculator
            .calculate_with_generated_state(molecule, options.clone())
            .expect("UHF SCF + gradient");
        let p_alpha = generated.electronic_state.alpha_density.clone().expect("α");
        let p_beta = generated.electronic_state.beta_density.clone().expect("β");
        let mut total = p_alpha.clone();
        total.add_assign(&p_beta).expect("shape");
        let nat = molecule.len();
        let context = FrozenContext::gather(&calculator, molecule, &options, &generated, &total)
            .expect("open-shell frozen context");
        let (alpha_jet, beta_jet) = context
            .spin_density_jets::<3, 3, 20>(&[])
            .expect("spin density Jets");
        let energy_at = |dof: usize, step: f64| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            atoms[dof / 3].position[dof % 3] += step;
            let mut displaced =
                Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("displaced radical");
            if let Some(lattice) = molecule.cell() {
                displaced = displaced.with_cell(lattice.clone());
            }
            calculator
                .calculate_with_generated_state(&displaced, options.clone())
                .expect("displaced SCF")
                .0
                .energy
                .total()
        };
        let h = 2.0e-3;
        let mut worst_functional = 0.0_f64;
        let mut worst_difference = 0.0_f64;
        let mut scale = 0.0_f64;
        for dof in 0..3 * nat {
            let dirs = JetDirections::new(
                vec![
                    Direction::Cartesian(unit(nat, dof)),
                    Direction::Field([0.0; 3]),
                    Direction::Field([0.0; 3]),
                ],
                3,
            )
            .expect("dirs");
            let geometry = context
                .seed()
                .seed_route_a::<3, 3, 20>(&dirs)
                .expect("Route-A seed");
            let functional = context
                .on_seed_with_spin_densities(&geometry, &alpha_jet, &beta_jet)
                .expect("open-shell functional")
                .total
                .derivative(&[1, 0, 0])
                .expect("(1,0,0)");
            let production = result.gradient[dof / 3][dof % 3];
            let coarse = (energy_at(dof, h) - energy_at(dof, -h)) / (2.0 * h);
            let fine = (energy_at(dof, 0.5 * h) - energy_at(dof, -0.5 * h)) / h;
            let richardson = (4.0 * fine - coarse) / 3.0;
            eprintln!(
                "periodic open-shell response gradient {label} dof {dof}: functional {functional:+.12e}, production \
                 {production:+.12e}, energy Richardson {richardson:+.12e}"
            );
            worst_functional = worst_functional.max((functional - production).abs());
            worst_difference = worst_difference.max((production - richardson).abs());
            scale = scale.max(production.abs());
        }
        eprintln!(
            "periodic open-shell response gradient {label}: |functional − production| {worst_functional:.3e}, \
             |production − energy difference| {worst_difference:.3e} on scale {scale:.3e}"
        );
        assert!(scale > 1.0e-3, "{label}: vacuous gradient {scale:.3e}");
        assert!(
            worst_functional <= 1.0e-12 * scale,
            "{label}: the functional's coefficient is not the production gradient \
             ({worst_functional:.3e})"
        );
        // The energy difference's floor: the SCF energy tolerance over the step.
        assert!(
            worst_difference <= 1.0e-9,
            "{label}: the production gradient leaves the energy difference \
             ({worst_difference:.3e})"
        );
    }
}

/// the periodic open-shell response, frozen third order: on the open-shell NH2 cell and the bare molecule,
/// the density-Jet functional's third coefficients — pure geometric
/// `(a, b, c)`, one per-spin density slot `(b, c, X)` and two `(R_c, X, Y)`,
/// i.e. every frozen object of the cubic assembly (`e_abc`, `f_ab_trace`,
/// `fp`) — against a Richardson difference over the geometric slot of the
/// functional's SECOND coefficients rebuilt at displaced geometries with
/// `(P, W)` held (`gather_with_weighted`, design §1.6(e)). The fourth object,
/// the density third derivative `g`, is gated against production by
/// `the_third_and_fourth_density_derivatives_on_a_cell_are_the_functionals`.
/// Measured: every total within 1e-11 of its difference except
/// the Richardson tail of `(R_0, X, Y)` on the cell (6.4e-10 on 0.109, ratio
/// 3.996).
#[test]
#[ignore = "runtime: 20 displaced frozen contexts per system (NH2 cell and molecule)"]
fn open_shell_cell_frozen_third_coefficients_match_fixed_density_differences() {
    use crate::jet::builder::JetDirections;
    let calculator = calculator();
    let mut options = options();
    options.include_aes = false;
    let cell = nh2_cell();
    let bare = Molecule::with_charge_and_multiplicity(cell.atoms().to_vec(), 0, 2)
        .expect("NH2 radical without the cell");
    let field = || Direction::Field([0.0; 3]);
    for (label, molecule) in [("cell", &cell), ("molecule", &bare)] {
        let generated = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("UHF SCF");
        let p_alpha = generated.electronic_state.alpha_density.clone().expect("α");
        let p_beta = generated.electronic_state.beta_density.clone().expect("β");
        let mut total = p_alpha.clone();
        total.add_assign(&p_beta).expect("shape");
        let weighted = crate::hessian::hessian_energy_weighted_density(&generated.electronic_state)
            .expect("W")
            .expect("W");
        let nat = molecule.len();
        let nao = total.nrows();
        let (x_alpha, x_beta) = (direction(nao, 7), direction(nao, 13));
        let (y_alpha, y_beta) = (direction(nao, 21), direction(nao, 29));
        let cart = |dof: usize| Direction::Cartesian(unit(nat, dof));
        let one_slot = [(3usize, &x_alpha, &x_beta)];
        let two_slots = [(2usize, &x_alpha, &x_beta), (3usize, &y_alpha, &y_beta)];
        // The total coefficient `alpha` of the functional at `molecule_at`,
        // `(P, W)` held, for the seed `dirs` and the density `slots`.
        let coefficient_at = |molecule_at: &Molecule,
                              dirs: Vec<Direction>,
                              slots: &[(usize, &Matrix, &Matrix)],
                              alpha: [u8; 4]|
         -> f64 {
            let context = FrozenContext::gather_with_weighted(
                &calculator,
                molecule_at,
                &options,
                &generated,
                &total,
                weighted.clone(),
            )
            .expect("frozen context at fixed (P, W)");
            let geometry = context
                .seed()
                .seed_route_a::<4, 3, 35>(&JetDirections::new(dirs, 3).expect("dirs"))
                .expect("Route-A seed");
            let (alpha_jet, beta_jet) = context
                .spin_density_jets::<4, 3, 35>(slots)
                .expect("spin density Jets");
            context
                .on_seed_with_spin_densities(&geometry, &alpha_jet, &beta_jet)
                .expect("open-shell functional")
                .total
                .derivative(&alpha)
                .expect("coefficient")
        };
        let displaced = |dof: usize, step: f64| -> Molecule {
            let mut atoms = molecule.atoms().to_vec();
            atoms[dof / 3].position[dof % 3] += step;
            let mut out =
                Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("displaced radical");
            if let Some(lattice) = molecule.cell() {
                out = out.with_cell(lattice.clone());
            }
            out
        };
        // (label, differentiated coordinate, third-order seed, its coefficient,
        //  second-order seed, its coefficient, density slots)
        type Case<'m> = (
            String,
            usize,
            Vec<Direction>,
            [u8; 4],
            Vec<Direction>,
            [u8; 4],
            &'m [(usize, &'m Matrix, &'m Matrix)],
        );
        let mut cases: Vec<Case<'_>> = Vec::new();
        for &(a, b, c) in &[(0usize, 0usize, 4usize), (2, 5, 4), (0, 1, 4)] {
            cases.push((
                format!("({a},{b},{c})"),
                c,
                vec![cart(a), cart(b), cart(c), field()],
                [1, 1, 1, 0],
                vec![cart(a), cart(b), field(), field()],
                [1, 1, 0, 0],
                &one_slot,
            ));
            cases.push((
                format!("({b},{c},X)"),
                c,
                vec![field(), cart(b), cart(c), field()],
                [0, 1, 1, 1],
                vec![field(), cart(b), field(), field()],
                [0, 1, 0, 1],
                &one_slot,
            ));
        }
        for c in [0usize, 4] {
            cases.push((
                format!("(R_{c},X,Y)"),
                c,
                vec![field(), cart(c), field(), field()],
                [0, 1, 1, 1],
                vec![field(); 4],
                [0, 0, 1, 1],
                &two_slots,
            ));
        }
        let h = 4.0e-3;
        for (name, c, third_dirs, third_alpha, second_dirs, second_alpha, slots) in cases {
            let value = coefficient_at(molecule, third_dirs, slots, third_alpha);
            let fd = |step: f64| -> f64 {
                (coefficient_at(
                    &displaced(c, step),
                    second_dirs.clone(),
                    slots,
                    second_alpha,
                ) - coefficient_at(
                    &displaced(c, -step),
                    second_dirs.clone(),
                    slots,
                    second_alpha,
                )) / (2.0 * step)
            };
            let (coarse, fine) = (fd(h), fd(0.5 * h));
            let richardson = (4.0 * fine - coarse) / 3.0;
            let delta = (value - richardson).abs();
            let ratio = (value - coarse).abs() / (value - fine).abs().max(1.0e-300);
            eprintln!(
                "periodic open-shell response frozen third {label} {name}: Jet {value:+.12e}, Richardson {richardson:+.12e}, \
                 |Δ| {delta:.3e}, ratio {ratio:.3}"
            );
            assert!(value.abs() > 1.0e-4, "{label} {name}: vacuous {value:.3e}");
            assert!(
                delta <= 1.0e-8 * value.abs(),
                "{label} {name}: Jet {value:+.12e} vs Richardson {richardson:+.12e}"
            );
            // A resolved truncation must be second order.
            if (value - coarse).abs() > 1.0e-9 * value.abs() {
                assert!(
                    (3.5..=4.5).contains(&ratio),
                    "{label} {name}: Richardson ratio {ratio:.3} outside [3.5, 4.5]"
                );
            }
        }
    }
}

/// The THIRD and FOURTH density derivatives the `2n+1` / `2n+2` assemblies
/// read on a CELL — production `unrestricted_g_bilinear` /
/// `restricted_g_bilinear` and `restricted_h_trilinear` — against the
/// density-Jet functional's own `(X, Y, Z)` and `(X, Y, Z, W)` coefficients,
/// on the open-shell NH2 cell and the closed-shell NaCl cell.
///
/// Until the D4 SCF-charge arm of both kernels summed the HOME
/// cell only (`iat != jat`), while the SCF potential and the second-order
/// kernel sum the 60-bohr lattice with self-images: the NH2 cell's `g` was
/// off by 1.7e-2 relative, which surfaced as a ~1e-6 defect of the periodic
/// cubic force constants (open AND closed shell) and was invisible to every
/// molecular gate and to the pair-object gates, which stop at second order.
#[test]
fn the_third_and_fourth_density_derivatives_on_a_cell_are_the_functionals() {
    use crate::jet::builder::JetDirections;
    use crate::response::fourth_kernel::restricted_h_trilinear;
    use crate::response::third_derivative::{SpinDensities, unrestricted_g_bilinear};
    let calculator = calculator();
    let mut options = options();
    options.include_aes = false;
    let field = || Direction::Field([0.0; 3]);
    let dirs = JetDirections::new(vec![field(), field(), field(), field()], 4).expect("dirs");
    fn d4_third(frozen: &crate::response::strain_frozen::FrozenEnergy<Jet<4, 4, 70>>) -> f64 {
        frozen
            .sectors
            .iter()
            .find(|sector| sector.name == "charge.d4")
            .map(|sector| sector.energy.derivative(&[1, 1, 1, 0]).expect("(1,1,1,0)"))
            .unwrap_or(0.0)
    }
    let check = |label: &str, what: &str, jet: f64, production: f64, d4: f64| {
        let delta = (jet - production).abs();
        eprintln!(
            "periodic open-shell response (g) {label} {what}: functional {jet:+.12e}, production {production:+.12e}, \
             |Δ| {delta:.3e} (relative {:.3e}); the D4 sector alone {d4:+.3e}",
            delta / production.abs().max(1.0e-300)
        );
        assert!(
            production.abs() > 1.0e-6,
            "{label} {what}: vacuous {production:.3e}"
        );
        assert!(
            delta <= 1.0e-10 * production.abs(),
            "{label} {what}: {jet:+.12e} vs production {production:+.12e}"
        );
    };

    // Open shell: the NH2 radical in the compact cell.
    let cell = nh2_cell();
    let generated = calculator
        .generate_scf_state(&cell, options.clone())
        .expect("UHF SCF");
    let p_alpha = generated.electronic_state.alpha_density.clone().expect("α");
    let p_beta = generated.electronic_state.beta_density.clone().expect("β");
    let mut total = p_alpha.clone();
    total.add_assign(&p_beta).expect("shape");
    let nao = total.nrows();
    let spin = |seed: u64| (direction(nao, seed), direction(nao, seed + 1));
    let ((xa, xb), (ya, yb), (za, zb), (wa, wb)) = (spin(7), spin(21), spin(37), spin(53));
    let context = FrozenContext::gather(&calculator, &cell, &options, &generated, &total)
        .expect("open-shell frozen context");
    let geometry = context
        .seed()
        .seed_route_a::<4, 4, 70>(&dirs)
        .expect("Route-A seed");
    let (alpha_jet, beta_jet) = context
        .spin_density_jets::<4, 4, 70>(&[
            (0, &xa, &xb),
            (1, &ya, &yb),
            (2, &za, &zb),
            (3, &wa, &wb),
        ])
        .expect("spin density Jets");
    let frozen = context
        .on_seed_with_spin_densities(&geometry, &alpha_jet, &beta_jet)
        .expect("open-shell functional");
    let (g_alpha, g_beta) = unrestricted_g_bilinear(
        &generated.electronic_state,
        &generated.scc_potential,
        &options,
        SpinDensities {
            alpha: &p_alpha,
            beta: &p_beta,
        },
        SpinDensities {
            alpha: &xa,
            beta: &xb,
        },
        SpinDensities {
            alpha: &ya,
            beta: &yb,
        },
    )
    .expect("production g");
    let d4 = d4_third(&frozen);
    check(
        "NH2 cell",
        "E3[X,Y,Z] vs Σσ⟨Z^σ, g_σ[X,Y]⟩",
        frozen.total.derivative(&[1, 1, 1, 0]).expect("(1,1,1,0)"),
        za.trace_product(&g_alpha).expect("shape") + zb.trace_product(&g_beta).expect("shape"),
        d4,
    );
    assert!(
        d4.abs() > 1.0e-4,
        "NH2 cell: the D4 arm is not exercised ({d4:.3e})"
    );
    let total_of = |a: &Matrix, b: &Matrix| {
        let mut out = a.clone();
        out.add_assign(b).expect("shape");
        out
    };
    let h = restricted_h_trilinear(
        &generated.electronic_state,
        &generated.scc_potential,
        &options,
        &total_of(&xa, &xb),
        &total_of(&ya, &yb),
        &total_of(&za, &zb),
    )
    .expect("production h");
    check(
        "NH2 cell",
        "E4[X,Y,Z,W] vs ⟨W, h[X,Y,Z]⟩",
        frozen.total.derivative(&[1, 1, 1, 1]).expect("(1,1,1,1)"),
        total_of(&wa, &wb).trace_product(&h).expect("shape"),
        d4,
    );

    // Closed shell: the NaCl pair in its cell.
    let crystal = nacl_cell();
    let (generated, density) = converged(&calculator, &crystal, &options);
    let nao = density.nrows();
    let (x, y, z, w) = (
        direction(nao, 7),
        direction(nao, 21),
        direction(nao, 37),
        direction(nao, 53),
    );
    let context = FrozenContext::gather(&calculator, &crystal, &options, &generated, &density)
        .expect("closed-shell frozen context");
    let geometry = context
        .seed()
        .seed_route_a::<4, 4, 70>(&dirs)
        .expect("Route-A seed");
    let density_jet = context
        .density_jet::<4, 4, 70>(&[(0, &x), (1, &y), (2, &z), (3, &w)])
        .expect("density Jet");
    let frozen = context
        .on_seed_with_density(&geometry, &density_jet)
        .expect("closed-shell functional");
    let g = restricted_g_bilinear(
        &generated.electronic_state,
        &generated.scc_potential,
        &options,
        &x,
        &y,
    )
    .expect("production g");
    let d4 = d4_third(&frozen);
    check(
        "NaCl cell",
        "E3[X,Y,Z] vs ⟨Z, g[X,Y]⟩",
        frozen.total.derivative(&[1, 1, 1, 0]).expect("(1,1,1,0)"),
        z.trace_product(&g).expect("shape"),
        d4,
    );
    let h = restricted_h_trilinear(
        &generated.electronic_state,
        &generated.scc_potential,
        &options,
        &x,
        &y,
        &z,
    )
    .expect("production h");
    check(
        "NaCl cell",
        "E4[X,Y,Z,W] vs ⟨W, h[X,Y,Z]⟩",
        frozen.total.derivative(&[1, 1, 1, 1]).expect("(1,1,1,1)"),
        w.trace_product(&h).expect("shape"),
        d4,
    );
}

// ---------------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------------

/// What stays refused on a cell is refused by name before any work: a
/// finite field (the periodic electric-field response, the d/dk field). The per-spin entry on a CLOSED-shell
/// cell state is an input error (it needs both spin densities), not a
/// roadmap refusal: since the periodic open-shell response the open-shell cell is carried and gated by
/// `the_per_spin_pair_object_on_an_open_shell_cell_matches_three_references`.
#[test]
fn the_field_entry_on_a_cell_is_refused_by_name() {
    let calculator = calculator();
    let options = options();
    let cell = nacl_cell();
    let (generated, density) = converged(&calculator, &cell, &options);
    let nao = density.nrows();
    let x = direction(nao, 3);
    let engine = FrozenKernelJet::new(&calculator, &cell, &options, &generated, &density);
    let error = engine
        .fock_p_directions_unrestricted(&unit(2, 0), &unit(2, 1), &x, &x)
        .expect_err("the per-spin entry on a closed-shell cell state");
    assert!(matches!(&error, GxtbError::InvalidInput(_)), "{error}");
    let mut field_options = options.clone();
    field_options.electric_field = Some([0.0, 0.0, 1.0e-3]);
    let field_engine =
        FrozenKernelJet::new(&calculator, &cell, &field_options, &generated, &density);
    for error in [
        field_engine
            .fock_p_coordinates(0, 1, &x)
            .expect_err("a finite field on a cell"),
        field_engine
            .frozen_triple(&unit(2, 0), &unit(2, 1), &unit(2, 2))
            .expect_err("a finite field on a cell"),
    ] {
        assert!(
            matches!(&error, GxtbError::NotImplemented { stage, .. } if stage.starts_with("the periodic electric-field response")),
            "{error}"
        );
    }
}
