// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §11 (periodic NN-xTB) follow-up: the PERIODIC legs of the analytic `∂E/∂Δp`
//! (`nn::adjoint_analytic` under a cell).
//!
//! The molecular adjoint was gated. What this file gates is the
//! part that is genuinely new under a cell — that every leg calls the PERIODIC
//! production sibling instead of the molecular one:
//!
//! | leg | periodic sibling now called |
//! |---|---|
//! | `h0_selfenergy`, `h0_selfenergy_cn` | the band fold's own shell-level adjoint (`integrals::periodic_band_shell_level_adjoint`) |
//! | `repulsion_alpha`, `repulsion_zeff` | the image-summed kernel matrix `repulsion_matrix_images` |
//! | `aes_dipole_scale` | `aes_atomic_multipole_dipole_scale_adjoint_periodic` |
//! | `hubbard`, `shell_hubbard` | the Ewald LR + short-range image `∂γ₂/∂η`, the image-summed `∂τ₃/∂η` |
//! | `hubbard` (exchange), `fock_cscale` | the SOFTMIN image blend of `∂γ_MFX/∂w` and `∂κ/∂coeff` |
//! | `increment`, `hubbard_derivs`, `spin_scale` | unchanged — their chains read only state quantities that are already periodic |
//!
//! Three gates, each catching a different class of defect:
//!
//!  * **(a) against the re-converged periodic SCF.** Every class is compared
//!    with `nn::adjoint`'s exact central difference of the FULLY RE-CONVERGED
//!    periodic energy, under the design §15(b) Richardson arbitration. This is
//!    the gate that fails if any leg is still the molecular assembly: a
//!    dropped image sum is an O(1) share of the answer, not a rounding
//!    difference.
//!  * **(b) the large-box limit.** As the cell grows, the periodic adjoint
//!    must CONVERGE to the molecular one. This catches the opposite error — a
//!    periodic leg that double-counts the home cell, or that adds an image
//!    contribution where there is no neighbour to interact with. Measured over
//!    a box sweep rather than asserted at one size, because the deviation at
//!    any finite box is physical (the converged DENSITY differs) while the
//!    convergence is the identity.
//!  * **(c) supercell replication.** A `[2,1,1]` replica's adjoint must be the
//!    primitive one on EVERY copy, and its per-class sum exactly twice the
//!    primitive sum. This catches an adjoint that is right in total but
//!    attributed to the wrong atom.
//!
//! Calibration: the measuring tests are `#[ignore]`; run one with
//! `cargo test --release --test nn_periodic_adjoint -- --ignored --nocapture <name>`.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::nn::{
    ANALYTIC_CLASSES, NnParameterShifts, analytic_energy_gradient, class, energy_at,
    loss_gradient_with,
};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::periodic::Lattice;

/// Shells per atom in every shift table here (the registry's per-shell
/// layout width).
const SHELLS_PER_ATOM: usize = 4;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn options() -> GeneratedScfOptions {
    GeneratedScfOptions::default()
}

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

/// The water crystal of `tests/phonon.rs`: a genuinely dense triclinic cell
/// (7.0 / 7.1 / 6.9 bohr edges with off-diagonal tilts), so every image sum in
/// the table above carries a resolvable contribution rather than decaying to
/// the molecular answer.
fn water_crystal() -> Molecule {
    Molecule::new(water_atoms(), 0).expect("water").with_cell(
        Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"),
    )
}

/// The same molecule in a cubic box of the given edge.
fn water_in_a_box(edge: f64) -> Molecule {
    Molecule::new(water_atoms(), 0).expect("water").with_cell(
        Lattice::new([[edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]]).expect("box"),
    )
}

fn water_molecule() -> Molecule {
    Molecule::new(water_atoms(), 0).expect("water")
}

/// A `[2,1,1]` replica of `primitive`, atoms ordered `(copy, atom)`: the
/// first `nat` entries are copy 0, the next `nat` copy 1 translated by `a₁`.
fn replicate_211(primitive: &Molecule) -> Molecule {
    let cell = primitive.cell().expect("periodic");
    let vectors = *cell.vectors();
    let base: Vec<Atom> = primitive.atoms().to_vec();
    let mut atoms = Vec::with_capacity(2 * base.len());
    for copy in 0..2 {
        for atom in &base {
            atoms.push(Atom {
                atomic_number: atom.atomic_number,
                position: [
                    atom.position[0] + vectors[0][0] * copy as f64,
                    atom.position[1] + vectors[0][1] * copy as f64,
                    atom.position[2] + vectors[0][2] * copy as f64,
                ],
            });
        }
    }
    let doubled = [
        [
            2.0 * vectors[0][0],
            2.0 * vectors[0][1],
            2.0 * vectors[0][2],
        ],
        vectors[1],
        vectors[2],
    ];
    Molecule::new(atoms, 0)
        .expect("supercell")
        .with_cell(Lattice::new(doubled).expect("supercell cell"))
}

/// `max |a − b|` and `max |a|` over one class's column.
fn compare(a: &[f64], b: &[f64]) -> (f64, f64) {
    let worst = a
        .iter()
        .zip(b.iter())
        .fold(0.0_f64, |worst, (x, y)| worst.max((x - y).abs()));
    let scale = a.iter().fold(0.0_f64, |worst, x| worst.max(x.abs()));
    (worst, scale)
}

/// The PERIODIC analytic adjoint agrees, class by class, with the
/// Richardson-arbitrated central difference of the fully re-converged periodic
/// SCF.
///
/// The finite-difference route (`nn::adjoint::loss_gradient_with` driving
/// `nn::adjoint::energy_at`) shares no code below the SCF with the analytic
/// one: it re-converges the periodic density at `x ± h` and differences the
/// total energy. A leg that is still the MOLECULAR assembly therefore shows up
/// here as a fraction of the answer, not as a rounding difference.
///
/// Cost: 2 SCF solves per shifted slot per step size, three step sizes for the
/// arbitration, over the eleven analytic classes of a 3-atom cell.
///
/// `cargo test --release --test nn_periodic_adjoint -- --ignored --nocapture \
///  every_periodic_class_matches_the_reconverged_finite_difference`
#[test]
#[ignore = "runtime: ~3 x 2 x (slots) periodic SCF solves on the 3-atom water crystal; see \
            the test doc for the calibration command"]
fn every_periodic_class_matches_the_reconverged_finite_difference() {
    let calculator = calculator();
    let molecule = water_crystal();
    let options = options();
    let shifts = NnParameterShifts::zeros(molecule.len(), SHELLS_PER_ATOM);

    let analytic = analytic_energy_gradient(&calculator, &molecule, &options, &shifts).expect(
        "the periodic analytic adjoint must be accepted after the periodic NN-xTB follow-up",
    );

    // The FD route at three step FRACTIONS: `loss_gradient_with` scales the
    // raw step by the class's own linear range, so halving the fraction halves
    // every class's step and the ratio below is the design §15(b) one.
    //
    // The coarse fraction is CALIBRATED, not guessed. At `4e-2` the Richardson
    // extrapolation's own `O(h⁴)` residual is what the comparison measures: it
    // came out at a systematic `8.6e-8 … 1.1e-7` RELATIVE on every class at
    // once (h0_selfenergy 8.639e-8, h0_selfenergy_cn 8.636e-8, hubbard
    // 8.112e-8, shell_hubbard 1.097e-7) — the same number for columns three
    // orders of magnitude apart, which is the signature of a truncation term,
    // not of a leg that is wrong. Halving it drops that residual by ~16x while
    // only doubling the FD noise.
    let coarse = 2.0e-2_f64;
    let fd: Vec<NnParameterShifts> = [coarse, 0.5 * coarse, 0.25 * coarse]
        .iter()
        .map(|&fraction| {
            loss_gradient_with(&shifts, fraction, ANALYTIC_CLASSES, |probe| {
                energy_at(&calculator, &molecule, &options, probe)
            })
            .expect("finite-difference adjoint")
        })
        .collect();

    let mut gated = 0usize;
    let mut vacuous: Vec<&str> = Vec::new();
    for id in ANALYTIC_CLASSES {
        let entry = class(id).expect("registry row");
        let (Some(have), Some(d_h), Some(d_h2), Some(d_h4)) = (
            analytic.raw(id),
            fd[0].raw(id),
            fd[1].raw(id),
            fd[2].raw(id),
        ) else {
            continue;
        };
        // Richardson per slot, then the comparison against the extrapolated
        // value — the finest difference alone still carries its own O(h²).
        let mut richardson = vec![0.0; d_h.len()];
        let mut worst_ratio_gap = 0.0_f64;
        let mut arbitrated = 0usize;
        let mut column_scale = 0.0_f64;
        for slot in 0..d_h.len() {
            richardson[slot] = (4.0 * d_h2[slot] - d_h[slot]) / 3.0;
            column_scale = column_scale.max(have[slot].abs());
        }
        for slot in 0..d_h.len() {
            let numerator = d_h[slot] - d_h2[slot];
            let denominator = d_h2[slot] - d_h4[slot];
            // A slot whose successive differences are already at the SCF's own
            // noise carries no ratio information; it is reported, never
            // arbitrated on noise.
            if denominator.abs() <= 1.0e-12 * column_scale.max(1.0e-12) {
                continue;
            }
            let ratio = numerator / denominator;
            arbitrated += 1;
            println!(
                "  [{}] slot {slot}: analytic {:.10e}  D_h {:.10e}  D_h/2 {:.10e}  \
                 D_h/4 {:.10e}  richardson {:.10e}  ratio {ratio:.6}",
                entry.id, have[slot], d_h[slot], d_h2[slot], d_h4[slot], richardson[slot]
            );
            assert!(
                (3.5..=4.5).contains(&ratio),
                "{}: slot {slot} has step-halving ratio {ratio} outside [3.5, 4.5] — the FD \
                 reference is not in its h² regime, so it cannot arbitrate anything",
                entry.id
            );
            worst_ratio_gap = worst_ratio_gap.max((ratio - 4.0).abs());
        }
        let (worst, scale) = compare(have, &richardson);
        println!(
            "[{}] max|analytic| {scale:.10e}, worst |analytic - richardson| {worst:.6e} \
             (relative {:.3e}), arbitrated slots {arbitrated}/{}",
            entry.id,
            if scale > 0.0 { worst / scale } else { 0.0 },
            d_h.len()
        );
        if scale <= 1.0e-12 {
            vacuous.push(entry.id);
            continue;
        }
        gated += 1;
        assert!(
            worst <= 1.0e-7 * scale,
            "{}: the PERIODIC analytic adjoint disagrees with the re-converged periodic FD \
             by {worst:.6e} against 1e-7 x max|g| = {:.6e} — a leg is still the molecular \
             assembly",
            entry.id,
            1.0e-7 * scale
        );
    }
    println!("gated classes: {gated}; identically-zero columns: {vacuous:?}");
    assert!(
        gated >= 8,
        "only {gated} of the eleven analytic classes carried a resolvable periodic column, so \
         this gate covers less than it claims (zero columns: {vacuous:?})"
    );
}

/// The large-box limit: as the cell grows, the PERIODIC adjoint converges to
/// the MOLECULAR one — measured over a box sweep, not asserted at one size.
///
/// This is the periodic legs' consistency check in the direction the FD gate
/// cannot see: the FD route re-converges the SAME periodic SCF, so a leg that
/// double-counted the home cell in BOTH the energy and the adjoint would agree
/// with it. Here the reference is a different assembly entirely.
///
/// **The limit is not a zero at any finite box, and the gate does not claim it
/// it is.** The periodic γ₂ is an Ewald long-range sum plus a short-range
/// difference, τ₃ and the repulsion are image sums, and the MFX γ is a softmin
/// image blend: at any finite edge the CONVERGED DENSITY itself differs from
/// the molecular one, which is why `hubbard_derivs` — whose chain contains no
/// periodic-specific code at all, only state quantities — moves too. The
/// identity is therefore the CONVERGENCE, asserted as (i) a monotone decrease
/// of the worst deviation across the sweep and (ii) a threshold at the largest
/// box, both calibrated on the measurement printed below.
///
/// `cargo test --release --test nn_periodic_adjoint -- --ignored --nocapture \
///  the_large_box_limit_converges_to_the_molecular_adjoint`
#[test]
#[ignore = "runtime: one molecular and four periodic SCF solves on a 3-atom system plus their \
            analytic adjoints; see the test doc for the calibration command"]
fn the_large_box_limit_converges_to_the_molecular_adjoint() {
    let calculator = calculator();
    let options = options();
    let shifts = NnParameterShifts::zeros(3, SHELLS_PER_ATOM);

    let molecular = analytic_energy_gradient(&calculator, &water_molecule(), &options, &shifts)
        .expect("molecular adjoint");

    let edges = [30.0_f64, 40.0, 60.0, 90.0];
    let mut worst_per_edge = Vec::with_capacity(edges.len());
    for &edge in &edges {
        let boxed = analytic_energy_gradient(&calculator, &water_in_a_box(edge), &options, &shifts)
            .expect("periodic adjoint in a box");
        let mut worst_relative = 0.0_f64;
        let mut compared = 0usize;
        for id in ANALYTIC_CLASSES {
            let (Some(mol), Some(per)) = (molecular.raw(id), boxed.raw(id)) else {
                continue;
            };
            let (worst, scale) = compare(mol, per);
            let relative = if scale > 0.0 { worst / scale } else { 0.0 };
            println!(
                "  [edge {edge:.0}] [{id}] molecular max {scale:.10e}, |periodic - molecular| \
                 {worst:.6e} (relative {relative:.3e})"
            );
            if scale <= 1.0e-12 {
                continue;
            }
            compared += 1;
            worst_relative = worst_relative.max(relative);
        }
        assert!(
            compared >= 8,
            "only {compared} classes were non-vacuous at edge {edge}"
        );
        println!("[edge {edge:.0}] worst relative deviation {worst_relative:.6e}");
        worst_per_edge.push(worst_relative);
    }

    for window in worst_per_edge.windows(2) {
        assert!(
            window[1] < window[0],
            "the large-box deviation is not decreasing: {:.6e} -> {:.6e}. The periodic legs \
             are supposed to REDUCE to the molecular ones as the images move away; a \
             deviation that stops falling means one of them carries a box-independent term",
            window[0],
            window[1]
        );
    }
    let limit = *worst_per_edge.last().expect("one edge");
    let reduction = worst_per_edge[0] / limit;
    println!(
        "large-box limit: {worst_per_edge:?} over edges {edges:?}, reduction 30->90 \
         {reduction:.1}x"
    );
    // CALIBRATED from the measurement, not chosen: the worst relative deviation
    // runs 3.129e-3 (30 bohr) → 1.322e-3 (40) → 3.926e-4 (60) → 1.164e-4 (90),
    // a 26.9x reduction. The deviation at any FINITE box is physical — the
    // periodic γ₂ is an Ewald sum, τ₃ and the repulsion are image sums, so the
    // converged DENSITY itself differs from the molecular one (which is why
    // `hubbard_derivs`, whose chain has no periodic-specific code at all, moves
    // by 5.7e-5 at 90 bohr, and why `aes_dipole_scale`, the smallest column,
    // carries the worst relative number). What is an IDENTITY is that the
    // deviation falls to zero with the box, so the REDUCTION FACTOR is the gate
    // and the endpoint is its non-vacuity partner.
    assert!(
        reduction >= 10.0,
        "the large-box deviation fell by only {reduction:.2}x between a 30-bohr and a \
         90-bohr box. The periodic legs are supposed to REDUCE to the molecular ones; a \
         deviation that plateaus means one of them carries a box-independent term"
    );
    assert!(
        limit <= 5.0e-4,
        "the 90-bohr box does not reproduce the molecular adjoint: worst relative deviation \
         {limit:.6e} against 5e-4 (measured 1.164e-4)"
    );
}

/// A `[2,1,1]` replica: the adjoint is TRANSLATIONALLY INVARIANT inside the
/// supercell, and its per-class sum is twice the primitive's once the Γ-only
/// sampling is converged.
///
/// The exact expectation, stated so the gate is not a vibe.
///
/// **(i) The sharp identity, asserted.** Within ONE supercell calculation, the
/// two copies are related by a lattice translation of that very cell, so
/// `g[A + nat] = g[A]` exactly — whatever the k sampling is, because it is one
/// calculation. An adjoint that is right in TOTAL but attributed to the wrong
/// atom fails here and nowhere else.
///
/// **(ii) The sum against the primitive, measured and classified.**
/// `Σ_A g_super = 2 Σ_A g_prim` holds only when the PRIMITIVE Γ-only SCF is
/// already converged in `k`: a Γ calculation of the `[2,1,1]` cell samples two
/// k points of the primitive Brillouin zone, so on a dense crystal the two
/// calculations have genuinely different densities and the relation is false
/// by the size of the band dispersion — a property of the model, not a defect
/// of the adjoint. The gate therefore asserts it on the DISPERSION-FREE
/// fixture (water in a 30-bohr box, whose bands are flat) and prints it for
/// the dense water crystal beside it, classified.
///
/// `cargo test --release --test nn_periodic_adjoint -- --ignored --nocapture \
///  a_supercell_replica_carries_the_primitive_adjoint_on_every_copy`
#[test]
#[ignore = "runtime: four periodic SCF solves (3 and 6 atoms, twice) plus their analytic \
            adjoints; see the test doc for the calibration command"]
fn a_supercell_replica_carries_the_primitive_adjoint_on_every_copy() {
    let calculator = calculator();
    let options = options();

    for (label, primitive, assert_sum) in [
        (
            "water in a 30-bohr box (flat bands)",
            water_in_a_box(30.0),
            true,
        ),
        ("dense water crystal (7 bohr)", water_crystal(), false),
    ] {
        let supercell = replicate_211(&primitive);
        let nat = primitive.len();
        assert_eq!(supercell.len(), 2 * nat);

        let g_prim = analytic_energy_gradient(
            &calculator,
            &primitive,
            &options,
            &NnParameterShifts::zeros(nat, SHELLS_PER_ATOM),
        )
        .expect("primitive adjoint");
        let g_super = analytic_energy_gradient(
            &calculator,
            &supercell,
            &options,
            &NnParameterShifts::zeros(2 * nat, SHELLS_PER_ATOM),
        )
        .expect("supercell adjoint");

        let mut worst_translation = 0.0_f64;
        let mut worst_sum = 0.0_f64;
        let mut compared = 0usize;
        for id in ANALYTIC_CLASSES {
            let entry = class(id).expect("registry row");
            let (Some(prim), Some(sup)) = (g_prim.raw(id), g_super.raw(id)) else {
                continue;
            };
            // A GLOBAL class is one parameter shared by every copy, so there
            // is no per-copy attribution to test: its supercell slope is the
            // SUM over the two copies, `2 x` the primitive one where the bands
            // are flat, and the dispersion otherwise (as for the sums below).
            if entry.layout.is_global() {
                assert_eq!(prim.len(), sup.len());
                let scale = prim.iter().fold(0.0_f64, |worst, x| worst.max(x.abs()));
                let defect = prim
                    .iter()
                    .zip(sup)
                    .fold(0.0_f64, |worst, (p, s)| worst.max((s - 2.0 * p).abs()));
                println!(
                    "  [{label}] [{}] global: max|g_prim| {scale:.10e}; |g_super - 2 g_prim| \
                     {defect:.6e} (relative {:.3e})",
                    entry.id,
                    if scale > 0.0 {
                        defect / (2.0 * scale)
                    } else {
                        0.0
                    }
                );
                if scale > 1.0e-12 {
                    compared += 1;
                    worst_sum = worst_sum.max(defect / (2.0 * scale));
                }
                continue;
            }
            // The slot width per atom: 1 for a per-atom class, SHELLS_PER_ATOM
            // for a per-shell one — read off the table lengths, not assumed.
            let width = prim.len() / nat;
            assert_eq!(prim.len(), nat * width);
            assert_eq!(sup.len(), 2 * nat * width);
            let super_scale = sup.iter().fold(0.0_f64, |worst, x| worst.max(x.abs()));
            let prim_scale = prim.iter().fold(0.0_f64, |worst, x| worst.max(x.abs()));
            // (i) translational invariance INSIDE the supercell.
            let mut translation_defect = 0.0_f64;
            for slot in 0..prim.len() {
                translation_defect =
                    translation_defect.max((sup[prim.len() + slot] - sup[slot]).abs());
            }
            let sum_prim: f64 = prim.iter().sum();
            let sum_super: f64 = sup.iter().sum();
            let sum_defect = (sum_super - 2.0 * sum_prim).abs();
            println!(
                "  [{label}] [{}] width {width}, max|g_super| {super_scale:.10e}; \
                 translation defect {translation_defect:.6e} (relative {:.3e}); \
                 Sum_super {sum_super:.10e} vs 2 x Sum_prim {:.10e}, defect {sum_defect:.6e} \
                 (relative {:.3e})",
                entry.id,
                if super_scale > 0.0 {
                    translation_defect / super_scale
                } else {
                    0.0
                },
                2.0 * sum_prim,
                if prim_scale > 0.0 {
                    sum_defect / (2.0 * nat as f64 * prim_scale)
                } else {
                    0.0
                }
            );
            if super_scale <= 1.0e-12 {
                continue;
            }
            compared += 1;
            worst_translation = worst_translation.max(translation_defect / super_scale);
            if prim_scale > 1.0e-12 {
                worst_sum = worst_sum.max(sum_defect / (2.0 * nat as f64 * prim_scale));
            }
        }
        println!(
            "[{label}] worst relative translation defect {worst_translation:.6e}, worst \
             relative sum defect {worst_sum:.6e} over {compared} non-zero classes"
        );
        assert!(
            compared >= 8,
            "[{label}] only {compared} classes were non-vacuous"
        );
        assert!(
            worst_translation <= 1.0e-10,
            "[{label}] the supercell adjoint is not translationally invariant: worst relative \
             defect {worst_translation:.6e} against 1e-10 — the total may still be right, so \
             this is an ATTRIBUTION error"
        );
        if assert_sum {
            assert!(
                worst_sum <= 1.0e-6,
                "[{label}] the supercell adjoint does not sum to twice the primitive one on a \
                 fixture with flat bands: worst relative defect {worst_sum:.6e} against 1e-6"
            );
        } else {
            println!(
                "[{label}] the sum relation is NOT asserted here: a Gamma calculation of the \
                 [2,1,1] cell samples two k points of the primitive zone, so on a dense \
                 crystal the two densities differ by the band dispersion. Measured relative \
                 defect {worst_sum:.6e} — that number IS the dispersion, not an adjoint fault \
                 (the translation defect above, which is insensitive to k sampling, is at \
                 {worst_translation:.6e})."
            );
        }
    }
}

/// The two periodic configurations that stay refused, BY NAME.
///
/// The k-point case is built as a REAL k-point run — a `[2,1,1]` supercell of
/// the water crystal on a `[2,1,1]` grid — rather than by handing a grid to a
/// primitive cell, which the k-SCF rejects for its own (AO divisibility)
/// reason before the adjoint is ever reached. A refusal test that fires on
/// someone else's error proves nothing about this one.
#[test]
#[ignore = "runtime: one k-point SCF on a 6-atom supercell plus one Gamma open-shell SCF; \
            see the test doc for the calibration command"]
fn the_periodic_adjoint_refuses_a_k_stack_and_an_open_shell_cell() {
    let calculator = calculator();

    let supercell = replicate_211(&water_crystal());
    let mut k_options = options();
    k_options.kpoint_grid = Some([2, 1, 1]);
    let err = analytic_energy_gradient(
        &calculator,
        &supercell,
        &k_options,
        &NnParameterShifts::zeros(supercell.len(), SHELLS_PER_ATOM),
    )
    .expect_err("a k-point stack was accepted");
    println!("k-stack refusal: {err}");
    assert!(err.to_string().contains("k-point stack"), "{err}");

    let triplet = Molecule::with_charge_and_multiplicity(water_atoms(), 0, 3)
        .expect("triplet")
        .with_cell(water_crystal().cell().expect("cell").clone());
    let err = analytic_energy_gradient(
        &calculator,
        &triplet,
        &options(),
        &NnParameterShifts::zeros(triplet.len(), SHELLS_PER_ATOM),
    )
    .expect_err("an open-shell periodic state was accepted");
    println!("open-shell periodic refusal: {err}");
    assert!(
        err.to_string().contains("closed-shell under a cell"),
        "{err}"
    );
}
