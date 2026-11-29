// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! DFPT step 3 (the q-phased kernel, design §3) acceptance gates on the PUBLIC API: the
//! q-phased Route B kernel `K_q` on a BvK k stack, held to the operator
//! identities of design §3 (iii)/(iv) at a genuinely COMPLEX phase, plus the
//! real-phase structure at `q = 0` / `q = ½` (stated as structurally blind
//! to a conjugation error) and the typed refusals.
//!
//! The production-kernel comparisons — gate (i) at `q = 0` and gate (ii),
//! the phase-twist supercell identity at `q = ¼` — need the crate-private
//! production kernel and live in `cargo test --lib dfpt::kernel_q`.

use faer::c64;
use gxtb_rs::dfpt::ground_state::BlochGroundState;
use gxtb_rs::dfpt::kernel_q::{QPairSystem, RouteBKernel};
use gxtb_rs::dfpt::phased::PhasedHomeRow;
use gxtb_rs::error::GxtbError;
use gxtb_rs::molecule::Atom;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::supercell::build_supercell;
use gxtb_rs::response::solver::Density;
use gxtb_rs::{GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Molecule, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// The polar LiH chain (lattice constant 8 bohr along x, vacuum in y/z): an
/// insulator whose atoms carry dipoles and quadrupoles, so every production
/// sector of the kernel is exercised.
fn lithium_hydride_chain() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [3.0, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("LiH chain")
    .with_cell(Lattice::new([[8.0, 0.0, 0.0], [0.0, 16.0, 0.0], [0.0, 0.0, 16.0]]).expect("cell"))
}

struct Fixture {
    options: GeneratedScfOptions,
    state: GeneratedScfState,
    supercell: Molecule,
    replication: [usize; 3],
    ground: BlochGroundState,
}

fn fixture(replication: [usize; 3]) -> Fixture {
    let calc = calculator();
    let supercell = build_supercell(&lithium_hydride_chain(), replication).expect("supercell");
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    let state = calc
        .generate_scf_state(&supercell.molecule, options.clone())
        .expect("supercell SCF");
    let ground = BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)
        .expect("Bloch ground state");
    Fixture {
        options,
        state,
        supercell: supercell.molecule,
        replication,
        ground,
    }
}

fn kernel(fx: &mut Fixture, q: [f64; 3]) -> RouteBKernel {
    RouteBKernel::build(
        &mut fx.state,
        &fx.supercell,
        fx.replication,
        &fx.options,
        &fx.ground,
        q,
    )
    .expect("Route B kernel")
}

fn density_max(density: &Density<c64>) -> (f64, f64) {
    let mut scale = 0.0f64;
    let mut imag = 0.0f64;
    for block in density.k_blocks(0).unwrap() {
        for i in 0..block.nrows() {
            for j in 0..block.ncols() {
                scale = scale.max(block[(i, j)].norm());
                imag = imag.max(block[(i, j)].im.abs());
            }
        }
    }
    (scale, imag)
}

/// design §3 gates (iii) and (iv) at `q = ¼` on a `[4,1,1]` torus, where the
/// phases are `±i`: self-adjointness of `D + K̃_q` in the signed-occupation
/// metric on two probes of the physical sector (each checked to be
/// q-symmetric and genuinely complex, with the antiresonant block stored and
/// nonzero — trap 1), positive curvature, and `K_q[iX] = i K_q[X]`.
#[test]
fn the_q_phased_kernel_is_self_adjoint_and_real_linear_at_a_quarter_zone_q() {
    let mut fx = fixture([4, 1, 1]);
    let q = [0.25, 0.0, 0.0];
    let kq = kernel(&mut fx, q);
    let summary = kq.summary();
    eprintln!("sectors: {summary:?}");
    assert!(
        summary.charge && summary.d4 && summary.aes,
        "a Coulomb sector is off: {summary:?}"
    );
    assert!(
        summary.exchange_direct && summary.exchange_lambda && summary.exchange_vsh,
        "an exchange channel is off: {summary:?}"
    );
    let pairs = QPairSystem::build(&fx.ground, q).expect("(k+q, k) system");
    assert!(pairs.stores_antiresonant());
    let layout = kq.layout().clone();
    let x = pairs.synthetic_symmetric_amplitude(&layout, 11).expect("X");
    let y = pairs.synthetic_symmetric_amplitude(&layout, 12).expect("Y");
    for (label, probe) in [("X", &x), ("Y", &y)] {
        let b = pairs
            .home_row_density(&layout, probe)
            .expect("density image");
        let (defect, scale) = b.q_symmetry_defect();
        eprintln!(
            "probe {label}: q-symmetry defect {:.3e}, imaginary fraction {:.3}",
            defect / scale,
            b.max_imag() / scale
        );
        assert!(scale > 1.0e-6, "probe {label} vanished");
        assert!(
            defect <= 1.0e-12 * scale,
            "probe {label} left the q-symmetric sector"
        );
        assert!(
            b.max_imag() > 0.1 * scale,
            "probe {label} is real — vacuous at q = ¼"
        );
        let anti: f64 = probe.blocks[0]
            .iter()
            .map(|block| {
                let a = block
                    .antiresonant
                    .as_ref()
                    .expect("stored antiresonant block");
                (0..a.nrows())
                    .flat_map(|i| (0..a.ncols()).map(move |j| a[(i, j)].norm()))
                    .fold(0.0f64, f64::max)
            })
            .fold(0.0f64, f64::max);
        assert!(
            anti > 1.0e-6,
            "probe {label}: the antiresonant block is empty"
        );
    }

    let mut closure = |density: &Density<c64>| kq.apply(density);
    let report = pairs
        .conformance(&mut closure, &x, &y)
        .expect("conformance");
    let norms = pairs.weighted_norm(&x).unwrap() * pairs.weighted_norm(&y).unwrap();
    let asymmetry = (report.x_ay - report.ax_y).abs();
    eprintln!(
        "GATE (iii) q=¼ [4,1,1]: ⟨X,AY⟩ = {:.12e}, ⟨AX,Y⟩ = {:.12e}, |Δ| = {asymmetry:.3e} \
         against ‖X‖‖Y‖ = {norms:.3e} (rel {:.3e}); curvatures {:.6e} / {:.6e}",
        report.x_ay,
        report.ax_y,
        asymmetry / norms,
        report.curvature_x,
        report.curvature_y
    );
    assert!(report.x_ay.abs() > 1.0e-8, "vacuous pairing");
    assert!(
        asymmetry <= 1.0e-9 * norms,
        "D + K̃_q is not self-adjoint: {asymmetry:.3e}"
    );
    assert!(report.curvature_x > 0.0 && report.curvature_y > 0.0);

    let ix = pairs.scaled(&x, c64::new(0.0, 1.0)).unwrap();
    let kx = kq.apply(&pairs.delta_density(&x).unwrap()).unwrap();
    let kix = kq.apply(&pairs.delta_density(&ix).unwrap()).unwrap();
    let (scale, imag) = density_max(&kx);
    let mut worst = 0.0f64;
    for (a, b) in kx
        .k_blocks(0)
        .unwrap()
        .iter()
        .zip(kix.k_blocks(0).unwrap().iter())
    {
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                worst = worst.max((b[(i, j)] - c64::new(0.0, 1.0) * a[(i, j)]).norm());
            }
        }
    }
    eprintln!(
        "GATE (iv) q=¼: worst |K[iX] − iK[X]| = {worst:.3e} against {scale:.3e} (|Im K[X]| \
         {imag:.3e})"
    );
    assert!(scale > 1.0e-8);
    assert!(imag > 0.1 * scale, "the kernel image is real — vacuous");
    assert!(
        worst <= 1.0e-13 * scale,
        "K_q is not real-linear: {worst:.3e}"
    );
}

/// At `q = 0` and `q = ½` every phase is `±1`: a REAL probe must give a real
/// response, the `q = 0` layout stores no antiresonant block and the `q = ½`
/// one does. This is the structure the real-phase points can show — and,
/// as design §15(d) records, all they can show: a conjugated phase is
/// invisible here, which is why the gate above runs at `q = ¼`.
#[test]
fn real_phase_wavevectors_keep_a_real_probe_real() {
    let mut fx = fixture([2, 1, 1]);
    for (q, stores_antiresonant) in [([0.0, 0.0, 0.0], false), ([0.5, 0.0, 0.0], true)] {
        let kq = kernel(&mut fx, q);
        let pairs = QPairSystem::build(&fx.ground, q).expect("(k+q, k) system");
        assert_eq!(
            pairs.stores_antiresonant(),
            stores_antiresonant,
            "q = {q:?}"
        );
        let layout = kq.layout().clone();
        let torus = layout.torus();
        let nao = layout.nao();
        // A real q-symmetric family `X(T) = A(T) + s(T) A(−T)ᵀ` with the INTEGER
        // sign `s(T) = e^{iq·T} = (−1)^{2 q·n}` of a real-phase q, formed without
        // trigonometry so the probe is EXACTLY real: `e^{iπ}` in floating point
        // is `−1 + 1.2e-16 i`, and building the probe through `q_partner` would
        // leave that crumb in it. The kernel's own (trigonometric) partner must
        // still agree with this sign to round-off — asserted below.
        let a = |cell: usize, i: usize, j: usize| -> f64 {
            (((cell * 5 + i * 7 + j * 11) % 13) as f64 - 6.0) * 1.0e-3
        };
        let mut probe = PhasedHomeRow::zeros(&layout);
        for cell in 0..layout.cells() {
            let n = torus.indices(cell);
            let turns: f64 = (0..3).map(|axis| q[axis] * n[axis] as f64).sum();
            let half_turns = (2.0 * turns).round();
            assert!(
                (2.0 * turns - half_turns).abs() <= 1.0e-12,
                "q = {q:?} is not a real-phase wavevector on this torus (cell {n:?})"
            );
            let sign = if (half_turns as i64).rem_euclid(2) == 0 {
                1.0
            } else {
                -1.0
            };
            let source = torus.negate(cell);
            for i in 0..nao {
                for j in 0..nao {
                    probe.set(
                        cell,
                        i,
                        j,
                        c64::new(a(cell, i, j) + sign * a(source, j, i), 0.0),
                    );
                }
            }
        }
        assert_eq!(
            probe.max_imag(),
            0.0,
            "the integer-sign probe is not exactly real"
        );
        let (defect, scale) = probe.q_symmetry_defect();
        eprintln!(
            "q = {q:?}: integer-sign probe vs the kernel's q_partner: defect {defect:.3e} \
             against {scale:.3e}"
        );
        assert!(scale > 1.0e-4, "vacuous probe at q = {q:?}");
        assert!(
            defect <= 1.0e-15 * scale,
            "the kernel's e^{{iq·T}} disagrees with the integer sign (−1)^(2q·n) at q = {q:?}: \
             {defect:.3e}"
        );
        let image = kq.apply_home_row(&probe).expect("K_q");
        eprintln!(
            "q = {q:?}: imaginary residue {:.3e} against {:.3e}",
            image.max_imag(),
            image.max_abs()
        );
        assert!(image.max_abs() > 1.0e-6, "vacuous image at q = {q:?}");
        assert!(image.max_imag() <= 1.0e-13 * image.max_abs());
    }
}

/// Typed refusals: an incommensurate `q` (Route A, incommensurate q) and a density image
/// outside the q-symmetric sector.
#[test]
fn incommensurate_q_and_off_sector_images_are_refused() {
    let mut fx = fixture([2, 1, 1]);
    let error = RouteBKernel::build(
        &mut fx.state,
        &fx.supercell,
        fx.replication,
        &fx.options,
        &fx.ground,
        [0.25, 0.0, 0.0],
    )
    .expect_err("q = ¼ is incommensurate with [2,1,1]");
    eprintln!("incommensurate refusal: {error}");
    assert!(matches!(error, GxtbError::InvalidInput(_)));

    let kq = kernel(&mut fx, [0.5, 0.0, 0.0]);
    let layout = kq.layout().clone();
    let mut raw = PhasedHomeRow::zeros(&layout);
    for cell in 0..layout.cells() {
        for i in 0..layout.nao() {
            for j in 0..layout.nao() {
                let value = (((cell * 3 + i * 5 + j * 7) % 11) as f64 - 5.0) * 1.0e-3;
                raw.set(cell, i, j, c64::new(value, 0.5 * value));
            }
        }
    }
    assert!(raw.q_symmetry_defect().0 > 1.0e-4);
    let error = kq.apply_home_row(&raw).expect_err("off-sector image");
    eprintln!("off-sector refusal: {error}");
    assert!(error.to_string().contains("q-symmetric"));
}
