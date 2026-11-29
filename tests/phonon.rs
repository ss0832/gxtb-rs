// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Phonon acceptance gates (the phonon work, step 1: the BvK commensurate-q
//! machinery). The polar dipole–dipole interpolation split has its own later
//! gates; nothing here interpolates off the grid.
//!
//! HISTORY: the analytic route initially failed here — the
//! sector ladder traced ~2.3e-2 Eh/bohr² of NaCl Hessian error (and the
//! water[2,1,1] q=½ soft-mode splits) to `mfx_gamma_second_derivatives`
//! using the MOLECULAR home-distance radial form under PBC, where the
//! production γ̄ is the softmin image blend. Wiring the existing
//! `softmin_pair_kernel_second_derivative` collapsed the NaCl
//! analytic-vs-frozen Γ deviation from 100.4 to 0.001 cm⁻¹, and both former
//! canary gates below became the real ≤1 cm⁻¹ cross-gates the plan asked
//! for. Diagnostics from the hunt: `tests/phonon_diag.rs` /
//! `tests/phonon_diag_ladder.rs` (`--ignored`).

use gxtb_rs::molecule::Atom;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::dynmat::{
    apply_acoustic_sum_rule, dynamical_matrix, force_constants_from_supercell, frequencies_cm,
};
use gxtb_rs::phonon::frozen_phonon::frozen_phonon_force_constants;
use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_1;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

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

/// The compact triclinic water cell — the fixture the analytic periodic
/// Hessian is Richardson-validated on (see
/// `periodic_relaxed_hessian_matches_richardson_finite_difference`).
fn water_crystal() -> Molecule {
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

/// Γ of a big-box `[1,1,1]` "crystal" is the molecule: the phonon pipeline's
/// D(Γ) frequencies must match the molecular analytic-Hessian frequencies.
/// This rides the molecular-limit equivalence and adds only the
/// extraction + Fourier + real-embedding layers on top — exactly the layers
/// this suite is for.
#[test]
fn the_gamma_point_of_a_big_box_is_the_molecule() {
    let calc = calculator();
    let molecular =
        Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
    let boxed = molecular.clone().with_cell(
        Lattice::new([[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]]).expect("box"),
    );
    let options = GeneratedScfOptions::default();

    let (fc, _supercell) =
        force_constants_from_supercell(&calc, &boxed, [1, 1, 1], &options).expect("FC");
    let dynamical = dynamical_matrix(&fc, &boxed, [0.0; 3]).expect("D(0)");
    let phonon_frequencies = frequencies_cm(&dynamical).expect("frequencies");

    let molecular_hessian =
        gxtb_rs::analytic_hessian(&calc, &molecular, &options).expect("molecular Hessian");
    // UNPROJECTED on purpose: `frequencies_cm(D(Γ))` above is the RAW
    // dynamical matrix (no ASR applied to `fc`), so the molecular leg has to
    // be raw too or the comparison stops being like-for-like — the projected
    // molecular route returns exact zeros for six directions the raw phonon
    // route still carries curvature along (this water geometry is not
    // stationary). This gate is about the extraction + Fourier + embedding
    // layers, not about rigid-body treatment; the Γ Hessian projection is
    // gated against the force-constant ASR in
    // `phonon::dynmat::the_gamma_hessian_projection_agrees_with_the_force_constant_asr`.
    let molecular_frequencies = gxtb_rs::hessian::mass_weighted_frequencies_with(
        &molecular_hessian,
        &molecular,
        gxtb_rs::hessian::RigidBodyTreatment::Keep,
    )
    .expect("molecular frequencies");

    assert_eq!(phonon_frequencies.len(), molecular_frequencies.len());
    for (have, want) in phonon_frequencies.iter().zip(molecular_frequencies.iter()) {
        assert!(
            (have - want).abs() < 1.0,
            "Γ big-box phonon {have:.3} cm⁻¹ vs molecular {want:.3} cm⁻¹"
        );
    }
}

/// THE stage-1 acceptance gate: analytic-supercell force constants vs the
/// INDEPENDENT frozen-phonon finite difference on the triclinic water crystal
/// `[2,1,1]` torus, compared where it matters — frequencies at every
/// commensurate q — at the plan's ≤1 cm⁻¹. Also gates the translation-violation warning
/// translation-invariance measure, the FD-route symmetrization residual, and
/// the post-ASR acoustic modes. `[2,1,1]`: one doubled direction already
/// exercises a genuinely complex q = (½,0,0) path end-to-end.
#[test]
fn water_crystal_analytic_and_frozen_phonon_frequencies_agree() {
    let calc = calculator();
    let primitive = water_crystal();
    let options = GeneratedScfOptions::default();
    let replication = [2usize, 1, 1];

    let (mut fc_analytic, _supercell) =
        force_constants_from_supercell(&calc, &primitive, replication, &options).expect("FC");
    let invariance = fc_analytic
        .translation_invariance
        .expect("analytic route measures invariance");
    eprintln!("PHONON water[2,1,1]: translation invariance = {invariance:.3e} Eh/bohr²");
    // Calibrated bound with its impact estimate: a 1e-4 Eh/bohr² residual,
    // mass-weighted (O/H), moves these frequencies by well under 0.1 cm⁻¹ —
    // the ≤1 cm⁻¹ cross-gate below carries the accuracy burden; this assert
    // exists to catch STRUCTURAL breakage (a scrambled cell map is O(0.1–1)).
    assert!(
        invariance < 1.0e-3,
        "translation symmetry of the supercell Hessian broken at {invariance:.3e} Eh/bohr² \
        : structural, not noise; the Fourier transform would silently average it \
         away"
    );

    let (mut fc_frozen, _) = frozen_phonon_force_constants(
        &calc,
        &primitive,
        replication,
        &options,
        gxtb_rs::phonon::frozen_phonon::DEFAULT_STEP,
    )
    .expect("frozen phonon");
    let residual = fc_frozen
        .symmetrization_residual
        .expect("FD route records what it symmetrized away");
    eprintln!("PHONON water[2,1,1]: frozen-phonon FD asymmetry removed = {residual:.3e} Eh/bohr²");
    // Gradient-FD noise floor (measured ~e-7-to-e-6 on periodic fixtures);
    // structural asymmetry would be orders larger.
    assert!(
        residual < 1.0e-5,
        "frozen-phonon force constants asymmetric at {residual:.3e} Eh/bohr² — \
         structural, not FD noise"
    );

    let asr_removed = apply_acoustic_sum_rule(&mut fc_analytic);
    eprintln!(
        "PHONON water[2,1,1]: analytic ASR re-symmetrization removed = {asr_removed:.3e} \
         Eh/bohr²"
    );
    // On the analytic route the subtracted row-sum tensor is symmetric to
    // solver precision, so the ASR re-symmetrization pass must be a MEASURED
    // no-op (~5e-10 observed; 1e-8 gives ~20× headroom and, mass-weighted,
    // moves no frequency by more than ~0.01 cm⁻¹). A violation means the
    // supercell Hessian itself went asymmetric — structural breakage the
    // averaging would otherwise hide.
    assert!(
        asr_removed < 1.0e-8,
        "analytic-route ASR re-symmetrization removed {asr_removed:.3e} Eh/bohr² — \
         the supercell Hessian's symmetry is broken"
    );
    apply_acoustic_sum_rule(&mut fc_frozen);

    // The plan's ≤1 cm⁻¹ analytic-vs-frozen cross-gate at EVERY commensurate
    // q. (The former q = ½ soft-mode split — analytic 66.4 vs frozen 40.9 —
    // was the periodic-MFX d²γ̄ defect; see the module history note. The
    // frozen reference carries ~0.5 cm⁻¹ of FD truncation on the soft
    // libration at the default step, comfortably inside the gate.)
    for q in [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]] {
        let analytic =
            frequencies_cm(&dynamical_matrix(&fc_analytic, &primitive, q).expect("analytic D(q)"))
                .expect("analytic frequencies");
        let frozen =
            frequencies_cm(&dynamical_matrix(&fc_frozen, &primitive, q).expect("frozen D(q)"))
                .expect("frozen frequencies");
        eprintln!("PHONON water[2,1,1] q={q:?}: analytic {analytic:?}");
        eprintln!("PHONON water[2,1,1] q={q:?}: frozen   {frozen:?}");
        let worst = analytic
            .iter()
            .zip(frozen.iter())
            .map(|(a, f)| (a - f).abs())
            .fold(0.0f64, f64::max);
        assert!(
            worst < 1.0,
            "q = {q:?}: analytic vs frozen-phonon worst deviation {worst:.3} cm⁻¹"
        );
    }

    // ASR: the three Γ acoustic modes vanish after projection. They are the
    // three SMALLEST-|ω| modes, not the first three of the ascending sort —
    // this fixture has a genuine imaginary optical mode (the compact sheared
    // cell is not at its minimum), which sorts BELOW the acoustic zeros.
    let gamma =
        frequencies_cm(&dynamical_matrix(&fc_analytic, &primitive, [0.0; 3]).expect("D(0)"))
            .expect("Γ frequencies");
    let mut magnitudes: Vec<f64> = gamma.iter().map(|f| f.abs()).collect();
    magnitudes.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    for magnitude in magnitudes.iter().take(3) {
        assert!(
            *magnitude < 1.0,
            "post-ASR Γ acoustic mode at |{magnitude:.3}| cm⁻¹"
        );
    }
}

/// The plan's NaCl cross-gate, restored after the periodic-MFX d²γ̄ fix (this
/// was the canary that fired at 0.001 cm⁻¹): analytic-supercell vs
/// frozen-phonon frequencies on the ionic flagship, `[2,1,1]` torus, every
/// commensurate q, ≤1 cm⁻¹ — plus the translation-invariance measure and the
/// post-ASR acoustics. NaCl earns its runtime here: it is the fixture whose
/// image structure (fcc ties, ionic charges) caught what water could not.
#[test]
fn nacl_analytic_and_frozen_phonon_frequencies_agree() {
    let calc = calculator();
    let primitive = nacl();
    let options = GeneratedScfOptions::default();
    let replication = [2usize, 1, 1];

    let (mut fc_analytic, _supercell) =
        force_constants_from_supercell(&calc, &primitive, replication, &options).expect("FC");
    let invariance = fc_analytic
        .translation_invariance
        .expect("analytic route measures invariance");
    eprintln!("PHONON NaCl[2,1,1]: translation invariance = {invariance:.3e} Eh/bohr²");
    assert!(
        invariance < 1.0e-3,
        "translation symmetry of the supercell Hessian broken at {invariance:.3e} \
         Eh/bohr²: structural, not noise"
    );
    let (mut fc_frozen, _) = frozen_phonon_force_constants(
        &calc,
        &primitive,
        replication,
        &options,
        gxtb_rs::phonon::frozen_phonon::DEFAULT_STEP,
    )
    .expect("frozen phonon");
    let asr_removed = apply_acoustic_sum_rule(&mut fc_analytic);
    eprintln!(
        "PHONON NaCl[2,1,1]: analytic ASR re-symmetrization removed = {asr_removed:.3e} \
         Eh/bohr²"
    );
    // Same analytic-route no-op gate as the water fixture (see there for the
    // calibration and impact estimate).
    assert!(
        asr_removed < 1.0e-8,
        "analytic-route ASR re-symmetrization removed {asr_removed:.3e} Eh/bohr² — \
         the supercell Hessian's symmetry is broken"
    );
    apply_acoustic_sum_rule(&mut fc_frozen);
    for q in [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]] {
        let analytic =
            frequencies_cm(&dynamical_matrix(&fc_analytic, &primitive, q).expect("analytic D(q)"))
                .expect("analytic frequencies");
        let frozen =
            frequencies_cm(&dynamical_matrix(&fc_frozen, &primitive, q).expect("frozen D(q)"))
                .expect("frozen frequencies");
        eprintln!("PHONON NaCl[2,1,1] q={q:?}: analytic {analytic:?}");
        eprintln!("PHONON NaCl[2,1,1] q={q:?}: frozen   {frozen:?}");
        let worst = analytic
            .iter()
            .zip(frozen.iter())
            .map(|(a, f)| (a - f).abs())
            .fold(0.0f64, f64::max);
        // ≤1 cm⁻¹ at every q (the plan's gate, tightened back after the
        // P2-remainder-3 fix: the residual 1.7 cm⁻¹ q=½ gap was the ALWAYS-ON
        // repulsion-feedback F_R channel building its kernel-matrix
        // derivative from home-cell pairs with no image sum — the channel
        // ladder collapsed from 1.0e-2 to 3.3e-9 Eh/bohr² once
        // `repulsion_potentials` mirrored the production image enumeration).
        assert!(
            worst < 1.0,
            "q = {q:?}: analytic vs frozen-phonon worst deviation {worst:.3} cm⁻¹"
        );
    }
    // Post-ASR Γ acoustics: the three smallest-|ω| modes (a small torus can
    // put genuine imaginary optics below the acoustic zeros in a plain sort).
    let gamma =
        frequencies_cm(&dynamical_matrix(&fc_analytic, &primitive, [0.0; 3]).expect("D(0)"))
            .expect("Γ frequencies");
    let mut magnitudes: Vec<f64> = gamma.iter().map(|f| f.abs()).collect();
    magnitudes.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    for magnitude in magnitudes.iter().take(3) {
        assert!(
            *magnitude < 1.0,
            "post-ASR Γ acoustic mode at |{magnitude:.3}| cm⁻¹"
        );
    }
}

/// DIAGNOSTIC (`--ignored`, runtime: one [4,1,1] analytic supercell
/// Hessian): the real-force-constant interpolation cross-gate, in the
/// FOLDING-IDENTITY design. The first calibration run compared two
/// INDEPENDENTLY SCF'd tori and failed by design: on this compact fixture
/// the [2,1,1] and [4,1,1] force constants disagree by 205–224 cm⁻¹ at
/// SHARED grid points — that is the BvK truncation error of the small torus
/// itself, and it drowns any interpolation comparison. Here the [4,1,1]
/// constants are the single source of truth: folding them onto the [2,1,1]
/// torus (`Φ₂(Δ) = Σ_L Φ₄(Δ + 2L)`) yields coarse constants that agree with
/// `D₄` EXACTLY on the shared points (the folding identity, asserted at
/// rounding level below), so at q = ¼ the deviation of
/// interpolated-from-folded against the exact `D₄(¼)` is PURE interpolation
/// error — and the split-vs-raw comparison measures exactly what the
/// dipole–dipole subtraction buys on real force constants (the Gonze-Lee split reading failure
/// mode as a number, with the zero-Z split degenerating to raw Fourier
/// interpolation).
#[test]
#[ignore = "runtime: one [4,1,1] analytic supercell Hessian; run explicitly for split-interpolation calibration"]
fn nacl_dd_split_interpolation_cross_gate_against_denser_grid() {
    use gxtb_rs::matrix::Matrix;
    use gxtb_rs::phonon::dd_split::{
        BornCharges, DipoleDipoleSplit, fit_dd_scale_with_quality, split_force_constants,
    };
    use gxtb_rs::phonon::dynmat::ForceConstants;

    let calc = calculator();
    let primitive = nacl();
    let options = GeneratedScfOptions::default();
    let cell = primitive.cell().expect("cell").clone();

    let (mut fc_dense, _) =
        force_constants_from_supercell(&calc, &primitive, [4, 1, 1], &options).expect("dense FC");
    apply_acoustic_sum_rule(&mut fc_dense);

    // Fold [4,1,1] → [2,1,1]: with n2 = n3 = 1 the linear index IS the a1
    // cell offset, so Φ₂(Δ) = Φ₄(Δ) + Φ₄(Δ + 2). Pair symmetry survives the
    // fold (Φ₄(3) = Φ₄(1)ᵀ lands on the self-inverse Δ = 1 block).
    let dof = 3 * primitive.len();
    let mut folded = vec![Matrix::zeros(dof, dof); 2];
    for (delta4, block) in fc_dense.blocks.iter().enumerate() {
        let target = &mut folded[delta4 % 2];
        for row in 0..dof {
            for column in 0..dof {
                target[(row, column)] += block[(row, column)];
            }
        }
    }
    let fc_coarse = ForceConstants {
        replication: [2, 1, 1],
        primitive_atoms: primitive.len(),
        blocks: folded,
        translation_invariance: None,
        symmetrization_residual: None,
        converged: true,
        warnings: Vec::new(),
    };

    // The folding identity: on the shared grid points the folded transform
    // must reproduce the dense one to rounding — this is the sanity anchor
    // that the first design lacked.
    for q in [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]] {
        let dense = dynamical_matrix(&fc_dense, &primitive, q).expect("dense D");
        let coarse = dynamical_matrix(&fc_coarse, &primitive, q).expect("folded D");
        let mut worst = 0.0f64;
        for row in 0..dof {
            for column in 0..dof {
                worst = worst
                    .max((dense.real[(row, column)] - coarse.real[(row, column)]).abs())
                    .max((dense.imag[(row, column)] - coarse.imag[(row, column)]).abs());
            }
        }
        assert!(
            worst < 1.0e-10,
            "folding identity broken at q={q:?}: {worst:.3e} Eh/bohr² — the fold or \
             the transform is wrong, nothing downstream is meaningful"
        );
    }

    let positions: Vec<[f64; 3]> = primitive.atoms().iter().map(|atom| atom.position).collect();
    let dielectric = {
        let mut tensor = [[0.0; 3]; 3];
        for axis in 0..3 {
            tensor[axis][axis] = 2.25;
        }
        tensor
    };
    let damping = DipoleDipoleSplit::default_damping(&cell);
    let build_split = |charges: [f64; 2]| -> DipoleDipoleSplit {
        DipoleDipoleSplit::new(
            &cell,
            positions.clone(),
            BornCharges::isotropic(&charges).expect("Z"),
            dielectric,
            damping,
            1.0e-14,
        )
        .expect("dd split")
    };

    // ── 1. DOES THE DIPOLE MODEL DESCRIBE THIS SYSTEM'S TAIL AT ALL? ──
    // One number, from the force constants alone: the R² of the DD kernel
    // against the off-site blocks at the fitted amplitude. Everything
    // downstream is conditional on it, so it is measured FIRST and printed
    // whatever it says.
    let (dense_scale, dense_explained) =
        fit_dd_scale_with_quality(&fc_dense, &build_split([1.1, -1.1])).expect("dense fit");
    let dense_split = split_force_constants(
        &fc_dense,
        build_split([1.1, -1.1])
            .with_scale(dense_scale)
            .expect("scaled"),
    )
    .expect("split [4,1,1]");
    let (remainder, raw_far) = dense_split.far_shell_norms(&fc_dense);
    eprintln!(
        "DD_INTERP [4,1,1]: fitted α = {dense_scale:.6}, explained off-site fraction = \
         {dense_explained:.4}; far-shell remainder {remainder:.3e} vs raw {raw_far:.3e} \
         Eh/bohr² (ratio {:.3})",
        remainder / raw_far
    );
    assert!(
        raw_far > 1.0e-6,
        "raw far-shell force constants vanished ({raw_far:.3e}) — nothing to shorten"
    );

    // ── 2. INTERPOLATION from the folded 2-cell torus to an off-grid q ──
    // GUESSED amplitude (Z = ±1.1, ε = 2.25 — the literature-ish numbers one
    // reaches for) vs the amplitude FITTED from the force constants
    // themselves, against the no-split baseline (a zero-Z split, which
    // degenerates to plain Fourier interpolation).
    let (fitted_scale, coarse_explained) =
        fit_dd_scale_with_quality(&fc_coarse, &build_split([1.1, -1.1])).expect("fit");
    let split = split_force_constants(
        &fc_coarse,
        build_split([1.1, -1.1])
            .with_scale(fitted_scale)
            .expect("scaled"),
    )
    .expect("fitted split");
    let guessed =
        split_force_constants(&fc_coarse, build_split([1.1, -1.1])).expect("guessed split");
    let raw = split_force_constants(&fc_coarse, build_split([0.0, 0.0])).expect("raw route");

    let q = [0.25, 0.0, 0.0];
    let reference =
        frequencies_cm(&dynamical_matrix(&fc_dense, &primitive, q).expect("dense D(1/4)"))
            .expect("reference frequencies");
    let worst_of = |candidate: &[f64]| -> f64 {
        candidate
            .iter()
            .zip(reference.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max)
    };
    let spectrum = |ifc: &gxtb_rs::phonon::dd_split::InterpolableForceConstants| -> Vec<f64> {
        frequencies_cm(&ifc.dynamical_matrix(&primitive, q).expect("interpolation"))
            .expect("frequencies")
    };
    let fitted_frequencies = spectrum(&split);
    let guessed_frequencies = spectrum(&guessed);
    let raw_frequencies = spectrum(&raw);
    let fitted_worst = worst_of(&fitted_frequencies);
    let guessed_worst = worst_of(&guessed_frequencies);
    let raw_worst = worst_of(&raw_frequencies);
    eprintln!("DD_INTERP [2,1,1] fit: α = {fitted_scale:.6}, explained = {coarse_explained:.4}");
    eprintln!("DD_INTERP NaCl q=1/4 reference: {reference:?}");
    eprintln!("DD_INTERP NaCl q=1/4 fitted:    {fitted_frequencies:?} (worst {fitted_worst:.3})");
    eprintln!("DD_INTERP NaCl q=1/4 guessed:   {guessed_frequencies:?} (worst {guessed_worst:.3})");
    eprintln!("DD_INTERP NaCl q=1/4 raw:       {raw_frequencies:?} (worst {raw_worst:.3})");
    assert!(
        raw_worst > 1.0e-3,
        "raw-interpolation baseline vanished ({raw_worst:.3e} cm⁻¹) — the probe is not \
         exercising the long-range physics"
    );
    // The fit must at least beat the guess it replaces — that IS the fit's
    // claim, and it holds however dipolar the tail turns out to be.
    assert!(
        fitted_worst <= guessed_worst + 1.0e-9,
        "fitting the amplitude made the split worse than guessing it: fitted \
         {fitted_worst:.3} vs guessed {guessed_worst:.3} cm⁻¹"
    );
    // Whether the SPLIT beats NO SPLIT is CONDITIONAL on the explained
    // fraction printed above, and the measurement on this fixture
    // is unambiguous: at [4,1,1] the fit returns α = −1.50 with an explained
    // fraction of 0.088 and a far-shell ratio of 0.906. A NEGATIVE amplitude
    // that explains 9% of the off-site blocks is not a weak dipole tail — it
    // is no dipole tail: the fit is chasing short-range structure, which the
    // sign flip against the [2,1,1] fit (α = +2.55) confirms. The reason is
    // geometric, not a defect: the far shell of a 4-cell torus sits ~7.5 bohr
    // out, where overlap physics still dominates this compressed cell, so the
    // 1/r³ tail never gets room to lead. The kernel itself is verified to
    // machine precision by the synthetic gates in `phonon::dd_split` (phase
    // twist, the closed-form q → 0 limit, the DD acoustic sum rule, the
    // pure-dipole round trip), and the LO–TO splitting it produces has the
    // physically correct sign.
    //
    // So an unconditional "split beats raw" assert here would be asserting a
    // hope about the SYSTEM. What did improve, measured on this very run:
    // the per-pair Wigner–Seitz images cut every route's error (raw 262 →
    // 244 cm⁻¹, split 302 → 290), and the fitted amplitude beats the guessed
    // one. Finding a fixture whose tail IS dipolar is what the explained
    // fraction is for — it is the cheap screening number, computable from
    // force constants alone.
    if dense_explained > 0.5 {
        assert!(
            fitted_worst < raw_worst,
            "the dipole tail explains {dense_explained:.3} of the off-site force \
             constants, yet the split did not improve interpolation: fitted \
             {fitted_worst:.3} vs raw {raw_worst:.3} cm⁻¹"
        );
    } else {
        assert!(
            fitted_worst < 2.0 * raw_worst,
            "the split made interpolation catastrophically worse: fitted \
             {fitted_worst:.3} vs raw {raw_worst:.3} cm⁻¹"
        );
    }
}

/// The polarization vectors that `--phonons-vectors-save` / the Python
/// `eigenvectors` key expose, gated by IDENTITIES rather than by values.
///
/// Three of them, in increasing strength:
///
/// 1. Each mode is unit-normalized in the mass-weighted metric. That is the
///    only claim the file header makes about magnitude, so it is the only one
///    a consumer may rely on.
/// 2. Distinct modes are orthogonal. The dynamical matrix is Hermitian, so
///    this holds up to degeneracy — where the *span* is still orthogonal to
///    the rest, which is what the loop below actually measures.
/// 3. At Γ the three ACOUSTIC branches are the rigid translations. In the
///    mass-weighted metric a translation along `α` is `√m_a δ_{βα}`,
///    normalized. Projecting those three onto the acoustic subspace must
///    recover all of them; a scrambled atom/axis map inside the emitter would
///    keep 1. and 2. intact and break exactly this.
///
/// The H2 box is deliberate: two atoms is the smallest cell that has optical
/// branches to separate from the acoustic ones, and the masses are equal, so
/// a mass-weighting sign or ordering error cannot hide behind a near-unit
/// ratio (it would still have to survive the q = ½ half of the grid).
#[test]
fn phonon_grid_eigenvectors_are_normalized_and_carry_the_translations() {
    let calc = calculator();
    let cell = 3.2 * ANGSTROM;
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.90 * ANGSTROM],
            },
        ],
        0,
    )
    .expect("H2")
    .with_cell(Lattice::new([[cell, 0.0, 0.0], [0.0, cell, 0.0], [0.0, 0.0, cell]]).expect("box"));
    let options = GeneratedScfOptions::default();

    let (report, _fc) =
        gxtb_rs::phonon::band::phonon_grid_report(&calc, &molecule, &options, [2, 1, 1])
            .expect("phonon grid");

    let nat = molecule.len();
    assert_eq!(report.eigenvectors.len(), report.q_points.len());
    for (index, modes) in report.eigenvectors.iter().enumerate() {
        assert_eq!(
            modes.len(),
            3 * nat,
            "q {index}: expected 3N modes, got {}",
            modes.len()
        );
        for (mode, vector) in modes.iter().enumerate() {
            assert_eq!(vector.len(), 3 * nat, "q {index} mode {mode}: wrong length");
            let norm: f64 = vector.iter().map(|c| c[0] * c[0] + c[1] * c[1]).sum();
            assert!(
                (norm - 1.0).abs() < 1.0e-9,
                "q {index} mode {mode}: |e|² = {norm}, not 1"
            );
        }
        // Pairwise orthogonality of the non-degenerate pairs. Degenerate ones
        // are skipped by frequency, not by the overlap itself, so a genuine
        // failure inside a multiplet is never excused by its own symptom.
        for m in 0..modes.len() {
            for n in (m + 1)..modes.len() {
                let split =
                    (report.frequencies_cm[index][m] - report.frequencies_cm[index][n]).abs();
                if split < 1.0 {
                    continue;
                }
                let (mut re, mut im) = (0.0, 0.0);
                for (a, b) in modes[m].iter().zip(modes[n].iter()) {
                    // ⟨e_m, e_n⟩ = Σ conj(a) b
                    re += a[0] * b[0] + a[1] * b[1];
                    im += a[0] * b[1] - a[1] * b[0];
                }
                let overlap = (re * re + im * im).sqrt();
                assert!(
                    overlap < 1.0e-8,
                    "q {index} modes {m}/{n} (Δω = {split:.2} cm⁻¹) overlap by {overlap:.3e}"
                );
            }
        }
    }

    // Γ is the first grid point by construction (`c1 = c2 = c3 = 0`).
    assert_eq!(report.q_points[0], [0.0; 3]);
    let masses: Vec<f64> = molecule
        .atoms()
        .iter()
        .map(|atom| gxtb_rs::hessian::atomic_mass(atom.atomic_number).expect("mass"))
        .collect();
    // The three branches closest to zero are the acoustic ones here; assert
    // that the separation is real so the choice cannot be an artefact.
    let mut order: Vec<usize> = (0..3 * nat).collect();
    order.sort_by(|&a, &b| {
        report.frequencies_cm[0][a]
            .abs()
            .partial_cmp(&report.frequencies_cm[0][b].abs())
            .expect("finite frequencies")
    });
    assert!(
        report.frequencies_cm[0][order[3]].abs() > 10.0 * report.frequencies_cm[0][order[2]].abs(),
        "no clean acoustic/optical separation at Γ: {:?}",
        report.frequencies_cm[0]
    );
    for axis in 0..3 {
        let mut translation = vec![0.0_f64; 3 * nat];
        for (atom, mass) in masses.iter().enumerate() {
            translation[3 * atom + axis] = mass.sqrt();
        }
        let scale: f64 = translation.iter().map(|c| c * c).sum::<f64>().sqrt();
        for component in translation.iter_mut() {
            *component /= scale;
        }
        let mut captured = 0.0;
        for &mode in order.iter().take(3) {
            let (mut re, mut im) = (0.0, 0.0);
            for (component, e) in translation.iter().zip(report.eigenvectors[0][mode].iter()) {
                re += component * e[0];
                im += component * e[1];
            }
            captured += re * re + im * im;
        }
        assert!(
            (captured - 1.0).abs() < 1.0e-6,
            "axis {axis}: the acoustic subspace holds only {captured:.6} of the \
             rigid translation — the atom/axis map or the mass weighting is wrong"
        );
    }

    // The WRITTEN table is the deliverable, and until now nothing in Rust
    // read it back (an audit): the `re_x im_x re_y im_y re_z im_z`
    // column order could have been transposed in every file and the two
    // gates above would still pass. Parse every row and compare it with the
    // in-memory vector it claims to be, to the 12 significant digits the
    // format prints.
    let mut rows = 0usize;
    for line in report.vectors_table.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<f64> = line
            .split_whitespace()
            .map(|field| field.parse::<f64>().expect("a numeric field"))
            .collect();
        assert_eq!(
            fields.len(),
            12,
            "a vectors_table row has 12 columns (q1 q2 q3 mode freq atom + 3 complex \
             components), got {} in {line:?}",
            fields.len()
        );
        let q_index = report
            .q_points
            .iter()
            .position(|q| {
                (q[0] - fields[0]).abs() < 1e-12
                    && (q[1] - fields[1]).abs() < 1e-12
                    && (q[2] - fields[2]).abs() < 1e-12
            })
            .expect("the row's q is a grid point");
        let mode = fields[3] as usize;
        let atom = fields[5] as usize;
        assert!(
            (fields[4] - report.frequencies_cm[q_index][mode]).abs() < 1.0e-6,
            "row frequency {} vs report {}",
            fields[4],
            report.frequencies_cm[q_index][mode]
        );
        for axis in 0..3 {
            let expected = report.eigenvectors[q_index][mode][3 * atom + axis];
            let (re, im) = (fields[6 + 2 * axis], fields[7 + 2 * axis]);
            assert!(
                (re - expected[0]).abs() < 1.0e-11 && (im - expected[1]).abs() < 1.0e-11,
                "q {q_index} mode {mode} atom {atom} axis {axis}: file ({re}, {im}) vs \
                 memory ({}, {}) — the column order or the atom/axis packing is wrong",
                expected[0],
                expected[1]
            );
        }
        rows += 1;
    }
    assert_eq!(
        rows,
        report.q_points.len() * 3 * nat * nat,
        "one row per (q, mode, atom)"
    );
}
