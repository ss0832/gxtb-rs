// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §8.4–§8.6 **§8.6 step 1** gates (theory §16.4): the synthetic
//! (`K = 0`, Peierls, orthogonal, point-orbital) certificate.
//!
//! These gates touch NO g-xTB physics and no production path. They exist
//! because a real-orbital g-xTB state has `M ≡ 0` exactly, so the
//! modern-theory evaluator cannot be tested on any fixture the crate computes
//! — it would pass with its body deleted.
//!
//! What is gated here:
//!
//! | gate | the design notes / theory | what a failure would mean |
//! |---|---|---|
//! | `∂M/∂μ · 2πc = C` on the Haldane model | §8.4 fixture, theory §16.4 | the covariant derivative `Q_k(∂_k C − i S⁻¹XC)` or the `−2μ` term is wrong |
//! | `C = 0` ⇒ `∂M/∂μ = 0` in the trivial phase | §8.4 | the same, with the Berry curvature non-zero pointwise and cancelling |
//! | `M = 0` for a real `H(T)` | §8.4 | time reversal is not respected |
//! | gauge invariance under a non-abelian `U(2)` | §8.4, ≤1e-10 | `Q_k` is missing, or `ε_n` was used where `C_occᴴ H C_occ` belongs |
//! | `V·M = m` for an isolated flux triangle | §8.4 large-box fixture | the position operator `X`/`τ` convention or the normalization is wrong |
//! | the Hofstadter Richardson ladder, ratio ∈ [3.5, 4.5] | theory §16.4 (16.23)–(16.24), the design notes the rational-flux arbitration | `E(φ)` is not analytic/even, the gap closed, or the `k` mesh is unconverged |
//!
//! What is NOT gated here, and why no number below may be read as certifying
//! it: the GZ-X **k-space** `χ` of theory (16.17)–(16.18) is not implemented,
//! so the Hofstadter values are the REFERENCE half of the §8.6 step-1 gate with
//! nothing yet to arbitrate. `magnetic::periodic::periodic_susceptibility`
//! keeps its typed periodic susceptibility refusal, unchanged by this file.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::error::GxtbError;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::magnetic::giao::{MagneticModel, SPEED_OF_LIGHT_AU, SecondMoment};
use gxtb_rs::magnetic::periodic::{
    OrbitalMagnetizationRoute, direct_nmr_shieldings, orbital_magnetization,
    periodic_susceptibility,
};
use gxtb_rs::magnetic::susceptibility::{ExchangeAntisym, magnetizability};
use gxtb_rs::magnetic::synthetic_tb::{
    TrigonometricGauge, band_energies, checkerboard_lattice, chern_number_tb, cluster_density,
    cluster_orbital_moment, doubled_haldane_lattice, flux_triangle, haldane_lattice, harper_energy,
    hofstadter_magnetizability, in_gap_chemical_potential, orbital_magnetization_tb,
    star_product_magnetizability,
};
use gxtb_rs::molecule::{CoordinateUnit, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::periodic::Lattice;

/// `3√3 t2 |sin φ|`, the closed-form Haldane phase boundary.
fn haldane_boundary(t2: f64, phase: f64) -> f64 {
    3.0 * 3.0_f64.sqrt() * t2 * phase.sin().abs()
}

/// The Haldane phase used by every gate below.
///
/// **Not `π/2`.** At `φ = π/2` the `2t2 cos φ Σ cos(k·b_i)` band-shift term
/// vanishes, the two bands become `±E(k)`, and `ε_a + ε_i ≡ 0` — so the whole
/// `A + C` half of the magnetization integrand cancels IDENTICALLY and, with
/// `μ` at the particle-hole-symmetric mid-gap `0`, `M ≡ 0` for a model whose
/// Chern number is `1`. `1.2` rad keeps the fixture topological
/// (`3√3 t2 |sin 1.2| = 0.727 > 0.3`) while `cos 1.2 = 0.362` leaves the
/// magnetization resolvable. `a_particle_hole_symmetric_fixture_gives_zero_m`
/// measures the trap rather than leaving it as a comment.
const HALDANE_PHASE: f64 = 1.2;

/// design §8.4: `∂M/∂μ = C/(2πc)`, with `C` from an INDEPENDENT lattice
/// (Fukui–Hatsugai–Suzuki) computation that shares only the eigenvectors.
///
/// The closed-form content the two routes cannot fake between them is the
/// MAGNITUDE: `|C| = 1` strictly inside the Haldane topological region and
/// `C = 0` outside it, which is a statement about the model, not about the
/// code. The relative sign of `∂M/∂μ` and `C` is what the identity pins.
#[test]
fn the_chern_number_identity_holds_for_the_haldane_model() {
    let t2 = 0.15;
    let phase = HALDANE_PHASE;
    let boundary = haldane_boundary(t2, phase);
    let two_pi_c = std::f64::consts::TAU * SPEED_OF_LIGHT_AU;

    for (label, mass, expected_magnitude) in [("topological", 0.3, 1.0), ("trivial", 1.5, 0.0)] {
        let lattice = haldane_lattice(1.0, t2, phase, mass).expect("Haldane lattice");
        let model = lattice.zero_field_model().expect("model");
        let sites = lattice.site_positions();
        let chemical_potential =
            in_gap_chemical_potential(&model, [64, 64, 1], 1).expect("in-gap mu");
        let chern = chern_number_tb(&model, &sites, [48, 48], 1).expect("Chern number");
        let rounded = chern.round();
        assert!(
            (chern - rounded).abs() <= 1.0e-8,
            "{label}: the lattice Chern number must be an integer; got {chern}"
        );
        assert!(
            (rounded.abs() - expected_magnitude).abs() < 0.5,
            "{label}: |C| = {} but the closed form (|m| = {mass} vs 3*sqrt(3)*t2*|sin phi| = \
             {boundary:.4}) predicts {expected_magnitude}",
            rounded.abs()
        );

        let result = orbital_magnetization_tb(&model, [64, 64, 1], 1, chemical_potential, None)
            .expect("evaluator");
        let predicted = rounded / two_pi_c;
        let difference = (result.dm_dmu[2] - predicted).abs();
        let scale = predicted.abs().max(1.0 / two_pi_c);
        println!(
            "[§8.6 step 1] Haldane {label}: C = {rounded:+.0} (raw {chern:+.3e}), \
             dM/dmu = {:.10e}, C/(2 pi c) = {predicted:.10e}, rel = {:.3e}, \
             gap = {:.4}, M_z = {:.6e}",
            result.dm_dmu[2],
            difference / scale,
            result.minimum_gap,
            result.magnetization[2]
        );
        assert!(
            difference / scale <= 1.0e-6,
            "{label}: dM/dmu = {} vs C/(2 pi c) = {predicted} (relative {:.3e})",
            result.dm_dmu[2],
            difference / scale
        );
        assert!(
            result.dm_dmu[0].abs().max(result.dm_dmu[1].abs()) <= 1.0e-12 / two_pi_c,
            "a 2D model has no in-plane dM/dmu; got {:?}",
            result.dm_dmu
        );
        assert!(result.converged, "nothing here iterates");
        if expected_magnitude > 0.5 {
            assert!(
                result.magnetization[2].abs() > 1.0e-6,
                "non-vacuity: the topological fixture must carry a resolvable M_z; got {}",
                result.magnetization[2]
            );
        }
    }
}

/// The blind spot the non-vacuity assert above exists for, measured.
///
/// At `φ_Haldane = π/2` the band-shift term `2t2 cos φ Σ cos(k·b_i)` vanishes,
/// the spectrum is `±E(k)`, and `ε_a + ε_i ≡ 0` at half filling. The whole
/// `Tr[D̃^{αᴴ}H D̃^β] + Tr[D̃^{αᴴ}S D̃^β H_occ]` half of the integrand therefore
/// cancels IDENTICALLY, and at the particle-hole-symmetric `μ = 0` the `−2μ`
/// half vanishes too: `M ≡ 0` for a model with `C = 1`. An implementation that
/// returned zero unconditionally would pass every gate written on this fixture
/// — the lesson design §15 records as "the blind spot of a single parameter
/// point".
#[test]
fn a_particle_hole_symmetric_fixture_gives_zero_m() {
    let lattice = haldane_lattice(1.0, 0.15, std::f64::consts::FRAC_PI_2, 0.3).expect("Haldane");
    let model = lattice.zero_field_model().expect("model");
    let symmetric = orbital_magnetization_tb(&model, [32, 32, 1], 1, 0.0, None).expect("evaluator");
    let shifted = orbital_magnetization_tb(&model, [32, 32, 1], 1, 0.2, None).expect("evaluator");
    println!(
        "[§8.6 step 1] particle-hole blind spot: M_z(mu = 0) = {:.3e}, M_z(mu = 0.2) = {:.6e}, \
         dM/dmu = {:.6e}",
        symmetric.magnetization[2], shifted.magnetization[2], symmetric.dm_dmu[2]
    );
    assert!(
        symmetric.magnetization[2].abs() <= 1.0e-16,
        "the particle-hole-symmetric point must give M = 0; got {}",
        symmetric.magnetization[2]
    );
    assert!(
        shifted.magnetization[2].abs() > 1.0e-6,
        "moving mu off the symmetric point must restore a resolvable M; got {}",
        shifted.magnetization[2]
    );
    assert!(
        symmetric.dm_dmu[2].abs() > 1.0e-6,
        "and the Chern term is non-zero the whole time; got {}",
        symmetric.dm_dmu[2]
    );
}

/// design §8.4: `M = 0` exactly for a real `H(T)`, and the topological fixture
/// is NOT zero — the non-vacuity half that makes the first statement mean
/// something.
#[test]
fn time_reversal_symmetry_zeroes_the_orbital_magnetization() {
    let symmetric = haldane_lattice(1.0, 0.15, 0.0, 0.3).expect("Haldane at zero phase");
    let symmetric_model = symmetric.zero_field_model().expect("model");
    // At phase 0 the NNN hopping is real, so `2t2 Σ cos(k·b_i)` shifts both
    // bands together and mid-gap is not 0: take mu from the spectrum.
    let symmetric_mu =
        in_gap_chemical_potential(&symmetric_model, [16, 16, 1], 1).expect("in-gap mu");
    let zero = orbital_magnetization_tb(&symmetric_model, [16, 16, 1], 1, symmetric_mu, None)
        .expect("evaluator");

    let broken = haldane_lattice(1.0, 0.15, HALDANE_PHASE, 0.3).expect("Haldane");
    let broken_model = broken.zero_field_model().expect("model");
    let broken_mu = in_gap_chemical_potential(&broken_model, [16, 16, 1], 1).expect("in-gap mu");
    let finite = orbital_magnetization_tb(&broken_model, [16, 16, 1], 1, broken_mu, None)
        .expect("evaluator");

    println!(
        "[§8.6 step 1] time reversal: M_z(real H) = {:.3e}, M_z(complex H) = {:.6e}",
        zero.magnetization[2], finite.magnetization[2]
    );
    assert!(
        zero.magnetization.iter().all(|v| v.abs() <= 1.0e-14),
        "a real H(T) must give M = 0 exactly; got {:?}",
        zero.magnetization
    );
    assert!(
        finite.magnetization[2].abs() > 1.0e-8,
        "non-vacuity: the time-reversal-broken fixture must have a resolvable M; got {:?}",
        finite.magnetization
    );
}

/// design §8.4: gauge invariance under an occupied-space unitary, ≤1e-10.
///
/// The fixture is TWO decoupled Haldane copies so the occupied manifold is
/// two-dimensional and the gauge group is a genuine non-abelian `U(2)` rather
/// than a phase. The rotation is applied to `C_occ` AND to `∂_k C_occ` before
/// the projector, so the gate sees the `C_occ ∂_kU` piece that `Q_k` must kill
/// and the off-diagonal `C_occᴴ H C_occ` that an `ε_n`-weighted transcription
/// would lose.
#[test]
fn an_occupied_space_unitary_leaves_the_magnetization_invariant() {
    let lattice =
        doubled_haldane_lattice(1.0, 0.15, HALDANE_PHASE, 0.3, 0.45).expect("doubled Haldane");
    let model = lattice.zero_field_model().expect("model");
    let chemical_potential = in_gap_chemical_potential(&model, [24, 24, 1], 2).expect("in-gap mu");
    let plain =
        orbital_magnetization_tb(&model, [24, 24, 1], 2, chemical_potential, None).expect("plain");
    let gauge = TrigonometricGauge {
        mixing: 0.43,
        phase_amplitude: 0.61,
    };
    let rotated =
        orbital_magnetization_tb(&model, [24, 24, 1], 2, chemical_potential, Some(&gauge))
            .expect("rotated");
    let difference = (plain.magnetization[2] - rotated.magnetization[2]).abs();
    println!(
        "[§8.6 step 1] gauge invariance: M_z = {:.10e} (plain) vs {:.10e} (U(2) rotated), \
         |diff| = {difference:.3e}, gap = {:.4}",
        plain.magnetization[2], rotated.magnetization[2], plain.minimum_gap
    );
    assert!(
        plain.magnetization[2].abs() > 1.0e-6,
        "non-vacuity: M_z = {}",
        plain.magnetization[2]
    );
    assert!(
        difference <= 1.0e-10,
        "gauge dependence {difference:.3e} in M_z (design §8.4 gates it at 1e-10)"
    );
}

/// design §8.4's large-box fixture, sharpened into an identity: with no
/// inter-cell hopping, `V·M` must equal the closed-form cluster moment
/// `m = (1/c) Im Tr[P X^x H X^y]` EXACTLY.
///
/// This is the only gate in the file that constrains the position operator
/// `X = diag(τ)` itself: the Chern identity is blind to `τ` (a constant
/// diagonal connection carries no curvature).
#[test]
fn the_isolated_flux_triangle_matches_the_closed_form_moment() {
    let lattice = flux_triangle(30.0, 0.8, 1.1).expect("triangle");
    let model = lattice.zero_field_model().expect("model");
    let folded = model.fold([0.0; 3]);
    let density = cluster_density(&model, 1).expect("density");
    let closed_form =
        cluster_orbital_moment(&folded.hamiltonian, &density, &lattice.site_positions())
            .expect("closed form");
    let energies = band_energies(&model, [0.0; 3]).expect("band energies");
    assert!(
        closed_form[2].abs() > 1.0e-3,
        "non-vacuity: the flux triangle must carry a moment; got {}",
        closed_form[2]
    );

    // Any mu inside the gap must give the SAME answer: the -2mu term cancels
    // because X^x and X^y commute for point orbitals (and equivalently because
    // an isolated cluster has C = 0).
    let mut totals = Vec::new();
    for fraction in [0.1_f64, 0.5, 0.9] {
        let chemical_potential = energies[0] + fraction * (energies[1] - energies[0]);
        let evaluated = orbital_magnetization_tb(&model, [1, 1, 1], 1, chemical_potential, None)
            .expect("evaluator");
        totals.push(evaluated.magnetization[2] * model.cell_volume());
    }
    let spread = totals
        .iter()
        .fold(0.0_f64, |acc, v| acc.max((v - totals[1]).abs()));
    println!(
        "[§8.6 step 1] isolated triangle: V*M_z = {:.15e}, closed form = {:.15e}, \
         |diff| = {:.3e}, mu spread over the gap = {spread:.3e}",
        totals[1],
        closed_form[2],
        (totals[1] - closed_form[2]).abs()
    );
    assert!(
        spread <= 1.0e-13 * closed_form[2].abs(),
        "M must not depend on mu inside the gap; spread {spread:.3e}"
    );
    assert!(
        (totals[1] - closed_form[2]).abs() <= 1.0e-12 * closed_form[2].abs(),
        "V*M = {} vs closed form {}",
        totals[1],
        closed_form[2]
    );
}

/// Theory §16.4 (16.23)–(16.24): the exact `E(φ = 1/q)` ladder, arbitrated at
/// TWO Richardson levels to the design §8.6 reference target of `1e-6` relative,
/// the indirect gap asserted at every `q`, and the `k`-mesh convergence checked
/// by doubling.
///
/// The three-point ladder of theory (16.24) reaches only `1.2e-3` relative on
/// this fixture (measured `χ_φ = 1.1856628936e-1 ± 1.41e-4` at `q ∈ {16, 32,
/// 64}`), which is a reference nothing could be certified against at `1e-6`.
/// Adding `q = 128` removes the `q⁻⁴` term too; the second-level ratio `≈ 16`
/// is what licenses that, and the three-point result is kept beside it as the
/// cross check the two-level value must sit inside.
#[test]
fn the_hofstadter_ladder_arbitrates_the_flux_curvature() {
    let lattice = checkerboard_lattice(1.0, 0.3, 1.2, 0.5).expect("checkerboard");
    let ladder = [16usize, 32, 64, 128];
    let mesh = [128usize, 24, 1];
    let doubled = [256usize, 48, 1];

    let coarse = hofstadter_magnetizability(&lattice, &ladder, 1, mesh).expect("coarse");
    let fine = hofstadter_magnetizability(&lattice, &ladder, 1, doubled).expect("fine");
    let three_point =
        hofstadter_magnetizability(&lattice, &ladder[..3], 1, mesh).expect("three-point");

    println!(
        "[§8.6 step 1] Hofstadter D_q = {:?}\n            first-level ratios = {:?}, \
         second-level ratio = {:?}\n            chi_phi = {:.12e} (+/- {:.2e}, {:.2e} \
         relative), chi_site = {:.6e}, gaps = {:?}",
        coarse.second_differences,
        coarse.first_level_ratios,
        coarse.second_level_ratio,
        coarse.chi_phi,
        coarse.uncertainty,
        coarse.uncertainty / coarse.chi_phi.abs(),
        coarse.chi_site,
        coarse.principal_gaps
    );
    println!(
        "[§8.6 step 1] three-point ladder (q <= 64): chi_phi = {:.12e} (+/- {:.2e}); \
         |two-level - three-point| = {:.3e}",
        three_point.chi_phi,
        three_point.uncertainty,
        (coarse.chi_phi - three_point.chi_phi).abs()
    );
    println!(
        "[§8.6 step 1] Hofstadter k-mesh doubled: chi_phi = {:.12e}, relative move = {:.3e}, \
         second-level ratio = {:?}",
        fine.chi_phi,
        ((fine.chi_phi - coarse.chi_phi) / coarse.chi_phi).abs(),
        fine.second_level_ratio
    );

    for (index, gap) in coarse.principal_gaps.iter().enumerate() {
        assert!(
            *gap > 0.1,
            "the principal gap must stay open at q = {}; got {gap:.3e}",
            ladder[index]
        );
    }
    assert!(
        coarse.chi_phi.abs() > 1.0e-6,
        "non-vacuity: chi_phi = {} (an s = 0 checkerboard gives EXACTLY zero because the \
         Landau-gauge phase lives only on bonds with dy != 0)",
        coarse.chi_phi
    );
    assert!(
        coarse.arbitrated && fine.arbitrated,
        "Richardson ratios outside their windows: first {:?} second {:?} / first {:?} second \
         {:?}; {:?}",
        coarse.first_level_ratios,
        coarse.second_level_ratio,
        fine.first_level_ratios,
        fine.second_level_ratio,
        coarse.warnings
    );
    assert!(
        three_point.arbitrated,
        "the three-point ladder must still arbitrate: {:?}",
        three_point.warnings
    );
    // The two-level value must sit inside the three-point value's own error bar.
    assert!(
        (coarse.chi_phi - three_point.chi_phi).abs() <= three_point.uncertainty,
        "the two-level extrapolant {} left the three-point error bar {} +/- {}",
        coarse.chi_phi,
        three_point.chi_phi,
        three_point.uncertainty
    );
    // design §8.6's target for the reference.
    assert!(
        coarse.uncertainty <= 1.0e-6 * coarse.chi_phi.abs(),
        "the two-level reference reaches only {:.3e} relative (design §8.6 asks 1e-6)",
        coarse.uncertainty / coarse.chi_phi.abs()
    );
    let mesh_move = ((fine.chi_phi - coarse.chi_phi) / coarse.chi_phi).abs();
    assert!(
        mesh_move <= 1.0e-8,
        "the k mesh is not converged: chi_phi moved {mesh_move:.3e} relative on doubling"
    );
}

/// The ladder refuses a sweep that is not a doubling sequence: its ratio
/// windows are those of a ratio-2 ladder and mean nothing otherwise.
#[test]
fn a_non_doubling_flux_ladder_is_refused() {
    let lattice = checkerboard_lattice(1.0, 0.3, 1.2, 0.5).expect("checkerboard");
    for bad in [&[16usize, 32][..], &[16, 32, 48][..], &[16, 24, 48, 96][..]] {
        let error = hofstadter_magnetizability(&lattice, bad, 1, [96, 8, 1]).unwrap_err();
        let gxtb_rs::error::GxtbError::InvalidInput(message) = &error else {
            panic!("expected InvalidInput for {bad:?}, got {error:?}");
        };
        assert!(
            message.contains("three-point") || message.contains("DOUBLE"),
            "unexpected message for {bad:?}: {message}"
        );
    }
}

/// Theory §16.4's actual comparison: the covariant k-space `χ` (the exact
/// star-product resolvent, [`star_product_magnetizability`]) against the
/// two-level Hofstadter/Harper reference, at `1e-6` relative — on TWO
/// parameter points (sublattice offset `0.5` and `0`), so a formula that
/// happens to agree at one geometry cannot pass.
#[test]
fn the_star_product_chi_matches_the_hofstadter_reference() {
    let ladder = [16usize, 32, 64, 128];
    for offset in [0.5_f64, 0.0] {
        let lattice = checkerboard_lattice(1.0, 0.3, 1.2, offset).expect("checkerboard");
        let model = lattice.zero_field_model().expect("model");
        let sites = lattice.site_positions();
        let mu = in_gap_chemical_potential(&model, [64, 24, 1], 1).expect("in-gap mu");
        let star = star_product_magnetizability(&model, &sites, [64, 24, 1], 1, mu, 128, 1.0, true)
            .expect("star-product chi");
        let reference =
            hofstadter_magnetizability(&lattice, &ladder, 1, [128, 24, 1]).expect("Harper");
        let relative = (star.chi_phi - reference.chi_phi).abs() / reference.chi_phi.abs();
        println!(
            "[§8.6 step 1] offset {offset}: chi_phi(star, k-space) = {:.12e}, chi_phi(Harper) = \
             {:.12e} +/- {:.2e}; rel = {relative:.3e}\n            Omega1 = {:.3e}, N1 = {:.3e}, \
             N2 = {:.3e}, |Im| = {:.3e}, M_z = {:.3e}, gap = {:.4}",
            star.chi_phi,
            reference.chi_phi,
            reference.uncertainty,
            star.omega_first,
            star.particle_number_first,
            star.particle_number_second,
            star.imaginary_residual,
            star.magnetization_z,
            star.minimum_gap
        );
        assert!(
            reference.arbitrated,
            "the reference must arbitrate: {:?}",
            reference.warnings
        );
        assert!(
            star.chi_phi.abs() > 1.0e-3,
            "non-vacuity: chi_phi = {}",
            star.chi_phi
        );
        assert!(
            relative <= 1.0e-6,
            "offset {offset}: the k-space star-product chi_phi {} misses the Hofstadter \
             reference {} by {relative:.3e} relative (theory 16.4 gate 1e-6)",
            star.chi_phi,
            reference.chi_phi
        );
        // A time-reversal-symmetric, C = 0 insulator: no first-order response,
        // no second-order change of the particle number.
        assert!(
            star.omega_first.abs() <= 1.0e-12,
            "Omega1 = {}",
            star.omega_first
        );
        assert!(
            star.particle_number_first.abs() <= 1.0e-12
                && star.particle_number_second.abs() <= 1.0e-12,
            "N1 = {}, N2 = {}",
            star.particle_number_first,
            star.particle_number_second
        );
        assert!(
            star.imaginary_residual <= 1.0e-12,
            "|Im| = {}",
            star.imaginary_residual
        );
    }
}

/// The convergence and invariance statements the comparison above rests on:
/// contour-node doubling, k-mesh doubling, and `μ`-independence across the gap
/// (theory §16.2: every term may be evaluated with `F − μS`, `μ` anywhere in the
/// gap, and the assembled `χ` must not depend on it).
#[test]
fn the_star_product_chi_is_converged_and_mu_independent() {
    let lattice = checkerboard_lattice(1.0, 0.3, 1.2, 0.5).expect("checkerboard");
    let model = lattice.zero_field_model().expect("model");
    let sites = lattice.site_positions();
    let run = |mesh: [usize; 3], mu: f64, nodes: usize| {
        star_product_magnetizability(&model, &sites, mesh, 1, mu, nodes, 1.0, true)
            .expect("star-product chi")
            .chi_phi
    };
    let base = run([64, 24, 1], 0.0, 128);
    let nodes_doubled = run([64, 24, 1], 0.0, 256);
    let mesh_doubled = run([128, 48, 1], 0.0, 128);
    let mu_low = run([64, 24, 1], -0.3, 128);
    let mu_high = run([64, 24, 1], 0.3, 128);
    let rel = |value: f64| (value - base).abs() / base.abs();
    println!(
        "[§8.6 step 1] star chi_phi = {base:.12e}; node doubling {:.3e}, mesh doubling {:.3e}, \
         mu = -0.3 {:.3e}, mu = +0.3 {:.3e} (relative)",
        rel(nodes_doubled),
        rel(mesh_doubled),
        rel(mu_low),
        rel(mu_high)
    );
    assert!(
        rel(nodes_doubled) <= 1.0e-10,
        "contour quadrature not converged"
    );
    assert!(rel(mesh_doubled) <= 1.0e-10, "k mesh not converged");
    assert!(
        rel(mu_low).max(rel(mu_high)) <= 1.0e-10,
        "chi depends on mu inside the gap"
    );
}

/// The FALSIFIER: dropping the intracell connection `(τ_μ − τ_ν)` from the
/// covariant derivative must break the offset-0.5 comparison — and must
/// reproduce, bit for bit, the offset-0 model (whose connection vanishes),
/// which is what the dropped term secretly computes.
#[test]
fn dropping_the_intracell_connection_breaks_the_gate() {
    let displaced = checkerboard_lattice(1.0, 0.3, 1.2, 0.5).expect("checkerboard");
    let collapsed = checkerboard_lattice(1.0, 0.3, 1.2, 0.0).expect("checkerboard");
    let displaced_model = displaced.zero_field_model().expect("model");
    let collapsed_model = collapsed.zero_field_model().expect("model");
    let with_connection = star_product_magnetizability(
        &displaced_model,
        &displaced.site_positions(),
        [64, 24, 1],
        1,
        0.0,
        128,
        1.0,
        true,
    )
    .expect("star chi");
    let without = star_product_magnetizability(
        &displaced_model,
        &displaced.site_positions(),
        [64, 24, 1],
        1,
        0.0,
        128,
        1.0,
        false,
    )
    .expect("star chi, falsifier");
    let collapsed_star = star_product_magnetizability(
        &collapsed_model,
        &collapsed.site_positions(),
        [64, 24, 1],
        1,
        0.0,
        128,
        1.0,
        true,
    )
    .expect("star chi, offset 0");
    let relative =
        (without.chi_phi - with_connection.chi_phi).abs() / with_connection.chi_phi.abs();
    println!(
        "[§8.6 step 1] falsifier: chi_phi with connection {:.10e}, without {:.10e} (rel {:.3e}); \
         offset-0 model {:.10e}",
        with_connection.chi_phi, without.chi_phi, relative, collapsed_star.chi_phi
    );
    assert!(
        relative > 1.0e-3,
        "the intracell connection must matter at offset 0.5; the falsifier moved chi only \
         {relative:.3e}"
    );
    assert_eq!(
        without.chi_phi.to_bits(),
        collapsed_star.chi_phi.to_bits(),
        "dropping the connection must be EXACTLY the offset-0 model"
    );
    assert!(without.warnings.iter().any(|w| w.contains("FALSIFIER")));
}

/// The FIRST-order star term is an independent route to the orbital
/// magnetization and to the Streda number: `M_z = −Ω₁/(2cA)` against the
/// modern-theory evaluator, and `N₁ = C·A/π` against the lattice Chern number,
/// on the Haldane model in both phases. The SIGN of `M` is pinned here, because
/// the star product carries the physical `p + A/c` phase of theory (16.2).
#[test]
fn the_first_order_star_term_reproduces_the_orbital_magnetization_and_streda() {
    for (label, mass) in [("topological", 0.3), ("trivial", 1.5)] {
        let lattice = haldane_lattice(1.0, 0.15, HALDANE_PHASE, mass).expect("Haldane");
        let model = lattice.zero_field_model().expect("model");
        let sites = lattice.site_positions();
        let mu = in_gap_chemical_potential(&model, [48, 48, 1], 1).expect("in-gap mu");
        let evaluator =
            orbital_magnetization_tb(&model, [48, 48, 1], 1, mu, None).expect("evaluator");
        let star = star_product_magnetizability(&model, &sites, [48, 48, 1], 1, mu, 128, 1.0, true)
            .expect("star");
        let chern = chern_number_tb(&model, &sites, [48, 48], 1)
            .expect("Chern")
            .round();
        let area = model.cell_volume();
        let streda = chern * area / std::f64::consts::PI;
        let m_rel = (star.magnetization_z - evaluator.magnetization[2]).abs()
            / evaluator.magnetization[2].abs();
        println!(
            "[§8.6 step 1] Haldane {label}: M_z(star) = {:.12e}, M_z(evaluator) = {:.12e}, rel \
             {m_rel:.3e}; N1 = {:.12e}, C*A/pi = {streda:.12e}; chi_phi(star) = {:.6e}",
            star.magnetization_z,
            evaluator.magnetization[2],
            star.particle_number_first,
            star.chi_phi
        );
        assert!(evaluator.magnetization[2].abs() > 1.0e-7, "non-vacuity");
        assert!(
            m_rel <= 1.0e-8,
            "{label}: the first-order star term gives M_z = {} but the modern-theory evaluator \
             gives {} (relative {m_rel:.3e})",
            star.magnetization_z,
            evaluator.magnetization[2]
        );
        assert!(
            (star.particle_number_first - streda).abs() <= 1.0e-8,
            "{label}: N1 = {} but Streda with the lattice Chern number gives {streda}",
            star.particle_number_first
        );
    }
}

/// design §8.4–§8.6 item (b): every PRODUCTION entry point that would have to
/// answer a periodic magnetism question refuses with a typed, stage-named
/// deferral — and nothing in this file changes that.
///
/// The synthetic certificate above does not validate GZ-X susceptibility for
/// an interacting periodic state. The projected and exact orbital moment
/// routes have different Gaussian-basis requirements.
#[test]
fn the_production_pbc_magnetism_entry_points_refuse_with_their_stages() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let cell = Lattice::new([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]).expect("cell");
    let molecule = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom)
        .expect("water")
        .with_cell(cell);
    let options = GeneratedScfOptions::default();
    let state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("periodic SCF state");

    // --magnetizability on a periodic input (design §8.6, GZ-X).
    let error = magnetizability(
        &state,
        &options,
        MagneticModel::LondonPhasePlusTmag,
        ExchangeAntisym::production(),
    )
    .unwrap_err();
    let GxtbError::NotImplemented { stage, feature } = &error else {
        panic!("--magnetizability on a cell must be a typed deferral, got {error:?}");
    };
    println!("[§8.6 step 1] --magnetizability on a cell: stage {stage}");
    assert!(
        stage.contains("8.4") || stage.contains("8.6"),
        "the stage must name design §8.4/8.6; got {stage}"
    );
    assert!(
        feature.contains("magnetic translation group"),
        "the refusal must say WHY there is no phased H(k): {feature}"
    );

    // The direct PBC NMR request and the GZ-X chi.
    for (label, error, wanted) in [
        (
            "direct NMR",
            direct_nmr_shieldings(&state).unwrap_err(),
            "§8.5",
        ),
        (
            "GZ-X periodic chi",
            periodic_susceptibility(&state).unwrap_err(),
            "§8.6",
        ),
        (
            "modern-theory M with the exact second moment",
            orbital_magnetization(
                &state,
                OrbitalMagnetizationRoute::ModernTheory,
                SecondMoment::Exact,
            )
            .unwrap_err(),
            "§8.4",
        ),
    ] {
        let GxtbError::NotImplemented { stage, .. } = &error else {
            panic!("{label} must be a typed deferral, got {error:?}");
        };
        println!("[§8.6 step 1] {label}: stage {stage}");
        assert!(
            stage.contains(wanted),
            "{label}: the stage must name the design notes {wanted}; got {stage}"
        );
    }

    let projected = orbital_magnetization(
        &state,
        OrbitalMagnetizationRoute::ModernTheory,
        SecondMoment::Projected,
    )
    .expect("projected orbital magnetization of a periodic insulator");
    assert!(projected.converged);
    assert_eq!(projected.route, OrbitalMagnetizationRoute::ModernTheory);
    assert!(projected.m.iter().all(|component| component.abs() < 1e-15));

    // The same zero is known independently from time reversal.
    let identity = orbital_magnetization(
        &state,
        OrbitalMagnetizationRoute::TimeReversalIdentity,
        SecondMoment::Exact,
    )
    .expect("the identity route always succeeds");
    assert_eq!(identity.m, [0.0; 3]);
    assert!(
        identity.warnings.iter().any(|w| w.contains("identity")),
        "the exact zero must be labelled an identity"
    );
}

/// `E(φ)` is even in `φ` (time reversal, `H(−B) = H(B)*`), which is what makes
/// the one-sided difference `2[E(1/q) − E(0)]q²` a CENTRED second difference.
#[test]
fn the_flux_energy_is_even_in_the_flux() {
    let lattice = checkerboard_lattice(1.0, 0.3, 1.2, 0.5).expect("checkerboard");
    for denominator in [8usize, 16] {
        let plus = harper_energy(&lattice, 1, denominator, 1, [32, 16, 1]).expect("E(+1/q)");
        let minus = harper_energy(&lattice, -1, denominator, 1, [32, 16, 1]).expect("E(-1/q)");
        let difference = (plus.energy_per_site - minus.energy_per_site).abs();
        println!(
            "[§8.6 step 1] evenness at q = {denominator}: |E(+1/q) - E(-1/q)| = {difference:.3e}, \
             gap = {:.4}",
            plus.principal_gap
        );
        assert!(
            difference <= 1.0e-13,
            "E(phi) must be even; |E(+1/{denominator}) - E(-1/{denominator})| = {difference:.3e}"
        );
    }
}
