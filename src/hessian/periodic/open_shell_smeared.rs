// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Γ-point OPEN-SHELL analytic Hessian at a FINITE electronic temperature:
//! the gates of the Fermi-smeared unrestricted route on a periodic cell
//! (theory §17, open-shell metallic DFPT, design §19.3–§19.4).
//!
//! At `kT > 0` the unrestricted relaxed Hessian takes the metallic branch
//! ([`crate::hessian::metallic::UnrestrictedSmearedState`]): the coupled
//! collinear response carries `(δP_α, δP_β, δf_α, δf_β, δμ_α, δμ_β)`, with
//! `N_α` and `N_β` separately conserved because the crate's unrestricted SCF
//! fills each channel against its own count. A Γ-point cell is that same
//! object with Γ-folded matrices, so the route needs no periodic code of its
//! own; what it needs is measurement on a fixture that is genuinely metallic
//! in BOTH channels, which the gapped NH2 cell of `super::open_shell` is not.
//!
//! Which of design §19.4 item 1's three `q` gates applies here: only the exact
//! `q = 0` one. This module runs no `q ≠ 0` route; the intraband / Fermi-surface
//! part enters through `δf_σ` and `δμ_σ` exactly as theory §17.5 writes it.

use super::open_shell::{calculator, frobenius_diff, max_abs, max_abs_diff};
use crate::calculator::GxtbCalculator;
use crate::hessian::HessianOptions;
use crate::hessian::metallic::UnrestrictedSmearedState;
use crate::hessian::numerical::numerical_hessian;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::{Atom, Molecule};
use crate::periodic::Lattice;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::Provenance;

/// The electronic temperature of every gate here: 12000 K (`kT = 3.8e-2 Eh`).
///
/// Chosen by `smeared_open_shell_fixture_scan`, not in advance.
/// At 3000 K the compact Li3 cell's unrestricted SCF did not converge in 500
/// cycles and the molecular Li3 α channel had no occupation in `[0.01, 0.99]`
/// (its 10 "partial" bands were all within 1e-2 of 0 or 1); at 6000 K the
/// cell converged but two other Li3 cells did not. At 12000 K every Li3
/// variant converged, with 3/3 (compact cell) and 8/6 (molecule) genuinely
/// fractional α/β occupations and distinct per-spin Fermi levels.
const KELVIN: f64 = 12000.0;

/// A lithium trimer chain, doublet, slightly displaced off the chain axis so
/// no transverse Hessian block vanishes by symmetry.
fn lithium_atoms() -> Vec<Atom> {
    [[0.0, 0.05, -0.03], [4.8, -0.10, 0.07], [10.1, 0.06, 0.12]]
        .into_iter()
        .map(|position| Atom {
            atomic_number: 3,
            position,
        })
        .collect()
}

/// The compact sheared cell: the chain is periodic along `a1` (15.2 bohr, so
/// the end atoms are 5.1 bohr from the next image) and the perpendicular
/// images sit ~9.5 bohr away.
fn chain_cell() -> Lattice {
    Lattice::new([[15.2, 0.0, 0.0], [0.3, 9.5, 0.0], [-0.2, 0.25, 9.8]]).expect("chain cell")
}

fn doublet(cell: Option<Lattice>) -> Molecule {
    let molecule =
        Molecule::with_charge_and_multiplicity(lithium_atoms(), 0, 2).expect("Li3 doublet");
    match cell {
        Some(cell) => molecule.with_cell(cell),
        None => molecule,
    }
}

fn smeared_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options.scf.electronic_kt = Some(KELVIN * crate::scf::KT_PER_KELVIN);
    options
}

fn smeared_state(generated: &GeneratedScfState, kt: f64) -> UnrestrictedSmearedState {
    let state = &generated.electronic_state;
    UnrestrictedSmearedState::from_converged(
        state.alpha_fock.as_ref().expect("alpha Fock"),
        state.beta_fock.as_ref().expect("beta Fock"),
        state.overlap.as_ref().expect("overlap"),
        state.alpha_electron_count.expect("alpha electrons"),
        state.beta_electron_count.expect("beta electrons"),
        kt,
    )
    .expect("smeared open-shell reference")
}

fn displaced(molecule: &Molecule, coordinate: usize, delta: f64) -> Molecule {
    crate::hessian::frozen_row::displaced_preserving_cell(molecule, coordinate, delta)
        .expect("displaced geometry")
}

/// `(A, E)` of one cell-preserving displaced SCF.
fn free_and_internal_energy(
    calc: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> (f64, f64) {
    let point = calc
        .calculate_with_generated_scf(molecule, options.clone())
        .expect("displaced SCF");
    (point.energy.free_energy(), point.energy.total())
}

/// NON-VACUITY shared by every gate: the fixture is an open shell whose TWO
/// channels are genuinely fractional, with two different Fermi levels.
fn assert_metallic_in_both_channels(smeared: &UnrestrictedSmearedState, label: &str) {
    let fractional = |occupations: &[f64]| {
        occupations
            .iter()
            .filter(|&&f| (1.0e-2..=0.99).contains(&f))
            .count()
    };
    let alpha = fractional(smeared.alpha.occupations());
    let beta = fractional(smeared.beta.occupations());
    let mu_alpha = smeared.alpha.smearing().fermi_level();
    let mu_beta = smeared.beta.smearing().fermi_level();
    eprintln!(
        "C13UHFPBC {label}: partial bands alpha {} / beta {}, occupations in [0.01, 0.99]: alpha \
         {alpha} / beta {beta}; mu_alpha {mu_alpha:.6e}, mu_beta {mu_beta:.6e} Eh",
        smeared.alpha.partial().len(),
        smeared.beta.partial().len()
    );
    assert!(
        alpha >= 1 && beta >= 1,
        "{label}: a channel has no occupation in [0.01, 0.99] (alpha {alpha}, beta {beta}); the \
         fixture is not metallic in both channels and proves nothing about delta f"
    );
    assert!(
        (mu_alpha - mu_beta).abs() > 1.0e-6,
        "{label}: the two channels share a Fermi level, so a per-spin mu cannot be told from a \
         shared one"
    );
}

/// FIXTURE SCAN (not a gate): which small open-shell cells converge a smeared
/// UHF SCF with genuinely fractional occupations in BOTH channels.
#[test]
#[ignore = "fixture scan; run with --ignored"]
fn smeared_open_shell_fixture_scan() {
    let calc = calculator();
    let chain = |z: u8, xs: [f64; 3]| -> Vec<Atom> {
        [
            [xs[0], 0.05, -0.03],
            [xs[1], -0.10, 0.07],
            [xs[2], 0.06, 0.12],
        ]
        .into_iter()
        .map(|position| Atom {
            atomic_number: z,
            position,
        })
        .collect()
    };
    let cell = |a: f64, b: f64| {
        Lattice::new([[a, 0.0, 0.0], [0.3, b, 0.0], [-0.2, 0.25, b + 0.3]]).expect("cell")
    };
    let candidates: Vec<(&str, Vec<Atom>, Option<Lattice>)> = vec![
        ("Li3 molecule", chain(3, [0.0, 4.8, 10.1]), None),
        (
            "Li3 cell a=15.2 b=9.5",
            chain(3, [0.0, 4.8, 10.1]),
            Some(cell(15.2, 9.5)),
        ),
        (
            "Li3 cell a=15.2 b=14",
            chain(3, [0.0, 4.8, 10.1]),
            Some(cell(15.2, 14.0)),
        ),
        (
            "Li3 uniform cell a=15 b=12",
            chain(3, [0.0, 5.0, 10.0]),
            Some(cell(15.0, 12.0)),
        ),
        ("H3 molecule", chain(1, [0.0, 1.9, 3.9]), None),
        (
            "H3 cell a=6 b=7",
            chain(1, [0.0, 1.9, 3.9]),
            Some(cell(6.0, 7.0)),
        ),
        (
            "H3 cell a=6.3 b=9",
            chain(1, [0.0, 1.9, 3.9]),
            Some(cell(6.3, 9.0)),
        ),
        (
            "Na3 cell a=18 b=12",
            chain(11, [0.0, 5.9, 12.1]),
            Some(cell(18.0, 12.0)),
        ),
    ];
    for kelvin in [3000.0, 6000.0, 12000.0] {
        for (label, atoms, lattice) in &candidates {
            let mut molecule =
                Molecule::with_charge_and_multiplicity(atoms.clone(), 0, 2).expect("doublet");
            if let Some(lattice) = lattice {
                molecule = molecule.with_cell(lattice.clone());
            }
            let mut options = smeared_options();
            options.scf.electronic_kt = Some(kelvin * crate::scf::KT_PER_KELVIN);
            options.include_derivative_buffers = false;
            let started = std::time::Instant::now();
            match calc.generate_scf_state(&molecule, options.clone()) {
                Ok(generated) => {
                    let smeared = smeared_state(&generated, options.resolved_electronic_kt());
                    let fractional = |occupations: &[f64]| {
                        occupations
                            .iter()
                            .filter(|&&f| (1.0e-2..=0.99).contains(&f))
                            .count()
                    };
                    eprintln!(
                        "FIXTURESCAN {kelvin} K {label}: converged in {:.2?}; partial a {} b {}; \
                         fractional a {} b {}; mu_a {:.5} mu_b {:.5}",
                        started.elapsed(),
                        smeared.alpha.partial().len(),
                        smeared.beta.partial().len(),
                        fractional(smeared.alpha.occupations()),
                        fractional(smeared.beta.occupations()),
                        smeared.alpha.smearing().fermi_level(),
                        smeared.beta.smearing().fermi_level()
                    );
                }
                Err(error) => eprintln!(
                    "FIXTURESCAN {kelvin} K {label}: FAILED after {:.2?}: {error}",
                    started.elapsed()
                ),
            }
        }
    }
}

/// ★ ACCEPTANCE GATE — the smeared open-shell periodic analytic Hessian is the
/// second derivative of the Mermin FREE ENERGY `A`, on a cell that is
/// metallic in both spin channels.
///
/// * the analytic gradient on this cell is `−dA/dR` (central difference of
///   `EnergyBreakdown::free_energy`), and differencing `E` instead MISSES — so
///   the cell-preserving numerical Hessian, which differentiates that
///   gradient, is the Hessian of `A` and not of `E`;
/// * the public analytic Hessian against the Richardson-extrapolated numerical
///   Hessian, `≤ 2e-5` Eh/bohr², with the O(h²) regime ratio arbitrated in
///   `[3.5, 4.5]`;
/// * the acoustic sum rule `≤ 1e-6` and the raw antisymmetry, asserted;
/// * THE FALSIFIER (theory §17.6): the same assembly with the occupation
///   response switched off must BREAK the value gate — miss the Richardson
///   reference by more than the `2e-5` bound and by more than 20× what the
///   enabled assembly misses by.
#[test]
fn smeared_open_shell_cell_hessian_is_the_free_energy_curvature() {
    let calc = calculator();
    let options = smeared_options();
    let kt = options.resolved_electronic_kt();
    let crystal = doublet(Some(chain_cell()));
    let nat = crystal.len();
    let ndof = 3 * nat;

    let generated = calc
        .generate_scf_state(&crystal, options.clone())
        .expect("smeared open-shell SCF");
    assert!(generated.electronic_state.alpha_density.is_some());
    assert_metallic_in_both_channels(&smeared_state(&generated, kt), "Li3 chain cell");

    // --- the gradient is -dA/dR on this cell --------------------------------
    let reference = calc
        .calculate_with_generated_scf(&crystal, options.clone())
        .expect("reference point");
    let entropy = reference.energy.free_energy() - reference.energy.total();
    let step = 1.0e-3;
    let mut worst_free = 0.0_f64;
    let mut worst_internal = 0.0_f64;
    let mut largest_force = 0.0_f64;
    for coordinate in 0..ndof {
        let (a_plus, e_plus) =
            free_and_internal_energy(&calc, &displaced(&crystal, coordinate, step), &options);
        let (a_minus, e_minus) =
            free_and_internal_energy(&calc, &displaced(&crystal, coordinate, -step), &options);
        let analytic = reference.gradient[coordinate / 3][coordinate % 3];
        worst_free = worst_free.max((analytic - (a_plus - a_minus) / (2.0 * step)).abs());
        worst_internal = worst_internal.max((analytic - (e_plus - e_minus) / (2.0 * step)).abs());
        largest_force = largest_force.max(analytic.abs());
    }
    eprintln!(
        "C13UHFPBC gradient: -T*S_el {entropy:.3e} Eh, max |g| {largest_force:.3e}; analytic vs \
         dA/dR {worst_free:.3e}, vs dE/dR {worst_internal:.3e} Eh/bohr"
    );
    assert!(
        entropy < -1.0e-4,
        "the entropy term {entropy:.3e} is vacuous"
    );
    assert!(
        largest_force > 1.0e-5,
        "a stationary cell cannot tell A from E"
    );
    assert!(
        worst_free <= 1.0e-7,
        "the smeared open-shell periodic gradient is not -dA/dR: {worst_free:.3e}"
    );
    assert!(
        worst_internal > 20.0 * worst_free.max(1.0e-12),
        "differencing E agrees with the gradient ({worst_internal:.3e}); the fixture cannot tell \
         A from E"
    );

    // --- the public analytic Hessian ---------------------------------------
    let report = crate::hessian::analytic_hessian_report(&calc, &crystal, &options)
        .expect("smeared open-shell periodic analytic Hessian");
    assert!(report.converged, "{:?}", report.warnings);
    // Default EEQ periodic frozen rows and Fock derivatives are analytic.
    assert!(
        matches!(report.provenance, Provenance::Analytic),
        "{:?}",
        report.provenance
    );
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let scale = max_abs(&report.cartesian);

    // --- the falsifier: the same assembly without the occupation channel ----
    let without = {
        let mut state = calc
            .generate_scf_state(&crystal, options.clone())
            .expect("SCF for the falsifier");
        crate::hessian::relaxed_total::relaxed_density_hessian_fd_fr_unrestricted_with_occupation_response(
            &calc,
            &crystal,
            &options,
            &mut state,
            1.0e-3,
            1.0e-3,
            &ResponseSolverConfig::default(),
            false,
        )
        .expect("falsifier Hessian")
    };

    // --- Richardson reference of d²A/dR² -----------------------------------
    let fd_at = |h: f64| {
        numerical_hessian(
            &calc,
            &crystal,
            &options,
            &HessianOptions {
                step_bohr: h,
                ..Default::default()
            },
        )
        .expect("cell-preserving numerical Hessian")
    };
    // Steps 8e-3 / 4e-3 / 2e-3: the O(h²) window of this smeared cell,
    // located by a six-step ladder scan rather than assumed. The
    // successive-difference ratios measured on 1.6e-2 → 5e-4 were 4.50/4.73
    // (max/Frobenius), 3.93/3.75, 2.85/2.98, 4.15/4.40: an h⁴ term above
    // 8e-3 and SCF noise (gradient noise ~2.5e-9 at the 1e-9 tolerances)
    // below 2e-3. Tightening the SCF to 1e-11 does not converge at 12000 K.
    // The integer gates' 1e-2/5e-3/2.5e-3 ladder read 6.83/6.71 here, and
    // 5e-3/2.5e-3/1.25e-3 read 3.13/3.28 — both outside [3.5, 4.5].
    let d_2h = fd_at(8.0e-3);
    let d_h = fd_at(4.0e-3);
    let d_half = fd_at(2.0e-3);
    let ratio_max = max_abs_diff(&d_2h, &d_h) / max_abs_diff(&d_h, &d_half);
    let ratio_fro = frobenius_diff(&d_2h, &d_h) / frobenius_diff(&d_h, &d_half);
    let mut richardson = d_half.scaled(4.0 / 3.0);
    richardson
        .add_scaled_assign(&d_h, -1.0 / 3.0)
        .expect("richardson");
    let dev = max_abs_diff(&report.cartesian, &richardson);
    let dev_single = max_abs_diff(&report.cartesian, &d_h);
    let dev_without = max_abs_diff(&without.matrix, &richardson);
    let moved = max_abs_diff(&without.matrix, &report.cartesian);

    let mut asr = 0.0_f64;
    for row in 0..ndof {
        for beta in 0..3 {
            let sum: f64 = (0..nat)
                .map(|atom| report.cartesian[(row, 3 * atom + beta)])
                .sum();
            asr = if sum.is_nan() {
                f64::NAN
            } else {
                asr.max(sum.abs())
            };
        }
    }
    eprintln!(
        "C13UHFPBC Hessian: analytic vs Richardson {dev:.3e} (single step {dev_single:.3e}); \
         regime ratio max {ratio_max:.3} / Frobenius {ratio_fro:.3}; |H|_max {scale:.3e}; ASR \
         {asr:.3e}; raw antisymmetry {:.3e}; FALSIFIER (delta f off) vs Richardson \
         {dev_without:.3e}, |H_off - H| {moved:.3e}",
        report.antisymmetry
    );
    for (label, ratio) in [("max-norm", ratio_max), ("Frobenius", ratio_fro)] {
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the numerical reference of d2A/dR2 is not in its O(h^2) regime ({label} {ratio:.3})"
        );
    }
    assert!(scale > 1.0e-3, "|H|_max {scale:.3e} is vacuous");
    assert!(
        report.antisymmetry <= 1.0e-8 * scale,
        "raw smeared open-shell periodic Hessian antisymmetry {:.3e}",
        report.antisymmetry
    );
    assert!(
        dev <= 2.0e-5,
        "smeared open-shell periodic Hessian vs Richardson d2A/dR2: {dev:.3e}"
    );
    assert!(asr <= 1.0e-6, "acoustic sum rule {asr:.3e}");
    assert!(
        dev_without > 2.0e-5 && dev_without > 20.0 * dev,
        "the falsifier does not break the value gate: without delta f {dev_without:.3e}, with \
         {dev:.3e}"
    );
}

/// ★ THE PARTICLE-NUMBER RESPONSE, per spin (design §19.4 item 2; the user's
/// formula-level review, item 1): `δN_σ` is COMPUTED from the actual
/// first-order objects and gated at zero, and `δμ_σ` is SOLVED from
/// `δN_σ = 0` in closed form and compared with the multiplier the constrained
/// solve returned — never assigned.
///
/// For every coordinate `b` of the compact metallic cell the coupled smeared
/// solve is run directly, and then, independently of the solver's projector:
///
/// ```text
///   F¹_σ      = F_R,b^σ + K^σ[P^{b,α}, P^{b,β}]            (full first-order Fock)
///   δε^σ_n    = [C_σᵀ (F¹_σ − ε^σ_n S_b) C_σ]_nn            (theory (17.5))
///   δμ_σ^cf   = Σ_n Θ^σ_n δε^σ_n / Σ_n Θ^σ_n                (theory (17.7))
///   δf^σ_n,cf = −Θ^σ_n (δε^σ_n − δμ_σ)                      (theory (17.8))
///   δN_σ      = Σ_n δf^σ_n ,   δN_σ^cf = Σ_n δf^σ_n,cf
/// ```
///
/// Gated: both `δN_σ` vanish on the scale of `max|δf|`; the per-band identity
/// `δf_cf = δf` and `δμ^cf = δμ` close to the CG tolerance; the two channels'
/// `δμ` differ (a shared reservoir would force them equal); the multipliers
/// are resolvably nonzero; and the acoustic combination `Σ_κ δμ_σ^{(κβ)}`
/// vanishes (theory §17.6: a rigid translation moves no level).
#[test]
fn smeared_open_shell_cell_particle_numbers_are_conserved_per_spin() {
    let calc = calculator();
    let options = smeared_options();
    let kt = options.resolved_electronic_kt();
    let crystal = doublet(Some(chain_cell()));
    let nat = crystal.len();
    let ndof = 3 * nat;
    let mut generated = calc
        .generate_scf_state(&crystal, options.clone())
        .expect("smeared open-shell SCF");
    let smeared = smeared_state(&generated, kt);
    assert_metallic_in_both_channels(&smeared, "Li3 chain cell (particle numbers)");

    let pa = generated
        .electronic_state
        .alpha_density
        .clone()
        .expect("alpha");
    let pb = generated
        .electronic_state
        .beta_density
        .clone()
        .expect("beta");
    let overlap_derivatives = generated
        .electronic_state
        .overlap_derivatives
        .clone()
        .expect("dS/dR");
    let columns: Vec<(Matrix, Matrix)> = (0..ndof)
        .map(|coordinate| {
            crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives(
                &calc, &crystal, &options, &generated, &pa, &pb, coordinate,
            )
            .expect("per-spin F_R")
        })
        .collect();
    let config = ResponseSolverConfig::default();
    let snapshot = generated.electronic_state.clone();
    let mut kernel = |dpa: &Matrix, dpb: &Matrix| {
        crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply(
            &snapshot,
            &mut generated.scc_potential,
            &options,
            &pa,
            &pb,
            dpa,
            dpb,
        )
    };

    let mut worst_count = 0.0_f64;
    let mut worst_count_closed = 0.0_f64;
    let mut worst_band_identity = 0.0_f64;
    let mut worst_mu_gap = 0.0_f64;
    let mut largest_mu = 0.0_f64;
    let mut largest_spin_split = 0.0_f64;
    let mut largest_delta_f = 0.0_f64;
    let mut acoustic = [[0.0_f64; 2]; 3];
    for (coordinate, (f_alpha, f_beta)) in columns.iter().enumerate() {
        let s_b = &overlap_derivatives[coordinate];
        let response = smeared
            .solve(
                f_alpha,
                f_beta,
                s_b,
                &mut kernel,
                &format!("R(coordinate {coordinate})"),
                &config,
            )
            .expect("smeared open-shell solve");
        assert!(response.converged, "{:?}", response.warnings);
        let (k_alpha, k_beta) =
            kernel(&response.density_alpha, &response.density_beta).expect("kernel");
        let channels = [
            (
                &smeared.alpha,
                f_alpha,
                k_alpha,
                &response.delta_f_alpha,
                &response.occupation_alpha,
            ),
            (
                &smeared.beta,
                f_beta,
                k_beta,
                &response.delta_f_beta,
                &response.occupation_beta,
            ),
        ];
        let mut channel_mu = [0.0_f64; 2];
        for (spin, (channel, f_r, k, delta_f, occupation)) in channels.into_iter().enumerate() {
            let mut first_order = f_r.clone();
            first_order.add_assign(&k).expect("F1");
            let c = channel.coefficients();
            let fock_mo = c
                .transpose()
                .mul(&first_order)
                .expect("CtF")
                .mul(c)
                .expect("CtFC");
            let overlap_mo = c.transpose().mul(s_b).expect("CtS").mul(c).expect("CtSC");
            let smearing = channel.smearing();
            let mut numerator = 0.0_f64;
            let mut dos = 0.0_f64;
            let mut count = 0.0_f64;
            let mut count_closed = 0.0_f64;
            let mut channel_max_df = 0.0_f64;
            let mut band_residual = 0.0_f64;
            for &n in channel.partial() {
                let eps = channel.energies()[n];
                let delta_eps = fock_mo[(n, n)] - eps * overlap_mo[(n, n)];
                let theta = smearing.diagonal_ratio(eps);
                numerator += theta * delta_eps;
                dos += theta;
                let closed = -theta * (delta_eps - occupation.delta_mu);
                count += delta_f[n];
                count_closed += closed;
                channel_max_df = channel_max_df.max(delta_f[n].abs());
                band_residual = band_residual.max((closed - delta_f[n]).abs());
            }
            let mu_closed = numerator / dos;
            let floor = channel_max_df.max(1.0e-12);
            worst_count = worst_count.max(count.abs() / floor);
            worst_count_closed = worst_count_closed.max(count_closed.abs() / floor);
            worst_band_identity = worst_band_identity.max(band_residual / floor);
            worst_mu_gap = worst_mu_gap.max((mu_closed - occupation.delta_mu).abs());
            largest_mu = largest_mu.max(occupation.delta_mu.abs());
            largest_delta_f = largest_delta_f.max(channel_max_df);
            channel_mu[spin] = occupation.delta_mu;
            acoustic[coordinate % 3][spin] += occupation.delta_mu;
            eprintln!(
                "C13UHFPBC coordinate {coordinate} spin {spin}: dmu (solver) {:+.6e}, dmu (closed \
                 form from dN = 0) {mu_closed:+.6e}, dN (solver) {count:+.3e}, dN (closed form) \
                 {count_closed:+.3e}, max |df| {channel_max_df:.3e}",
                occupation.delta_mu
            );
        }
        largest_spin_split = largest_spin_split.max((channel_mu[0] - channel_mu[1]).abs());
    }
    let acoustic_worst = acoustic
        .iter()
        .flat_map(|axis| axis.iter())
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    eprintln!(
        "C13UHFPBC particle numbers: worst |dN_sigma|/max|df| solver {worst_count:.3e}, closed \
         form {worst_count_closed:.3e}; per-band identity {worst_band_identity:.3e}; |dmu_cf - \
         dmu| {worst_mu_gap:.3e}; max |dmu| {largest_mu:.3e}; max |dmu_a - dmu_b| \
         {largest_spin_split:.3e}; max |df| {largest_delta_f:.3e}; acoustic sum of dmu \
         {acoustic_worst:.3e}"
    );
    assert!(
        largest_delta_f > 1.0e-4,
        "the occupation response is vacuous"
    );
    assert!(
        largest_mu > 1.0e-4,
        "every dmu_sigma is vacuous ({largest_mu:.3e})"
    );
    assert!(
        largest_spin_split > 1.0e-5,
        "the two channels returned the same dmu everywhere ({largest_spin_split:.3e})"
    );
    assert!(
        worst_count <= 1.0e-10,
        "the constrained solve does not conserve N_sigma: {worst_count:.3e}"
    );
    assert!(
        worst_count_closed <= 1.0e-6,
        "dN_sigma rebuilt from the first-order objects does not vanish: {worst_count_closed:.3e}"
    );
    assert!(
        worst_band_identity <= 1.0e-6,
        "per-band identity df = -Theta (d eps - dmu) violated: {worst_band_identity:.3e}"
    );
    assert!(
        worst_mu_gap <= 1.0e-6 * largest_mu.max(1.0),
        "dmu solved from dN = 0 disagrees with the multiplier: {worst_mu_gap:.3e}"
    );
    // The bound is relative to the largest multiplier and was calibrated on
    // the first measurement (4.8e-9 absolute, 6.8e-8 relative),
    // when the per-coordinate δμ carried the CG tolerance AND the O(h²)
    // truncation of the then-ledgered the periodic AES F_R `F_R` FD row. The periodic AES F_R part is gone
    //; the bound is kept, not tightened, until re-measured.
    assert!(
        acoustic_worst <= 1.0e-6 * largest_mu,
        "a rigid translation shifts a Fermi level: {acoustic_worst:.3e}"
    );
}

/// ★ BIG-BOX LIMIT of the smeared open-shell Hessian against the MOLECULAR
/// smeared unrestricted analytic Hessian at the same temperature.
///
/// The same construction as `super::open_shell`'s integer gate — the physical
/// Γ-box image tail arbitrated to decay as `1/L³` between successive boxes
/// (within `±12.5%` of `(L₂/L₁)³`) and removed by the two-box extrapolant,
/// which must meet the molecular Hessian to `≤ 1e-6` — on LARGER boxes.
///
/// Why larger: on the 30/45/60 ladder this smeared chain measured
/// `|H_box − H_mol|` = `1.688e-4`, `4.264e-5`, `1.663e-5`, tail
/// ratios `3.960` (pure 1/L³: 3.375) and `2.564` (2.370), and a 1/L³
/// extrapolant miss of `2.36e-6`. A two-term fit `a/L³ + b/L⁵` to those three
/// points gives `a = 3.2`, `b = 1.36e3`, whose `b` term alone predicts an
/// extrapolant miss of `−2.35e-6` — the measured one. The residual is a
/// physical `1/L⁵` image multipole tail, not a defect, and it shrinks as `L⁻²`
/// relative to the leading term; at `(90, 120)` the same fit predicts a miss
/// of `7e-8`. The 30- and 45-bohr boxes are reported, not arbitrated.
#[test]
fn smeared_open_shell_big_box_limit_matches_the_molecular_hessian() {
    let calc = calculator();
    let options = smeared_options();
    let kt = options.resolved_electronic_kt();
    let hessian_of = |molecule: &Molecule| {
        let report = crate::hessian::analytic_hessian_report(&calc, molecule, &options)
            .expect("smeared open-shell analytic Hessian");
        assert!(report.converged, "{:?}", report.warnings);
        report.cartesian
    };
    let molecule = doublet(None);
    {
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("molecular SCF");
        assert_metallic_in_both_channels(&smeared_state(&generated, kt), "molecular Li3");
    }
    let molecular = hessian_of(&molecule);
    let edges = [30.0_f64, 45.0, 60.0, 90.0, 120.0];
    let boxed: Vec<Matrix> = edges
        .iter()
        .map(|&edge| {
            let cell = Lattice::new([[edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]])
                .expect("cubic box");
            hessian_of(&doublet(Some(cell)))
        })
        .collect();
    let gaps: Vec<f64> = boxed
        .iter()
        .map(|matrix| max_abs_diff(matrix, &molecular))
        .collect();
    let last = edges.len() - 1;
    let (w1, w2) = (edges[last - 1].powi(3), edges[last].powi(3));
    let mut extrapolated = boxed[last].scaled(w2 / (w2 - w1));
    extrapolated
        .add_scaled_assign(&boxed[last - 1], -w1 / (w2 - w1))
        .expect("extrapolant");
    let limit = max_abs_diff(&extrapolated, &molecular);
    let listed: Vec<String> = edges
        .iter()
        .zip(&gaps)
        .map(|(edge, gap)| format!("{gap:.3e} (L={edge})"))
        .collect();
    eprintln!(
        "C13UHFPBC big box: |H_box - H_mol| = {}; 1/L^3-extrapolated (90, 120) vs molecular \
         {limit:.3e}",
        listed.join(", ")
    );
    for pair in 0..last {
        let expected = (edges[pair + 1] / edges[pair]).powi(3);
        let ratio = gaps[pair] / gaps[pair + 1];
        eprintln!(
            "C13UHFPBC big box tail ratio L={} -> L={}: {ratio:.4} (pure 1/L^3: {expected:.4})",
            edges[pair],
            edges[pair + 1]
        );
        // Arbitrated on the boxes the extrapolant uses and the one before.
        if pair + 2 >= last {
            assert!(
                (0.875 * expected..=1.125 * expected).contains(&ratio),
                "the smeared periodic-minus-molecular gap does not decay as 1/L^3 between L = \
                 {} and {} ({ratio:.4} vs {expected:.4})",
                edges[pair],
                edges[pair + 1]
            );
        }
    }
    assert!(
        gaps[last - 1] > 1.0e-6,
        "the L = 90 tail {:.3e} is vacuous against the 1e-6 bound",
        gaps[last - 1]
    );
    assert!(
        limit <= 1.0e-6,
        "the extrapolated smeared open-shell box Hessian misses the molecular one by {limit:.3e}"
    );
}
