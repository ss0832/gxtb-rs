// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Part-level gates for the three kernel derivatives design §11 (analytic NN parameter adjoints) had to
//! write out (`∂τ₃/∂η`, `∂γ_MFX/∂w`, `∂avg/∂U`) and for the γ₂ direction that
//! reuses the production `∂γ/∂η`.
//!
//! These are deliberately BELOW the SCF. The end-to-end gate in
//! `crate::nn::adjoint_analytic::tests` compares the whole chain against a
//! re-converged central difference, which is the statement that matters — but
//! when it fails it cannot say which of four factors is wrong. Each test here
//! differentiates ONE production builder in ONE variable, so a failure names
//! the factor.

use super::*;
use crate::formula::{avg_mfx_hardness, mfx_offsite_gamma};
use crate::molecule::{Atom, Molecule};

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -0.143225],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.489554, 1.136548],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.489554, 1.136548],
            },
        ],
        0,
    )
    .expect("water")
}

fn calculator() -> GxtbCalculator {
    let store =
        crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
    GxtbCalculator::new(store)
}

/// At zero distance the kernel is `α w`, so its weight derivative is `α`.
#[test]
fn the_mfx_gamma_weight_derivative_is_alpha_at_zero_distance() {
    let (alpha, omega, k0, k1) = (0.31, 0.42, 1.7, 0.23);
    for w in [0.15, 0.35, 0.81] {
        let value = mfx_offsite_gamma(0.0, w, 3.1, alpha, omega, k0, k1);
        let slope = mfx_offsite_gamma_deriv_w(0.0, w, 3.1, alpha, omega, k0, k1);
        assert!((value - alpha * w).abs() < 1.0e-15, "value {value} at w = {w}");
        assert!((slope - alpha).abs() < 1.0e-15, "slope {slope} at w = {w}");
    }
}

/// `∂γ_MFX/∂w` against a central difference of the production value kernel,
/// arbitrated by step halving.
///
/// The kernel's `w` dependence sits in the denominator `D = r + e^{−ar}/w`, so
/// a sign slip there is the single most plausible error and it produces a
/// gradient that still points somewhere.
#[test]
fn the_mfx_gamma_weight_derivative_matches_a_richardson_arbitrated_difference() {
    let (alpha, omega, k0, k1) = (0.31, 0.42, 1.7, 0.23);
    // Three points inside the regime where `w` MATTERS. The kernel's whole `w`
    // dependence is the `e^{−ar}/w` term of the denominator, which is
    // exponentially suppressed against `r`: past about 6 bohr the derivative is
    // `O(1e-9)` against a kernel of `O(0.14)`, so a central difference there is
    // pure round-off and the step-halving ratio is noise. Testing it anyway
    // would only measure the difference's floor, so the fixtures stay where the
    // physics is — and the far-field limit `∂γ/∂w → 0` is a structural
    // consequence of the closed form, not something a difference could confirm.
    for &(r, w, r0) in &[
        (1.4_f64, 0.35_f64, 3.1_f64),
        (3.9, 0.81, 4.4),
        (0.9, 0.15, 2.5),
    ] {
        let analytic = mfx_offsite_gamma_deriv_w(r, w, r0, alpha, omega, k0, k1);
        let value = |h: f64| {
            (mfx_offsite_gamma(r, w + h, r0, alpha, omega, k0, k1)
                - mfx_offsite_gamma(r, w - h, r0, alpha, omega, k0, k1))
                / (2.0 * h)
        };
        let base = 1.0e-3 * w;
        let (coarse, medium, fine) = (value(base), value(0.5 * base), value(0.25 * base));
        let ratio = (coarse - medium) / (medium - fine);
        let richardson = (4.0 * fine - medium) / 3.0;
        assert!(
            (3.5..=4.5).contains(&ratio),
            "∂γ/∂w at (r={r}, w={w}): step-halving ratio {ratio:.4} is outside [3.5, 4.5]; the \
             difference is not in its O(h²) regime, so the comparison is REJECTED"
        );
        let residual = (analytic - richardson).abs();
        let relative = residual / richardson.abs().max(1.0e-300);
        // The difference's own ROUND-OFF FLOOR, from IEEE-754 rather than from
        // a guess: `γ` carries `|γ|·ε` of representation error, the central
        // difference divides it by the step on each of two evaluations, and
        // the Richardson combination amplifies the finest stencil by 4/3 and
        // the coarser one by 1/6 — under 3/2 in total. `k = 8` ulp bounds the
        // rounding of the kernel's own erf/exp chain. At `r = 3.9` the kernel
        // is `O(0.25)` while its `w` derivative is `O(2.5e-6)`, so the relative
        // bound alone would be asking the difference for a number below its
        // own resolution.
        let resolution =
            1.5 * 8.0 * mfx_offsite_gamma(r, w, r0, alpha, omega, k0, k1).abs() * f64::EPSILON
                / (0.25 * base);
        println!(
            "analytic NN parameter adjoints part gate ∂γ_MFX/∂w (r={r}, w={w}): analytic {analytic:+.12e}  ref \
             {richardson:+.12e}  rel {relative:.3e}  abs {residual:.3e}  ratio {ratio:.4}  \
             resolution {resolution:.3e}"
        );
        assert!(
            relative <= 1.0e-8 || residual <= resolution,
            "∂γ/∂w at (r={r}, w={w}): analytic {analytic:.12e} vs arbitrated difference \
             {richardson:.12e} — relative {relative:.3e} > 1e-8 and the absolute residual \
             {residual:.3e} is ABOVE the difference's own resolution {resolution:.3e}"
        );
    }
}

/// `∂avg_mfx_hardness/∂U_a` against a central difference of the production
/// interpolation, at every ξ regime it branches on.
///
/// The value function SHORT-CIRCUITS ξ = 1 and ξ = 2 to closed forms and takes
/// the general `powf` path otherwise. One logarithmic-derivative expression is
/// claimed to cover all three; this is what makes that a measurement.
#[test]
fn the_mfx_hardness_average_derivative_covers_every_exponent_branch() {
    for &xi in &[1.0_f64, 2.0, 1.5, 0.7] {
        for &(ua, ub) in &[(0.41_f64, 0.63_f64), (1.9, 0.22)] {
            let analytic = avg_mfx_hardness_deriv_first(ua, ub, xi);
            let value = |h: f64| {
                (avg_mfx_hardness(ua + h, ub, xi) - avg_mfx_hardness(ua - h, ub, xi)) / (2.0 * h)
            };
            let base = 1.0e-4 * ua;
            let (coarse, medium, fine) = (value(base), value(0.5 * base), value(0.25 * base));
            let ratio = (coarse - medium) / (medium - fine);
            let richardson = (4.0 * fine - medium) / 3.0;
            assert!(
                (3.5..=4.5).contains(&ratio),
                "∂avg/∂U_a at (ξ={xi}, U=({ua},{ub})): ratio {ratio:.4} outside [3.5, 4.5]"
            );
            let relative = (analytic - richardson).abs() / richardson.abs().max(1.0e-300);
            println!(
                "analytic NN parameter adjoints part gate ∂avg/∂U_a (ξ={xi}, U=({ua},{ub})): analytic {analytic:+.12e}  \
                 ref {richardson:+.12e}  rel {relative:.3e}"
            );
            assert!(
                relative <= 1.0e-8,
                "∂avg/∂U_a at (ξ={xi}, U=({ua},{ub})): {analytic:.12e} vs {richardson:.12e} \
                 (relative {relative:.3e} > 1e-8)"
            );
        }
    }
}

/// The γ₂ and τ₃ DIRECTION matrices against a central difference of the
/// PRODUCTION builders in the Hubbard parameter itself.
///
/// This is the gate that keeps `tau3_direction`'s mirrored `dt_dh`/`dh_dη`
/// honest, and the one that proves `∂η/∂U = η/U` is really what the builders
/// see (the proportionality is an algebraic claim about
/// `required_shell_hardness`, and a future CN-coupled Hubbard table would break
/// it silently). Both kernels are differenced through the SAME shift table the
/// SCF would install, so nothing about the parameter plumbing is assumed.
#[test]
fn the_charge_kernel_directions_match_the_production_builders() {
    let calc = calculator();
    let molecule = water();
    let mut options = crate::integrals::GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;

    let entry = crate::nn::registry::class("hubbard").expect("registered");
    let shifts = NnParameterShifts::zeros(molecule.len(), 4);
    let mut with_shifts = options.clone();
    with_shifts.nn_shifts = Some(std::sync::Arc::new(shifts.clone()));
    let (_result, state) = calc
        .calculate_with_generated_state(&molecule, with_shifts)
        .expect("scf");

    let basis = crate::integrals::build_shell_basis(
        calc.parameters(),
        &molecule,
        &state.basis_cn_input,
        &state.coordination.values,
        &state.basis_q_input,
        &state.scc_options,
    )
    .expect("shell basis");
    let view = calc
        .parameters()
        .gxtb_with_shifts(crate::nn::ShiftView::new(&shifts));
    let (eta, _d_eta_dcn, gexp) = crate::integrals::charge_second_order_hardness_inputs(
        &view,
        &basis,
        &state.coordination.values,
        state.scc_options.include_second_order_hubbard_cn_scaling,
    )
    .expect("hardness inputs");
    let active: Vec<bool> = basis.iter().map(charge_shell_active).collect();

    // The analytic direction for atom 0's Hubbard parameter, in RAW-output
    // units: `∂η/∂x = (η/U)·(dU/dx)`.
    let numbers = molecule.atomic_numbers();
    let baseline = calc
        .parameters()
        .gxtb()
        .element_f64("pa_hubbard_parameter", numbers[0])
        .expect("table");
    let dp_dx =
        crate::nn::bound::apply_derivative(baseline, 0.0, entry.bound, entry.parameterization);
    let u0 = view
        .hubbard_parameter_for_atom(numbers[0], 0)
        .expect("shifted");
    let mut d_eta = vec![0.0; basis.len()];
    for (index, shell) in basis.iter().enumerate() {
        if shell.atom_index == 0 && active[index] {
            d_eta[index] = eta[index] / u0 * dp_dx;
        }
    }
    let dgamma = gamma2_direction(&basis, &eta, &active, &d_eta, gexp, None)
        .expect("the molecular direction is infallible");
    let dtau = tau3_direction(&basis, &eta, &active, &d_eta, None);

    // The production builders at x ± h, three stencils.
    let kernels_at = |x: f64| {
        let mut probe = shifts.clone();
        probe.raw_mut("hubbard").expect("class")[0] = x;
        let probe_view = calc
            .parameters()
            .gxtb_with_shifts(crate::nn::ShiftView::new(&probe));
        let probe_basis = crate::integrals::build_shell_basis(
            calc.parameters(),
            &molecule,
            &state.basis_cn_input,
            &state.coordination.values,
            &state.basis_q_input,
            &state.scc_options,
        )
        .expect("shell basis");
        let (gamma, _) = crate::integrals::build_charge_gamma2(
            &probe_view,
            &molecule,
            &probe_basis,
            &state.coordination.values,
            &state.coordination.derivatives,
            state.scc_options.include_second_order_hubbard_cn_scaling,
            false,
        )
        .expect("gamma2");
        let (tau, _) = crate::integrals::build_charge_tau3(
            &probe_view,
            &molecule,
            &probe_basis,
            &state.coordination.values,
            &state.coordination.derivatives,
            state.scc_options.include_second_order_hubbard_cn_scaling,
            false,
        )
        .expect("tau3");
        (gamma, tau)
    };

    let base = 0.08 * entry.bound / crate::nn::bound::INNER_SCALE;
    let difference = |h: f64| {
        let (gp, tp) = kernels_at(h);
        let (gm, tm) = kernels_at(-h);
        let mut dg = Matrix::zeros(basis.len(), basis.len());
        let mut dt = Matrix::zeros(basis.len(), basis.len());
        for i in 0..basis.len() {
            for j in 0..basis.len() {
                dg[(i, j)] = (gp[(i, j)] - gm[(i, j)]) / (2.0 * h);
                dt[(i, j)] = (tp[(i, j)] - tm[(i, j)]) / (2.0 * h);
            }
        }
        (dg, dt)
    };
    let (gc, tc) = difference(base);
    let (gm_, tm_) = difference(0.5 * base);
    let (gf, tf) = difference(0.25 * base);

    for (label, analytic, coarse, medium, fine) in [
        ("γ₂", &dgamma, &gc, &gm_, &gf),
        ("τ₃", &dtau, &tc, &tm_, &tf),
    ] {
        let scale = (0..basis.len())
            .flat_map(|i| (0..basis.len()).map(move |j| (i, j)))
            .fold(0.0f64, |acc, (i, j)| acc.max(fine[(i, j)].abs()));
        assert!(
            scale > 1.0e-12,
            "the {label} direction is identically zero on water, so this gate would compare a \
             zero with a zero"
        );
        let mut worst = 0.0f64;
        let mut worst_ratio = f64::NAN;
        for i in 0..basis.len() {
            for j in 0..basis.len() {
                let richardson = (4.0 * fine[(i, j)] - medium[(i, j)]) / 3.0;
                let residual = (analytic[(i, j)] - richardson).abs();
                if residual > worst {
                    worst = residual;
                    worst_ratio =
                        (coarse[(i, j)] - medium[(i, j)]) / (medium[(i, j)] - fine[(i, j)]);
                }
            }
        }
        let relative = worst / scale;
        println!(
            "analytic NN parameter adjoints part gate {label} direction: worst abs {worst:.3e} over scale {scale:.3e} \
             (relative {relative:.3e}, ratio at the worst entry {worst_ratio:.4})"
        );
        assert!(
            relative <= 1.0e-7,
            "the {label} parameter direction disagrees with a Richardson-arbitrated central \
             difference of the PRODUCTION builder by {worst:.6e} against a kernel scale of \
             {scale:.6e} (relative {relative:.3e} > 1e-7)"
        );
    }
}

/// The reassembled exchange energy equals the assembly's own `fock_mfx`.
///
/// The exchange legs contract adjoints that live in shell and atom space,
/// reduced from AO space by a representative-AO map that this module keeps its
/// own copy of. A wrong map produces correctly shaped, completely wrong
/// numbers — every dimension still matches — so the reassembled ENERGY is the
/// check that the map is the assembly's.
#[test]
fn the_reassembled_exchange_energy_matches_the_assembly() {
    let calc = calculator();
    let molecule = water();
    let mut options = crate::integrals::GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    let shifts = NnParameterShifts::zeros(molecule.len(), 4);
    let mut with_shifts = options.clone();
    with_shifts.nn_shifts = Some(std::sync::Arc::new(shifts.clone()));
    let (result, state) = calc
        .calculate_with_generated_state(&molecule, with_shifts)
        .expect("scf");
    let basis = crate::integrals::build_shell_basis(
        calc.parameters(),
        &molecule,
        &state.basis_cn_input,
        &state.coordination.values,
        &state.basis_q_input,
        &state.scc_options,
    )
    .expect("shell basis");
    let legs =
        kernel_parameter_legs(&calc, &molecule, &state, &basis, &shifts).expect("kernel legs");

    assert!(
        legs.certification.exchange_available,
        "the unified exchange route did not run on water, so the exchange legs of `hubbard` and \
         `fock_cscale` were never exercised"
    );
    let reference = result.energy.fock_mfx;
    let residual = (legs.certification.exchange - reference).abs();
    let relative = residual / reference.abs().max(1.0e-300);
    println!(
        "analytic NN parameter adjoints part gate exchange reassembly: {:.15e} vs assembly {reference:.15e} (relative \
         {relative:.3e})",
        legs.certification.exchange
    );
    assert!(
        relative <= 1.0e-12,
        "the reassembled unified-exchange energy is {:.17e} against the assembly's \
         {reference:.17e} (relative {relative:.3e}); the representative-AO map this module uses \
         is not the assembly's, so the exchange adjoints are in the wrong space",
        legs.certification.exchange
    );

    let second = result.energy.second_order_charge;
    let second_residual = (legs.certification.second_order_charge - second).abs();
    println!(
        "analytic NN parameter adjoints part gate second-order reassembly: {:.15e} vs assembly {second:.15e} (abs \
         {second_residual:.3e})",
        legs.certification.second_order_charge
    );
    // The assembly's `second_order_charge` also carries the reference-offsite
    // leg when it is enabled, so this is a bound rather than an equality: what
    // it rules out is the γ₂ contraction being taken against the wrong charges
    // or the wrong kernel, which is an O(1) error.
    assert!(
        second_residual <= 0.5 * second.abs().max(1.0e-12),
        "the reassembled ½qᵀγ₂q is {:.12e} against the assembly's second-order charge energy \
         {second:.12e}; that is not the same kernel",
        legs.certification.second_order_charge
    );
}
