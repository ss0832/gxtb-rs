// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The GEOMETRY GRADIENT of a finite-`B` state — the PHASE legs (design §8.2,
//! the imaginary response and magnetizability).
//!
//! # The term with no zero-field counterpart
//!
//! At `B = 0` a nuclear displacement moves only the INTEGRALS, and every leg of
//! the production gradient is `⟨adjoint, ∂(integral)/∂R⟩`. At finite `B` the
//! pair phase
//!
//! ```text
//!   θ_μν = (1/2c) B·(R_μ × R_ν)
//! ```
//!
//! is itself built from the nuclear coordinates, so it has its own derivative,
//! and that derivative multiplies EVERY family — there is no block in the
//! Hamiltonian that the phase does not touch. It is the leg a zero-field
//! gradient has no slot for, so it is the one a port would drop silently: the
//! result would still be exactly right at `B = 0`, still translationally
//! covariant (both `Θ` and its derivative are covariant on their own), and
//! wrong at `O(B)` everywhere else. This module builds it explicitly and gates
//! it on its own, in isolation from every integral derivative.
//!
//! ## `∂θ/∂R`, derived
//!
//! With `R_μ` carried by the atom `A(μ)` and `e_a` the Cartesian unit vector,
//! the scalar triple product gives `B·(e_a × R_ν) = e_a·(R_ν × B)` and
//! `B·(R_μ × e_a) = e_a·(B × R_μ)`, so
//!
//! ```text
//!   ∂θ_μν/∂R_{κ,a} = (1/2c) [ δ_{κ,A(μ)} (R_ν × B)_a + δ_{κ,A(ν)} (B × R_μ)_a ] .
//! ```
//!
//! Both terms are needed: dropping either leaves a quantity that is still
//! antisymmetric in `μν` and still vanishes at `B = 0`, and is half the answer.
//!
//! ## `∂E/∂θ`, per family
//!
//! The pair-midpoint Hamiltonian is
//! `H(B) = Θ ∘ F_pl + H^ACP(B) + K_x(B) + T^mag(B)`, and each family reaches
//! `θ` differently:
//!
//! | family | how `θ` enters | `Φ_μν := ∂E/∂θ_μν` |
//! |---|---|---|
//! | every pair-local block | only through `P_eff` | `F_pl,μν · P_eff′_μν` |
//! | the unified exchange | through the metric `S(B) = Θ ∘ S` | `S_μν (A^I cos θ − A^R sin θ)_μν` |
//! | `T^mag = Θ ∘ (t⁽¹⁾+t⁽²⁾)` | through `P_eff` AND `P_eff′` | `P_eff′_μν T^R_μν − P_eff,μν T^I_μν` |
//! | the Pulay term `−Re tr(W dS(B))` | through the metric | `−(W_eff′ ∘ S)_μν` |
//!
//! with `A^R + iA^I := ∂E_x/∂(Re S(B)) + i∂E_x/∂(Im S(B))`
//! ([`crate::magnetic::scf_complex::ComplexExchangeGeometryAdjoints`]) and
//! `W_eff′ := Im(W ∘ Θ̄)`.
//!
//! The first row is the one that carries the whole charge stage, `H0`, and the
//! dynamic-OFX `λ` response, and it follows from ONE differentiation:
//! `P_eff = Re P ∘ cos θ + Im P ∘ sin θ` gives `∂P_eff,μν/∂θ_μν = P_eff′_μν`
//! termwise, so `∂E_pl/∂θ_μν = (∂E/∂P_eff)_μν P_eff′_μν = F_pl,μν P_eff′_μν`.
//! Two facts make that legitimate where it may look doubtful. `dθ` stays
//! ANTISYMMETRIC under any nuclear displacement (it is `θ` of a moved
//! geometry), so `dP_eff = P_eff′ ∘ dθ` is a Hadamard product of two
//! antisymmetric matrices and is therefore SYMMETRIC — which is exactly the
//! class of perturbation production's symmetric Fock is the derivative for. And
//! `F_pl` is the FULL `∂E/∂P_eff`, `λ`-response potential included, so the
//! charge-mediated chains (`q → λ → E_x`, `q → E_charge`, `q → E_rep`, …) are
//! in it rather than needing their own phase legs.
//!
//! The ACP is NOT in the table: its phase is the THREE-centre
//! `Θ_{μP}Θ_{Pν}`, whose angles `φ_{Pμ} = (1/2c) B·(R_P × R_μ)` are a
//! different set of variables from `θ_μν`, and it carries its own leg
//! ([`acp_phase_gradient`]).
//!
//! # How the whole gradient is assembled
//!
//! The phase legs are one half of `dE(B)/dR`. The other half is the INTEGRAL
//! half, and the `P_eff` theorem gives most of it for free: the parametrised
//! g-xTB functional at finite `B` IS production's functional at `P_eff`, so its
//! derivative is production's own gradient there
//! ([`electronic_state_at_density`] refills the state, and the refill is gated
//! bit-identical at the converged density). What production's assembly cannot
//! know about is added as four CORRECTIONS, each exactly `0.0` at zero field:
//! the phased exchange's adjoints against production's at `P_eff`, the
//! three-centre-phased ACP against the same, the phase legs above, and
//! `T^mag`'s own integral leg ([`tmag_integral_gradient`]) — whose cores are
//! referred to the PAIR MIDPOINT, so they carry a `½ ∂/∂O` chain rule no other
//! derivative family in the crate has.
//!
//! [`magnetic_field_gradient`] is the assembly, and
//! `GxtbCalculator::calculate_with_generated_state` routes a finite-`B` request
//! to it. What is verified, and to what:
//!
//! | gate | measured |
//! |---|---|
//! | `B = 0` is production's gradient, entry by entry | BITWISE, and every finite-`B` leg exactly `+0.0` |
//! | the gradient is `dE/dR` of the energy the same code reports | 2.6008e-9 Eh/bohr against a 6.6543e-2 gradient, Richardson ratios in [3.9698, 4.1644] |
//! | non-vacuity against the zero-field gradient | 1.1881e-5 Eh/bohr, 4568× the agreement above |
//! | N1 rigid-translation covariance | 2.4290e-11 Eh/bohr |
//! | translational sum rule `Σ_κ dE/dR_κ = 0` | 1.8763e-12 Eh/bohr (and 5.0822e-21 for the `T^mag` leg alone) |
//!
//! all on water at `B = (0.6, −0.4, 1.0)` a.u., `|B| = 1.2328828` a.u. =
//! **2114.71 T** in this track's Gaussian atomic units
//! (`1 a.u. = 2.350517570e5 / c = 1715.2555 T`).
//!
//! # The OPEN-SHELL (collinear UHF) reference
//!
//! [`magnetic_field_unrestricted_gradient`] is the same assembly with the two
//! spin channels carried through every phase leg: a real-slot Fock
//! `∂E/∂P_eff^σ` per channel, the exchange adjoints in their `2(A^α + A^β)`
//! combination, the spin-polarization term at the finite-`B` magnetization,
//! and the SPIN-ZEEMAN block — a multiple of the phased metric, so it has an
//! explicit `∂S/∂R` + `∂θ/∂R` leg AND a Pulay leg through `W`, which cancel.
//! What is verified, on the distorted CH3 radical at the same field:
//!
//! | gate | measured |
//! |---|---|
//! | `B = 0` is production's UHF gradient, entry by entry | BITWISE, every finite-`B` leg exactly `+0.0`, at a shell magnetization of 1.2602 |
//! | the gradient is `dE/dR` of the energy the same code reports | 4.0809e-9 Eh/bohr against a 1.1904e-2 gradient, coarse Richardson ratios in [3.9586, 4.0527], fine in [3.9897, 4.0132] |
//! | non-vacuity against the zero-field gradient | 1.4238e-5 Eh/bohr, 3489× the agreement above |
//! | the SPIN-ZEEMAN explicit integral leg (non-vacuity) | 9.6333e-5 Eh/bohr, 23606× the agreement — an implementation keeping only its Pulay half is wrong by this much |
//! | the spin-Zeeman three-leg cancellation | 1.3553e-20 Eh/bohr |
//! | `G(spin-Zeeman on) = G(spin-Zeeman off)`, two separate solves | 2.3061e-13 Eh/bohr |
//! | the `±shift·S` rows really are in the two channel Focks, isolated at the SEEDS | rows 1.1276e-17 against `shift·S` = 4.5036e-3; the phase leg they make is the reported one to 8.7309e-22 of 3.7402e-9 |
//! | the CLOSED-SHELL LIMIT against the restricted assembly | 4.2352e-22 Eh/bohr (8 of 9 components bit-identical, energy bit-identical) |
//! | N1 rigid-translation covariance | 2.3389e-13 Eh/bohr |
//! | translational sum rule `Σ_κ dE/dR_κ = 0` | 5.6091e-14 (and 1.3553e-20 for the spin-Zeeman leg alone) |
//!
//! # The operator-valued phase
//!
//! Under [`crate::magnetic::LondonPhaseModel::FullOperator`] every block is
//! `Θ ∘ W` with `W` complex Hermitian. The populations and multipoles then
//! carry two contractions, and two terms join the assembly above
//! ([`crate::magnetic::field::MagneticOperatorSeeds`]):
//!
//! - the phase adjoint of a pair-local family is
//!   `F^R ∘ P_eff′ − F^I ∘ P_eff`, with `F^I = ∂E/∂P_eff′`;
//! - the operator leg `⟨∂E/∂W, d(W − W(0))/dR⟩` over the metric, the H0 scaled
//!   overlap and anisotropy, the AES moments and the ACP rows.
//!
//! `tests/full_operator_gradient.rs` compares both references with
//! directional differences of the same total energy, with s, p and d shells.
//!
//! A periodic cell has no London-phased Bloch Hamiltonian at a general field,
//! so the periodic magnetism stages refuse it.

use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedSccPotential;
use crate::magnetic::field::{LondonPhase, MagneticGeometrySeeds};
use crate::magnetic::giao::SPEED_OF_LIGHT_AU;
use crate::magnetic::scf_complex::PhasedAcpProjectors;
use crate::matrix::Matrix;

/// The AO → atom map, expanded from the potential's shell list.
///
/// Rebuilt here rather than borrowed because [`LondonPhase`] carries AO
/// CENTRES (which is what the angle needs) and not AO owners (which is what the
/// derivative needs).
pub fn ao_atom_map(potential: &GeneratedSccPotential) -> Vec<usize> {
    let n = potential.ao_shell.len();
    let mut out = vec![0usize; n];
    for (ao, &shell) in potential.ao_shell.iter().enumerate() {
        out[ao] = potential.shell_atoms[shell];
    }
    out
}

/// `g_{κa} = Σ_μν X_μν ∂θ_μν/∂R_{κ,a}` — the contraction of a PHASE ADJOINT
/// with the derivative of the pair-phase angle (module docs).
///
/// One `O(N²)` pass: each `(μ,ν)` deposits `X_μν (R_ν × B)` on the atom that
/// carries `μ` and `X_μν (B × R_μ)` on the atom that carries `ν`. The `1/2c` is
/// applied once at the end rather than per pair, so the accumulation order does
/// not depend on it.
///
/// Identically zero at `B = 0` for the two cross products alone, so every leg
/// built on this vanishes at zero field WITHOUT a branch — which is what makes
/// the zero-field gradient bit-identical to production's.
///
/// # Errors
///
/// [`GxtbError::DimensionMismatch`] when `x`, `ao_center` and `ao_atom` do not
/// describe the same AO set.
pub fn phase_angle_gradient(
    x: &Matrix,
    ao_center: &[[f64; 3]],
    ao_atom: &[usize],
    field: [f64; 3],
    nat: usize,
) -> Result<Vec<[f64; 3]>> {
    let n = ao_center.len();
    if x.nrows() != n || x.ncols() != n || ao_atom.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "London phase-angle gradient contraction".to_string(),
            expected: format!("{n}x{n} adjoint and {n} AO owners"),
            actual: format!(
                "{}x{} adjoint and {} AO owners",
                x.nrows(),
                x.ncols(),
                ao_atom.len()
            ),
        });
    }
    // `R × B` and `B × R` per AO, hoisted: they are read `N` times each.
    let cross_r_b: Vec<[f64; 3]> = ao_center
        .iter()
        .map(|r| {
            [
                r[1] * field[2] - r[2] * field[1],
                r[2] * field[0] - r[0] * field[2],
                r[0] * field[1] - r[1] * field[0],
            ]
        })
        .collect();
    let mut out = vec![[0.0_f64; 3]; nat];
    for mu in 0..n {
        let atom_mu = ao_atom[mu];
        for nu in 0..n {
            let value = x[(mu, nu)];
            if value == 0.0 {
                continue;
            }
            let atom_nu = ao_atom[nu];
            for axis in 0..3 {
                // (R_ν × B) on the bra's atom, (B × R_μ) = −(R_μ × B) on the
                // ket's.
                out[atom_mu][axis] += value * cross_r_b[nu][axis];
                out[atom_nu][axis] -= value * cross_r_b[mu][axis];
            }
        }
    }
    let scale = 1.0 / (2.0 * SPEED_OF_LIGHT_AU);
    for row in out.iter_mut() {
        for axis in 0..3 {
            row[axis] *= scale;
        }
    }
    Ok(out)
}

/// `Φ_μν = ∂E(B)/∂θ_μν` of the pair-midpoint Hamiltonian, summed over the
/// families whose phase is the PAIR angle `θ` (module docs' table, rows 1–3).
///
/// `overlap` is the UNPHASED production metric `S`; `S(B) = Θ ∘ S` is rebuilt
/// from it and the phase table rather than passed, so the two cannot disagree.
///
/// The Pulay row of the table is NOT included: it needs the energy-weighted
/// density, which is a property of the SOLVE and not of one Hamiltonian
/// evaluation — [`pulay_phase_adjoint`] takes it.
pub fn phase_adjoint(seeds: &MagneticGeometrySeeds, overlap: &Matrix) -> Result<Matrix> {
    let phase = &seeds.phase;
    let n = phase.len();
    if overlap.nrows() != n || overlap.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "finite-B phase adjoint metric".to_string(),
            expected: format!("{n}x{n} overlap"),
            actual: format!("{}x{} overlap", overlap.nrows(), overlap.ncols()),
        });
    }
    let mut out = Matrix::zeros(n, n);
    // (1) Every pair-local family, through `P_eff` alone — or, for an
    //     OPEN-SHELL state, through the two channel densities separately:
    //     `Σ_σ F^σ_pl ∘ P_eff′^σ`. The two channels have DIFFERENT real-slot
    //     Focks (the spin-polarization shell potential and the spin-Zeeman
    //     block are opposite on them), so summing the densities first and
    //     contracting once would cancel exactly the part that is spin
    //     dependent — see [`crate::magnetic::MagneticSpinSeeds`].
    match seeds.spin.as_ref() {
        None => {
            for mu in 0..n {
                for nu in 0..n {
                    out[(mu, nu)] += seeds.pair_local_fock[(mu, nu)]
                        * seeds.effective_imaginary_density[(mu, nu)];
                }
            }
        }
        Some(spin) => {
            for mu in 0..n {
                for nu in 0..n {
                    out[(mu, nu)] += spin.alpha_pair_local_fock[(mu, nu)]
                        * spin.alpha_effective_imaginary_density[(mu, nu)]
                        + spin.beta_pair_local_fock[(mu, nu)]
                            * spin.beta_effective_imaginary_density[(mu, nu)];
                }
            }
        }
    }
    // (1b) The operator-valued phase also has `F^I = ∂E/∂P_eff′`, and
    //      `∂P_eff′/∂θ = −P_eff`.
    if let Some(operator) = seeds.full_operator.as_ref() {
        let mut subtract = |fock: &Matrix, density: &Matrix| {
            for mu in 0..n {
                for nu in 0..n {
                    out[(mu, nu)] -= fock[(mu, nu)] * density[(mu, nu)];
                }
            }
        };
        match (seeds.spin.as_ref(), operator.spin_imaginary_focks.as_ref()) {
            (Some(spin), Some([alpha, beta])) => {
                subtract(alpha, &spin.alpha_effective_density);
                subtract(beta, &spin.beta_effective_density);
            }
            _ => subtract(&operator.imaginary_fock, &seeds.effective_density),
        }
    }
    // (2) The unified exchange, through the phased metric.
    if let (Some(exchange), Some(operator)) =
        (seeds.exchange.as_ref(), seeds.full_operator.as_ref())
    {
        // `∂S(B)/∂θ = i S(B)` for the complete metric `S(B) = Θ ∘ W^S`.
        let metric = phase.apply_complex(&operator.blocks.overlap);
        for mu in 0..n {
            for nu in 0..n {
                out[(mu, nu)] += exchange.overlap.im[(mu, nu)] * metric.re[(mu, nu)]
                    - exchange.overlap.re[(mu, nu)] * metric.im[(mu, nu)];
            }
        }
    } else if let Some(exchange) = seeds.exchange.as_ref() {
        for mu in 0..n {
            for nu in 0..n {
                let (cos, sin) = (phase.cos[(mu, nu)], phase.sin[(mu, nu)]);
                let rotated =
                    exchange.overlap.im[(mu, nu)] * cos - exchange.overlap.re[(mu, nu)] * sin;
                out[(mu, nu)] += overlap[(mu, nu)] * rotated;
            }
        }
    }
    // (3) The declared model extension, which reaches `θ` through BOTH
    //     effective densities (its core is complex Hermitian, not real
    //     symmetric): `E = ⟨P_eff, T^R⟩ + ⟨P_eff′, T^I⟩` with
    //     `∂P_eff/∂θ = P_eff′` and `∂P_eff′/∂θ = −P_eff`.
    if let Some(tmag) = seeds.tmag.as_ref() {
        let core = tmag.to_complex();
        for mu in 0..n {
            for nu in 0..n {
                out[(mu, nu)] += seeds.effective_imaginary_density[(mu, nu)] * core.re[(mu, nu)];
                out[(mu, nu)] -= seeds.effective_density[(mu, nu)] * core.im[(mu, nu)];
            }
        }
    }
    Ok(out)
}

/// The PULAY row of the phase table: `Φ^Pulay = −(W_eff′ ∘ S)`.
///
/// The variational gradient closes with `−Re tr(W · dS(B)/dR)`, and
/// `S(B) = Θ ∘ S` splits that into an INTEGRAL leg and a PHASE leg exactly as
/// the exchange metric does:
///
/// ```text
///   Re tr(W dS(B)/dR) = ⟨W_eff, dS/dR⟩ + ⟨W_eff′ ∘ S, dθ/dR⟩ ,
///   W_eff := Re(W ∘ Θ̄) ,   W_eff′ := Im(W ∘ Θ̄) .
/// ```
///
/// So a caller hands `W_eff` to production's own Pulay leg (which contracts it
/// with `∂S/∂R`) and this term to [`phase_angle_gradient`]. At `B = 0`,
/// `W_eff = W` bitwise and `W_eff′ = 0`, so production's leg is untouched and
/// this one is exactly zero.
pub fn pulay_phase_adjoint(
    phase: &LondonPhase,
    energy_weighted: &crate::magnetic::scf_complex::ComplexMatrix,
    overlap: &Matrix,
) -> Result<Matrix> {
    let n = phase.len();
    if energy_weighted.nrows() != n || overlap.nrows() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "finite-B Pulay phase adjoint".to_string(),
            expected: format!("{n}x{n} energy-weighted density and overlap"),
            actual: format!(
                "{}x{} energy-weighted density, {}x{} overlap",
                energy_weighted.nrows(),
                energy_weighted.ncols(),
                overlap.nrows(),
                overlap.ncols()
            ),
        });
    }
    let weighted_imaginary = phase.effective_imaginary_density(energy_weighted);
    let mut out = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            out[(mu, nu)] = -weighted_imaginary[(mu, nu)] * overlap[(mu, nu)];
        }
    }
    Ok(out)
}

/// [`pulay_phase_adjoint`] for `S(B) = Θ ∘ W` with a complex factor:
/// `−(W_eff′ ∘ Re W − W_eff ∘ Im W)`.
fn pulay_phase_adjoint_of_factor(
    phase: &LondonPhase,
    energy_weighted: &crate::magnetic::scf_complex::ComplexMatrix,
    factor: &crate::magnetic::scf_complex::ComplexMatrix,
) -> Result<Matrix> {
    let mut out = pulay_phase_adjoint(phase, energy_weighted, &factor.re)?;
    let real = phase.effective_real_density(energy_weighted);
    for mu in 0..phase.len() {
        for nu in 0..phase.len() {
            out[(mu, nu)] += real[(mu, nu)] * factor.im[(mu, nu)];
        }
    }
    Ok(out)
}

/// The ACP's own phase leg: `Σ_{Pμ} (∂E/∂φ_{Pμ}) ∂φ_{Pμ}/∂R`, with
/// `φ_{Pμ} = (1/2c) B·(R_P × R_μ)` the THREE-centre angle of
/// [`PhasedAcpProjectors`].
///
/// # The adjoint, derived
///
/// With `a := Re u^P`, `b := Im u^P` (`u^P_μ = e^{iφ_{Pμ}} V_{Pμ}`) and the
/// Hamiltonian `H_μν = Σ_P w_P conj(u_μ) u_ν`, the energy
/// `E = ⟨P^R, H^R⟩ + ⟨P^I, H^I⟩` collapses (using `P^I` antisymmetric) to
///
/// ```text
///   E = Σ_P w_P [ aᵀ P^R a + bᵀ P^R b + 2 aᵀ P^I b ] ,
/// ```
///
/// so `ā = 2w_P(P^R a + P^I b)`, `b̄ = 2w_P(P^R b − P^I a)`, and with
/// `a = V cos φ`, `b = V sin φ`,
///
/// ```text
///   ∂E/∂φ_{Pμ} = V_{Pμ} ( b̄_μ cos φ_{Pμ} − ā_μ sin φ_{Pμ} ) .
/// ```
///
/// `∂φ_{Pμ}/∂R_{κ,a} = (1/2c)[ δ_{κ,atom(P)} (R_μ × B)_a
/// + δ_{κ,A(μ)} (B × R_P)_a ]`, the same triple-product identity as `θ`.
///
/// `projector_atoms` gives the atom each projector ROW sits on;
/// `projector_centers` its position.
pub fn acp_phase_gradient(
    projectors: &PhasedAcpProjectors,
    density: &crate::magnetic::scf_complex::ComplexMatrix,
    projector_centers: &[[f64; 3]],
    projector_atoms: &[usize],
    ao_center: &[[f64; 3]],
    ao_atom: &[usize],
    field: [f64; 3],
    nat: usize,
) -> Result<Vec<[f64; 3]>> {
    let rows = projectors.rows.nrows();
    let nao = projectors.rows.ncols();
    if projector_centers.len() != rows || projector_atoms.len() != rows {
        return Err(GxtbError::DimensionMismatch {
            context: "finite-B ACP phase gradient projector rows".to_string(),
            expected: format!("{rows} projector centres and owners"),
            actual: format!(
                "{} centres, {} owners",
                projector_centers.len(),
                projector_atoms.len()
            ),
        });
    }
    if ao_center.len() != nao || ao_atom.len() != nao || density.nrows() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "finite-B ACP phase gradient AO set".to_string(),
            expected: format!("{nao} AO centres, owners and a {nao}x{nao} density"),
            actual: format!(
                "{} centres, {} owners, {}x{} density",
                ao_center.len(),
                ao_atom.len(),
                density.nrows(),
                density.ncols()
            ),
        });
    }
    let mut out = vec![[0.0_f64; 3]; nat];
    let scale = 1.0 / (2.0 * SPEED_OF_LIGHT_AU);
    let cross = |u: [f64; 3], v: [f64; 3]| {
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    };
    for projector in 0..rows {
        let weight = projectors.weights[projector];
        if weight == 0.0 {
            continue;
        }
        // `ā` and `b̄` for this projector row.
        let mut a_bar = vec![0.0_f64; nao];
        let mut b_bar = vec![0.0_f64; nao];
        for mu in 0..nao {
            let mut acc_a = 0.0;
            let mut acc_b = 0.0;
            for nu in 0..nao {
                let a_nu = projectors.rows.re[(projector, nu)];
                let b_nu = projectors.rows.im[(projector, nu)];
                acc_a += density.re[(mu, nu)] * a_nu + density.im[(mu, nu)] * b_nu;
                acc_b += density.re[(mu, nu)] * b_nu - density.im[(mu, nu)] * a_nu;
            }
            a_bar[mu] = 2.0 * weight * acc_a;
            b_bar[mu] = 2.0 * weight * acc_b;
        }
        let center = projector_centers[projector];
        let atom_p = projector_atoms[projector];
        for mu in 0..nao {
            // `∂E/∂φ` recovered from the two channels: with `a = V cos φ` and
            // `b = V sin φ`, `V(b̄ cos φ − ā sin φ) = b̄ a − ā b`.
            let a_mu = projectors.rows.re[(projector, mu)];
            let b_mu = projectors.rows.im[(projector, mu)];
            let phi_bar = b_bar[mu] * a_mu - a_bar[mu] * b_mu;
            if phi_bar == 0.0 {
                continue;
            }
            let d_center = cross(ao_center[mu], field);
            let d_ao = cross(field, center);
            for axis in 0..3 {
                out[atom_p][axis] += scale * phi_bar * d_center[axis];
                out[ao_atom[mu]][axis] += scale * phi_bar * d_ao[axis];
            }
        }
    }
    Ok(out)
}

/// `⟨adjoint, block⟩` over one shell pair's slot of a full AO matrix.
fn contract_pair(adjoint: &Matrix, block: &Matrix, row_offset: usize, col_offset: usize) -> f64 {
    let mut sum = 0.0;
    for r in 0..block.nrows() {
        for c in 0..block.ncols() {
            sum += adjoint[(row_offset + r, col_offset + c)] * block[(r, c)];
        }
    }
    sum
}

/// The INTEGRAL leg of `T^mag`'s geometry gradient:
/// `⟨P_eff, ∂T^R/∂R⟩ + ⟨P_eff′, ∂T^I/∂R⟩` at FIXED phase and fixed density.
///
/// # What has to be differentiated, and the part that is easy to miss
///
/// `T^mag`'s two cores are moment integrals referred to the PAIR MIDPOINT
/// `O = ½(R_μ + R_ν)`, so a shell pair's block depends on the geometry through
/// THREE positions, not two: the bra centre `A`, the ket centre `B`, and the
/// moment origin `O` — which is not an independent variable but a function of
/// the other two. The total derivative is therefore
///
/// ```text
///   d/dR_{A,a} = ∂/∂A_a + ½ ∂/∂O_a ,     d/dR_{B,a} = ∂/∂B_a + ½ ∂/∂O_a ,
/// ```
///
/// and the `½ ∂/∂O` halves are the term with no counterpart anywhere else in
/// the crate: every OTHER moment family in g-xTB is referred to a fixed atom,
/// so its origin channel is either zero or already carried by the centre it
/// sits on. Dropping them here leaves a quantity that is still exactly zero at
/// `B = 0`, still has the right translational behaviour (a rigid translation
/// moves `A`, `B` and `O` together and the sum rule closes on the total), and
/// is wrong — which is why the isolated finite-difference gate below
/// differences the `T^mag` cores themselves rather than only the total energy.
///
/// # The two cores as moment combinations
///
/// Matching [`crate::magnetic::field::tmag_blocks`] term for term:
///
/// ```text
///   T^R = Σ_k d_k ⟨μ|(r−O)^{p_k}|ν⟩ ,        d_k = (1/8c²) Σ_{αβ: idx(αβ)=k} w_αβ ,
///                                             w_αβ = |B|²δ_αβ − B_α B_β ,
///   T^I = Σ_βγ g_βγ ∂⟨μ|(r−O)_β|ν⟩/∂B_γ ,   g_βγ = (1/2c) Σ_α B_α ε_αβγ .
/// ```
///
/// `T^I` is the `−paramagnetic` channel of [`crate::magnetic::TmagBlocks`]:
/// `⟨μ|(r−O)_β ∂_γ|ν⟩ = −∂m_β/∂B_γ` (a Gaussian on `B` depends on `r` only
/// through `r − B`), `M_α = Σ ε_αβγ ⟨μ|(r−O)_β∂_γ|ν⟩`, and
/// `T^I = −(1/2c) Σ_α B_α M_α = +Σ_βγ g_βγ ∂m_β/∂B_γ` — the two sign flips
/// cancel, which is exactly the place a sign error would hide.
///
/// So `∂T^I/∂X` needs the SECOND derivatives
/// [`crate::formula::overlap::moment_block_second_derivatives`], read as
/// `∂²m_β/∂B_γ∂A_a = h_ab[a][γ]`, `∂²m_β/∂B_γ∂B_a = h_bb[a][γ]` and
/// `∂²m_β/∂B_γ∂O_a = h_bo[γ][a]`.
///
/// # The q-vSZP coefficient response
///
/// Folded in per shell pair, as production folds it into every other
/// derivative family: the four blocks built with `dcoeff_dq`/`dcoeff_dcn`
/// substituted for one side's coefficients, each scaled by
/// `integrals::response_scalar_dq` / `response_scalar_dcn` for the
/// (moved atom, axis) component. Both scalars are functions of the GEOMETRY
/// alone — the EEQ-BC input-charge derivative and the CN derivative — so this
/// channel does not depend on the finite-`B` density and is the same chain the
/// zero-field overlap derivatives carry.
///
/// # Errors
///
/// [`GxtbError::DimensionMismatch`] when the adjoints do not match the
/// potential's AO count.
pub fn tmag_integral_gradient(
    potential: &GeneratedSccPotential,
    options: &crate::integrals::GeneratedScfOptions,
    coordination_derivatives: &[Vec<[f64; 3]>],
    field: [f64; 3],
    effective: &Matrix,
    effective_imaginary: &Matrix,
) -> Result<TmagIntegralGradient> {
    let mut out = tmag_image_gradient(
        potential,
        options,
        coordination_derivatives,
        effective,
        &[(field, effective_imaginary)],
        potential.shells.len(),
        &[[0.0; 3]],
    )?;
    Ok(out.remove(0))
}

/// The Cartesian components of the two cores of `T^mag` for one pair: the six
/// second moments, and `∂m_β/∂B_γ` for `β ≠ γ` in the order of
/// [`ANGULAR_PAIRS`].
const TMAG_COMPONENTS: usize = 12;
const ANGULAR_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)];

/// Contractions of component blocks: the second moments with the real
/// density, the angular components with the imaginary density of every field.
fn contract_components(
    blocks: &[Matrix],
    pair: [&crate::integrals::ShellBasis; 2],
    effective: &Matrix,
    fields: &[([f64; 3], &Matrix)],
) -> Result<Vec<[f64; TMAG_COMPONENTS]>> {
    let mut out = vec![[0.0; TMAG_COMPONENTS]; fields.len()];
    for (component, block) in blocks.iter().enumerate() {
        let block = crate::formula::diatomic::spherical_overlap_from_cartesian(
            block,
            pair[0].angular_momentum,
            pair[1].angular_momentum,
        )?;
        let contract =
            |density: &Matrix| contract_pair(density, &block, pair[0].ao_offset, pair[1].ao_offset);
        if component < 6 {
            let value = contract(effective);
            for row in &mut out {
                row[component] = value;
            }
        } else {
            for (row, (_, density)) in out.iter_mut().zip(fields) {
                row[component] = contract(density);
            }
        }
    }
    Ok(out)
}

/// `∂/∂B_axis` of a contracted Gaussian with the centre `B`.
fn centre_derivative(
    function: &crate::formula::overlap::ContractedGaussian,
    axis: usize,
) -> crate::formula::overlap::ContractedGaussian {
    use crate::formula::overlap::cartesian_primitive_normalization;
    let mut primitives = Vec::with_capacity(2 * function.primitives.len());
    for primitive in &function.primitives {
        let norm = cartesian_primitive_normalization(primitive.exponent, primitive.angular);
        let mut shifted = |angular: [usize; 3], factor: f64| {
            let mut term = *primitive;
            term.angular = angular;
            term.coefficient *=
                factor * norm / cartesian_primitive_normalization(primitive.exponent, angular);
            primitives.push(term);
        };
        let mut angular = primitive.angular;
        angular[axis] += 1;
        shifted(angular, 2.0 * primitive.exponent);
        if primitive.angular[axis] > 0 {
            let mut angular = primitive.angular;
            angular[axis] -= 1;
            shifted(angular, -(primitive.angular[axis] as f64));
        }
    }
    crate::formula::overlap::ContractedGaussian {
        center: function.center,
        primitives,
    }
}

/// The weights of the components in `T^mag` of a field.
fn component_weights(field: [f64; 3]) -> [f64; TMAG_COMPONENTS] {
    use crate::magnetic::giao::second_power_index;
    let square = field[0] * field[0] + field[1] * field[1] + field[2] * field[2];
    let diamagnetic = 1.0 / (8.0 * SPEED_OF_LIGHT_AU * SPEED_OF_LIGHT_AU);
    let mut out = [0.0; TMAG_COMPONENTS];
    for a in 0..3 {
        for b in 0..3 {
            let diagonal = if a == b { square } else { 0.0 };
            out[second_power_index(a, b)] += diamagnetic * (diagonal - field[a] * field[b]);
        }
    }
    for (slot, &(b, c)) in ANGULAR_PAIRS.iter().enumerate() {
        out[6 + slot] = (0..3)
            .map(|a| field[a] * levi_civita(a, b, c) / (2.0 * SPEED_OF_LIGHT_AU))
            .sum();
    }
    out
}

/// [`tmag_integral_gradient`] of several fields with their imaginary
/// densities. In a crystal the pairs are those of the first `rows` shells with
/// every shell moved by each of the lattice `translations`, which include
/// zero.
pub(super) fn tmag_image_gradient(
    potential: &GeneratedSccPotential,
    options: &crate::integrals::GeneratedScfOptions,
    coordination_derivatives: &[Vec<[f64; 3]>],
    effective: &Matrix,
    fields: &[([f64; 3], &Matrix)],
    rows: usize,
    translations: &[[f64; 3]],
) -> Result<Vec<TmagIntegralGradient>> {
    use crate::formula::overlap::{ContractedGaussian, moment_grad_cgto_multi};
    use crate::magnetic::giao::{DIPOLE_POWERS, SECOND_POWERS};
    use rayon::prelude::*;

    let nat = potential.molecule.len();
    let nao = potential.overlap.nrows();
    for matrix in std::iter::once(effective).chain(fields.iter().map(|(_, matrix)| *matrix)) {
        if matrix.nrows() != nao || matrix.ncols() != nao {
            return Err(GxtbError::DimensionMismatch {
                context: "T^mag integral gradient adjoints".to_string(),
                expected: format!("{nao}x{nao} effective densities"),
                actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
            });
        }
    }
    let shells = &potential.shells;
    let cutoff = crate::integrals::periodic_band_cutoff(shells);
    let weights: Vec<[f64; TMAG_COMPONENTS]> = fields
        .iter()
        .map(|(field, _)| component_weights(*field))
        .collect();
    let combine = |components: &[[f64; TMAG_COMPONENTS]]| -> Vec<f64> {
        components
            .iter()
            .zip(&weights)
            .map(|(row, weights)| row.iter().zip(weights).map(|(a, b)| a * b).sum())
            .collect()
    };

    /// Per field: the direct forces of the pairs, their midpoint halves, and
    /// the contractions with the coefficient derivatives `[q, CN]` by shell.
    struct Partial {
        direct: Vec<[f64; 3]>,
        midpoint: Vec<[f64; 3]>,
        response: Vec<[f64; 2]>,
    }
    let empty = || -> Vec<Partial> {
        fields
            .iter()
            .map(|_| Partial {
                direct: vec![[0.0; 3]; nat],
                midpoint: vec![[0.0; 3]; nat],
                response: vec![[0.0; 2]; shells.len()],
            })
            .collect()
    };
    let have_dq = options.initial_charge_derivatives.is_some();
    let row = |left_index: usize| -> Result<Vec<Partial>> {
        let left = &shells[left_index];
        let mut out = empty();
        for right_index in 0..shells.len() {
            for translation in translations {
                let mut moved = shells[right_index].clone();
                for axis in 0..3 {
                    moved.center[axis] += translation[axis];
                }
                let right = &moved;
                if translations.len() > 1 {
                    let distance2 = (0..3)
                        .map(|axis| (right.center[axis] - left.center[axis]).powi(2))
                        .sum::<f64>();
                    if !crate::integrals::band_pair_image_included(
                        left,
                        right,
                        *translation == [0.0; 3] && right_index < rows,
                        distance2.sqrt(),
                        distance2,
                        cutoff,
                    ) {
                        continue;
                    }
                }
                let origin: [f64; 3] =
                    std::array::from_fn(|axis| 0.5 * (left.center[axis] + right.center[axis]));
                let left_functions = left.cartesian_functions(&left.coefficients);
                let right_functions = right.cartesian_functions(&right.coefficients);
                let (nrows, ncols) = (left_functions.len(), right_functions.len());
                let slopes: Vec<[ContractedGaussian; 3]> = right_functions
                    .iter()
                    .map(|ket| std::array::from_fn(|gamma| centre_derivative(ket, gamma)))
                    .collect();
                // Derivatives with respect to `A`, `B` and `O`, which stay
                // separate until the midpoint chain rule below.
                let mut blocks: [[Vec<Matrix>; 3]; 3] = std::array::from_fn(|_| {
                    std::array::from_fn(|_| vec![Matrix::zeros(nrows, ncols); TMAG_COMPONENTS])
                });
                for (r, lf) in left_functions.iter().enumerate() {
                    for (c, rf) in right_functions.iter().enumerate() {
                        let batch = moment_grad_cgto_multi(lf, rf, origin, &SECOND_POWERS)?;
                        for axis in 0..3 {
                            for index in 0..SECOND_POWERS.len() {
                                blocks[0][axis][index][(r, c)] = batch.d_center_a[index][axis];
                                blocks[1][axis][index][(r, c)] = batch.d_center_b[index][axis];
                                blocks[2][axis][index][(r, c)] = batch.d_origin[index][axis];
                            }
                        }
                        for (gamma, ket) in slopes[c].iter().enumerate() {
                            let batch = moment_grad_cgto_multi(lf, ket, origin, &DIPOLE_POWERS)?;
                            for (slot, &(beta, g)) in ANGULAR_PAIRS.iter().enumerate() {
                                if g != gamma {
                                    continue;
                                }
                                for axis in 0..3 {
                                    blocks[0][axis][6 + slot][(r, c)] =
                                        batch.d_center_a[beta][axis];
                                    blocks[1][axis][6 + slot][(r, c)] =
                                        batch.d_center_b[beta][axis];
                                    blocks[2][axis][6 + slot][(r, c)] = batch.d_origin[beta][axis];
                                }
                            }
                        }
                    }
                }
                // The midpoint chain rule. The `½ ∂/∂O` halves are ALSO recorded
                // on their own, because they are the channel no other g-xTB
                // derivative family has and a caller is entitled to see how large
                // the term is rather than to trust that it was not dropped.
                for axis in 0..3 {
                    let slots: [Vec<f64>; 3] = {
                        let mut values = [Vec::new(), Vec::new(), Vec::new()];
                        for (slot, value) in values.iter_mut().enumerate() {
                            *value = combine(&contract_components(
                                &blocks[slot][axis],
                                [left, right],
                                effective,
                                fields,
                            )?);
                        }
                        values
                    };
                    for (field, part) in out.iter_mut().enumerate() {
                        let half = 0.5 * slots[2][field];
                        part.direct[left.atom_index][axis] += slots[0][field] + half;
                        part.direct[right.atom_index][axis] += slots[1][field] + half;
                        part.midpoint[left.atom_index][axis] += half;
                        part.midpoint[right.atom_index][axis] += half;
                    }
                }

                // The q-vSZP coefficient response: the same blocks with
                // `∂c/∂q` or `∂c/∂CN` in the place of one side's coefficients.
                let mut respond =
                    |shell: usize, channel: usize, bra: &[f64], ket: &[f64]| -> Result<()> {
                        let bra = left.cartesian_functions(bra);
                        let ket = right.cartesian_functions(ket);
                        let mut blocks = vec![Matrix::zeros(nrows, ncols); TMAG_COMPONENTS];
                        let mut values = vec![0.0; SECOND_POWERS.len()];
                        for (r, lf) in bra.iter().enumerate() {
                            for (c, rf) in ket.iter().enumerate() {
                                crate::formula::overlap::moment_cgto_multi(
                                    lf,
                                    rf,
                                    origin,
                                    &SECOND_POWERS,
                                    &mut values,
                                )?;
                                for (block, value) in blocks.iter_mut().zip(&values) {
                                    block[(r, c)] = *value;
                                }
                                let batch = moment_grad_cgto_multi(lf, rf, origin, &DIPOLE_POWERS)?;
                                for (slot, &(b, gamma)) in ANGULAR_PAIRS.iter().enumerate() {
                                    blocks[6 + slot][(r, c)] = batch.d_center_b[b][gamma];
                                }
                            }
                        }
                        let values = combine(&contract_components(
                            &blocks,
                            [left, right],
                            effective,
                            fields,
                        )?);
                        for (part, value) in out.iter_mut().zip(values) {
                            part.response[shell][channel] += value;
                        }
                        Ok(())
                    };
                let nonzero = |values: &[f64]| values.iter().any(|value| *value != 0.0);
                if have_dq && nonzero(&left.response.dcoeff_dq) {
                    respond(left_index, 0, &left.response.dcoeff_dq, &right.coefficients)?;
                }
                if nonzero(&left.response.dcoeff_dcn) {
                    respond(
                        left_index,
                        1,
                        &left.response.dcoeff_dcn,
                        &right.coefficients,
                    )?;
                }
                if have_dq && nonzero(&right.response.dcoeff_dq) {
                    respond(
                        right_index,
                        0,
                        &left.coefficients,
                        &right.response.dcoeff_dq,
                    )?;
                }
                if nonzero(&right.response.dcoeff_dcn) {
                    respond(
                        right_index,
                        1,
                        &left.coefficients,
                        &right.response.dcoeff_dcn,
                    )?;
                }
            }
        }
        Ok(out)
    };
    // Collected in the order of the shells, so the sum does not depend on the
    // threads.
    let parts = (0..rows)
        .into_par_iter()
        .map(row)
        .collect::<Result<Vec<_>>>()?;
    let mut total = empty();
    for part in parts {
        for (sum, part) in total.iter_mut().zip(part) {
            for (a, b) in [
                (&mut sum.direct, &part.direct),
                (&mut sum.midpoint, &part.midpoint),
            ] {
                for (a, b) in a.iter_mut().flatten().zip(b.iter().flatten()) {
                    *a += b;
                }
            }
            for (a, b) in sum
                .response
                .iter_mut()
                .flatten()
                .zip(part.response.iter().flatten())
            {
                *a += b;
            }
        }
    }
    Ok(total
        .into_iter()
        .map(|sum| {
            let mut coefficient_channel = vec![[0.0_f64; 3]; nat];
            for (shell, &[charge, coordination]) in shells.iter().zip(&sum.response) {
                for (moved, forces) in coefficient_channel.iter_mut().enumerate() {
                    for (axis, force) in forces.iter_mut().enumerate() {
                        if charge != 0.0 {
                            *force += charge
                                * crate::integrals::response_scalar_dq(shell, moved, axis, options);
                        }
                        if coordination != 0.0 {
                            *force += coordination
                                * crate::integrals::response_scalar_dcn(
                                    shell,
                                    moved,
                                    axis,
                                    coordination_derivatives,
                                );
                        }
                    }
                }
            }
            let mut total = sum.direct;
            for (a, b) in total
                .iter_mut()
                .flatten()
                .zip(coefficient_channel.iter().flatten())
            {
                *a += b;
            }
            TmagIntegralGradient {
                total,
                midpoint_channel: sum.midpoint,
                coefficient_channel,
            }
        })
        .collect())
}

/// [`tmag_integral_gradient`]'s result, with the two channels a reader cannot
/// otherwise see reported next to the total.
#[derive(Clone, Debug)]
pub struct TmagIntegralGradient {
    /// The leg itself, `⟨P_eff, ∂T^R/∂R⟩ + ⟨P_eff′, ∂T^I/∂R⟩`.
    pub total: Vec<[f64; 3]>,
    /// The `½ ∂/∂O` PAIR-MIDPOINT halves on their own. Reported, never
    /// subtracted: `T^mag`'s moments are the only family in the crate referred
    /// to a point that moves with BOTH centres, so this is the one channel a
    /// port of a zero-field derivative has no slot for.
    pub midpoint_channel: Vec<[f64; 3]>,
    /// The q-vSZP coefficient-response channel on its own — the chain
    /// production folds into every other derivative family.
    pub coefficient_channel: Vec<[f64; 3]>,
}

/// `∂E_ACP/∂V_{Pμ}` — the adjoint of the ACP energy with respect to the
/// UNPHASED projector-overlap rows, for a complex Hermitian density and
/// London-phased rows.
///
/// # Derivation
///
/// Per projector row `P` with `u_μ = e^{iφ_{Pμ}} V_{Pμ}`, write `a = Re u`,
/// `b = Im u`. With `H_μν = Σ_P w_P conj(u_μ) u_ν` and
/// `E = ⟨P^R, H^R⟩ + ⟨P^I, H^I⟩` the antisymmetry of `P^I` collapses the
/// double sum to
///
/// ```text
///   E = Σ_P w_P [ aᵀ P^R a + bᵀ P^R b + 2 aᵀ P^I b ] ,
/// ```
///
/// so `ā = 2w(P^R a + P^I b)`, `b̄ = 2w(P^R b − P^I a)` and, since
/// `a = V cos φ` and `b = V sin φ`,
///
/// ```text
///   ∂E/∂V_{Pμ} = ā_μ cos φ_{Pμ} + b̄_μ sin φ_{Pμ} .
/// ```
///
/// At `B = 0` (`φ = 0`, `Im P = 0`) this is `2 w_P (V P)_{Pμ}`, which is
/// `formula::acp_energy_fock_weighted`'s `w·(V·P + V·Pᵀ)` on a symmetric
/// density. The finite-`B` gradient does NOT rely on that agreement being
/// bitwise: it calls this ONE routine twice — once phased and complex, once at
/// `φ ≡ 0` with `P_eff` — and takes the difference, so the two legs cancel
/// exactly at zero field whatever the op order.
///
/// `angles` is the three-centre table `φ_{Pμ}` and is passed rather than
/// recovered from the rows: `V_{Pμ}` changes sign, so `cos φ` read back as
/// `Re u / |u|` would carry `sign(V)` and be wrong on every negative
/// projector-overlap entry.
pub fn acp_projector_overlap_adjoint(
    rows: &crate::magnetic::scf_complex::ComplexMatrix,
    weights: &[f64],
    angles: &Matrix,
    density: &crate::magnetic::scf_complex::ComplexMatrix,
) -> Result<Matrix> {
    let [real, _] = acp_projector_factor_adjoints(rows, weights, angles, density)?;
    Ok(real)
}

/// The adjoints of BOTH channels of a complex projector factor `W^V`, with
/// `u = e^{iφ} W^V`: `∂E/∂Re W^V = ā cos φ + b̄ sin φ` and
/// `∂E/∂Im W^V = b̄ cos φ − ā sin φ`.
fn acp_projector_factor_adjoints(
    rows: &crate::magnetic::scf_complex::ComplexMatrix,
    weights: &[f64],
    angles: &Matrix,
    density: &crate::magnetic::scf_complex::ComplexMatrix,
) -> Result<[Matrix; 2]> {
    let projectors = rows.nrows();
    let nao = rows.ncols();
    if density.nrows() != nao
        || density.ncols() != nao
        || weights.len() != projectors
        || angles.nrows() != projectors
        || angles.ncols() != nao
    {
        return Err(GxtbError::DimensionMismatch {
            context: "ACP projector-overlap adjoint".to_string(),
            expected: format!(
                "{nao}x{nao} density, {projectors} weights and a {projectors}x{nao} angle table"
            ),
            actual: format!(
                "{}x{} density, {} weights, {}x{} angles",
                density.nrows(),
                density.ncols(),
                weights.len(),
                angles.nrows(),
                angles.ncols()
            ),
        });
    }
    let mut out = Matrix::zeros(projectors, nao);
    let mut imaginary = Matrix::zeros(projectors, nao);
    for projector in 0..projectors {
        let weight = weights[projector];
        if weight == 0.0 {
            continue;
        }
        for mu in 0..nao {
            let mut acc_a = 0.0;
            let mut acc_b = 0.0;
            for nu in 0..nao {
                let a_nu = rows.re[(projector, nu)];
                let b_nu = rows.im[(projector, nu)];
                acc_a += density.re[(mu, nu)] * a_nu + density.im[(mu, nu)] * b_nu;
                acc_b += density.re[(mu, nu)] * b_nu - density.im[(mu, nu)] * a_nu;
            }
            let a_bar = 2.0 * weight * acc_a;
            let b_bar = 2.0 * weight * acc_b;
            let (sin, cos) = angles[(projector, mu)].sin_cos();
            out[(projector, mu)] = a_bar * cos + b_bar * sin;
            imaginary[(projector, mu)] = b_bar * cos - a_bar * sin;
        }
    }
    Ok([out, imaginary])
}

/// The three-centre ACP phase table `φ_{Pμ} = (1/2c) B·(R_P × R_μ)`.
///
/// Mirrors the loop `magnetic::field::build_magnetic_fock` phases the projector
/// rows with, and the finite-`B` gradient ASSERTS the two agree — it rebuilds
/// `V ∘ (cos φ + i sin φ)` and compares it to the stored
/// [`PhasedAcpProjectors::rows`] rather than trusting that the two enumerations
/// have stayed in step.
pub fn acp_phase_angles(
    projector_centers: &[[f64; 3]],
    ao_center: &[[f64; 3]],
    field: [f64; 3],
) -> Matrix {
    let scale = 1.0 / (2.0 * SPEED_OF_LIGHT_AU);
    let mut out = Matrix::zeros(projector_centers.len(), ao_center.len());
    for (projector, center) in projector_centers.iter().enumerate() {
        for (mu, ao) in ao_center.iter().enumerate() {
            let cross = [
                center[1] * ao[2] - center[2] * ao[1],
                center[2] * ao[0] - center[0] * ao[2],
                center[0] * ao[1] - center[1] * ao[0],
            ];
            out[(projector, mu)] =
                scale * (field[0] * cross[0] + field[1] * cross[1] + field[2] * cross[2]);
        }
    }
    out
}

/// Production's own [`crate::calculator::ElectronicState`], refilled at an
/// ARBITRARY real symmetric density and energy-weighted density.
///
/// # Why this exists
///
/// The finite-`B` gradient's pair-local half is production's gradient
/// evaluated at `P_eff = Re(P ∘ Θ̄)` — the `P_eff` theorem says the whole
/// parametrised g-xTB functional is production's own functional at that
/// density, so its DERIVATIVE is production's own gradient there. What
/// `calculator::calculate` reads is an `ElectronicState`, and every field of
/// one that depends on the density has to be moved to `P_eff` for that to be
/// true. This is that move, and every field is refilled through the SAME
/// production call `integrals::build_generated_cycle` fills it with, in the
/// same order — so at `B = 0`, where `P_eff` IS the converged density, the
/// refilled state is the original BITWISE
/// (`the_state_rebuild_reproduces_production_bitwise_at_the_converged_density`).
///
/// The families NOT refilled are the ones that do not depend on the density:
/// the integral derivative buffers (`overlap_derivatives`,
/// `h0_scaled_overlap_derivatives`, `mfx_gamma_derivatives`,
/// `mfx_bocorr_derivatives`, `acp_projector_overlap_derivatives`) are pure
/// geometry, and the q-vSZP coefficient chain they carry is driven by the
/// EEQ-BC INPUT charges, which are a function of the geometry alone and do not
/// see the field.
///
/// # Errors
///
/// [`GxtbError::InvalidInput`] when the state cannot supply an input a refill
/// needs (an AES potential without its multipole parameters, say).
pub fn electronic_state_at_density(
    state: &crate::integrals::GeneratedScfState,
    density: &Matrix,
    energy_weighted: Matrix,
) -> Result<crate::calculator::ElectronicState> {
    electronic_state_at_density_inner(state, density, energy_weighted, None, None)
}

/// [`electronic_state_at_density`] for a COLLINEAR OPEN-SHELL state: the same
/// refill at the TOTAL effective density `P_eff = P_eff^α + P_eff^β`, plus the
/// three families production's assembly reads per channel.
///
/// # What the channels change downstream
///
/// `calculator::calculate` branches on `alpha_density`/`beta_density` being
/// present in exactly two places, and both have to see the EFFECTIVE
/// densities for the `P_eff` theorem to hold:
///
/// - the unified exchange takes its open-shell form
///   `E_x = 2(E_x[P^α] + E_x[P^β])` with the four adjoint sets combined as
///   `2(A^α + A^β)`;
/// - the spin-polarization term's magnetization `m` and its geometry
///   derivative `dm/dR` are rebuilt here from `P_eff^α − P_eff^β` (the stored
///   ones belong to the ZERO-FIELD densities and would put a field-free
///   magnetization into a finite-`B` gradient).
///
/// `spin_moments` is refilled only when the state carries a `spin_coupling`:
/// without one the assembly skips the family entirely, and inventing moments
/// for it would be a term with no energy.
pub fn electronic_state_at_spin_densities(
    state: &crate::integrals::GeneratedScfState,
    density: &Matrix,
    alpha_density: &Matrix,
    beta_density: &Matrix,
    energy_weighted: Matrix,
) -> Result<crate::calculator::ElectronicState> {
    electronic_state_at_density_inner(
        state,
        density,
        energy_weighted,
        Some((alpha_density, beta_density)),
        None,
    )
}

fn electronic_state_at_density_inner(
    state: &crate::integrals::GeneratedScfState,
    density: &Matrix,
    energy_weighted: Matrix,
    channels: Option<(&Matrix, &Matrix)>,
    operator: Option<&MagneticGeometrySeeds>,
) -> Result<crate::calculator::ElectronicState> {
    // The options the CYCLE ran with, never a caller's copy: they carry the
    // derived `initial_charge_derivatives` that drives the q-vSZP coefficient
    // chain of every derivative family. Rebuilding the AES derivative blocks
    // with a caller's options instead moved them by 8.7e-2 on water.
    let options = &state.scc_options;
    let potential = &state.scc_potential;
    let nat = potential.molecule.len();
    let mut out = state.electronic_state.clone();

    // Under the operator-valued phase the populations and multipoles carry the
    // second contraction `⟨P_eff′, Im W⟩`, so they come from the Hamiltonian
    // evaluation. The derivative tables below are those of the production
    // blocks at `P_eff`; the operator leg supplies the rest.
    let (shell_charges, atomic_charges) = match operator {
        Some(seeds) => (
            seeds.variables.shell_charges.clone(),
            seeds.variables.atomic_charges.clone(),
        ),
        None => {
            let shell = potential.charge_shell_charges_for_density(density)?;
            let atomic = crate::scf::mulliken_atomic_charges(&shell, &potential.shell_atoms, nat)?;
            (shell, atomic)
        }
    };
    out.density = Some(density.clone());
    out.atomic_charges = Some(atomic_charges.clone());
    out.charge_shell_charges = Some(shell_charges.clone());
    // The Pulay leg reads this instead of rebuilding `W` from the Fock: at
    // finite `B` there is no REAL Fock to rebuild it from, and `W_eff` is the
    // object production's `−⟨W, ∂S/∂R⟩` leg needs (see [`pulay_phase_adjoint`]
    // for the split).
    out.energy_weighted_density_override = Some(energy_weighted);

    let charge_components = match out.overlap_derivatives.as_ref() {
        Some(derivatives) if !derivatives.is_empty() => {
            Some(crate::integrals::build_mulliken_atomic_charge_derivatives(
                density,
                derivatives,
                &potential.ao_shell,
                &potential.shell_atoms,
                nat,
            )?)
        }
        _ => None,
    };
    if let Some(components) = charge_components.as_ref() {
        out.charge_atom_derivatives = Some(
            crate::integrals::charge_component_derivatives_to_atom_axes(components, nat)?,
        );
    }

    if options.include_ofx {
        let dual = crate::formula::symmetric_dual_density(density, &potential.overlap)?;
        out.ofx_symv_work_vectors = Some(crate::formula::ofx_symv_work_vectors(
            &dual,
            &potential.overlap,
        )?);
        out.ofx_dual_density = Some(dual);
    }
    if let (Some(base), Some(kq)) = (out.ofx_lambda_base.clone(), out.ofx_kq.clone()) {
        out.ofx_lambda = Some(crate::integrals::build_dynamic_ofx_lambda(
            &base,
            &kq,
            &potential.ao_shell,
            &shell_charges,
        ));
    }

    if options.include_aes {
        let aes_parameters = potential.aes_multipole_parameters.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput(
                "the state was built with include_aes but its SCC potential carries no AES \
                 multipole parameters, so the AES moments cannot be refilled at the effective \
                 density"
                    .to_string(),
            )
        })?;
        let (mut multipoles, derivatives) =
            crate::integrals::build_aes_atomic_multipoles_with_derivatives(
                aes_parameters,
                &potential.molecule,
                &potential.shells,
                potential.aes_moment_block_cache.as_ref(),
                density,
                &atomic_charges,
                charge_components.as_deref(),
                &state.coordination.values,
                &state.coordination.derivatives,
                &state.coordination.basis_derivatives,
                options,
                options.include_derivative_buffers,
            )?;
        if let Some(seeds) = operator {
            multipoles.dipoles.clone_from(&seeds.variables.dipoles);
            multipoles
                .quadrupoles
                .clone_from(&seeds.variables.quadrupoles);
        }
        out.aes_atomic_multipoles = Some(multipoles);
        out.aes_atomic_multipole_derivatives = derivatives;
    }

    if let Some((alpha, beta)) = channels {
        out.alpha_density = Some(alpha.clone());
        out.beta_density = Some(beta.clone());
        if out.spin_coupling.is_some() {
            let shells = potential.shells.len();
            out.spin_moments = Some(crate::integrals::build_spin_moments_from_densities(
                alpha,
                beta,
                &potential.overlap,
                &potential.ao_shell,
                shells,
            )?);
            if let Some(magnetization) = operator
                .and_then(|seeds| seeds.full_operator.as_ref())
                .and_then(|operator| operator.shell_magnetization.as_ref())
            {
                out.spin_moments = Some(magnetization.clone());
            }
            // Rebuilt, never inherited: `spin_moment_derivatives` on the
            // incoming state is `d/dR` of the ZERO-FIELD magnetization, and
            // `calculate` prefers a stored table over recomputing one, so
            // leaving it would silently put a field-free `dm/dR` into the
            // finite-`B` spin gradient.
            out.spin_moment_derivatives = match out.overlap_derivatives.as_ref() {
                Some(derivatives) if !derivatives.is_empty() => Some(
                    crate::integrals::build_spin_moment_derivatives_from_densities(
                        alpha,
                        beta,
                        derivatives,
                        &potential.ao_shell,
                        shells,
                        nat,
                    )?,
                ),
                _ => None,
            };
        }
    }

    Ok(out)
}

/// The unified exchange's INTEGRAL legs, contracted from a GIVEN adjoint set.
///
/// A transliteration of `calculator::assembly`'s unified-exchange block: the
/// same four `⟨adjoint, ∂(kernel)/∂R⟩` contractions in the same order, plus the
/// dynamic-OFX `λ`-response leg through the Mulliken overlap response. It is
/// called TWICE by the finite-`B` gradient — once with the complex adjoints and
/// once with production's own at `P_eff` — and only the DIFFERENCE is added, so
/// the leg production already assembled is corrected rather than duplicated,
/// and the correction is exactly `0.0` at `B = 0` because the two adjoint sets
/// are then bit-identical.
#[allow(clippy::too_many_arguments)]
pub(super) fn exchange_integral_gradient(
    state: &crate::calculator::ElectronicState,
    ao_shell: &[usize],
    shell_rep: &[usize],
    atom_rep: &[usize],
    overlap_adjoint: &Matrix,
    gamma_adjoint: &Matrix,
    bocorr_adjoint: &Matrix,
    lambda_total_adjoint: &Matrix,
    shell_response: &[f64],
    density: &Matrix,
    nat: usize,
) -> Result<Vec<[f64; 3]>> {
    let mut gradient = vec![[0.0_f64; 3]; nat];
    for component in 0..(3 * nat) {
        let mut value = 0.0;
        if let Some(derivatives) = &state.overlap_derivatives
            && let Some(derivative) = derivatives.get(component)
        {
            value += overlap_adjoint.trace_product(derivative)?;
        }
        if let Some(derivatives) = &state.mfx_gamma_derivatives
            && let Some(derivative) = derivatives.get(component)
        {
            value += crate::calculator::trace_representative_derivative(
                gamma_adjoint,
                derivative,
                shell_rep,
            );
        }
        if let Some(derivatives) = &state.mfx_bocorr_derivatives
            && let Some(derivative) = derivatives.get(component)
        {
            value += crate::calculator::trace_representative_derivative(
                bocorr_adjoint,
                derivative,
                atom_rep,
            );
        }
        if let Some(derivatives) = &state.ofx_lambda_derivatives
            && let Some(derivative) = derivatives.get(component)
        {
            value += crate::calculator::trace_representative_derivative(
                lambda_total_adjoint,
                derivative,
                shell_rep,
            );
        }
        gradient[component / 3][component % 3] += value;
    }
    if let Some(derivatives) = &state.overlap_derivatives
        && !derivatives.is_empty()
    {
        crate::calculator::add_mulliken_shell_overlap_response_gradient(
            &mut gradient,
            density,
            derivatives,
            ao_shell,
            shell_response,
            nat,
        )?;
    }
    Ok(gradient)
}

/// The finite-`B` GEOMETRY GRADIENT `dE(B)/dR` at a GIVEN complex density and
/// energy-weighted density (design §8.2 (the imaginary response and magnetizability)).
///
/// # How it is assembled, and why it reduces to production at `B = 0`
///
/// The `P_eff` theorem says the whole parametrised g-xTB functional at finite
/// `B` IS production's functional evaluated at `P_eff = Re(P ∘ Θ̄)`. So the
/// gradient is production's own assembly at a state refilled to `P_eff`
/// ([`electronic_state_at_density`]), plus four CORRECTIONS, each of which is
/// exactly `0.0` at zero field:
///
/// | correction | why it vanishes at `B = 0` |
/// |---|---|
/// | exchange: complex adjoints − production's at `P_eff` | the complex sweep reduces to production's BITWISE (gated) |
/// | ACP: phased three-centre adjoint − the same routine at `φ ≡ 0` | identical inputs, so identical outputs |
/// | the phase legs `⟨Φ, ∂θ/∂R⟩` and the ACP's `⟨∂E/∂φ, ∂φ/∂R⟩` | `∂θ/∂R ∝ B` and `P_eff′ = 0` |
/// | the `T^mag` integral leg | `t⁽¹⁾ ∝ B`, `t⁽²⁾ ∝ B²` — the cores are zero matrices |
///
/// Adding an exact `0.0` to a gradient accumulator is the identity: every
/// accumulator here starts at `+0.0` and is only ever `+=`-ed, and `+0.0` can
/// never become `−0.0` under addition, so the reduction is a BIT identity and
/// not merely a numerical one. That is the binding gate
/// (`the_zero_field_gradient_is_the_production_gradient_bitwise`).
///
/// # Open shell
///
/// This is the RESTRICTED entry point;
/// [`magnetic_field_unrestricted_gradient`] is the collinear open-shell one
/// and takes the two channel densities plus their two energy-weighted
/// densities. Handing an unrestricted state to this function is an
/// [`GxtbError::InvalidInput`] naming that route, not a deferral — the
/// alternative works (design §15(h2)).
///
/// # Errors
///
/// - [`GxtbError::InvalidInput`] for a periodic cell;
/// - [`GxtbError::InvalidInput`] when the state carries no derivative buffers
///   (a gradient cannot be assembled from a state that was not asked to build
///   them), or when the state is unrestricted — statements about the INPUT,
///   not deferrals.
pub fn magnetic_field_gradient(
    calculator: &crate::calculator::GxtbCalculator,
    state: &crate::integrals::GeneratedScfState,
    field: [f64; 3],
    config: &crate::magnetic::MagneticFieldOptions,
    density: &crate::magnetic::scf_complex::ComplexMatrix,
    energy_weighted: &crate::magnetic::scf_complex::ComplexMatrix,
) -> Result<MagneticGradient> {
    config.require_zero_temperature_for_gradient()?;
    require_derivative_buffers(state)?;
    // ONE evaluation of H(B) at this density supplies every adjoint.
    let seeds = crate::magnetic::field::magnetic_geometry_seeds(
        state,
        &state.scc_options,
        field,
        config,
        density,
    )?;
    assemble_magnetic_gradient(calculator, state, field, seeds, density, energy_weighted)
}

/// The finite-`B` GEOMETRY GRADIENT `dE(B)/dR` of a COLLINEAR OPEN-SHELL
/// (UHF) state, at a GIVEN pair of channel densities and their energy-weighted
/// densities (design §8.2 (the imaginary response and magnetizability)).
///
/// # What is different from the restricted assembly, and what is not
///
/// Nothing about the ORBITAL half changes: the same London pair phase, the
/// same `P_eff` theorem on the total density, the same phased ACP, the same
/// `T^mag`, the same `∂θ/∂R`. Four things do.
///
/// | leg | open-shell form |
/// |---|---|
/// | the pair-local phase leg | `Σ_σ F^σ_pl ∘ P_eff′^σ` — a real-slot Fock PER CHANNEL, because the spin potential and the Zeeman block are opposite on them |
/// | the unified exchange | `2(A^α + A^β)` in every adjoint slot, against production's own `2(A^α + A^β)` at `(P_eff^α, P_eff^β)` |
/// | the spin-polarization term | production's, at a magnetization and a `dm/dR` rebuilt from the EFFECTIVE channel densities |
/// | the spin-Zeeman block | a multiple of the phased metric, so it has BOTH an explicit `∂S/∂R` + `∂θ/∂R` leg and a Pulay leg through `W` |
///
/// # The spin-Zeeman block is the one that hides
///
/// `E_Z = shift·(N_α − N_β)` is geometry-INDEPENDENT (the metric normalisation
/// makes `Re tr(P^σ S(B))` exactly `N_σ`), so the term contributes nothing to
/// the total gradient — and an implementation that dropped it ENTIRELY would
/// still be right. What it cannot do is drop HALF of it, and half is exactly
/// what is easily dropped: the Pulay half arrives whether or not
/// anyone asked for it, because the shift is inside every `ε^σ` and therefore
/// inside `W = W^α + W^β`. Both halves are built here, reported separately
/// ([`MagneticGradient::zeeman_integral_leg`],
/// [`MagneticGradient::zeeman_phase_leg`],
/// [`MagneticGradient::zeeman_pulay_leg`]) and gated against each other, and
/// the gradient is additionally required to be UNCHANGED by
/// `MagneticFieldOptions::include_spin_zeeman`
/// (`the_spin_zeeman_block_cancels_between_its_explicit_and_pulay_legs`).
///
/// # Errors
///
/// The same set as [`magnetic_field_gradient`], minus the open-shell routing
/// statement: PBC is refused by name, a state without
/// derivative buffers is an [`GxtbError::InvalidInput`], and a state whose
/// evaluation records no [`crate::magnetic::MagneticSpinSeeds`] is one too.
#[allow(clippy::too_many_arguments)]
pub fn magnetic_field_unrestricted_gradient(
    calculator: &crate::calculator::GxtbCalculator,
    state: &crate::integrals::GeneratedScfState,
    field: [f64; 3],
    config: &crate::magnetic::MagneticFieldOptions,
    alpha_density: &crate::magnetic::scf_complex::ComplexMatrix,
    beta_density: &crate::magnetic::scf_complex::ComplexMatrix,
    alpha_energy_weighted: &crate::magnetic::scf_complex::ComplexMatrix,
    beta_energy_weighted: &crate::magnetic::scf_complex::ComplexMatrix,
) -> Result<MagneticGradient> {
    config.require_zero_temperature_for_gradient()?;
    require_derivative_buffers(state)?;
    let seeds = crate::magnetic::field::magnetic_unrestricted_geometry_seeds(
        state,
        &state.scc_options,
        field,
        config,
        alpha_density,
        beta_density,
    )?;
    if seeds.spin.is_none() {
        return Err(GxtbError::InvalidInput(
            "the open-shell finite-B Hamiltonian evaluation recorded no spin seeds, so the two \
             channel real-slot Focks the phase leg needs are missing; this is a wiring defect in \
             magnetic::field, not an input problem"
                .to_string(),
        ));
    }
    let mut density = alpha_density.clone();
    density.add_assign(beta_density)?;
    // The Pulay force's `W` is the SUM over channels — the object
    // `−Re tr(W dS(B)/dR)` contracts. The channels themselves reach the
    // assembly through the seeds, so the spin-Zeeman half of this sum can
    // still be separated out and measured.
    let mut energy_weighted = alpha_energy_weighted.clone();
    energy_weighted.add_assign(beta_energy_weighted)?;
    assemble_magnetic_gradient(calculator, state, field, seeds, &density, &energy_weighted)
}

/// A gradient cannot be assembled from a state that was not asked to build the
/// integral derivative buffers — a statement about the INPUT.
fn require_derivative_buffers(state: &crate::integrals::GeneratedScfState) -> Result<()> {
    if state
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .is_none_or(|derivatives| derivatives.is_empty())
    {
        return Err(GxtbError::InvalidInput(
            "the finite-B geometry gradient needs the state's overlap-derivative buffers; this \
             state was generated with GeneratedScfOptions::include_derivative_buffers = false, so \
             there is nothing to contract the adjoints with"
                .to_string(),
        ));
    }
    Ok(())
}

/// The assembly both entry points share, at seeds that already describe which
/// reference they came from ([`crate::magnetic::MagneticGeometrySeeds::spin`]).
///
/// `density` and `energy_weighted` are the TOTALS (`P^α + P^β`,
/// `W^α + W^β` on the open-shell route), because every leg that is not spin
/// resolved contracts those.
fn assemble_magnetic_gradient(
    calculator: &crate::calculator::GxtbCalculator,
    state: &crate::integrals::GeneratedScfState,
    field: [f64; 3],
    seeds: crate::magnetic::MagneticGeometrySeeds,
    density: &crate::magnetic::scf_complex::ComplexMatrix,
    energy_weighted: &crate::magnetic::scf_complex::ComplexMatrix,
) -> Result<MagneticGradient> {
    state.scc_options.refuse_moving_shifts("the forces in a finite magnetic field")?;
    use crate::magnetic::scf_complex::ComplexMatrix;

    let options = &state.scc_options;
    let potential = &state.scc_potential;
    let molecule = potential.molecule.clone();
    let nat = molecule.len();
    let phase = &seeds.phase;
    let overlap = &potential.overlap;
    let ao_atom = ao_atom_map(potential);

    // (1) The pair-local half: production's own assembly at `P_eff`, with the
    //     Pulay leg reading `W_eff = Re(W ∘ Θ̄)` through the state's override.
    //     On the open-shell route the two EFFECTIVE channel densities go with
    //     it, so production takes its own `2(E_x[P^α] + E_x[P^β])` exchange and
    //     its own spin-polarization gradient at the finite-`B` magnetization.
    let effective_weighted = phase.effective_real_density(energy_weighted);
    let refilled = electronic_state_at_density_inner(
        state,
        &seeds.effective_density,
        effective_weighted,
        seeds
            .spin
            .as_ref()
            .map(|spin| (&spin.alpha_effective_density, &spin.beta_effective_density)),
        seeds.full_operator.is_some().then_some(&seeds),
    )?;
    let base = calculator.calculate(&molecule, &refilled)?;
    let mut gradient = base.gradient.clone();
    // THE ENERGY THIS GRADIENT IS THE DERIVATIVE OF, assembled from the same
    // calls: production's total at `P_eff`, with the REAL exchange and ACP it
    // contains swapped for the phased ones and the declared `T^mag` added. At
    // `B = 0` every swap is a no-op and this is production's total energy.
    let mut total_energy = base.energy.total();
    let mut operator_core_energy = 0.0;

    // (2) The exchange correction.
    let mut exchange_correction = vec![[0.0_f64; 3]; nat];
    if let Some(exchange) = seeds.exchange.as_ref() {
        let inputs = crate::magnetic::scf_complex::exchange_inputs(
            potential,
            &seeds.variables.shell_charges,
        )
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "the finite-B Hamiltonian built a unified-exchange block but the potential no \
                 longer reports one; the state was edited between the two calls"
                    .to_string(),
            )
        })?;
        let shell_rep = crate::calculator::representative_ao_per_shell(
            &potential.ao_shell,
            potential.shells.len(),
        )?;
        let atom_rep = crate::calculator::representative_ao_per_atom(&inputs.kernel.ao_atom)?;
        // Production's own leg at `P_eff` — the one `calculate` above already
        // added — recomputed here so the correction is a difference of two
        // numbers this function produced. On the OPEN-SHELL route production
        // took the same-spin form, so this side has to take it too: the same
        // `2(A^α + A^β)` combination `calculator::assembly` forms, or the
        // "correction" would be the difference of two different functionals.
        let unified = |density: &Matrix| {
            crate::formula::fock::kfock_unified_with_adjoint(
                density,
                overlap,
                &inputs.kernel.g_shell,
                &inputs.kernel.k_atom,
                &inputs.kernel.shell_lambda,
                &inputs.kernel.ri,
                &potential.ao_shell,
                &inputs.kernel.ao_atom,
            )
        };
        let fold_ri = |adjoint: &Matrix, ri: &[f64]| {
            let mut lambda_total = adjoint.clone();
            for (shell, &lang) in inputs.shell_angular.iter().enumerate() {
                lambda_total[(shell, shell)] += ri[shell] / (2.0 * (2.0 * lang + 1.0));
            }
            lambda_total
        };
        let (
            real_energy,
            real_overlap_adjoint,
            real_gamma_adjoint,
            real_bocorr_adjoint,
            real_lambda_total,
        ) = match seeds.spin.as_ref() {
            None => {
                let real = unified(&seeds.effective_density)?;
                let lambda_total = fold_ri(&real.lambda_adjoint, &real.ri_adjoint);
                (
                    real.energy,
                    real.overlap_adjoint,
                    real.gamma_adjoint,
                    real.bocorr_adjoint,
                    lambda_total,
                )
            }
            Some(spin) => {
                let alpha = unified(&spin.alpha_effective_density)?;
                let beta = unified(&spin.beta_effective_density)?;
                let combine = |a: &Matrix, b: &Matrix| -> Result<Matrix> {
                    let mut out = a.scaled(2.0);
                    out.add_scaled_assign(b, 2.0)?;
                    Ok(out)
                };
                (
                    2.0 * (alpha.energy + beta.energy),
                    combine(&alpha.overlap_adjoint, &beta.overlap_adjoint)?,
                    combine(&alpha.gamma_adjoint, &beta.gamma_adjoint)?,
                    combine(&alpha.bocorr_adjoint, &beta.bocorr_adjoint)?,
                    combine(
                        &fold_ri(&alpha.lambda_adjoint, &alpha.ri_adjoint),
                        &fold_ri(&beta.lambda_adjoint, &beta.ri_adjoint),
                    )?,
                )
            }
        };
        let real_response = crate::integrals::dynamic_ofx_lambda_response_potential(
            &real_lambda_total,
            &inputs.base_shell_lambda,
            &inputs.kq_shell,
        );
        // `A_eff = A^R ∘ cos θ + A^I ∘ sin θ` — the metric adjoint pulled back
        // through the phase, so it contracts production's own `∂S/∂R`. The
        // `∂θ/∂R` half of `∂S(B)/∂R` is the phase leg below.
        let mut effective_overlap_adjoint = Matrix::zeros(overlap.nrows(), overlap.ncols());
        for mu in 0..overlap.nrows() {
            for nu in 0..overlap.ncols() {
                effective_overlap_adjoint[(mu, nu)] = exchange.overlap.re[(mu, nu)]
                    * phase.cos[(mu, nu)]
                    + exchange.overlap.im[(mu, nu)] * phase.sin[(mu, nu)];
            }
        }
        let complex_leg = exchange_integral_gradient(
            &refilled,
            &potential.ao_shell,
            &shell_rep,
            &atom_rep,
            &effective_overlap_adjoint,
            &exchange.gamma,
            &exchange.bocorr,
            &exchange.lambda_total,
            &exchange.shell_response,
            &seeds.effective_density,
            nat,
        )?;
        let real_leg = exchange_integral_gradient(
            &refilled,
            &potential.ao_shell,
            &shell_rep,
            &atom_rep,
            &real_overlap_adjoint,
            &real_gamma_adjoint,
            &real_bocorr_adjoint,
            &real_lambda_total,
            &real_response,
            &seeds.effective_density,
            nat,
        )?;
        for atom in 0..nat {
            for axis in 0..3 {
                exchange_correction[atom][axis] = complex_leg[atom][axis] - real_leg[atom][axis];
            }
        }
        total_energy += exchange.energy - real_energy;
    }

    // (3) The ACP correction and its own phase leg.
    let mut acp_correction = vec![[0.0_f64; 3]; nat];
    let mut acp_phase = vec![[0.0_f64; 3]; nat];
    let mut acp_factor_adjoints = None;
    if let (Some(projectors), Some(stored), Some(derivatives)) = (
        seeds.acp.as_ref(),
        potential.acp_projector_overlap.as_ref(),
        state
            .electronic_state
            .acp_projector_overlap_derivatives
            .as_ref(),
    ) {
        let owners =
            crate::magnetic::field::acp_projector_row_owners(potential, options, stored.nrows())?;
        let centers: Vec<[f64; 3]> = owners.iter().map(|(_, center)| *center).collect();
        let atoms: Vec<usize> = owners.iter().map(|(atom, _)| *atom).collect();
        let angles = acp_phase_angles(&centers, &phase.ao_center, field);
        let factor = seeds
            .full_operator
            .as_ref()
            .and_then(|operator| operator.blocks.acp_rows.as_ref());
        // The angle table is rebuilt here, so it is ASSERTED against the rows
        // the Hamiltonian actually used rather than assumed to match them.
        let mut defect = 0.0_f64;
        for projector in 0..stored.nrows() {
            for mu in 0..stored.ncols() {
                let (sin, cos) = angles[(projector, mu)].sin_cos();
                let (re, im) = match factor {
                    Some(w) => (w.re[(projector, mu)], w.im[(projector, mu)]),
                    None => (stored[(projector, mu)], 0.0),
                };
                defect = defect
                    .max((re * cos - im * sin - projectors.rows.re[(projector, mu)]).abs())
                    .max((re * sin + im * cos - projectors.rows.im[(projector, mu)]).abs());
            }
        }
        if defect > 1.0e-12 {
            return Err(GxtbError::InvalidInput(format!(
                "the finite-B gradient's ACP three-centre angle table disagrees with the phased \
                 projector rows the Hamiltonian used by {defect:.3e}; the row enumeration in \
                 magnetic::field::build_magnetic_fock has drifted from \
                 magnetic::gradient::acp_phase_angles and the ACP leg would be differentiated \
                 against the wrong centres"
            )));
        }
        let [complex_adjoint, imaginary_adjoint] =
            acp_projector_factor_adjoints(&projectors.rows, &projectors.weights, &angles, density)?;
        let real_adjoint = acp_projector_overlap_adjoint(
            &ComplexMatrix::from_real(stored.clone()),
            &projectors.weights,
            &Matrix::zeros(angles.nrows(), angles.ncols()),
            &ComplexMatrix::from_real(seeds.effective_density.clone()),
        )?;
        let complex_leg = crate::formula::acp_cartesian_gradient_from_derivatives(
            &complex_adjoint,
            nat,
            derivatives,
        )?;
        let real_leg = crate::formula::acp_cartesian_gradient_from_derivatives(
            &real_adjoint,
            nat,
            derivatives,
        )?;
        for atom in 0..nat {
            for axis in 0..3 {
                acp_correction[atom][axis] = complex_leg[atom][axis] - real_leg[atom][axis];
            }
        }
        if factor.is_some() {
            acp_factor_adjoints = Some([complex_adjoint, imaginary_adjoint]);
        }
        // The REAL ACP energy production's assembly already counted, at the
        // same `P_eff` and through the same routine, so the swap is exact.
        let real_energy = crate::formula::acp_energy_fock_weighted(
            stored,
            &projectors.weights,
            &seeds.effective_density,
        )?
        .energy;
        total_energy += seeds.acp_energy - real_energy;
        acp_phase = acp_phase_gradient(
            projectors,
            density,
            &centers,
            &atoms,
            &phase.ao_center,
            &ao_atom,
            field,
            nat,
        )?;
    }

    // (4) The PAIR-PHASE legs: pair-local + exchange metric + `T^mag`, plus
    //     the Pulay row, all through one `∂θ/∂R` contraction.
    let mut adjoint = phase_adjoint(&seeds, overlap)?;
    let metric_factor = seeds
        .full_operator
        .as_ref()
        .map(|operator| &operator.blocks.overlap);
    let pulay = match metric_factor {
        None => pulay_phase_adjoint(phase, energy_weighted, overlap)?,
        Some(factor) => pulay_phase_adjoint_of_factor(phase, energy_weighted, factor)?,
    };
    adjoint.add_assign(&pulay)?;
    let phase_leg = phase_angle_gradient(&adjoint, &phase.ao_center, &ao_atom, field, nat)?;

    // (5) The `T^mag` INTEGRAL leg.
    let tmag = match seeds.tmag.as_ref() {
        Some(_) => tmag_integral_gradient(
            potential,
            options,
            &state.coordination.basis_derivatives,
            field,
            &seeds.effective_density,
            &seeds.effective_imaginary_density,
        )?,
        None => TmagIntegralGradient {
            total: vec![[0.0; 3]; nat],
            midpoint_channel: vec![[0.0; 3]; nat],
            coefficient_channel: vec![[0.0; 3]; nat],
        },
    };

    // `T^mag`'s own energy, `⟨P_eff, T^R⟩ + ⟨P_eff′, T^I⟩`, from the same
    // cores the integral leg differentiates.
    let mut tmag_energy = 0.0;
    if let Some(cores) = seeds.tmag.as_ref() {
        let core = cores.to_complex();
        tmag_energy = seeds.effective_density.trace_product(&core.re)?
            + seeds.effective_imaginary_density.trace_product(&core.im)?;
        total_energy += tmag_energy;
    }

    // (6) The SPIN-ZEEMAN block, whose three legs are built and reported
    //     SEPARATELY even though two of them cancel the third.
    //
    // `h^σ = ±shift · S(B)` is a multiple of the phased metric, so its
    // geometry derivative splits the same way `S(B)` does — an INTEGRAL leg
    // against `∂S/∂R` and a PHASE leg against `∂θ/∂R` — and the phase half is
    // already inside `phase_leg` above, through the `±shift·S` rows of the two
    // channel real-slot Focks. The PULAY half arrives on its own: the shift
    // sits inside every `ε^σ`, hence inside `W = W^α + W^β`, hence inside the
    // Pulay leg production and `pulay_phase_adjoint` already took.
    //
    // The three sum to zero, which is the statement that
    // `E_Z = shift·(N_α − N_β)` does not depend on the geometry. That is
    // precisely why they are measured rather than cancelled analytically: the
    // Pulay half is UNAVOIDABLE, so an implementation that omits the other two
    // is wrong by their full size while still passing the `B = 0` reduction,
    // the translational sum rule and N1 covariance.
    let mut zeeman_integral_leg = vec![[0.0_f64; 3]; nat];
    let mut zeeman_phase_leg = vec![[0.0_f64; 3]; nat];
    let mut zeeman_pulay_leg = vec![[0.0_f64; 3]; nat];
    let mut zeeman_energy = 0.0;
    if let Some(spin) = seeds.spin.as_ref() {
        zeeman_energy = spin.zeeman_energy;
        total_energy += zeeman_energy;
        if let Some(shift) = spin.zeeman_shift {
            // `∂E_Z/∂S_μν = shift (P_eff^α − P_eff^β)_μν`, the explicit
            // integral leg production's assembly has no slot for.
            let mut difference = spin.alpha_effective_density.clone();
            difference.add_scaled_assign(&spin.beta_effective_density, -1.0)?;
            let integral_adjoint = difference.scaled(shift);
            // `∂E_Z/∂θ_μν = shift (P_eff′^α − P_eff′^β)_μν S_μν`, isolated from
            // the same rows `phase_adjoint` folded into `phase_leg` — reported
            // here, NOT added again.
            let mut imaginary_difference = spin.alpha_effective_imaginary_density.clone();
            imaginary_difference.add_scaled_assign(&spin.beta_effective_imaginary_density, -1.0)?;
            let imaginary_adjoint = imaginary_difference.scaled(shift);
            let mut phase_adjoint_zeeman = Matrix::zeros(overlap.nrows(), overlap.ncols());
            for mu in 0..overlap.nrows() {
                for nu in 0..overlap.ncols() {
                    phase_adjoint_zeeman[(mu, nu)] = match metric_factor {
                        None => imaginary_adjoint[(mu, nu)] * overlap[(mu, nu)],
                        Some(factor) => {
                            imaginary_adjoint[(mu, nu)] * factor.re[(mu, nu)]
                                - integral_adjoint[(mu, nu)] * factor.im[(mu, nu)]
                        }
                    };
                }
            }
            zeeman_phase_leg = phase_angle_gradient(
                &phase_adjoint_zeeman,
                &phase.ao_center,
                &ao_atom,
                field,
                nat,
            )?;
            // The PULAY half. `ε^σ = ε^σ_0 ± shift` shifts every orbital
            // energy of its channel rigidly, so
            // `W = W_0 + shift(P^α − P^β)` exactly, and the Zeeman part of the
            // Pulay leg is that `W_Z` put through the SAME two routines the
            // full Pulay leg uses. `W_Z` is rebuilt as `Θ ∘ (Re + i Im)` from
            // the two effective differences — a round trip through
            // `LondonPhase::apply_pair` and back out through
            // `effective_real_density` / `pulay_phase_adjoint`, so a phase
            // convention that disagreed between the direct and the Pulay side
            // would show up as a failure to cancel rather than as agreement.
            let weighted_zeeman = phase.apply_pair(&integral_adjoint, &imaginary_adjoint);
            let weighted_zeeman_effective = phase.effective_real_density(&weighted_zeeman);
            let overlap_derivatives = state
                .electronic_state
                .overlap_derivatives
                .as_ref()
                .expect("checked by require_derivative_buffers");
            for component in 0..(3 * nat) {
                if let Some(derivative) = overlap_derivatives.get(component) {
                    zeeman_integral_leg[component / 3][component % 3] +=
                        integral_adjoint.trace_product(derivative)?;
                    zeeman_pulay_leg[component / 3][component % 3] -=
                        weighted_zeeman_effective.trace_product(derivative)?;
                }
            }
            let pulay_zeeman = match metric_factor {
                None => pulay_phase_adjoint(phase, &weighted_zeeman, overlap)?,
                Some(factor) => pulay_phase_adjoint_of_factor(phase, &weighted_zeeman, factor)?,
            };
            let pulay_zeeman_leg =
                phase_angle_gradient(&pulay_zeeman, &phase.ao_center, &ao_atom, field, nat)?;
            for atom in 0..nat {
                for axis in 0..3 {
                    zeeman_pulay_leg[atom][axis] += pulay_zeeman_leg[atom][axis];
                }
            }
        }
    }

    // (7) The operator factors `W` of the full London phase move with the
    //     nuclei as well. Production's assembly holds the real blocks; this is
    //     the energy and the derivative of `W − (production block)`.
    let mut operator_leg = vec![[0.0_f64; 3]; nat];
    if let Some(operator) = seeds.full_operator.as_ref() {
        let core_energy = seeds
            .effective_density
            .trace_product(&operator.blocks.h_core.re)?
            + seeds
                .effective_imaginary_density
                .trace_product(&operator.blocks.h_core.im)?;
        let mut production_core = state.h0.clone();
        if let Some(anisotropy) = state.electronic_state.h0_anisotropy.as_ref() {
            production_core.add_assign(anisotropy)?;
        }
        operator_core_energy =
            core_energy - seeds.effective_density.trace_product(&production_core)?;
        total_energy += operator_core_energy;
        let adjoints = operator_overlap_adjoints(&seeds, operator, energy_weighted)?;
        operator_leg = crate::magnetic::full_phase::operator_factor_gradient(
            state,
            field,
            &operator.blocks,
            &crate::magnetic::full_phase::OperatorFactorAdjoints {
                overlap: adjoints,
                density: [&seeds.effective_density, &seeds.effective_imaginary_density],
                aes: &operator.aes_potentials,
                acp: acp_factor_adjoints,
            },
        )?;
    }

    for atom in 0..nat {
        for axis in 0..3 {
            gradient[atom][axis] += operator_leg[atom][axis];
            gradient[atom][axis] += exchange_correction[atom][axis];
            gradient[atom][axis] += acp_correction[atom][axis];
            gradient[atom][axis] += phase_leg[atom][axis];
            gradient[atom][axis] += acp_phase[atom][axis];
            gradient[atom][axis] += tmag.total[atom][axis];
            gradient[atom][axis] += zeeman_integral_leg[atom][axis];
        }
    }

    // The CalculationResult a caller gets back: production's own result at
    // `P_eff` — every pair-local term is already the finite-`B` value by the
    // `P_eff` theorem — with the finite-`B` gradient in place of the real one,
    // and the two families whose HAMILTONIAN changed swapped for their phased
    // energies. The orbital magnetic extension has its own slot, leaving
    // the electric interaction at P_eff intact when both fields are present.
    let zero_field_reference = base.gradient.clone();
    let mut result = base;
    result.gradient = gradient.clone();
    let exchange_energy = seeds.exchange.as_ref().map(|exchange| exchange.energy);
    let acp_energy = seeds.acp.as_ref().map(|_| seeds.acp_energy);
    if let Some(exchange) = exchange_energy {
        result.energy.fock_mfx = exchange;
    }
    if let Some(acp) = acp_energy {
        result.energy.acp = acp;
    }
    result.energy.eht_h0 += operator_core_energy;
    result.energy.magnetic_orbital = tmag_energy;
    // The spin-Zeeman coupling gets its OWN slot rather than sharing
    // `external_field` with `T^mag`: they are different physical terms, and
    // two of those summed into one number is exactly the quiet hybrid the rest
    // of this track refuses.
    result.energy.spin_zeeman = zeeman_energy;

    Ok(MagneticGradient {
        result,
        gradient,
        zero_field_reference,
        exchange_correction,
        acp_correction,
        phase_leg,
        operator_leg,
        acp_phase_leg: acp_phase,
        tmag_leg: tmag.total,
        tmag_midpoint_channel: tmag.midpoint_channel,
        zeeman_integral_leg,
        zeeman_phase_leg,
        zeeman_pulay_leg,
        total_energy,
        scf_energy: seeds.energy,
        exchange_energy,
        acp_energy,
        tmag_energy,
        zeeman_energy,
        spin_energy: seeds.spin.as_ref().map(|spin| spin.spin_energy),
    })
}

/// `∂E/∂W^S` in both channels, pulled back through the scalar phase: the
/// shell-potential maps on the effective densities, the exchange metric
/// adjoint, the spin-Zeeman multiple of the metric and the Pulay term.
fn operator_overlap_adjoints(
    seeds: &MagneticGeometrySeeds,
    operator: &crate::magnetic::field::MagneticOperatorSeeds,
    energy_weighted: &crate::magnetic::scf_complex::ComplexMatrix,
) -> Result<[Matrix; 2]> {
    let phase = &seeds.phase;
    let n = phase.len();
    let mut out = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
    let mut add_map = |map: &Matrix, densities: [&Matrix; 2]| {
        for (target, density) in out.iter_mut().zip(densities) {
            for ((value, c), p) in target
                .data_mut()
                .iter_mut()
                .zip(map.data())
                .zip(density.data())
            {
                *value += c * p;
            }
        }
    };
    add_map(
        &operator.shell_map,
        [&seeds.effective_density, &seeds.effective_imaginary_density],
    );
    if let Some(spin) = seeds.spin.as_ref() {
        let alpha = [
            &spin.alpha_effective_density,
            &spin.alpha_effective_imaginary_density,
        ];
        let beta = [
            &spin.beta_effective_density,
            &spin.beta_effective_imaginary_density,
        ];
        if let Some([map_alpha, map_beta]) = operator.spin_shell_maps.as_ref() {
            add_map(map_alpha, alpha);
            add_map(map_beta, beta);
        }
        if let Some(shift) = spin.zeeman_shift {
            for (target, (a, b)) in out.iter_mut().zip(alpha.into_iter().zip(beta)) {
                target.add_scaled_assign(a, shift)?;
                target.add_scaled_assign(b, -shift)?;
            }
        }
    }
    if let Some(exchange) = seeds.exchange.as_ref() {
        out[0].add_assign(&phase.effective_real_density(&exchange.overlap))?;
        out[1].add_assign(&phase.effective_imaginary_density(&exchange.overlap))?;
    }
    out[0].add_scaled_assign(&phase.effective_real_density(energy_weighted), -1.0)?;
    out[1].add_scaled_assign(&phase.effective_imaginary_density(energy_weighted), -1.0)?;
    Ok(out)
}

/// The finite-`B` geometry gradient, with every finite-`B`-only leg reported
/// next to the total.
///
/// The legs are exposed because they are the whole content of the difference
/// from a zero-field gradient: a caller that wants to know whether the field is
/// doing anything to the forces reads them rather than differencing two runs.
#[derive(Clone, Debug)]
pub struct MagneticGradient {
    /// The full result a caller gets back: the finite-`B` gradient, and an
    /// [`crate::calculator::EnergyBreakdown`] whose `total()` IS `E(B)`
    /// ([`Self::total_energy`]).
    pub result: crate::calculator::CalculationResult,
    /// `dE(B)/dR` (Eh/bohr) — the same vector [`Self::result`] carries.
    pub gradient: Vec<[f64; 3]>,
    /// Production's assembly at `P_eff` — the gradient BEFORE the finite-`B`
    /// corrections listed below it. At `B = 0` it IS the total.
    ///
    /// NOT the same thing as the gradient of a field-free run: its Pulay leg
    /// already reads `W_eff = Re(W ∘ Θ̄)`, so on an open-shell state it
    /// carries the spin-Zeeman half of `W`. Difference it against a real
    /// zero-field calculation, not against this, to ask "what did the field
    /// do".
    pub zero_field_reference: Vec<[f64; 3]>,
    /// The phased exchange's correction to its own integral legs.
    pub exchange_correction: Vec<[f64; 3]>,
    /// The phased ACP's correction to its projector-overlap leg.
    pub acp_correction: Vec<[f64; 3]>,
    /// `⟨Φ, ∂θ/∂R⟩` — the PAIR-PHASE leg (pair-local + exchange metric +
    /// `T^mag` + Pulay).
    pub phase_leg: Vec<[f64; 3]>,
    /// The derivative of the operator factors `W − (production block)` of
    /// [`crate::magnetic::LondonPhaseModel::FullOperator`]. Zero under the
    /// pair-midpoint phase.
    pub operator_leg: Vec<[f64; 3]>,
    /// `⟨∂E/∂φ, ∂φ/∂R⟩` — the ACP's THREE-CENTRE phase leg.
    pub acp_phase_leg: Vec<[f64; 3]>,
    /// `T^mag`'s integral leg.
    pub tmag_leg: Vec<[f64; 3]>,
    /// The pair-midpoint channel inside [`Self::tmag_leg`].
    pub tmag_midpoint_channel: Vec<[f64; 3]>,
    /// `shift·⟨P_eff^α − P_eff^β, ∂S/∂R⟩` — the SPIN-ZEEMAN block's explicit
    /// INTEGRAL leg. Zero for a restricted state and when
    /// `MagneticFieldOptions::include_spin_zeeman` is off. **Included in
    /// [`Self::gradient`].**
    pub zeeman_integral_leg: Vec<[f64; 3]>,
    /// `⟨shift(P_eff′^α − P_eff′^β) ∘ S, ∂θ/∂R⟩` — the spin-Zeeman block's
    /// EXPLICIT phase leg, isolated for reporting. It is ALREADY inside
    /// [`Self::phase_leg`] (through the `±shift·S` rows of the two channel
    /// real-slot Focks) and is therefore NOT added to [`Self::gradient`] a
    /// second time.
    ///
    /// So is its NEGATIVE: [`pulay_phase_adjoint`] reads the same `W` the
    /// Pulay leg does, and `W` carries the Zeeman shift. `phase_leg` is
    /// therefore NET Zeeman-free — switching the coupling off does not move
    /// it — and cannot show either half. Each half is 3.7402e-9 Eh/bohr on the
    /// CH3 fixture, under both the finite-difference agreement (4.0809e-9) and
    /// the on/off bound (1e-8), so an assembly carrying only ONE of them is
    /// caught by exactly one gate:
    /// `the_spin_zeeman_rows_are_inside_the_two_channel_real_slot_focks`,
    /// which isolates them at the SEEDS where they are still separate.
    pub zeeman_phase_leg: Vec<[f64; 3]>,
    /// The spin-Zeeman block's PULAY leg — `−Re tr(W_Z dS(B)/dR)` with
    /// `W_Z = shift(P^α − P^β)`, the part of `W = W^α + W^β` the rigid shift
    /// `ε^σ → ε^σ ± shift` puts there. **Already inside [`Self::gradient`]**,
    /// through production's Pulay leg and [`pulay_phase_adjoint`], because `W`
    /// carries the shift whether or not anyone asked for it.
    ///
    /// It equals minus the sum of [`Self::zeeman_integral_leg`] and
    /// [`Self::zeeman_phase_leg`] to round-off, which is the statement that
    /// `E_Z = shift·(N_α − N_β)` does not depend on the geometry. It is
    /// reported because that
    /// cancellation is the trap: the Pulay half is unavoidable, so an
    /// implementation missing the other two is wrong by exactly this vector
    /// while passing every symmetry gate. The size printed by
    /// `the_open_shell_finite_field_gradient_reproduces_its_own_finite_difference`
    /// is what says the finite-difference gate constrains it.
    pub zeeman_pulay_leg: Vec<[f64; 3]>,
    /// THE ENERGY [`Self::gradient`] IS THE DERIVATIVE OF: the full g-xTB
    /// total energy at finite `B` — production's total at `P_eff` with the
    /// real exchange and ACP swapped for the phased ones and `T^mag` added.
    ///
    /// It is reported so a finite-difference gate differences the SAME
    /// functional the gradient differentiates, rather than the SCF's
    /// ELECTRONIC energy ([`Self::scf_energy`]), which omits every classical
    /// term whose derivative is nevertheless in the gradient.
    pub total_energy: f64,
    /// `E(B)` on the SCF's own electronic footing
    /// (`MagneticFieldBreakdown::total`), for cross-reference.
    pub scf_energy: f64,
    /// The PHASED unified-exchange energy — the value that belongs in
    /// `EnergyBreakdown::fock_mfx` at finite `B`, replacing the real one
    /// production's assembly put there. `None` when the state has no unified
    /// exchange.
    pub exchange_energy: Option<f64>,
    /// The PHASED ACP energy, replacing `EnergyBreakdown::acp`. `None` when
    /// the state has no ACP.
    pub acp_energy: Option<f64>,
    /// `Re tr(P T^mag(B))` — the DECLARED MODEL EXTENSION's own energy, `0.0`
    /// under `MagneticModel::LondonPhaseInheritance`.
    pub tmag_energy: f64,
    /// `shift·(N_α − N_β)` — the SPIN-ZEEMAN energy. `0.0` for a restricted
    /// state (no magnetization) and under `include_spin_zeeman = false`.
    ///
    /// It is a CONSTANT in the geometry, so it moves `total_energy` and moves
    /// [`Self::gradient`] not at all — which is why the two Zeeman legs above
    /// have to cancel.
    pub zeeman_energy: f64,
    /// The g-xTB SPIN-POLARIZATION energy at the finite-`B` magnetization, or
    /// `None` for a restricted reference (a STRUCTURAL absence — there is no
    /// magnetization — not an unmeasured zero).
    pub spin_energy: Option<f64>,
}

/// `ε_abc` for the `T^mag` paramagnetic combination.
fn levi_civita(a: usize, b: usize, c: usize) -> f64 {
    match (a, b, c) {
        (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
        (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
    use crate::magnetic::field::{
        LondonPhaseModel, MagneticFieldOptions, magnetic_energy_and_fock, magnetic_geometry_seeds,
    };
    use crate::magnetic::giao::MagneticModel;
    use crate::magnetic::scf_complex::ComplexMatrix;
    use crate::molecule::Molecule;
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn water_molecule() -> Molecule {
        Molecule::from_xyz_file("data/water.xyz", crate::molecule::CoordinateUnit::Angstrom)
            .expect("water fixture")
    }

    /// A state with the two families whose blocks are rebuilt from the SHELL
    /// CENTRES switched off, so displacing those centres moves the London
    /// PHASE and nothing else. `include_acp = false` removes the three-centre
    /// projector phase (a different angle set), and the caller switches
    /// `T^mag` off through [`MagneticModel::LondonPhaseInheritance`] so its
    /// pair-midpoint moment integrals do not move either.
    fn phase_only_state(molecule: &Molecule) -> (GeneratedScfOptions, GeneratedScfState) {
        let options = GeneratedScfOptions {
            include_acp: false,
            include_derivative_buffers: false,
            ..GeneratedScfOptions::default()
        };
        let state = calculator()
            .generate_scf_state(molecule, options.clone())
            .expect("water SCF state");
        (options, state)
    }

    fn phase_only_config() -> MagneticFieldOptions {
        MagneticFieldOptions {
            phase_model: LondonPhaseModel::PairMidpoint,
            model: MagneticModel::LondonPhaseInheritance,
            include_zero_field_reference: false,
            ..MagneticFieldOptions::default()
        }
    }

    /// `∂θ/∂R` is right, and so is `∂E/∂θ`.
    ///
    /// The gate perturbs the AO CENTRES THE PHASE IS BUILT FROM and nothing
    /// else — a clone of the potential whose `shells[..].center` is displaced,
    /// with `T^mag` and the ACP switched off so no integral and no other angle
    /// moves with them. The energy is then a function of `θ` alone, its central
    /// difference is the phase leg in isolation, and the comparison cannot be
    /// passed by a gradient that happens to be right for another reason.
    ///
    /// Richardson: the ratio of the `h` and `h/2` differences must land in
    /// `[3.5, 4.5]` (design §15(b)) or the comparison is REJECTED — a central
    /// difference that is not yet in its `O(h²)` regime says nothing.
    #[test]
    fn the_phase_derivative_reproduces_the_central_difference_of_the_phase_energy() {
        let molecule = water_molecule();
        let (options, state) = phase_only_state(&molecule);
        let config = phase_only_config();
        // Large enough that the phase legs are far above the finite-difference
        // floor: at this field the whole phase-inheritance contribution to the
        // water energy is O(1e-7) Eh (field.rs measures -1.8234e-7 at
        // B = (0,0.5,0)), so a smaller field would be differencing noise.
        let field = [0.3, -0.2, 0.5];
        let density = ComplexMatrix::from_real(state.scf.density.clone());

        let seeds = magnetic_geometry_seeds(&state, &options, field, &config, &density)
            .expect("geometry seeds");
        let adjoint = phase_adjoint(&seeds, &state.scc_potential.overlap).expect("phase adjoint");
        let ao_atom = ao_atom_map(&state.scc_potential);
        let analytic = phase_angle_gradient(
            &adjoint,
            &seeds.phase.ao_center,
            &ao_atom,
            field,
            molecule.len(),
        )
        .expect("phase-angle gradient");

        // The energy as a function of the phase alone: a clone whose SHELL
        // CENTRES are displaced, feeding `LondonPhase::new`. Every integral
        // (`overlap`, `h0`, the kernels) is a stored matrix and does not move.
        let energy_at = |atom: usize, axis: usize, step: f64| -> f64 {
            let mut moved = state.clone();
            for shell in moved.scc_potential.shells.iter_mut() {
                if shell.atom_index == atom {
                    shell.center[axis] += step;
                }
            }
            magnetic_energy_and_fock(&moved, &options, field, &config, &density)
                .expect("phase-displaced energy")
                .0
        };

        let mut ladder = Vec::new();
        for atom in 0..molecule.len() {
            for axis in 0..3 {
                let central = |step: f64| {
                    (energy_at(atom, axis, step) - energy_at(atom, axis, -step)) / (2.0 * step)
                };
                // A THREE-STEP LADDER spanning a factor of four in `h`. The
                // arbitration below is step-INDEPENDENCE, not the usual
                // Richardson ratio, and the reason is a property of this
                // particular energy rather than a weakening of design §15(b) —
                // see the block comment after the loop.
                let (h1, h2, h4) = (0.4_f64, 0.2_f64, 0.1_f64);
                let (d1, d2, d4) = (central(h1), central(h2), central(h4));
                let reference = analytic[atom][axis];
                eprintln!(
                    "LADDER atom {atom} axis {axis}: D1={d1:.6e} D2={d2:.6e} D4={d4:.6e} \
                     analytic={reference:.6e}"
                );
                ladder.push((atom, axis, d1, d2, d4, reference));
            }
        }

        // WHY THE RICHARDSON RATIO DOES NOT APPLY HERE, and what replaces it.
        //
        // design §15(b) arbitrates a central difference by the ratio of
        // successive step-halved differences, which must be 4 because the
        // truncation is `O(h²)`. This particular energy has NO RESOLVABLE
        // truncation term, and that is a theorem about it, not an accident of
        // the step:
        //
        //   * `θ_μν = (1/2c) B·(R_μ × R_ν)` is EXACTLY LINEAR in a rigid
        //     displacement of one atom. The would-be bilinear part comes from
        //     pairs with both AOs on the moved atom, and those have
        //     `R_μ × R_ν = 0` identically;
        //   * the energy depends on `θ` only through `cos θ` and `sin θ` of an
        //     angle of order `1e-4` rad at this field, so its curvature in the
        //     displacement is down by `θ² ~ 1e-8` on its slope.
        //
        // MEASURED: the three steps agree to 8.5e-14 — i.e. `D(h)` is already
        // flat at the round-off floor of differencing a `~5 Eh` energy
        // (`eps·|E|/2h ≈ 2.8e-15` at `h = 0.1`, times the tens of ULP an SCC
        // energy assembly accumulates), so `(D(h)−D(h/2))` and `(D(h/2)−D(h/4))`
        // are both pure noise and their ratio came out at 1.5, −0.5, −0.125 and
        // `inf` on the nine components. Arbitrating on that would be
        // arbitrating on noise. The replacement is STRONGER, not weaker: the
        // difference is required to be step-INDEPENDENT across a factor of four
        // in `h` (which is what "no truncation" means and what Richardson would
        // otherwise have to establish), and then to equal the analytic value at
        // the same floor. The `O(h²)` ratio IS arbitrated on the full finite-`B`
        // gradient, where the SCF energy has real curvature.
        //
        // `1e-12` is an order over the 8.5e-14 measured spread and still
        // 2.1e-5 of the leg it is arbitrating, so a truncation term large
        // enough to matter cannot hide under it.
        const FD_FLOOR: f64 = 1.0e-12;
        let largest = ladder.iter().fold(0.0_f64, |acc, row| acc.max(row.5.abs()));
        let mut worst_error = 0.0_f64;
        let mut worst_spread = 0.0_f64;
        for &(atom, axis, d1, d2, d4, reference) in &ladder {
            let spread = (d1 - d4).abs().max((d2 - d4).abs());
            assert!(
                spread < FD_FLOOR,
                "the central difference at atom {atom} axis {axis} moved by {spread:.3e} across a \
                 factor of four in the step (D(h)={d1:.12e}, D(h/2)={d2:.12e}, D(h/4)={d4:.12e}): \
                 it carries a resolvable truncation term after all, so the step-independence \
                 arbitration is INVALID here and the comparison is REJECTED — re-derive it as an \
                 O(h^2) Richardson ratio"
            );
            worst_spread = worst_spread.max(spread);
            worst_error = worst_error.max((d4 - reference).abs());
        }
        eprintln!(
            "MEASURE phase leg: max|analytic| = {largest:.4e} Eh/bohr, \
             max|FD - analytic| = {worst_error:.4e}, max step spread = {worst_spread:.4e}"
        );
        // NON-VACUITY: the leg is not zero, so the agreement is a statement
        // about numbers and not about nine agreeing zeros. MEASURED:
        // max|analytic| = 2.0717e-7 Eh/bohr against max|FD - analytic| =
        // 7.0e-15 (9.95e-15 on a second run — the fold order of the parallel
        // assembly moves the last words), i.e. agreement to 3.4e-8 RELATIVE.
        // Dropping the phase leg entirely would move the gradient by
        // 2.07e-7 Eh/bohr, seven orders above that.
        assert!(
            largest > 1.0e-9,
            "the phase leg is {largest:.3e} Eh/bohr, too small for the agreement to mean anything"
        );
        // 1e-6 of the leg is 2.1e-13, twenty times the measured 9.95e-15.
        assert!(
            worst_error < 1.0e-6 * largest,
            "phase leg mismatch {worst_error:.3e} against a leg of {largest:.3e} Eh/bohr"
        );
    }

    /// `T^mag`'s INTEGRAL leg against the central difference of `T^mag`'s own
    /// energy, in isolation from every other family.
    ///
    /// The energy differenced here is exactly the expression the Hamiltonian
    /// evaluates, `⟨P_eff, T^R⟩ + ⟨P_eff′, T^I⟩`, rebuilt from
    /// [`crate::magnetic::tmag_blocks`] at DISPLACED shell centres with the two
    /// effective densities held fixed. Displacing the shell centres moves the
    /// basis centres AND the pair midpoint the moments are referred to, so the
    /// `½ ∂/∂O` halves of the chain rule are inside what is being differenced:
    /// a version that dropped them fails this gate by their own size, which is
    /// MEASURED below rather than assumed.
    ///
    /// The q-vSZP coefficient channel is switched OFF for this comparison
    /// (no input-charge derivatives, zero CN derivatives) because displacing a
    /// stored shell centre does not re-solve the basis — that channel is gated
    /// separately, by its own non-vacuity assertion and by the total gradient.
    ///
    /// MEASURED on water at `B = (0.3, −0.2, 0.5)` a.u.: the leg is
    /// 6.0321e-7 Eh/bohr, the Richardson extrapolation of its own central
    /// difference agrees to 5.6237e-17 (9.3e-11 RELATIVE) with the nine
    /// step-halving ratios in [3.9991, 4.0074], and the pair-midpoint channel
    /// inside it is 1.0024e-6 Eh/bohr — LARGER than the leg it belongs to, so
    /// the two ends of the chain rule cancel substantially and dropping the
    /// `½ ∂/∂O` halves would not be a small error.
    #[test]
    fn the_tmag_integral_derivative_reproduces_the_central_difference_of_the_tmag_energy() {
        use crate::magnetic::field::tmag_blocks;

        let molecule = water_molecule();
        let (options, state) = phase_only_state(&molecule);
        let nat = molecule.len();
        let field = [0.3, -0.2, 0.5];
        let density = ComplexMatrix::from_real(state.scf.density.clone());
        let phase = LondonPhase::new(&state.scc_potential, field, LondonPhaseModel::PairMidpoint)
            .expect("phase table");
        let effective = phase.effective_real_density(&density);
        let effective_imaginary = phase.effective_imaginary_density(&density);
        assert!(
            effective_imaginary.max_abs() > 0.0,
            "the antisymmetric effective density is zero, so the T^I channel would not be tested"
        );

        let mut frozen_basis = options.clone();
        frozen_basis.initial_charge_derivatives = None;
        let zero_cn = vec![vec![[0.0_f64; 3]; nat]; nat];
        let analytic = tmag_integral_gradient(
            &state.scc_potential,
            &frozen_basis,
            &zero_cn,
            field,
            &effective,
            &effective_imaginary,
        )
        .expect("T^mag integral gradient");
        let midpoint = analytic.midpoint_channel.iter().fold(0.0_f64, |acc, row| {
            acc.max(row[0].abs()).max(row[1].abs()).max(row[2].abs())
        });
        let analytic = analytic.total;

        let energy_at = |atom: usize, axis: usize, step: f64| -> f64 {
            let mut moved = state.scc_potential.clone();
            for shell in moved.shells.iter_mut() {
                if shell.atom_index == atom {
                    shell.center[axis] += step;
                }
            }
            let core = tmag_blocks(&moved, field)
                .expect("displaced T^mag blocks")
                .to_complex();
            effective.trace_product(&core.re).expect("T^R pairing")
                + effective_imaginary
                    .trace_product(&core.im)
                    .expect("T^I pairing")
        };

        let mut worst_error = 0.0_f64;
        let mut worst_ratio = (f64::INFINITY, f64::NEG_INFINITY);
        let mut largest = 0.0_f64;
        for atom in 0..nat {
            for axis in 0..3 {
                let central = |step: f64| {
                    (energy_at(atom, axis, step) - energy_at(atom, axis, -step)) / (2.0 * step)
                };
                let (h1, h2, h4) = (2.0e-2_f64, 1.0e-2_f64, 5.0e-3_f64);
                let (d1, d2, d4) = (central(h1), central(h2), central(h4));
                let reference = analytic[atom][axis];
                let ratio = (d1 - d2) / (d2 - d4);
                eprintln!(
                    "TMAG LADDER atom {atom} axis {axis}: D1={d1:.9e} D2={d2:.9e} D4={d4:.9e} \
                     ratio={ratio:.4} analytic={reference:.9e}"
                );
                assert!(
                    (3.5..=4.5).contains(&ratio),
                    "Richardson ratio {ratio:.4} outside [3.5, 4.5] at atom {atom} axis {axis}: \
                     the central difference is not in its O(h^2) regime, so the comparison is \
                     REJECTED (D(h)={d1:.12e}, D(h/2)={d2:.12e}, D(h/4)={d4:.12e})"
                );
                worst_ratio = (worst_ratio.0.min(ratio), worst_ratio.1.max(ratio));
                let extrapolated = d4 + (d4 - d2) / 3.0;
                worst_error = worst_error.max((extrapolated - reference).abs());
                largest = largest.max(reference.abs());
            }
        }

        eprintln!(
            "MEASURE T^mag integral leg: max|analytic| = {largest:.4e} Eh/bohr, \
             max|FD_richardson - analytic| = {worst_error:.4e}, ratio range [{:.4}, {:.4}], \
             max|midpoint channel| = {midpoint:.4e}",
            worst_ratio.0, worst_ratio.1
        );
        assert!(
            largest > 1.0e-9,
            "the T^mag integral leg is {largest:.3e} Eh/bohr, too small to mean anything"
        );
        // NON-VACUITY of the `½ ∂/∂O` halves: the pair-midpoint channel is of
        // the SAME ORDER as the leg it belongs to, so a version that dropped it
        // would miss this comparison by orders of magnitude rather than by a
        // tolerance. MEASURED below and printed above.
        assert!(
            midpoint > 0.1 * largest,
            "the pair-midpoint channel is {midpoint:.3e} Eh/bohr against a leg of \
             {largest:.3e}; too small for this gate to be evidence that it is carried"
        );
        assert!(
            worst_error < 1.0e-5 * largest,
            "T^mag integral leg mismatch {worst_error:.3e} against a leg of {largest:.3e} Eh/bohr"
        );
    }

    /// The q-vSZP COEFFICIENT channel of `T^mag`'s integral leg is not dead.
    ///
    /// The finite-difference gate above freezes the basis, so it cannot see
    /// this channel at all. This one switches it on and off and MEASURES the
    /// difference: production folds the same chain into every other derivative
    /// family, and a `T^mag` leg that silently omitted it would still pass the
    /// isolated comparison.
    #[test]
    fn the_tmag_integral_leg_carries_the_qvszp_coefficient_response() {
        let molecule = water_molecule();
        let (options, state) = phase_only_state(&molecule);
        let nat = molecule.len();
        let field = [0.3, -0.2, 0.5];
        let density = ComplexMatrix::from_real(state.scf.density.clone());
        let phase = LondonPhase::new(&state.scc_potential, field, LondonPhaseModel::PairMidpoint)
            .expect("phase table");
        let effective = phase.effective_real_density(&density);
        let effective_imaginary = phase.effective_imaginary_density(&density);

        let zero_cn = vec![vec![[0.0_f64; 3]; nat]; nat];
        let mut frozen = options.clone();
        frozen.initial_charge_derivatives = None;
        let without = tmag_integral_gradient(
            &state.scc_potential,
            &frozen,
            &zero_cn,
            field,
            &effective,
            &effective_imaginary,
        )
        .expect("frozen-basis leg")
        .total;

        // A UNIT CN derivative on every (shell atom, moved atom, axis): not a
        // physical chain, but it drives the `dcoeff_dcn` blocks so the channel
        // is exercised and its size is visible.
        let unit_cn = vec![vec![[1.0_f64; 3]; nat]; nat];
        let with = tmag_integral_gradient(
            &state.scc_potential,
            &frozen,
            &unit_cn,
            field,
            &effective,
            &effective_imaginary,
        )
        .expect("CN-driven leg")
        .total;

        let mut worst = 0.0_f64;
        for atom in 0..nat {
            for axis in 0..3 {
                worst = worst.max((with[atom][axis] - without[atom][axis]).abs());
            }
        }
        // MEASURED: 8.5449e-7 Eh/bohr under a unit CN derivative, i.e. the
        // channel is of the same order as the leg itself (6.0321e-7).
        eprintln!("MEASURE T^mag q-vSZP coefficient channel: max|delta| = {worst:.4e} Eh/bohr");
        assert!(
            worst > 1.0e-12,
            "the q-vSZP coefficient channel of the T^mag leg moved the gradient by only \
             {worst:.3e} Eh/bohr under a unit CN derivative; it is not wired"
        );
    }

    /// The state refill reproduces production BITWISE at the converged
    /// density — energy AND gradient, entry by entry.
    ///
    /// This is the load-bearing gate under the pair-local half of the finite-`B`
    /// gradient. That half is `calculator::calculate` at `P_eff`, and at `B = 0`
    /// `P_eff` IS the converged density, so the finite-`B` gradient can only
    /// reduce to production's if refilling the state at that density is a no-op
    /// to the last bit. Every density-derived family is in scope: the Mulliken
    /// charges, their Cartesian derivatives, the OFX dual density and its work
    /// vectors, the dynamic OFX `λ`, and the AES atomic multipoles WITH their
    /// derivative blocks.
    ///
    /// The default water fixture is used deliberately — AES, ACP, MFX, OFX and
    /// D4 all on — because a fixture with those switched off would make the
    /// gate pass by having nothing to refill.
    ///
    /// If it ever fails, bisect it by comparing the refilled fields against
    /// `state.electronic_state` one family at a time: that is how the missing
    /// `initial_charge_derivatives` channel was found (it moved
    /// `aes_atomic_multipole_derivatives` by 8.7e-2 while leaving every energy
    /// and every other family bit-identical, so only the gradient saw it — by
    /// 1.5e-18 on the one component water's symmetry does not already zero).
    #[test]
    fn the_state_rebuild_reproduces_production_bitwise_at_the_converged_density() {
        let molecule = water_molecule();
        let options = GeneratedScfOptions {
            include_derivative_buffers: true,
            ..GeneratedScfOptions::default()
        };
        let calculator = calculator();
        let state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF state");
        assert!(
            state
                .electronic_state
                .aes_atomic_multipole_derivatives
                .is_some(),
            "the fixture must carry AES derivative blocks for this gate to mean anything"
        );
        assert!(state.electronic_state.acp_projector_overlap.is_some());
        assert!(state.electronic_state.ofx_lambda.is_some());

        let reference = calculator
            .calculate(&molecule, &state.electronic_state)
            .expect("production assembly");
        let weighted = crate::hessian::energy_response::hessian_energy_weighted_density(
            &state.electronic_state,
        )
        .expect("energy-weighted density")
        .expect("a molecular state carries one");
        let rebuilt = electronic_state_at_density(&state, &state.scf.density.clone(), weighted)
            .expect("state refill");
        let refilled = calculator
            .calculate(&molecule, &rebuilt)
            .expect("assembly at the refilled state");

        assert_eq!(
            refilled.energy.total().to_bits(),
            reference.energy.total().to_bits(),
            "total energy {:.17e} vs {:.17e}",
            refilled.energy.total(),
            reference.energy.total()
        );
        let mut largest = 0.0_f64;
        for atom in 0..molecule.len() {
            for axis in 0..3 {
                largest = largest.max(reference.gradient[atom][axis].abs());
                assert_eq!(
                    refilled.gradient[atom][axis].to_bits(),
                    reference.gradient[atom][axis].to_bits(),
                    "gradient at atom {atom} axis {axis}: {:.17e} vs {:.17e}",
                    refilled.gradient[atom][axis],
                    reference.gradient[atom][axis]
                );
            }
        }
        eprintln!("MEASURE state rebuild: max|production gradient| = {largest:.4e} Eh/bohr");
        // NON-VACUITY: the gradient is not zero, so the bit-identity is a
        // statement about numbers.
        assert!(largest > 1.0e-4, "gradient max|.| = {largest:.3e}");
    }

    /// The DEFAULT water fixture with derivative buffers — the one the
    /// finite-`B` gradient gates run on.
    fn gradient_fixture() -> (GeneratedScfOptions, GeneratedScfState) {
        let options = GeneratedScfOptions {
            include_derivative_buffers: true,
            ..GeneratedScfOptions::default()
        };
        let state = calculator()
            .generate_scf_state(&water_molecule(), options.clone())
            .expect("water SCF state");
        (options, state)
    }

    fn gradient_config() -> MagneticFieldOptions {
        MagneticFieldOptions {
            phase_model: LondonPhaseModel::PairMidpoint,
            model: MagneticModel::LondonPhasePlusTmag,
            include_zero_field_reference: false,
            ..MagneticFieldOptions::default()
        }
    }

    /// THE BINDING GATE: at `B = 0` the finite-`B` gradient is the PRODUCTION
    /// gradient, entry by entry, BITWISE.
    ///
    /// Evaluated at the seam the whole finite-`B` layer is gated at — the
    /// production converged density, promoted to complex, with the production
    /// energy-weighted density — because the finite-`B` SCF at `B = 0`
    /// converges to the same fixed point through a DIFFERENT iteration and
    /// would land a few ULP away. What is asserted here is the HAMILTONIAN's
    /// gradient at a given density, which is the object that has to reduce.
    ///
    /// Every finite-`B`-only leg is asserted to be exactly `+0.0` as well, so a
    /// failure says which leg stopped vanishing rather than only that the total
    /// moved.
    #[test]
    fn the_zero_field_gradient_is_the_production_gradient_bitwise() {
        let (_options, state) = gradient_fixture();
        let molecule = water_molecule();
        let calculator = calculator();
        let reference = calculator
            .calculate(&molecule, &state.electronic_state)
            .expect("production gradient");
        let density = ComplexMatrix::from_real(state.scf.density.clone());
        let weighted = ComplexMatrix::from_real(
            crate::hessian::energy_response::hessian_energy_weighted_density(
                &state.electronic_state,
            )
            .expect("energy-weighted density")
            .expect("a molecular state carries one"),
        );
        let result = magnetic_field_gradient(
            &calculator,
            &state,
            [0.0; 3],
            &gradient_config(),
            &density,
            &weighted,
        )
        .expect("finite-B gradient at zero field");

        let mut largest = 0.0_f64;
        for atom in 0..molecule.len() {
            for axis in 0..3 {
                largest = largest.max(reference.gradient[atom][axis].abs());
                for (name, leg) in [
                    ("exchange correction", &result.exchange_correction),
                    ("ACP correction", &result.acp_correction),
                    ("phase leg", &result.phase_leg),
                    ("ACP phase leg", &result.acp_phase_leg),
                    ("T^mag leg", &result.tmag_leg),
                ] {
                    assert_eq!(
                        leg[atom][axis].to_bits(),
                        0.0_f64.to_bits(),
                        "the {name} at atom {atom} axis {axis} is {:.3e}, not +0.0",
                        leg[atom][axis]
                    );
                }
                assert_eq!(
                    result.gradient[atom][axis].to_bits(),
                    reference.gradient[atom][axis].to_bits(),
                    "gradient at atom {atom} axis {axis}: {:.17e} vs {:.17e}",
                    result.gradient[atom][axis],
                    reference.gradient[atom][axis]
                );
            }
        }
        eprintln!("MEASURE zero-field gradient: max|production| = {largest:.4e} Eh/bohr");
        assert!(largest > 1.0e-4, "gradient max|.| = {largest:.3e}");
    }

    /// The probe field of the finite-difference gate: `B = (0.6, −0.4, 1.0)`
    /// a.u., `|B| = sqrt(1.52) = 1.2328828` a.u.
    ///
    /// In TESLA, in the Gaussian atomic units this track uses
    /// (`μ_B = 1/2c = α/2`, [`crate::magnetic::BOHR_MAGNETON_AU`]):
    /// `1 a.u. = 2.350517570e5 / c = 1715.2555 T`
    /// ([`crate::magnetic::TESLA_PER_ATOMIC_UNIT`]), so this is
    /// **|B| = 2114.71 T** — asserted, not asserted-in-a-comment, by
    /// `the_probe_field_is_the_tesla_value_this_module_documents`. Checked
    /// against the convention independently: the
    /// SI-based Hartree unit of magnetic flux density is
    /// `ħ/(e a₀²) = 2.350517570e5 T`, and the Gaussian and SI conventions
    /// differ by exactly one factor of `c` because the orbital Zeeman coupling
    /// is `(1/2c) B·L` in the first and `(1/2) B·L` in the second — which is
    /// why a first cut at this constant that used the SI number directly was
    /// wrong by 137.
    ///
    /// It is DELIBERATELY large. Every finite-`B` leg of the gradient is
    /// `O(B²)` (the `T^mag` diamagnetic core is `B²`, and the paramagnetic one
    /// pairs with `P_eff′ ∝ sin θ ∝ B`), so at a laboratory field they would
    /// sit below the finite-difference floor and the comparison would be
    /// vacuous. The number reported by the non-vacuity assertion below says how
    /// far above the floor they actually are at this field.
    const PROBE_FIELD: [f64; 3] = [0.6, -0.4, 1.0];

    fn tight_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions {
            include_derivative_buffers: true,
            ..GeneratedScfOptions::default()
        };
        // The finite-difference floor is set by how well each energy is
        // converged: an SCF stopped at `1e-10` gives `1e-10/2h = 5e-9` of noise
        // at `h = 1e-2`, which is the same order as the legs being measured.
        options.scf.energy_tolerance = 1.0e-13;
        options.scf.density_tolerance = 1.0e-11;
        options.scf.residual_tolerance = 1.0e-11;
        options.scf.max_cycles = 500;
        options
    }

    fn tight_config() -> MagneticFieldOptions {
        let mut config = gradient_config();
        config.scf.energy_tolerance = 1.0e-13;
        config.scf.residual_tolerance = 1.0e-10;
        config.scf.max_cycles = 500;
        config
    }

    /// One atom moved, with the CHARGE AND THE MULTIPLICITY carried over.
    ///
    /// The multiplicity is not decoration: `Molecule::new` defaults it to 1, so
    /// a displaced doublet built that way converges a RESTRICTED state and the
    /// finite-difference ladder of an open-shell gate would silently difference
    /// closed-shell energies. `open_shell_point` asserts against exactly that,
    /// which is how this was caught.
    fn displaced(molecule: &Molecule, atom: usize, axis: usize, step: f64) -> Molecule {
        let mut atoms = molecule.atoms().to_vec();
        atoms[atom].position[axis] += step;
        Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
        .expect("displaced molecule")
    }

    /// One full finite-`B` evaluation: converge the state, converge the
    /// finite-`B` SCF, assemble the gradient. Returns the energy the gradient
    /// is the derivative of, and the gradient.
    fn finite_field_point(molecule: &Molecule) -> (f64, Vec<[f64; 3]>) {
        let calculator = calculator();
        let state = calculator
            .generate_scf_state(molecule, tight_options())
            .expect("SCF state");
        let config = tight_config();
        let scf =
            crate::magnetic::magnetic_field_scf(&state, &state.scc_options, PROBE_FIELD, &config)
                .expect("finite-B SCF");
        assert!(
            scf.converged,
            "the finite-B SCF did not converge (residual {:.3e}, |dE| {:.3e}); a gradient gate \
             cannot difference unconverged energies",
            scf.residual, scf.energy_delta
        );
        let weighted = scf
            .energy_weighted_density
            .as_ref()
            .expect("the restricted branch carries the energy-weighted density");
        let result = magnetic_field_gradient(
            &calculator,
            &state,
            PROBE_FIELD,
            &config,
            &scf.density,
            weighted,
        )
        .expect("finite-B gradient");
        (result.total_energy, result.gradient)
    }

    /// THE GRADIENT IS THE DERIVATIVE OF THE ENERGY THE SAME CODE COMPUTES.
    ///
    /// A Richardson-arbitrated central difference of `MagneticGradient::
    /// total_energy` — the finite-`B` total energy assembled by
    /// [`magnetic_field_gradient`] itself, at a geometry re-converged from
    /// scratch at every displacement (a fresh q-vSZP state AND a fresh
    /// finite-`B` complex SCF, both tightened). design §15(b): the ratio of
    /// successive step-halved differences must land in `[3.5, 4.5]` or the
    /// comparison is REJECTED rather than passed loosely.
    ///
    /// It also carries the NON-VACUITY statement, in the same run because it
    /// needs the same numbers: the finite-`B` gradient is compared to the
    /// ZERO-FIELD one, and the assertion is that they differ by far more than
    /// the finite-difference agreement above. What would still pass if the
    /// magnetic terms were dropped is stated next to that assertion.
    #[test]
    fn the_finite_field_gradient_reproduces_the_central_difference_of_its_own_energy() {
        let molecule = water_molecule();
        let nat = molecule.len();
        let (_energy, analytic) = finite_field_point(&molecule);

        // The zero-field gradient of the SAME geometry, for the non-vacuity
        // comparison.
        let calculator = calculator();
        let zero_state = calculator
            .generate_scf_state(&molecule, tight_options())
            .expect("zero-field state");
        let zero_field = calculator
            .calculate(&molecule, &zero_state.electronic_state)
            .expect("zero-field gradient")
            .gradient;

        let mut worst_error = 0.0_f64;
        let mut worst_ratio = (f64::INFINITY, f64::NEG_INFINITY);
        let mut worst_fine_ratio = (f64::INFINITY, f64::NEG_INFINITY);
        let mut largest = 0.0_f64;
        let mut magnetic_shift = 0.0_f64;
        let mut arbitrated = 0usize;
        for atom in 0..nat {
            for axis in 0..3 {
                let central = |step: f64| {
                    let plus = finite_field_point(&displaced(&molecule, atom, axis, step)).0;
                    let minus = finite_field_point(&displaced(&molecule, atom, axis, -step)).0;
                    (plus - minus) / (2.0 * step)
                };
                // A FOUR-step ladder, because the two jobs need different ends
                // of it. The Richardson RATIO has to be read where the
                // truncation term dominates the noise: at the `(2e-2, 1e-2,
                // 5e-3)` ladder a first attempt used, two of the nine
                // components had `D(h/2) − D(h/4)` at 6.4e-12, the same order
                // as the differencing floor, and their ratios came out at 4.72
                // — arbitrating noise. The VALUE, on the other hand, has to be
                // read where `O(h⁴)` is smallest: extrapolating the coarse pair
                // left a 4.2e-8 residual on the largest component (its ratio,
                // 4.16, is that `h⁴` term showing up). So the ratio is taken on
                // the three COARSE steps and the extrapolation on the two FINE
                // ones.
                let (h1, h2, h4, h8) = (8.0e-2_f64, 4.0e-2_f64, 2.0e-2_f64, 1.0e-2_f64);
                let (d1, d2, d4, d8) = (central(h1), central(h2), central(h4), central(h8));
                let reference = analytic[atom][axis];
                let ratio = (d1 - d2) / (d2 - d4);
                let fine_ratio = (d2 - d4) / (d4 - d8);
                let extrapolated = d8 + (d8 - d4) / 3.0;
                eprintln!(
                    "FDGRAD atom {atom} axis {axis}: D1={d1:.10e} D2={d2:.10e} D4={d4:.10e} \
                     D8={d8:.10e} ratio={ratio:.4} fine_ratio={fine_ratio:.4} \
                     rich={extrapolated:.10e} analytic={reference:.10e} zero_field={:.10e}",
                    zero_field[atom][axis]
                );
                assert!(
                    (3.5..=4.5).contains(&ratio),
                    "Richardson ratio {ratio:.4} outside [3.5, 4.5] at atom {atom} axis {axis}: \
                     the central difference is not in its O(h^2) regime, so the comparison is \
                     REJECTED (D(h)={d1:.12e}, D(h/2)={d2:.12e}, D(h/4)={d4:.12e})"
                );
                worst_ratio = (worst_ratio.0.min(ratio), worst_ratio.1.max(ratio));
                worst_fine_ratio = (
                    worst_fine_ratio.0.min(fine_ratio),
                    worst_fine_ratio.1.max(fine_ratio),
                );
                arbitrated += 1;
                worst_error = worst_error.max((extrapolated - reference).abs());
                largest = largest.max(reference.abs());
                magnetic_shift = magnetic_shift.max((reference - zero_field[atom][axis]).abs());
            }
        }
        eprintln!(
            "MEASURE finite-B gradient: max|analytic| = {largest:.4e} Eh/bohr, \
             max|FD_richardson - analytic| = {worst_error:.4e}, coarse ratio range \
             [{:.4}, {:.4}], fine ratio range [{:.4}, {:.4}], {arbitrated} components \
             arbitrated, max|G(B) - G(0)| = {magnetic_shift:.4e}",
            worst_ratio.0, worst_ratio.1, worst_fine_ratio.0, worst_fine_ratio.1
        );
        assert_eq!(arbitrated, 3 * nat);
        // The FINE pair the extrapolation is built on must itself be in the
        // `O(h²)` regime, or the extrapolated value is not arbitrated either.
        // MEASURED: [3.7941, 4.0416].
        assert!(
            (3.5..=4.5).contains(&worst_fine_ratio.0) && (3.5..=4.5).contains(&worst_fine_ratio.1),
            "the FINE step pair is outside the O(h^2) regime (ratio range [{:.4}, {:.4}]), so the \
             extrapolation it feeds is not arbitrated and the comparison is REJECTED",
            worst_fine_ratio.0,
            worst_fine_ratio.1
        );
        // MEASURED on this fixture at B = (0.6, -0.4, 1.0) a.u. = 2114.71 T:
        // max|FD_richardson - analytic| = 2.6008e-9 Eh/bohr against a gradient
        // of 6.6543e-2, i.e. 3.9e-8 RELATIVE. The 1e-8 floor is four times the
        // measured value.
        assert!(
            worst_error < 1.0e-8,
            "finite-B gradient mismatch {worst_error:.3e} Eh/bohr against the Richardson \
             extrapolation of its own energy"
        );
        // NON-VACUITY, stated as the thing that WOULD still pass.
        //
        // Dropping every magnetic term returns the ZERO-FIELD gradient. That
        // gradient still reduces to production at `B = 0` (trivially), still
        // satisfies the translational sum rule exactly, still passes N1
        // rigid-translation covariance, and is still right to
        // max|G(B) - G(0)| = 1.1881e-5 Eh/bohr — 1.8e-4 RELATIVE, which reads
        // as a converged force on any tolerance a geometry optimiser uses. This
        // comparison is the only gate in the file that separates the two, and
        // it separates them by 1.1881e-5 / 2.6008e-9 = 4568.
        //
        // Three components make it sharper still: atom 0 axis 0, atom 0 axis 1
        // and atom 1 axis 1 have a zero-field gradient of 7.4e-17, -3.6e-16 and
        // 1.4e-17 (symmetry zeros) against finite-`B` values of -9.03e-6,
        // -1.31e-6 and -1.20e-6. On those three the magnetic terms are the
        // WHOLE gradient, so dropping them is not a small error but a total
        // one.
        assert!(
            magnetic_shift > 100.0 * worst_error,
            "the finite-B gradient differs from the zero-field one by {magnetic_shift:.3e} \
             Eh/bohr while agreeing with its own finite difference to {worst_error:.3e}; the \
             margin is too small for the comparison to be evidence that the magnetic terms are \
             carried"
        );
    }

    /// N1 RIGID-TRANSLATION COVARIANCE of the finite-`B` gradient, and the
    /// TRANSLATIONAL SUM RULE — both MEASURED.
    ///
    /// The finite-`B` energy is invariant under a rigid translation even though
    /// the London phase is not: translating by `d` acts on every phased block
    /// as the gauge `D = diag(e^{iφ_μ})`, `φ_μ = (1/2c) B·(R_μ × d)`, and every
    /// term carries `D … D†` (`magnetic::field`'s N1 gate). Two consequences the
    /// gradient must satisfy, and neither is automatic once `∂θ/∂R` is in the
    /// assembly:
    ///
    ///  * `G(R + d) = G(R)` atom by atom — a wrong `∂θ/∂R` breaks this because
    ///    `θ` itself changes under the translation while the energy does not;
    ///  * `Σ_κ dE/dR_κ = 0`, the infinitesimal version.
    ///
    /// The `T^mag` INTEGRAL leg is asserted to satisfy the sum rule ON ITS OWN,
    /// which the total cannot show: its cores are referred to the pair midpoint
    /// and are therefore translation-invariant by themselves, so a `½ ∂/∂O`
    /// half that were mis-weighted (or applied to only one of the two centres)
    /// would leave a residual here even though the total still closed.
    #[test]
    fn the_finite_field_gradient_is_translation_covariant_and_sums_to_zero() {
        let molecule = water_molecule();
        let nat = molecule.len();
        let calculator = calculator();
        let displacement = [0.7_f64, -1.1, 0.4];

        let evaluate = |molecule: &Molecule| -> MagneticGradient {
            let state = calculator
                .generate_scf_state(molecule, tight_options())
                .expect("SCF state");
            let config = tight_config();
            let scf = crate::magnetic::magnetic_field_scf(
                &state,
                &state.scc_options,
                PROBE_FIELD,
                &config,
            )
            .expect("finite-B SCF");
            assert!(scf.converged, "residual {:.3e}", scf.residual);
            magnetic_field_gradient(
                &calculator,
                &state,
                PROBE_FIELD,
                &config,
                &scf.density,
                scf.energy_weighted_density
                    .as_ref()
                    .expect("restricted branch"),
            )
            .expect("finite-B gradient")
        };

        let here = evaluate(&molecule);
        let moved = {
            let mut atoms = molecule.atoms().to_vec();
            for atom in atoms.iter_mut() {
                for axis in 0..3 {
                    atom.position[axis] += displacement[axis];
                }
            }
            evaluate(&Molecule::new(atoms, molecule.total_charge()).expect("translated"))
        };

        let mut covariance_defect = 0.0_f64;
        let mut largest = 0.0_f64;
        let mut sum = [0.0_f64; 3];
        let mut tmag_sum = [0.0_f64; 3];
        let mut tmag_largest = 0.0_f64;
        for atom in 0..nat {
            for axis in 0..3 {
                covariance_defect = covariance_defect
                    .max((here.gradient[atom][axis] - moved.gradient[atom][axis]).abs());
                largest = largest.max(here.gradient[atom][axis].abs());
                sum[axis] += here.gradient[atom][axis];
                tmag_sum[axis] += here.tmag_leg[atom][axis];
                tmag_largest = tmag_largest.max(here.tmag_leg[atom][axis].abs());
            }
        }
        let sum_norm = sum.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let tmag_sum_norm = tmag_sum
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        eprintln!(
            "MEASURE N1 gradient covariance: max|G(R+d) - G(R)| = {covariance_defect:.4e} \
             against max|G| = {largest:.4e} Eh/bohr; translational sum |Sum_k G_k| = \
             {sum_norm:.4e}; T^mag leg max|.| = {tmag_largest:.4e} with |Sum_k| = \
             {tmag_sum_norm:.4e}"
        );
        // MEASURED on water at `B = (0.6, −0.4, 1.0)` a.u. = 2114.71 T:
        // max|G(R+d) − G(R)| = 2.4290e-11 Eh/bohr under `d = (0.7, −1.1, 0.4)`
        // bohr (3.7e-10 of the gradient), |Σ_κ G_κ| = 1.8763e-12, and the
        // `T^mag` leg's own sum 5.0822e-21 against a leg of 8.8816e-6 — that
        // last one is at the round-off floor, which is what a translation-
        // invariant core referred to a correctly-chain-ruled midpoint gives.
        assert!(
            covariance_defect < 1.0e-9,
            "the finite-B gradient moved by {covariance_defect:.3e} Eh/bohr under a rigid \
             translation of {displacement:?} bohr"
        );
        assert!(
            sum_norm < 1.0e-9,
            "the finite-B gradient does not sum to zero: |Sum_k G_k| = {sum_norm:.3e} Eh/bohr"
        );
        assert!(
            tmag_sum_norm < 1.0e-12,
            "the T^mag integral leg does not sum to zero on its own: {tmag_sum_norm:.3e} \
             Eh/bohr against a leg of {tmag_largest:.3e}; its pair-midpoint chain rule is \
             unbalanced"
        );
        // NON-VACUITY: the gradient is not zero, and neither is the T^mag leg.
        assert!(largest > 1.0e-4 && tmag_largest > 1.0e-8);

        // EVERY finite-`B` leg is reported and required to be non-negligible.
        // The finite-difference gate agrees to 2.6008e-9 Eh/bohr, so it only
        // constrains a leg that is ABOVE that: a leg an order or two under it
        // could be wrong and the gate would still pass. Printing all five and
        // requiring each to clear `1e-8` is what says the gate is testing them.
        let leg_max = |leg: &[[f64; 3]]| {
            leg.iter().fold(0.0_f64, |acc, row| {
                acc.max(row[0].abs()).max(row[1].abs()).max(row[2].abs())
            })
        };
        let legs = [
            ("exchange correction", leg_max(&here.exchange_correction)),
            ("ACP correction", leg_max(&here.acp_correction)),
            ("pair-phase leg", leg_max(&here.phase_leg)),
            ("ACP phase leg", leg_max(&here.acp_phase_leg)),
            ("T^mag leg", leg_max(&here.tmag_leg)),
        ];
        for (name, size) in legs {
            eprintln!("MEASURE leg {name}: max|.| = {size:.4e} Eh/bohr");
        }
        for (name, size) in legs {
            assert!(
                size > 1.0e-8,
                "the {name} is {size:.3e} Eh/bohr, at or under the 2.6e-9 finite-difference \
                 agreement — the FD gate does not constrain it and it is untested"
            );
        }
    }

    /// THE REFUSAL IS GONE: the ordinary calculator entry point returns
    /// `dE(B)/dR`, and the energy it reports alongside is the one that gradient
    /// differentiates.
    ///
    /// `GxtbCalculator::calculate_with_generated_state` used to refuse a
    /// finite-`B` request by name, because the finite-`B` SCF is attached
    /// ALONGSIDE the zero-field state and the path would otherwise have handed
    /// back `dE(0)/dR`. This gate asserts the three things that had to become
    /// true for that refusal to be deletable: the gradient is the finite-`B`
    /// one (it differs from the zero-field gradient by far more than any
    /// tolerance), `energy.total()` is `E(B)` (equal to the assembly's own
    /// reported functional to the last bits), and the state still carries the
    /// converged finite-`B` SCF with its convergence flags (design §2.2).
    #[test]
    fn the_calculator_entry_point_returns_the_finite_field_gradient_and_energy() {
        let molecule = water_molecule();
        let calculator = calculator();
        let mut options = tight_options();
        options.magnetic_field = Some(crate::magnetic::MagneticFieldRequest {
            field: PROBE_FIELD,
            options: tight_config(),
        });
        let (result, state) = calculator
            .calculate_with_generated_state(&molecule, options)
            .expect("the finite-B path returns a result rather than refusing");

        let magnetic = state
            .magnetic_field
            .as_ref()
            .expect("the state carries the finite-B SCF");
        assert!(
            magnetic.converged,
            "residual {:.3e}, |dE| {:.3e}",
            magnetic.residual, magnetic.energy_delta
        );
        assert!(
            !magnetic.warnings.is_empty(),
            "the finite-B model declaration must reach the caller (design §2.2)"
        );

        // The energy the gradient differentiates, recomputed through the
        // library entry point, must be the energy the calculator reported.
        let direct = magnetic_field_gradient(
            &calculator,
            &state,
            PROBE_FIELD,
            &tight_config(),
            &magnetic.density,
            magnetic
                .energy_weighted_density
                .as_ref()
                .expect("restricted branch"),
        )
        .expect("direct assembly");
        assert!(
            (result.energy.total() - direct.total_energy).abs() < 1.0e-12,
            "the reported energy {:.12e} is not the one the gradient differentiates ({:.12e})",
            result.energy.total(),
            direct.total_energy
        );

        let zero = calculator
            .calculate_with_generated_scf(&molecule, tight_options())
            .expect("zero-field run");
        let mut shift = 0.0_f64;
        for atom in 0..molecule.len() {
            for axis in 0..3 {
                assert_eq!(
                    result.gradient[atom][axis].to_bits(),
                    direct.gradient[atom][axis].to_bits(),
                    "the routed gradient is not the assembly's at atom {atom} axis {axis}"
                );
                shift = shift.max((result.gradient[atom][axis] - zero.gradient[atom][axis]).abs());
            }
        }
        let energy_shift = result.energy.total() - zero.energy.total();
        eprintln!(
            "MEASURE calculator entry: max|G(B) - G(0)| = {shift:.4e} Eh/bohr, \
             E(B) - E(0) = {energy_shift:.4e} Eh"
        );
        // NON-VACUITY: the routed answer is not the field-free one. MEASURED
        // below; the floors are two orders under what the field actually does.
        assert!(
            shift > 1.0e-7,
            "the routed gradient differs from the zero-field one by only {shift:.3e} Eh/bohr"
        );
        assert!(
            energy_shift.abs() > 1.0e-6,
            "the routed energy differs from the zero-field one by only {energy_shift:.3e} Eh"
        );
    }

    /// The probe field's strength in TESLA is the number this module's docs
    /// quote — asserted rather than asserted-in-a-comment.
    ///
    /// The unit conversion is the one place in this track where an error is
    /// invisible to every physics gate: `χ`, the gradient, the sum rule and the
    /// covariance are all computed in atomic units and would be unchanged by a
    /// wrong Tesla constant. Theory §14 records that this crate's FIRST cut at
    /// it used the SI-based Hartree unit `ħ/(e a₀²) = 2.350517570e5 T`
    /// directly, which is wrong by exactly one factor of `c = 137.036`: the
    /// orbital Zeeman coupling is `(1/2c) B·L` in the Gaussian units this whole
    /// track writes (`μ_B = α/2`) and `(1/2) B·L` in the SI-based ones, so a
    /// numerical field of 1 in these units is a PHYSICAL field of `1/c` SI a.u.
    #[test]
    fn the_probe_field_is_the_tesla_value_this_module_documents() {
        let magnitude = (PROBE_FIELD[0] * PROBE_FIELD[0]
            + PROBE_FIELD[1] * PROBE_FIELD[1]
            + PROBE_FIELD[2] * PROBE_FIELD[2])
            .sqrt();
        let tesla = magnitude * crate::magnetic::TESLA_PER_ATOMIC_UNIT;
        eprintln!(
            "MEASURE probe field: |B| = {magnitude:.7} a.u. = {tesla:.2} T \
             (1 a.u. = {:.4} T)",
            crate::magnetic::TESLA_PER_ATOMIC_UNIT
        );
        assert!(
            (crate::magnetic::TESLA_PER_ATOMIC_UNIT - 1715.2555).abs() < 1.0e-3,
            "1 a.u. of magnetic field is {:.6} T, not the 1715.2555 T this track's Gaussian \
             convention gives; a factor of c = 137.036 here is the classic failure",
            crate::magnetic::TESLA_PER_ATOMIC_UNIT
        );
        assert!(
            (magnitude - 1.2328828).abs() < 1.0e-6,
            "|B| = {magnitude:.7} a.u., not the sqrt(1.52) the docs quote"
        );
        assert!(
            (tesla - 2114.71).abs() < 0.01,
            "the probe field is {tesla:.2} T, not the 2114.71 T the docs quote"
        );
    }

    /// Both interactions must affect the same converged state and force.
    #[test]
    fn simultaneous_electric_and_magnetic_fields_have_consistent_forces() {
        let molecule = water_molecule();
        let calc = calculator();
        let mut options = GeneratedScfOptions {
            include_derivative_buffers: true,
            ..GeneratedScfOptions::default()
        };
        options.magnetic_field = Some(crate::magnetic::MagneticFieldRequest::new([
            0.13, -0.07, 0.2,
        ]));
        options.electric_field = Some([0.001, -0.0004, 0.0007]);
        let (result, _) = calc
            .calculate_with_generated_state(&molecule, options.clone())
            .unwrap();
        assert!(result.energy.external_field.abs() > 1e-7);
        assert!(result.energy.magnetic_orbital.abs() > 1e-8);
        let mut electric_only = options.clone();
        electric_only.magnetic_field = None;
        let electric_energy = calc
            .calculate_with_generated_scf(&molecule, electric_only)
            .unwrap()
            .energy
            .total();
        let mut magnetic_only = options.clone();
        magnetic_only.electric_field = None;
        let magnetic_energy = calc
            .calculate_with_generated_scf(&molecule, magnetic_only)
            .unwrap()
            .energy
            .total();
        assert!((result.energy.total() - electric_energy).abs() > 1e-8);
        assert!((result.energy.total() - magnetic_energy).abs() > 1e-7);
        for (atom, axis) in [(0, 0), (1, 1), (2, 2)] {
            let derivative = |step: f64| {
                let energy = |delta: f64| {
                    let mut atoms = molecule.atoms().to_vec();
                    atoms[atom].position[axis] += delta;
                    let shifted = Molecule::new(atoms, molecule.total_charge()).unwrap();
                    calc.calculate_with_generated_scf(&shifted, options.clone())
                        .unwrap()
                        .energy
                        .total()
                };
                (energy(step) - energy(-step)) / (2.0 * step)
            };
            let d1 = derivative(0.002);
            let d2 = derivative(0.001);
            let reference = (4.0 * d2 - d1) / 3.0;
            let error = (result.gradient[atom][axis] - reference).abs();
            eprintln!(
                "E+B force ({atom},{axis}): analytic={}, oracle={reference}, error={error:e}",
                result.gradient[atom][axis]
            );
            assert!(error < 2e-7);
        }
    }

    // ---------------------------------------------------------------------
    // The OPEN-SHELL (collinear UHF) finite-`B` gradient.
    // ---------------------------------------------------------------------

    /// A slightly distorted planar CH3 radical (bohr, doublet) — the
    /// open-shell fixture.
    ///
    /// # Why this one and not a diatomic or a symmetric radical
    ///
    /// The gates below measure the spin-Zeeman block, whose adjoint is the
    /// SPIN density `P^α − P^β` contracted with `∂S/∂R`. On a symmetry-degenerate
    /// fixture that contraction can vanish component by component without the
    /// gate failing, which is how a vacuous gate ships. This crate has two
    /// recorded instances: a hot OH radical was rejected as a Hessian fixture
    /// because on a diatomic even the numerical engine came out symmetric to
    /// 5.0e-14, and ideal NaCl hid a Born-charge defect because every atom sat
    /// on an inversion centre.
    ///
    /// This geometry is the one `hessian::cpscf_uhf`, `hessian::relaxed_total`,
    /// `response::polarizability` and `conceptual::spin` already use for the
    /// same reason: planar CH3 pushed OFF its stationary point and off every
    /// symmetry element, so the two spin channels differ in every block and no
    /// component of any leg is zero by symmetry. The measured leg sizes are
    /// printed by every gate below.
    fn ch3_radical() -> Molecule {
        let atom = |atomic_number: u8, position: [f64; 3]| crate::molecule::Atom {
            atomic_number,
            position,
        };
        Molecule::with_charge_and_multiplicity(
            vec![
                atom(6, [0.02, -0.01, 0.06]),
                atom(1, [2.05, 0.11, -0.04]),
                atom(1, [-1.00, 1.76, 0.02]),
                atom(1, [-1.06, -1.73, -0.01]),
            ],
            0,
            2,
        )
        .expect("CH3 radical")
    }

    /// One full OPEN-SHELL finite-`B` evaluation: converge the q-vSZP state,
    /// converge the complex UHF SCF, assemble the gradient. Returns the whole
    /// [`MagneticGradient`], so a caller can read the energy the gradient
    /// differentiates AND every leg from the same evaluation.
    fn open_shell_point(molecule: &Molecule, config: &MagneticFieldOptions) -> MagneticGradient {
        let calculator = calculator();
        let state = calculator
            .generate_scf_state(molecule, tight_options())
            .expect("open-shell SCF state");
        assert!(
            state.unrestricted_scf.is_some(),
            "the fixture must converge an UNRESTRICTED state, or these gates test the restricted \
             path under an open-shell name"
        );
        let scf =
            crate::magnetic::magnetic_field_scf(&state, &state.scc_options, PROBE_FIELD, config)
                .expect("finite-B UHF SCF");
        assert!(
            scf.converged,
            "the finite-B UHF SCF did not converge (residual {:.3e}, |dE| {:.3e}); a gradient \
             gate cannot difference unconverged energies",
            scf.residual, scf.energy_delta
        );
        let spin = scf
            .spin
            .as_ref()
            .expect("the open-shell branch reports its two channels");
        magnetic_field_unrestricted_gradient(
            &calculator,
            &state,
            PROBE_FIELD,
            config,
            &spin.alpha_density,
            &spin.beta_density,
            &spin.alpha_energy_weighted_density,
            &spin.beta_energy_weighted_density,
        )
        .expect("open-shell finite-B gradient")
    }

    fn leg_max(leg: &[[f64; 3]]) -> f64 {
        leg.iter().fold(0.0_f64, |acc, row| {
            acc.max(row[0].abs()).max(row[1].abs()).max(row[2].abs())
        })
    }

    /// THE BINDING OPEN-SHELL GATE: at `B = 0` the open-shell finite-`B`
    /// gradient is PRODUCTION'S UHF gradient, entry by entry, BITWISE.
    ///
    /// The open-shell sibling of
    /// [`the_zero_field_gradient_is_the_production_gradient_bitwise`], and it
    /// tests what the closed-shell limit cannot: with `P^α = P^β` the
    /// spin-polarization term, the channel asymmetry of the
    /// `2(A^α + A^β)` exchange combination and the two DIFFERENT real-slot
    /// Focks are all degenerate, so a factor or a sign wrong on any of them
    /// survives that comparison. Here the two channels genuinely differ.
    ///
    /// Evaluated at the seam the whole finite-`B` layer is gated at — the
    /// PRODUCTION converged channel densities, promoted to complex — because
    /// the finite-`B` UHF SCF at `B = 0` reaches the same fixed point through a
    /// different iteration and would land a few ULP away. What is asserted is
    /// the HAMILTONIAN's gradient at a given pair of densities.
    ///
    /// The energy-weighted densities are passed as `(W^α + W^β, 0)`: the
    /// assembly consumes only their SUM (the Pulay leg contracts one `W`), so
    /// the split is immaterial to what is being asserted, and taking the sum
    /// from production's own `hessian_energy_weighted_density` is what makes
    /// this a comparison against production rather than against a second
    /// construction of the same thing.
    #[test]
    fn the_zero_field_open_shell_gradient_is_the_production_gradient_bitwise() {
        use crate::magnetic::scf_complex::ComplexMatrix;

        let molecule = ch3_radical();
        let calculator = calculator();
        let state = calculator
            .generate_scf_state(&molecule, tight_options())
            .expect("open-shell SCF state");
        let unrestricted = state
            .unrestricted_scf
            .as_ref()
            .expect("the fixture converges an UNRESTRICTED state");
        let reference = calculator
            .calculate(&molecule, &state.electronic_state)
            .expect("production UHF gradient");
        assert!(
            state.electronic_state.spin_coupling.is_some(),
            "the fixture must carry a spin-polarization coupling, or this gate passes by having \
             no spin term to reduce"
        );

        let alpha = ComplexMatrix::from_real(unrestricted.alpha_density.clone());
        let beta = ComplexMatrix::from_real(unrestricted.beta_density.clone());
        let weighted = ComplexMatrix::from_real(
            crate::hessian::energy_response::hessian_energy_weighted_density(
                &state.electronic_state,
            )
            .expect("energy-weighted density")
            .expect("an unrestricted molecular state carries W^alpha + W^beta"),
        );
        let zero = ComplexMatrix::zeros(weighted.nrows(), weighted.ncols());
        let result = magnetic_field_unrestricted_gradient(
            &calculator,
            &state,
            [0.0; 3],
            &gradient_config(),
            &alpha,
            &beta,
            &weighted,
            &zero,
        )
        .expect("open-shell finite-B gradient at zero field");

        let mut largest = 0.0_f64;
        let mut magnetization = 0.0_f64;
        for atom in 0..molecule.len() {
            for axis in 0..3 {
                largest = largest.max(reference.gradient[atom][axis].abs());
                for (name, leg) in [
                    ("exchange correction", &result.exchange_correction),
                    ("ACP correction", &result.acp_correction),
                    ("phase leg", &result.phase_leg),
                    ("ACP phase leg", &result.acp_phase_leg),
                    ("T^mag leg", &result.tmag_leg),
                    ("spin-Zeeman integral leg", &result.zeeman_integral_leg),
                    ("spin-Zeeman phase leg", &result.zeeman_phase_leg),
                    ("spin-Zeeman Pulay leg", &result.zeeman_pulay_leg),
                ] {
                    assert_eq!(
                        leg[atom][axis].to_bits(),
                        0.0_f64.to_bits(),
                        "the {name} at atom {atom} axis {axis} is {:.3e}, not +0.0",
                        leg[atom][axis]
                    );
                }
                assert_eq!(
                    result.gradient[atom][axis].to_bits(),
                    reference.gradient[atom][axis].to_bits(),
                    "gradient at atom {atom} axis {axis}: {:.17e} vs {:.17e}",
                    result.gradient[atom][axis],
                    reference.gradient[atom][axis]
                );
            }
        }
        for value in state
            .electronic_state
            .spin_moments
            .as_deref()
            .expect("an open-shell state carries shell magnetizations")
        {
            magnetization = magnetization.max(value.abs());
        }
        eprintln!(
            "MEASURE zero-field open-shell gradient: max|production| = {largest:.4e} Eh/bohr, \
             max|shell magnetization| = {magnetization:.4e}, spin energy = {:?}",
            result.spin_energy
        );
        // NON-VACUITY, twice: the gradient is not zero, and the two channels
        // are not the same density — otherwise every open-shell-only leg would
        // reduce for the wrong reason.
        assert!(largest > 1.0e-4, "gradient max|.| = {largest:.3e}");
        assert!(
            magnetization > 1.0e-2,
            "the shell magnetization is {magnetization:.3e}; the two channels are effectively \
             equal and this gate cannot see the spin-resolved legs"
        );
        assert_eq!(
            result.zeeman_energy, 0.0,
            "at B = 0 the spin-Zeeman shift is exactly zero"
        );
    }

    /// THE OPEN-SHELL GRADIENT IS THE DERIVATIVE OF THE ENERGY THE SAME CODE
    /// COMPUTES — Richardson-arbitrated, on the CH3 radical.
    ///
    /// The open-shell sibling of
    /// [`the_finite_field_gradient_reproduces_the_central_difference_of_its_own_energy`],
    /// with the same four-step ladder and the same arbitration: the ratio of
    /// successive step-halved differences must land in `[3.5, 4.5]` (the design notes
    /// §15(b)) or the comparison is REJECTED, read on the three COARSE steps
    /// where the truncation term dominates the differencing floor, while the
    /// extrapolated VALUE is taken on the two FINE ones where `O(h⁴)` is
    /// smallest.
    ///
    /// It also carries the SPIN-ZEEMAN non-vacuity statement, because it needs
    /// the same numbers: the block's explicit legs are printed next to the
    /// agreement they are constrained by. See
    /// [`the_spin_zeeman_block_cancels_between_its_explicit_and_pulay_legs`]
    /// for what would still pass without them.
    ///
    /// MEASURED: `max|FD_richardson − analytic| = 4.0809e-9 Eh/bohr` on a
    /// `1.1904e-2` gradient, coarse ratios `[3.9586, 4.0527]`, fine ratios
    /// `[3.9897, 4.0132]`, 12 of 12 components arbitrated,
    /// `max|G(B) − G(0)| = 1.4238e-5` (3489× the agreement) and a spin-Zeeman
    /// explicit leg of `9.6333e-5` (23606× the agreement).
    #[test]
    fn the_open_shell_finite_field_gradient_reproduces_its_own_finite_difference() {
        let molecule = ch3_radical();
        let nat = molecule.len();
        let config = tight_config();
        let base = open_shell_point(&molecule, &config);
        let analytic = base.gradient.clone();

        // The ZERO-FIELD open-shell gradient of the same geometry, for the
        // non-vacuity comparison.
        let calculator = calculator();
        let zero_field = calculator
            .calculate_with_generated_scf(&molecule, tight_options())
            .expect("zero-field open-shell run")
            .gradient;

        let mut worst_error = 0.0_f64;
        let mut worst_ratio = (f64::INFINITY, f64::NEG_INFINITY);
        let mut worst_fine_ratio = (f64::INFINITY, f64::NEG_INFINITY);
        let mut largest = 0.0_f64;
        let mut magnetic_shift = 0.0_f64;
        let mut arbitrated = 0usize;
        for atom in 0..nat {
            for axis in 0..3 {
                let central = |step: f64| {
                    let plus = open_shell_point(&displaced(&molecule, atom, axis, step), &config)
                        .total_energy;
                    let minus = open_shell_point(&displaced(&molecule, atom, axis, -step), &config)
                        .total_energy;
                    (plus - minus) / (2.0 * step)
                };
                let (h1, h2, h4, h8) = (8.0e-2_f64, 4.0e-2_f64, 2.0e-2_f64, 1.0e-2_f64);
                let (d1, d2, d4, d8) = (central(h1), central(h2), central(h4), central(h8));
                let reference = analytic[atom][axis];
                let ratio = (d1 - d2) / (d2 - d4);
                let fine_ratio = (d2 - d4) / (d4 - d8);
                let extrapolated = d8 + (d8 - d4) / 3.0;
                eprintln!(
                    "UFDGRAD atom {atom} axis {axis}: D1={d1:.10e} D2={d2:.10e} D4={d4:.10e} \
                     D8={d8:.10e} ratio={ratio:.4} fine_ratio={fine_ratio:.4} \
                     rich={extrapolated:.10e} analytic={reference:.10e} zero_field={:.10e}",
                    zero_field[atom][axis]
                );
                assert!(
                    (3.5..=4.5).contains(&ratio),
                    "Richardson ratio {ratio:.4} outside [3.5, 4.5] at atom {atom} axis {axis}: \
                     the central difference is not in its O(h^2) regime, so the comparison is \
                     REJECTED (D(h)={d1:.12e}, D(h/2)={d2:.12e}, D(h/4)={d4:.12e})"
                );
                worst_ratio = (worst_ratio.0.min(ratio), worst_ratio.1.max(ratio));
                worst_fine_ratio = (
                    worst_fine_ratio.0.min(fine_ratio),
                    worst_fine_ratio.1.max(fine_ratio),
                );
                arbitrated += 1;
                worst_error = worst_error.max((extrapolated - reference).abs());
                largest = largest.max(reference.abs());
                magnetic_shift = magnetic_shift.max((reference - zero_field[atom][axis]).abs());
            }
        }

        let zeeman_integral = leg_max(&base.zeeman_integral_leg);
        let zeeman_pulay = leg_max(&base.zeeman_pulay_leg);
        eprintln!(
            "MEASURE open-shell finite-B gradient: max|analytic| = {largest:.4e} Eh/bohr, \
             max|FD_richardson - analytic| = {worst_error:.4e}, coarse ratio range \
             [{:.4}, {:.4}], fine ratio range [{:.4}, {:.4}], {arbitrated} components \
             arbitrated, max|G(B) - G(0)| = {magnetic_shift:.4e}, spin-Zeeman legs \
             integral {zeeman_integral:.4e} / Pulay {zeeman_pulay:.4e}",
            worst_ratio.0, worst_ratio.1, worst_fine_ratio.0, worst_fine_ratio.1
        );
        assert_eq!(arbitrated, 3 * nat);
        assert!(
            (3.5..=4.5).contains(&worst_fine_ratio.0) && (3.5..=4.5).contains(&worst_fine_ratio.1),
            "the FINE step pair is outside the O(h^2) regime (ratio range [{:.4}, {:.4}]), so the \
             extrapolation it feeds is not arbitrated and the comparison is REJECTED",
            worst_fine_ratio.0,
            worst_fine_ratio.1
        );
        assert!(
            worst_error < OPEN_SHELL_FD_TOLERANCE,
            "open-shell finite-B gradient mismatch {worst_error:.3e} Eh/bohr against the \
             Richardson extrapolation of its own energy"
        );
        // NON-VACUITY (i): the magnetic terms are doing something.
        assert!(
            magnetic_shift > 100.0 * worst_error,
            "the open-shell finite-B gradient differs from the zero-field one by \
             {magnetic_shift:.3e} Eh/bohr while agreeing with its own finite difference to \
             {worst_error:.3e}; the margin is too small for the comparison to be evidence that \
             the magnetic terms are carried"
        );
        // NON-VACUITY (ii), THE SPIN-ZEEMAN ONE. The explicit integral leg is
        // what an implementation that kept only the Pulay half would be wrong
        // by, and the finite-difference agreement above is the resolution this
        // gate has. Requiring the leg to clear it by two orders is what makes
        // the FD comparison a test OF THAT LEG rather than a test that happens
        // to run with it present.
        assert!(
            zeeman_integral > 100.0 * worst_error,
            "the spin-Zeeman explicit integral leg is {zeeman_integral:.3e} Eh/bohr against a \
             finite-difference agreement of {worst_error:.3e}; the gate does not resolve it, so \
             an implementation that dropped it would pass and this fixture cannot test the \
             feature"
        );
    }

    /// The finite-difference bound of the open-shell gates, stated once so the
    /// two that use it cannot drift.
    ///
    /// MEASURED on the CH3 radical at `B = (0.6, −0.4, 1.0)` a.u.:
    /// `max|FD_richardson − analytic| = 4.0809e-9 Eh/bohr` against a gradient
    /// of `1.1904e-2` (3.4e-7 RELATIVE), with the coarse Richardson ratios in
    /// `[3.9586, 4.0527]` and the fine pair in `[3.9897, 4.0132]`. The bound is
    /// 2.5× that, the same `1e-8` the restricted gate uses, and the residual is
    /// TRUNCATION rather than disagreement — which is what the ratios establish
    /// and what the tightened SCF thresholds (`1e-13` energy, `1e-10`
    /// residual, so a differencing floor of `~5e-12` at `h = 1e-2`) leave room
    /// for.
    ///
    /// The second use is the NON-VACUITY floor of the leg census in
    /// [`the_open_shell_finite_field_gradient_is_translation_covariant_and_sums_to_zero`]:
    /// a leg at or under this size is not constrained by the comparison above,
    /// so it would be untested rather than verified.
    const OPEN_SHELL_FD_TOLERANCE: f64 = 1.0e-8;

    /// The SPIN-ZEEMAN block: its explicit legs and its Pulay leg CANCEL, and
    /// the gradient is therefore unchanged by switching the coupling off.
    ///
    /// # What this gate is for
    ///
    /// `h^σ = ±shift·S(B)` is a multiple of the phased metric, so
    /// `E_Z = shift·(N_α − N_β)` exactly — a constant in the geometry. The
    /// term therefore contributes NOTHING to `dE(B)/dR`, and an implementation
    /// that dropped it entirely would be right.
    ///
    /// What it cannot do is drop HALF of it. The PULAY half arrives whether or
    /// not anyone asks: the shift sits inside every `ε^σ`, hence inside
    /// `W = W^α + W^β`, hence inside `−Re tr(W dS(B)/dR)`. So an assembly that
    /// takes `W` from the solver (as this one does, as any variational
    /// gradient must) and omits the explicit `∂S/∂R` and `∂θ/∂R` legs is wrong
    /// by the full size of the Pulay half — while still reducing to production
    /// at `B = 0`, still summing to zero, and still passing N1.
    ///
    /// Two statements are asserted, and the second is the independent one:
    ///
    ///  1. the three legs sum to zero at the round-off floor (they are built
    ///     through different routines — the `∂S/∂R` contraction, the channel
    ///     real-slot Focks' `∂θ/∂R` rows, and `pulay_phase_adjoint` on a `W_Z`
    ///     round-tripped through `LondonPhase::apply_pair` — so a sign or a
    ///     factor that disagreed between them would show here);
    ///  2. the gradient with `include_spin_zeeman = true` equals the one with
    ///     it `false`. These are TWO SEPARATE SCF solves and two separate
    ///     assemblies, and dropping the explicit legs would make them differ by
    ///     exactly the Pulay half — so this is the falsifier, not a
    ///     rearrangement of the arithmetic above.
    ///
    /// MEASURED on the CH3 radical at `B = (0.6, −0.4, 1.0)` a.u.: explicit
    /// integral leg `9.6333e-5`, explicit phase leg `3.7402e-9`, Pulay leg
    /// `9.6330e-5` Eh/bohr; three-leg cancellation `1.3553e-20`;
    /// `max|G(on) − G(off)| = 2.3061e-13` while `E(on) − E(off)` is
    /// `−4.503607e-3 Eh`, exactly `shift·(N_α − N_β)`. The falsifier's margin
    /// is `9.6e-5 / 2.3e-13`, i.e. eight orders.
    #[test]
    fn the_spin_zeeman_block_cancels_between_its_explicit_and_pulay_legs() {
        let molecule = ch3_radical();
        let nat = molecule.len();
        let with = open_shell_point(&molecule, &tight_config());
        let without = {
            let mut config = tight_config();
            config.include_spin_zeeman = false;
            open_shell_point(&molecule, &config)
        };

        let mut cancellation = 0.0_f64;
        let mut on_off = 0.0_f64;
        let mut phase_row_defect = 0.0_f64;
        for atom in 0..nat {
            for axis in 0..3 {
                cancellation = cancellation.max(
                    (with.zeeman_integral_leg[atom][axis]
                        + with.zeeman_phase_leg[atom][axis]
                        + with.zeeman_pulay_leg[atom][axis])
                        .abs(),
                );
                on_off =
                    on_off.max((with.gradient[atom][axis] - without.gradient[atom][axis]).abs());
                // `phase_leg` is NET Zeeman-free, and that is a measurement,
                // not an assumption: it carries BOTH phase halves — the
                // `±shift·S` rows of the two channel real-slot Focks
                // (`phase_adjoint`) and the Zeeman part of `W` through
                // `pulay_phase_adjoint` — and they cancel INSIDE it. So
                // switching the coupling off must not move it. MEASURED at
                // 3.7402e-9, i.e. the full size of one half, when this was
                // first written the other way round: the difference is zero,
                // not the leg.
                //
                // Which is why the phase half needs its own gate, at the SEEDS
                // level where the two halves are still separate —
                // `the_spin_zeeman_rows_are_inside_the_two_channel_real_slot_focks`.
                phase_row_defect = phase_row_defect
                    .max((with.phase_leg[atom][axis] - without.phase_leg[atom][axis]).abs());
            }
        }
        let integral = leg_max(&with.zeeman_integral_leg);
        let phase = leg_max(&with.zeeman_phase_leg);
        let pulay = leg_max(&with.zeeman_pulay_leg);
        let energy_shift = with.total_energy - without.total_energy;
        let expected = with.zeeman_energy;
        eprintln!(
            "MEASURE spin-Zeeman legs: integral {integral:.4e}, phase {phase:.4e}, Pulay \
             {pulay:.4e} Eh/bohr; three-leg cancellation {cancellation:.4e}; \
             max|G(zeeman on) - G(zeeman off)| = {on_off:.4e}; phase-row defect \
             {phase_row_defect:.4e}; E(on) - E(off) = {energy_shift:.6e} against \
             shift*(N_a - N_b) = {expected:.6e}"
        );
        assert!(
            leg_max(&without.zeeman_integral_leg) == 0.0
                && leg_max(&without.zeeman_pulay_leg) == 0.0,
            "with include_spin_zeeman = false the block does not exist, so its legs must be \
             STRUCTURALLY zero rather than numerically small"
        );
        // NON-VACUITY: the legs that cancel are not two zeros.
        assert!(
            integral > 1.0e-6 && pulay > 1.0e-6,
            "the spin-Zeeman legs are {integral:.3e} / {pulay:.3e} Eh/bohr — too small for their \
             cancellation to be evidence of anything. This fixture cannot test the feature; pick \
             one whose spin density is not symmetry-suppressed"
        );
        assert!(
            cancellation < 1.0e-12 * integral.max(pulay),
            "the spin-Zeeman explicit and Pulay legs do not cancel: residual \
             {cancellation:.3e} against legs of {integral:.3e} / {pulay:.3e} Eh/bohr, so \
             E_Z = shift*(N_alpha - N_beta) is not coming out geometry independent"
        );
        // The ENERGY does move, by exactly the constant — so the two runs are
        // genuinely different Hamiltonians and the gradient agreement below is
        // a statement about the derivative, not about two identical runs.
        assert!(
            (energy_shift - expected).abs() < 1.0e-10,
            "E(zeeman on) - E(zeeman off) = {energy_shift:.6e} but the block's own energy is \
             {expected:.6e}; the coupling is not entering the reported energy as the constant it \
             is"
        );
        assert!(
            expected.abs() > 1.0e-4,
            "the spin-Zeeman energy is {expected:.3e} Eh, too small for the on/off comparison to \
             mean anything"
        );
        // THE FALSIFIER: two separate solves, two separate assemblies. An
        // implementation missing the explicit legs differs here by `pulay`
        // (9.6e-5 on this fixture), four orders above the floor.
        assert!(
            on_off < 1.0e-8,
            "the finite-B gradient moved by {on_off:.3e} Eh/bohr when the spin-Zeeman coupling \
             was switched off, but E_Z = shift*(N_alpha - N_beta) is a CONSTANT in the geometry \
             — so one of its two halves is missing or double counted (explicit legs \
             {integral:.3e} / {phase:.3e}, Pulay leg {pulay:.3e})"
        );
        // AND: `phase_leg` is NET Zeeman-free. It carries both phase halves,
        // and they cancel inside it, so switching the coupling off must not
        // move it — by MORE than the solver noise between the two converged
        // densities, and by MUCH LESS than one half (3.7402e-9). A version
        // carrying only one of the two halves fails here, and would fail
        // NOWHERE else: the on/off bound above cannot resolve 3.7e-9, and
        // neither can the finite-difference gate (4.0809e-9).
        assert!(
            phase > 1.0e-10,
            "the spin-Zeeman phase leg is {phase:.3e} Eh/bohr, too small for the comparison \
             below to be evidence of anything"
        );
        assert!(
            phase_row_defect < 1.0e-3 * phase,
            "`phase_leg` moved by {phase_row_defect:.3e} Eh/bohr when the spin-Zeeman coupling \
             was switched off, against a single phase half of {phase:.3e}: it carries BOTH \
             halves and they must cancel inside it, so one of them is missing"
        );
    }

    /// THE SPIN-ZEEMAN ROWS ARE INSIDE THE TWO CHANNEL REAL-SLOT FOCKS —
    /// isolated at the SEEDS, where the two phase halves are still separate.
    ///
    /// # Why this gate has to exist
    ///
    /// The spin-Zeeman block reaches `∂θ/∂R` twice with opposite signs: once
    /// through the `±shift·S` rows of `F^σ_pl = ∂E/∂P_eff^σ`
    /// ([`phase_adjoint`]), once through the Zeeman part of `W` in
    /// [`pulay_phase_adjoint`]. `MagneticGradient::phase_leg` is their SUM, so
    /// it is net Zeeman-free and cannot show either half — and each half is
    /// 3.7402e-9 Eh/bohr on this fixture, BELOW both the finite-difference
    /// agreement (4.0809e-9) and the on/off bound (1e-8). So a version that
    /// dropped the `F^σ` rows while keeping the Pulay half — the asymmetric
    /// failure, because the Pulay half arrives from the solver whether or not
    /// anyone asks — would pass every gate in this file except this one.
    ///
    /// The construction: ONE converged state and ONE pair of channel
    /// densities, with the SEEDS built twice, `include_spin_zeeman` on and
    /// off. Same densities, same phase, same everything else — so the
    /// difference in `⟨phase_adjoint, ∂θ/∂R⟩` IS the `F^σ` rows, with no SCF
    /// noise in it at all.
    ///
    /// The rows themselves are checked too, against `shift·S` rebuilt from
    /// [`crate::magnetic::spin_zeeman_shift`] and the production overlap: the
    /// α slot must gain it and the β slot must lose it.
    #[test]
    fn the_spin_zeeman_rows_are_inside_the_two_channel_real_slot_focks() {
        let molecule = ch3_radical();
        let nat = molecule.len();
        let calculator = calculator();
        let state = calculator
            .generate_scf_state(&molecule, tight_options())
            .expect("open-shell SCF state");
        let scf = crate::magnetic::magnetic_field_scf(
            &state,
            &state.scc_options,
            PROBE_FIELD,
            &tight_config(),
        )
        .expect("finite-B UHF SCF");
        assert!(scf.converged, "residual {:.3e}", scf.residual);
        let channels = scf.spin.as_ref().expect("two channels");

        let seeds_at = |zeeman: bool| {
            let mut config = tight_config();
            config.include_spin_zeeman = zeeman;
            crate::magnetic::magnetic_unrestricted_geometry_seeds(
                &state,
                &state.scc_options,
                PROBE_FIELD,
                &config,
                &channels.alpha_density,
                &channels.beta_density,
            )
            .expect("open-shell geometry seeds")
        };
        let on = seeds_at(true);
        let off = seeds_at(false);
        let overlap = &state.scc_potential.overlap;
        let ao_atom = ao_atom_map(&state.scc_potential);
        let leg = |seeds: &crate::magnetic::MagneticGeometrySeeds| {
            let adjoint = phase_adjoint(seeds, overlap).expect("phase adjoint");
            phase_angle_gradient(&adjoint, &seeds.phase.ao_center, &ao_atom, PROBE_FIELD, nat)
                .expect("phase-angle gradient")
        };
        let on_leg = leg(&on);
        let off_leg = leg(&off);

        // The reported vector, from the full assembly at the same densities.
        let result = magnetic_field_unrestricted_gradient(
            &calculator,
            &state,
            PROBE_FIELD,
            &tight_config(),
            &channels.alpha_density,
            &channels.beta_density,
            &channels.alpha_energy_weighted_density,
            &channels.beta_energy_weighted_density,
        )
        .expect("open-shell finite-B gradient");

        let mut leg_defect = 0.0_f64;
        for atom in 0..nat {
            for axis in 0..3 {
                leg_defect = leg_defect.max(
                    ((on_leg[atom][axis] - off_leg[atom][axis])
                        - result.zeeman_phase_leg[atom][axis])
                        .abs(),
                );
            }
        }

        // And the rows themselves: `F^α_pl − F^α_pl(no Zeeman) = +shift·S`,
        // `F^β_pl − F^β_pl(no Zeeman) = −shift·S`.
        let shift = crate::magnetic::spin_zeeman_shift(PROBE_FIELD);
        let on_spin = on.spin.as_ref().expect("open-shell seeds carry spin seeds");
        let off_spin = off
            .spin
            .as_ref()
            .expect("open-shell seeds carry spin seeds");
        assert_eq!(
            on_spin.zeeman_shift,
            Some(shift),
            "the seeds must carry the SAME shift `spin_zeeman_shift` defines"
        );
        assert_eq!(
            off_spin.zeeman_shift, None,
            "with the coupling off the shift is a STRUCTURAL absence, not a zero"
        );
        let n = overlap.nrows();
        let mut row_defect = 0.0_f64;
        let mut row_size = 0.0_f64;
        for mu in 0..n {
            for nu in 0..n {
                let expected = shift * overlap[(mu, nu)];
                row_size = row_size.max(expected.abs());
                row_defect = row_defect
                    .max(
                        (on_spin.alpha_pair_local_fock[(mu, nu)]
                            - off_spin.alpha_pair_local_fock[(mu, nu)]
                            - expected)
                            .abs(),
                    )
                    .max(
                        (on_spin.beta_pair_local_fock[(mu, nu)]
                            - off_spin.beta_pair_local_fock[(mu, nu)]
                            + expected)
                            .abs(),
                    );
            }
        }

        let reported = leg_max(&result.zeeman_phase_leg);
        eprintln!(
            "MEASURE spin-Zeeman rows: shift = {shift:.6e}, max|shift*S| = {row_size:.4e}, \
             row defect = {row_defect:.4e}; isolated phase leg on-minus-off vs reported: \
             defect {leg_defect:.4e} against {reported:.4e} Eh/bohr"
        );
        // NON-VACUITY: the rows are not zero and neither is the leg they make.
        assert!(
            row_size > 1.0e-4,
            "the spin-Zeeman row `shift*S` is {row_size:.3e}, too small to test"
        );
        assert!(
            reported > 1.0e-10,
            "the spin-Zeeman phase leg is {reported:.3e} Eh/bohr, too small to test"
        );
        // The defect is `(slot + x) − slot − x`, so its scale is the ULP of the
        // SLOT (an O(1) Fock entry, ~2e-16), not of `x`. `1e-13` RELATIVE to
        // the row allows about two of those; MEASURED at 1.1276e-17.
        assert!(
            row_defect < 1.0e-13 * row_size,
            "the difference between the two channel real-slot Focks with and without the \
             coupling is not +-shift*S: defect {row_defect:.3e} against a row of {row_size:.3e}"
        );
        assert!(
            leg_defect < 1.0e-9 * reported,
            "the phase leg the F^sigma rows produce ({:.6e}) is not the reported \
             zeeman_phase_leg ({reported:.6e}); defect {leg_defect:.3e}",
            leg_max(&on_leg)
        );
    }

    /// THE CLOSED-SHELL LIMIT: the open-shell path on a closed-shell state
    /// reproduces the restricted gradient.
    ///
    /// # What is compared, and why it is not bit-identical
    ///
    /// The same water state, the same field, the same converged complex
    /// density — routed twice: once through [`magnetic_field_gradient`], once
    /// through [`magnetic_field_unrestricted_gradient`] at
    /// `P^α = P^β = P/2`, `W^α = W^β = W/2`. Mathematically the two are the
    /// same number: the g-xTB exchange is QUADRATIC in the density, so
    /// `2(E_x[P/2] + E_x[P/2]) = E_x[P]` and every adjoint scales the same way;
    /// the magnetization is identically zero, so the spin-polarization term and
    /// the spin-Zeeman block are structural zeros; and the phase leg's
    /// `Σ_σ F^σ ∘ P_eff′^σ` collapses onto `F ∘ P_eff′` because the two channel
    /// Focks are equal.
    ///
    /// # Bit-identical or a rounding bound? MEASURED: eight of nine components
    /// are bit-identical, the ninth differs by 4.2352e-22
    ///
    /// The three places the two paths do different arithmetic are the exchange
    /// (`kfock_unified_with_adjoint` twice at half the density, recombined as
    /// `2(A^α + A^β)`, against once at the full density), the phase leg (two
    /// Hadamard products summed instead of one) and production's own
    /// `spin_unified` branch. Each of those is a rescaling by a POWER OF TWO,
    /// and IEEE-754 multiplication and division by a power of two is EXACT and
    /// distributes over `+` and `×` (the same argument design §2.2 makes for the
    /// signed-occupation metric weights): `4·A[P/2] = A[P]` and
    /// `a(x/2) + a(x/2) = ax` to the last bit. So the agreement is bitwise
    /// almost everywhere, and the residual 4.2352e-22 (6.36e-21 RELATIVE, and
    /// the total energy identical to the last bit) sits on the one component
    /// where an accumulation elsewhere in the assembly is not power-of-two
    /// scaled.
    ///
    /// The gate is therefore a stated ROUNDING BOUND rather than `to_bits()`,
    /// because "bit-identical" is not what was measured and asserting it would
    /// make the gate a hostage to any future accumulation-order change that is
    /// physically irrelevant. `1e-15` RELATIVE allows about forty ULP of the
    /// largest component — 1.6e5 times the measured residual, seven orders
    /// under the finite-difference tolerance of the open-shell gate, and eleven
    /// orders under what the magnetic terms move the gradient by.
    #[test]
    fn the_open_shell_gradient_reproduces_the_restricted_one_on_a_closed_shell_state() {
        use crate::magnetic::scf_complex::ComplexMatrix;

        let molecule = water_molecule();
        let calculator = calculator();
        let state = calculator
            .generate_scf_state(&molecule, tight_options())
            .expect("water SCF state");
        assert!(
            state.unrestricted_scf.is_none(),
            "the closed-shell limit must be taken on a RESTRICTED state, or it compares two \
             open-shell paths"
        );
        let config = tight_config();
        let scf =
            crate::magnetic::magnetic_field_scf(&state, &state.scc_options, PROBE_FIELD, &config)
                .expect("finite-B SCF");
        assert!(scf.converged, "residual {:.3e}", scf.residual);
        let weighted = scf
            .energy_weighted_density
            .as_ref()
            .expect("the restricted branch carries the energy-weighted density");

        let restricted = magnetic_field_gradient(
            &calculator,
            &state,
            PROBE_FIELD,
            &config,
            &scf.density,
            weighted,
        )
        .expect("restricted finite-B gradient");

        let half_density = scf.density.scaled(0.5);
        let half_weighted = weighted.scaled(0.5);
        let open_shell = magnetic_field_unrestricted_gradient(
            &calculator,
            &state,
            PROBE_FIELD,
            &config,
            &half_density,
            &half_density,
            &half_weighted,
            &half_weighted,
        )
        .expect("open-shell finite-B gradient at P/2 per channel");

        // The spin-resolved families are STRUCTURAL zeros here, and that is
        // asserted rather than assumed: `N_α = N_β` and the magnetization
        // vanishes, so a non-zero value would mean the closed-shell limit is
        // being taken of something else.
        let _: ComplexMatrix = half_density;
        assert_eq!(
            open_shell.zeeman_energy, 0.0,
            "the spin-Zeeman energy of a closed-shell channel pair must be exactly zero"
        );
        assert_eq!(leg_max(&open_shell.zeeman_integral_leg), 0.0);
        assert_eq!(leg_max(&open_shell.zeeman_pulay_leg), 0.0);
        assert_eq!(
            open_shell
                .spin_energy
                .expect("the open-shell route reports one"),
            0.0,
            "the spin-polarization energy of a zero magnetization must be exactly zero"
        );

        let mut worst = 0.0_f64;
        let mut largest = 0.0_f64;
        let mut bitwise = 0usize;
        for atom in 0..molecule.len() {
            for axis in 0..3 {
                let (a, b) = (
                    restricted.gradient[atom][axis],
                    open_shell.gradient[atom][axis],
                );
                worst = worst.max((a - b).abs());
                largest = largest.max(a.abs());
                if a.to_bits() == b.to_bits() {
                    bitwise += 1;
                }
            }
        }
        let energy_defect = (restricted.total_energy - open_shell.total_energy).abs();
        eprintln!(
            "MEASURE closed-shell limit: max|G_open - G_restricted| = {worst:.4e} Eh/bohr \
             against max|G| = {largest:.4e} ({:.2e} RELATIVE), |dE| = {energy_defect:.4e} Eh, \
             {bitwise}/{} components bit-identical",
            worst / largest,
            3 * molecule.len()
        );
        // NON-VACUITY: the gradient is not zero, so the agreement is a
        // statement about numbers.
        assert!(largest > 1.0e-4, "gradient max|.| = {largest:.3e}");
        // The bound is a ROUNDING bound (see the derivation in this test's
        // doc): the differing steps are power-of-two rescalings, which are
        // exact, so the agreement is bitwise on 8 of the 9 components and
        // 4.2352e-22 on the ninth. `1e-15` RELATIVE allows about forty ULP of
        // the largest component. It is NOT the finite-difference tolerance and
        // must not be read as one.
        assert!(
            worst < 1.0e-15 * largest,
            "the open-shell path does not reproduce the restricted gradient on a closed-shell \
             state: max|difference| = {worst:.3e} Eh/bohr against a gradient of {largest:.3e}"
        );
        // MEASURED at exactly 0.0 — the energy the two paths differentiate is
        // bit-identical. The bound is loose on purpose: the claim being gated
        // is "the same functional", not "the same accumulation order".
        assert!(
            energy_defect < 1.0e-12,
            "the two paths differ on the energy they differentiate by {energy_defect:.3e} Eh"
        );
    }

    /// N1 RIGID-TRANSLATION COVARIANCE and the TRANSLATIONAL SUM RULE of the
    /// OPEN-SHELL finite-`B` gradient.
    ///
    /// The open-shell sibling of
    /// [`the_finite_field_gradient_is_translation_covariant_and_sums_to_zero`],
    /// and it is the net theory §14 asks for: a rigid translation acts on every
    /// phased block as the gauge `D = diag(e^{iφ_μ})`, `φ_μ = (1/2c) B·(R_μ×d)`,
    /// so an unphased block, a forgotten conjugate, or a channel whose phase
    /// was applied to the wrong side breaks `G(R + d) = G(R)` even though the
    /// energy is invariant.
    ///
    /// The SPIN-ZEEMAN block is a live participant: it is `shift·S(B)`, so a
    /// version whose explicit legs used the UNPHASED metric while its Pulay
    /// half used the phased one would sum to zero and still fail here.
    ///
    /// MEASURED on the CH3 radical: `max|G(R+d) − G(R)| = 2.3389e-13 Eh/bohr`
    /// under `d = (0.7, −1.1, 0.4)` bohr against a `1.1904e-2` gradient,
    /// `|Σ_κ G_κ| = 5.6091e-14`, and the spin-Zeeman leg's own sum
    /// `1.3553e-20` against a leg of `9.6333e-5`.
    #[test]
    fn the_open_shell_finite_field_gradient_is_translation_covariant_and_sums_to_zero() {
        let molecule = ch3_radical();
        let nat = molecule.len();
        let config = tight_config();
        let displacement = [0.7_f64, -1.1, 0.4];

        let here = open_shell_point(&molecule, &config);
        let moved = {
            let mut atoms = molecule.atoms().to_vec();
            for atom in atoms.iter_mut() {
                for axis in 0..3 {
                    atom.position[axis] += displacement[axis];
                }
            }
            open_shell_point(
                &Molecule::with_charge_and_multiplicity(
                    atoms,
                    molecule.total_charge(),
                    molecule.spin_multiplicity(),
                )
                .expect("translated radical"),
                &config,
            )
        };

        let mut covariance_defect = 0.0_f64;
        let mut largest = 0.0_f64;
        let mut sum = [0.0_f64; 3];
        let mut zeeman_sum = [0.0_f64; 3];
        for atom in 0..nat {
            for axis in 0..3 {
                covariance_defect = covariance_defect
                    .max((here.gradient[atom][axis] - moved.gradient[atom][axis]).abs());
                largest = largest.max(here.gradient[atom][axis].abs());
                sum[axis] += here.gradient[atom][axis];
                zeeman_sum[axis] += here.zeeman_integral_leg[atom][axis];
            }
        }
        let sum_norm = sum.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let zeeman_sum_norm = zeeman_sum
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let zeeman = leg_max(&here.zeeman_integral_leg);
        eprintln!(
            "MEASURE open-shell N1 covariance: max|G(R+d) - G(R)| = {covariance_defect:.4e} \
             against max|G| = {largest:.4e} Eh/bohr; translational sum |Sum_k G_k| = \
             {sum_norm:.4e}; spin-Zeeman integral leg max|.| = {zeeman:.4e} with |Sum_k| = \
             {zeeman_sum_norm:.4e}"
        );
        assert!(
            covariance_defect < 1.0e-8,
            "the open-shell finite-B gradient moved by {covariance_defect:.3e} Eh/bohr under a \
             rigid translation of {displacement:?} bohr"
        );
        assert!(
            sum_norm < 1.0e-9,
            "the open-shell finite-B gradient does not sum to zero: |Sum_k G_k| = \
             {sum_norm:.3e} Eh/bohr"
        );
        // The spin-Zeeman leg satisfies the sum rule ON ITS OWN: its adjoint is
        // `shift(P_eff^α − P_eff^β)` contracted with `∂S/∂R`, and `Σ_κ ∂S/∂R_κ`
        // vanishes for a rigid translation whatever the adjoint is. A leg built
        // against the wrong derivative family would leave a residual here even
        // though the total still closed.
        assert!(
            zeeman_sum_norm < 1.0e-12,
            "the spin-Zeeman integral leg does not sum to zero on its own: \
             {zeeman_sum_norm:.3e} Eh/bohr against a leg of {zeeman:.3e}"
        );
        // NON-VACUITY on every finite-`B`-only leg, including the two the
        // restricted gate cannot see.
        let legs = [
            ("exchange correction", leg_max(&here.exchange_correction)),
            ("ACP correction", leg_max(&here.acp_correction)),
            ("pair-phase leg", leg_max(&here.phase_leg)),
            ("ACP phase leg", leg_max(&here.acp_phase_leg)),
            ("T^mag leg", leg_max(&here.tmag_leg)),
            ("spin-Zeeman integral leg", zeeman),
            ("spin-Zeeman Pulay leg", leg_max(&here.zeeman_pulay_leg)),
        ];
        for (name, size) in legs {
            eprintln!("MEASURE open-shell leg {name}: max|.| = {size:.4e} Eh/bohr");
        }
        for (name, size) in legs {
            assert!(
                size > OPEN_SHELL_FD_TOLERANCE,
                "the {name} is {size:.3e} Eh/bohr, at or under the {OPEN_SHELL_FD_TOLERANCE:.1e} \
                 finite-difference agreement — the FD gate does not constrain it and it is \
                 untested"
            );
        }
        assert!(largest > 1.0e-4, "gradient max|.| = {largest:.3e}");
    }

    /// THE OPEN-SHELL REFUSAL IS GONE: the ordinary calculator entry point
    /// returns `dE(B)/dR` for a radical, and the energy it reports alongside is
    /// the one that gradient differentiates.
    ///
    /// The three statements that had to become true for
    /// `calculator::assembly`'s `NotImplemented` refusal to be deletable:
    /// the routed gradient IS the open-shell assembly's (bitwise), the reported
    /// `energy.total()` is `E(B)` including the spin-Zeeman slot, and the
    /// state still carries the converged finite-`B` UHF SCF with its
    /// convergence flags and its two spin channels (design §2.2).
    #[test]
    fn the_calculator_entry_point_returns_the_open_shell_finite_field_gradient() {
        let molecule = ch3_radical();
        let calculator = calculator();
        let mut options = tight_options();
        options.magnetic_field = Some(crate::magnetic::MagneticFieldRequest {
            field: PROBE_FIELD,
            options: tight_config(),
        });
        let (result, state) = calculator
            .calculate_with_generated_state(&molecule, options)
            .expect("the open-shell finite-B path returns a result rather than refusing");

        let magnetic = state
            .magnetic_field
            .as_ref()
            .expect("the state carries the finite-B SCF");
        assert!(
            magnetic.converged,
            "residual {:.3e}, |dE| {:.3e}",
            magnetic.residual, magnetic.energy_delta
        );
        let spin = magnetic
            .spin
            .as_ref()
            .expect("an open-shell run reports its two channels");
        assert!(
            magnetic
                .warnings
                .iter()
                .any(|line| line.contains("SPIN-ZEEMAN")),
            "the spin-Zeeman declaration must reach the caller (design §2.2): {:?}",
            magnetic.warnings
        );

        let direct = magnetic_field_unrestricted_gradient(
            &calculator,
            &state,
            PROBE_FIELD,
            &tight_config(),
            &spin.alpha_density,
            &spin.beta_density,
            &spin.alpha_energy_weighted_density,
            &spin.beta_energy_weighted_density,
        )
        .expect("direct open-shell assembly");
        assert!(
            (result.energy.total() - direct.total_energy).abs() < 1.0e-12,
            "the reported energy {:.12e} is not the one the gradient differentiates ({:.12e})",
            result.energy.total(),
            direct.total_energy
        );
        assert_eq!(
            result.energy.spin_zeeman.to_bits(),
            direct.zeeman_energy.to_bits(),
            "the spin-Zeeman energy must reach the breakdown in its OWN slot"
        );

        // THE ONE SEAM THE FINITE-DIFFERENCE GATE CANNOT SEE. Every other term
        // of the reported `E(B)` is either production's own call at `P_eff`
        // (the `P_eff` theorem, so identical by construction) or a value this
        // assembly writes into the slot itself (exchange, ACP, `T^mag`,
        // spin-Zeeman). The SPIN-POLARIZATION term is different: the finite-`B`
        // Hamiltonian evaluates it through `GeneratedSccPotential::
        // spin_energy_and_fock`, and production's assembly re-evaluates it
        // through `spin_energy_potential_gradient` at a magnetization rebuilt
        // here from the effective channel densities. Two routines, one
        // quantity — and a finite difference of `total_energy` would be
        // self-consistent even if they disagreed, because it differences the
        // SAME assembly it differentiates. So the three values are compared
        // explicitly: the SCF's own, the gradient assembly's, and the one in
        // the reported breakdown.
        let hamiltonian_spin = direct
            .spin_energy
            .expect("the open-shell route reports the spin-polarization energy");
        let scf_spin = magnetic.breakdown.spin;
        eprintln!(
            "MEASURE spin-polarization seam: SCF {scf_spin:.12e}, gradient assembly \
             {hamiltonian_spin:.12e}, reported breakdown {:.12e} Eh",
            result.energy.spin
        );
        assert!(
            hamiltonian_spin.abs() > 1.0e-4,
            "the spin-polarization energy is {hamiltonian_spin:.3e} Eh, too small for this \
             comparison to mean anything"
        );
        assert!(
            (result.energy.spin - hamiltonian_spin).abs() < 1.0e-12,
            "production's spin-polarization energy at the refilled magnetization ({:.12e}) is \
             not the finite-B Hamiltonian's ({hamiltonian_spin:.12e}); the reported E(B) is then \
             not the energy the SCF converged",
            result.energy.spin
        );
        assert!(
            (scf_spin - hamiltonian_spin).abs() < 1.0e-10,
            "the finite-B SCF's own spin-polarization energy ({scf_spin:.12e}) is not the \
             gradient assembly's ({hamiltonian_spin:.12e}); the two evaluations are at different \
             densities"
        );

        let zero = calculator
            .calculate_with_generated_scf(&molecule, tight_options())
            .expect("zero-field open-shell run");
        let mut shift = 0.0_f64;
        for atom in 0..molecule.len() {
            for axis in 0..3 {
                assert_eq!(
                    result.gradient[atom][axis].to_bits(),
                    direct.gradient[atom][axis].to_bits(),
                    "the routed gradient is not the assembly's at atom {atom} axis {axis}"
                );
                shift = shift.max((result.gradient[atom][axis] - zero.gradient[atom][axis]).abs());
            }
        }
        let energy_shift = result.energy.total() - zero.energy.total();
        eprintln!(
            "MEASURE open-shell calculator entry: max|G(B) - G(0)| = {shift:.4e} Eh/bohr, \
             E(B) - E(0) = {energy_shift:.4e} Eh, spin_zeeman slot = {:.6e} Eh",
            result.energy.spin_zeeman
        );
        assert!(
            shift > 1.0e-7,
            "the routed gradient differs from the zero-field one by only {shift:.3e} Eh/bohr"
        );
        assert!(
            energy_shift.abs() > 1.0e-6,
            "the routed energy differs from the zero-field one by only {energy_shift:.3e} Eh"
        );
    }

    /// The RESTRICTED entry point REFUSES an unrestricted state by name, and
    /// the refusal is an `InvalidInput` naming the route that works.
    ///
    /// design §15(h2): `NotImplemented{feature, stage}` is for a roadmap gap.
    /// This is a routing predicate whose alternative
    /// ([`magnetic_field_unrestricted_gradient`]) actually produces the
    /// observable, so writing "not implemented" would be false about the crate.
    #[test]
    fn the_restricted_seed_entry_point_refuses_an_unrestricted_state_by_route() {
        let molecule = ch3_radical();
        let state = calculator()
            .generate_scf_state(&molecule, tight_options())
            .expect("open-shell SCF state");
        assert!(state.unrestricted_scf.is_some());
        let density =
            crate::magnetic::scf_complex::ComplexMatrix::from_real(state.scf.density.clone());
        let error = crate::magnetic::magnetic_geometry_seeds(
            &state,
            &state.scc_options,
            PROBE_FIELD,
            &tight_config(),
            &density,
        )
        .expect_err("the restricted seed entry point refuses an unrestricted state");
        let crate::error::GxtbError::InvalidInput(message) = &error else {
            panic!("expected an InvalidInput routing statement, got {error:?}");
        };
        assert!(
            message.contains("magnetic_unrestricted_geometry_seeds"),
            "the refusal must name the route that works: {message}"
        );
    }

    /// A finite `B` with a SMEARED reference is an INPUT error, by name.
    ///
    /// At `kT > 0` the variational quantity is the Mermin free energy
    /// `A = E − T·S_el`, and this path can only see the ZERO-FIELD
    /// occupations: `H(B)` is a different Hamiltonian with a different
    /// spectrum (spin-Zeeman shifted, open shell). Reporting `E(B)` with
    /// `E(0)`'s entropy would give a free energy the gradient beside it is not
    /// the derivative of — the same class of defect the metallic Hessian's
    /// `kT > 0` guard exists for, where a smeared density paired with an
    /// integer-filled `W` missed a 7.4e-3 Eh/bohr force by 7.0e-3.
    ///
    /// `InvalidInput` and not `NotImplemented`: it is a statement about the
    /// REQUEST, and both alternatives it names work (design §15(h2)).
    #[test]
    fn a_magnetic_field_with_a_smeared_reference_is_refused_by_name() {
        let molecule = water_molecule();
        let mut options = GeneratedScfOptions {
            include_derivative_buffers: true,
            ..GeneratedScfOptions::default()
        };
        options.magnetic_field = Some(crate::magnetic::MagneticFieldRequest::new([0.0, 0.0, 0.2]));
        options.scf.electronic_kt = Some(5.0e-3);
        let error = calculator()
            .calculate_with_generated_state(&molecule, options.clone())
            .expect_err("a smeared finite-B run is refused");
        let crate::error::GxtbError::InvalidInput(message) = &error else {
            panic!("expected an InvalidInput statement about the request, got {error:?}");
        };
        assert!(
            message.contains("SMEARED") && message.contains("Mermin free energy"),
            "the refusal must name the smearing and what it breaks: {message}"
        );
        // NON-VACUITY: the SAME options WITHOUT the smearing run, so the
        // refusal is about the temperature and not about the field.
        options.scf.electronic_kt = None;
        let (result, _) = calculator()
            .calculate_with_generated_state(&molecule, options)
            .expect("the same request at kT = 0 runs");
        assert_eq!(
            result.energy.electronic_entropy, 0.0,
            "at kT = 0 the Mermin term is exactly zero"
        );
    }

    /// The phase leg is IDENTICALLY zero at `B = 0` — without a branch.
    ///
    /// This is what makes the finite-`B` gradient reduce to production's:
    /// `P_eff′` is zero (`Im P = 0`, `sin 0 = 0`) and both cross products in
    /// `∂θ/∂R` carry a factor of `B`, so the leg is `0.0` bitwise rather than
    /// merely small.
    #[test]
    fn the_phase_leg_is_exactly_zero_at_zero_field() {
        let molecule = water_molecule();
        let (options, state) = phase_only_state(&molecule);
        let config = phase_only_config();
        let density = ComplexMatrix::from_real(state.scf.density.clone());
        let seeds = magnetic_geometry_seeds(&state, &options, [0.0; 3], &config, &density)
            .expect("geometry seeds");
        let adjoint = phase_adjoint(&seeds, &state.scc_potential.overlap).expect("phase adjoint");
        let ao_atom = ao_atom_map(&state.scc_potential);
        let gradient = phase_angle_gradient(
            &adjoint,
            &seeds.phase.ao_center,
            &ao_atom,
            [0.0; 3],
            molecule.len(),
        )
        .expect("phase-angle gradient");
        for (atom, row) in gradient.iter().enumerate() {
            for axis in 0..3 {
                assert_eq!(
                    row[axis].to_bits(),
                    0.0_f64.to_bits(),
                    "phase leg at atom {atom} axis {axis} is {:.3e}, not +0.0",
                    row[axis]
                );
            }
        }
    }
}
