// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The excited-state Hessian, the RESPONSE layer of the excited-state analytic Hessian (theory
//! §20.2–§20.5; design §10): the first-order geometry response of every
//! variable of the TDA excited-state Lagrangian that the Hessian assembly
//! (`response::excited_hessian`) contracts —
//!
//! * the COMPLETED nuclear CPHF leg ([`CompletedLeg`], theory §20.3): the
//!   Hessian's `U^b` with its `vv` and `ov` blocks filled in the
//!   parallel-transport gauge, and the first-order Fock in the TRANSPORTED
//!   basis `𝓕^b = 𝔉^b + U^{bᵀ}ε + εU^b`, whose `oo` and `vv` blocks (not
//!   only their diagonals) drive the operator derivatives;
//! * the operator geometry derivative `𝒜^b[V]` ([`operator_geometry_derivative`],
//!   theory (20.9)) shared by the TDA operator (`κ = 2`: `𝒦^S = 2K` on
//!   `Sym(C_v V C_oᵀ)`) and the CPHF operator (`κ = 4`: `δP = 4 Sym(C_v V C_oᵀ)`);
//! * the amplitude response `X^b` (`amplitude_geometry_response`, theory
//!   (20.8)): the linearized TDA eigenproblem `(𝒜 − ω)X^b = −P_⊥(𝒜^b X)`
//!   solved on `X^⊥` with `tda_sigma` as the operator, and `ω^b = Xᵀ𝒜^bX`
//!   — the analytic excited-state gradient by a route that uses `U^b` and
//!   no Z-vector (the first gate);
//! * the PAIRED RPA amplitude response `(V₊^b, V₋^b)`
//!   (`rpa_amplitude_geometry_response`, theory §20.6): the geometry response
//!   of `V₊ = X+Y` and `V₋ = X−Y` through the Hermitian Casida form
//!   `Ω = Δ^{½}(A+B)Δ^{½}`, `ΩZ = ω²Z`, solved on `Z^⊥` with the `(A+B)`
//!   sigma, and `ω^b = ZᵀΩ^bZ/2ω`.
//! * the Z-adjoint `Λ^a` ([`z_adjoint_rhs`], [`z_adjoint_solve`], theory
//!   (20.11)): `(A+B)Λ^a = G_{a,Z}`, one CPHF solve per coordinate with the
//!   production operator, so that the multiplier response `dZ/dR_b` is never
//!   formed (`G_{a,Z}[Z^b] = −⟨Λ^a, (A+B)^bZ + Q^b/2⟩`).
//!
//! Every `vo` object is carried in the solver's `norb × norb` layout (entry
//! `(a, i)`, virtual row, occupied column; everything else zero), so the
//! full-MO embedding of an amplitude is the matrix itself.
//!
//! Scope: closed-shell singlet TDA and singlet RPA on a molecule (the triplet
//! arm is a typed refusal naming the stage; the open-shell sector follows the
//! UHF-TDA gradient). The frozen-kernel geometry matrices `K^{(b)}[·]` come from
//! `response::kernel_jet` and are passed in by the caller (one engine call per
//! coordinate and density direction, shared by every consumer).

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, cpscf_analytic_kernel_apply};
use crate::hessian::cpscf_uhf::UcphfSystem;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;

use super::TdSpin;
use super::kernel::split_symmetric_antisymmetric;
use super::second_order::FirstOrderLeg;
use super::solver::{self, Amplitude, Density, ResponseSystem};
use super::solver_config::ResponseSolverConfig;
use super::tda::{OvSpace, tda_sigma};
use super::third_derivative::restricted_g_bilinear;

/// The convention constant of an operator of the form
/// `𝒜[V] = [F̃_vv V − V F̃_oo] + P_ov[K[κ·Sym(C_v V C_oᵀ)]]` (theory (20.1)):
/// the TDA singlet operator (`𝒦^S = 2K`).
pub const KAPPA_TDA_SINGLET: f64 = 2.0;
/// The same for the closed-shell CPHF operator `(A+B)` of the solver
/// (`δP(U) = C(Uf + fUᵀ)Cᵀ = 4·Sym(C_v U C_oᵀ)` at `f = 2`).
pub const KAPPA_CPHF_RESTRICTED: f64 = 4.0;

// ---------------------------------------------------------------------------
// The completed leg
// ---------------------------------------------------------------------------

/// One nuclear coordinate's first-order objects, COMPLETED for the operator
/// derivatives (theory §20.3).
#[derive(Clone, Debug)]
pub struct CompletedLeg {
    /// The Cartesian coordinate `b = 3·atom + axis`.
    pub coordinate: usize,
    /// `U^b`, every block, in the parallel-transport gauge: `oo = −½𝔰^b_oo`,
    /// `vv = −½𝔰^b_vv`, `vo` from the CPHF solve, `ov = −𝔰^b_ov − U^{bᵀ}_vo`.
    pub rotation: Matrix,
    /// `𝓕^b = 𝔉^b + U^{bᵀ}ε + εU^b`, the first-order Fock in the transported
    /// basis (full MO). Its `oo` block is the first-order Lagrange multiplier
    /// `ε^b_o` of theory §3.2; its `vv` block is the same expression on the
    /// virtuals; its `vo`/`ov` blocks vanish by the CPHF equation.
    pub transported_fock: Matrix,
    /// `𝔰^b = CᵀS^{(b)}C` (full MO).
    pub overlap_mo: Matrix,
    /// `𝔉^b = Cᵀ(F^{(b)}_frozen + K[P^b])C` (full MO).
    pub fock_mo: Matrix,
    /// `P^b` in the AO basis.
    pub density: Matrix,
    /// `max |𝓕^b_vo|`, `max |𝓕^b_ov|` — the CPHF residual in the
    /// transported basis, measured and reported (it is the solve's own
    /// residual, not a new statement).
    pub brillouin_residual: f64,
}

/// Complete a Hessian CPHF leg (`assembly_2np1::nuclear_first_order_legs`):
/// fill `U^b_vv = −½𝔰^b_vv`, `U^b_ov = −𝔰^b_ov − U^{bᵀ}_vo`, and form the
/// transported first-order Fock.
///
/// # Errors
/// A leg whose blocks do not match the propagator's MO dimension.
pub fn complete_leg(
    propagator: &OccVirtResponsePropagator,
    leg: &FirstOrderLeg,
    coordinate: usize,
) -> Result<CompletedLeg> {
    let norb = propagator.num_orbitals();
    for (block, what) in [
        (&leg.rotation, "U^b"),
        (&leg.fock_mo, "𝔉^b"),
        (&leg.overlap_mo, "𝔰^b"),
    ] {
        if block.nrows() != norb || block.ncols() != norb {
            return Err(GxtbError::DimensionMismatch {
                context: format!("td_response::complete_leg (coordinate {coordinate}): {what}"),
                expected: format!("{norb}x{norb}"),
                actual: format!("{}x{}", block.nrows(), block.ncols()),
            });
        }
    }
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let s = &leg.overlap_mo;
    let mut u = leg.rotation.clone();
    for &a in &virtuals {
        for &b in &virtuals {
            u[(a, b)] = -0.5 * s[(a, b)];
        }
    }
    for &i in &occupied {
        for &a in &virtuals {
            u[(i, a)] = -s[(i, a)] - u[(a, i)];
        }
    }
    let eps = &propagator.orbital_energies;
    let mut transported = leg.fock_mo.clone();
    for p in 0..norb {
        for q in 0..norb {
            transported[(p, q)] += u[(q, p)] * eps[q] + eps[p] * u[(p, q)];
        }
    }
    let mut brillouin_residual = 0.0_f64;
    for &i in &occupied {
        for &a in &virtuals {
            brillouin_residual = brillouin_residual
                .max(transported[(a, i)].abs())
                .max(transported[(i, a)].abs());
        }
    }
    Ok(CompletedLeg {
        coordinate,
        rotation: u,
        transported_fock: transported,
        overlap_mo: leg.overlap_mo.clone(),
        fock_mo: leg.fock_mo.clone(),
        density: leg.density.clone(),
        brillouin_residual,
    })
}

// ---------------------------------------------------------------------------
// Layout helpers
// ---------------------------------------------------------------------------

/// Keep the `(virtual, occupied)` entries of a full MO matrix, zero the rest.
pub(crate) fn mask_vo(propagator: &OccVirtResponsePropagator, m: &Matrix) -> Matrix {
    let norb = propagator.num_orbitals();
    let mut out = Matrix::zeros(norb, norb);
    for &i in propagator.occupied() {
        for &a in propagator.virtuals() {
            out[(a, i)] = m[(a, i)];
        }
    }
    out
}

/// `Sym(C V Cᵀ)` for a `vo` amplitude `V` in the `norb × norb` layout — the
/// symmetric AO transition density `Sym(C_v V C_oᵀ)`.
pub(crate) fn symmetric_transition_density(
    propagator: &OccVirtResponsePropagator,
    v: &Matrix,
) -> Result<Matrix> {
    let c = &propagator.orbital_coefficients;
    let one_sided = c.mul(v)?.mul(&c.transpose())?;
    let (sym, _) = split_symmetric_antisymmetric(&one_sided);
    Ok(sym)
}

// ---------------------------------------------------------------------------
// The operator geometry derivative
// ---------------------------------------------------------------------------

/// `𝒜^b[V]` (theory (20.9)) for an operator of convention `kappa`:
///
/// ```text
///   𝒜^b[V] = [𝓕^b_vv V − V 𝓕^b_oo] + [U^{bᵀ}K̂ + K̂U^b]_vo
///          + P_ov[ K^{(b)}[D] + g[D, P^b] + K[δ_b D] ],
///   D = κ·Sym(C_v V C_oᵀ),   K̂ = CᵀK[D]C,   δ_b D = κ·Sym(C(U^b V + V U^{bᵀ})Cᵀ).
/// ```
///
/// `kernel_geometry_sym` is `K^{(b)}[Sym(C_v V C_oᵀ)]` — the `[1, 0]` slot of
/// `response::kernel_jet` for the direction `Sym(C_v V C_oᵀ)` on coordinate
/// `b` (linear in its direction, so it is scaled by `κ` here).
///
/// # Errors
/// Shape mismatches; a kernel action that fails.
#[allow(clippy::too_many_arguments)]
pub fn operator_geometry_derivative(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    leg: &CompletedLeg,
    v: &Matrix,
    kappa: f64,
    kernel_geometry_sym: &Matrix,
) -> Result<Matrix> {
    let norb = propagator.num_orbitals();
    if v.nrows() != norb || v.ncols() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "td_response::operator_geometry_derivative: V".to_string(),
            expected: format!("{norb}x{norb}"),
            actual: format!("{}x{}", v.nrows(), v.ncols()),
        });
    }
    let c = &propagator.orbital_coefficients;
    let u = &leg.rotation;
    // D = κ·Sym(C V Cᵀ) and its kernel action, full MO.
    let d = symmetric_transition_density(propagator, v)?.scaled(kappa);
    let k_d = {
        let state = &generated.electronic_state;
        cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, options, &d)?
    };
    let k_hat = propagator.fock_to_mo(&k_d)?;
    // Term 1: the transported Fock's oo/vv blocks.
    let f = &leg.transported_fock;
    let mut term1 = f.mul(v)?;
    term1.add_scaled_assign(&v.mul(f)?, -1.0)?;
    let term1 = mask_vo(propagator, &term1);
    // Term 2: the rotation of the projection.
    let mut term2 = u.transpose().mul(&k_hat)?;
    term2.add_assign(&k_hat.mul(u)?)?;
    let term2 = mask_vo(propagator, &term2);
    // Term 3: the kernel's own geometry and density dependence, and the
    // rotated direction.
    let mut rotated = u.mul(v)?;
    rotated.add_assign(&v.mul(&u.transpose())?)?;
    let rotated_ao = c.mul(&rotated)?.mul(&c.transpose())?;
    let (delta_d, _) = split_symmetric_antisymmetric(&rotated_ao);
    let delta_d = delta_d.scaled(kappa);
    let mut m = kernel_geometry_sym.scaled(kappa);
    {
        let state = &generated.electronic_state;
        let potential = &generated.scc_potential;
        m.add_assign(&restricted_g_bilinear(
            state,
            potential,
            options,
            &d,
            &leg.density,
        )?)?;
    }
    {
        let state = &generated.electronic_state;
        m.add_assign(&cpscf_analytic_kernel_apply(
            state,
            &mut generated.scc_potential,
            options,
            &delta_d,
        )?)?;
    }
    let term3 = mask_vo(propagator, &propagator.fock_to_mo(&m)?);
    let mut out = term1;
    out.add_assign(&term2)?;
    out.add_assign(&term3)?;
    Ok(out)
}

/// `𝒜^{T,b}[V]` (theory §20 triplet arm, §20.6): the total geometry derivative
/// of a closed-shell TRIPLET operator of convention `kappa` at fixed amplitude
/// (`kappa = 2` for the TDA operator, `4` for the Casida `(A+B)^T` — the same
/// `κ = 2 → 4` doubling as the singlet entry, theory (20.9)/(20.14)):
///
/// ```text
///   𝒜^{T,b}[V] = [𝓕^b_vv V − V 𝓕^b_oo] + [U^{bᵀ}K̂^T + K̂^TU^b]_vo
///              + P_ov[ K^{T,(b)}[D_c] + g^T[D_c, P^b] + 𝒦^T[δ_bD_c] ],
///   D_c = κ·Sym(C_v V C_oᵀ), K̂^T = Cᵀ𝒦^T_unscaled[D_c]C,
///   δ_bD_c = κ·Sym(C(U^bV + VU^{bᵀ})Cᵀ),
///   𝒦^T[D_one-sided] = 2·[W + direct][Sym] (`kernel::apply_triplet_kernel`).
/// ```
///
/// `kernel_geometry_sym_triplet` is `K^{T,(b)}_unscaled[Sym(C_v V C_oᵀ)]`
/// (the α channel of `fock_p_directions_unrestricted` at `(P/2,P/2)` with
/// `(+D,−D)`, HALVED — i.e. the `K_unscaled` geometry at `Sym`, scaled by
/// `κ` here exactly like the singlet entry scales its `K^{(b)}[Sym]`; the
/// spike gates the α channel itself at rel 3.7e-12, ratio 4.0).
///
/// With `apply_triplet_kernel(Sym) = 2·K_unscaled[Sym]`, `K̂^T` is
/// `apply(Sym)·κ/2` and `K[δD_c]` is `apply(δSym)·κ/2`, landing on `D_c`
/// and `δD_c` respectively; `g^T[D_c, P^b]` is the mixed direct arm
/// (`triplet_g_mixed` on the unscaled direction, scaled by `κ`).
///
/// # Errors
/// Shape mismatches; a kernel action that fails.
#[allow(clippy::too_many_arguments)]
pub fn operator_geometry_derivative_triplet(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    leg: &CompletedLeg,
    v: &Matrix,
    kappa: f64,
    kernel_geometry_sym_triplet: &Matrix,
) -> Result<Matrix> {
    use super::kernel::apply_triplet_kernel;
    let norb = propagator.num_orbitals();
    if v.nrows() != norb || v.ncols() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "td_response::operator_geometry_derivative_triplet: V".to_string(),
            expected: format!("{norb}x{norb}"),
            actual: format!("{}x{}", v.nrows(), v.ncols()),
        });
    }
    let c = &propagator.orbital_coefficients;
    let u = &leg.rotation;
    // D_c = κ·Sym(C V Cᵀ) and its triplet kernel image K_unscaled[D_c] = apply(Sym)·κ/2.
    let d_sym = symmetric_transition_density(propagator, v)?;
    let d_c = d_sym.scaled(kappa);
    let k_d = {
        let state = &generated.electronic_state;
        apply_triplet_kernel(state, &generated.scc_potential, &d_sym, false)?.scaled(kappa / 2.0)
    };
    let k_hat = propagator.fock_to_mo(&k_d)?;
    // Term 1: the transported Fock's oo/vv blocks (same as singlet: ground-state Fock).
    let f = &leg.transported_fock;
    let mut term1 = f.mul(v)?;
    term1.add_scaled_assign(&v.mul(f)?, -1.0)?;
    let term1 = mask_vo(propagator, &term1);
    // Term 2: the rotation of the projection.
    let mut term2 = u.transpose().mul(&k_hat)?;
    term2.add_assign(&k_hat.mul(u)?)?;
    let term2 = mask_vo(propagator, &term2);
    // Term 3: κ·K^{T,(b)}_unscaled[Sym] (= K^{T,(b)}[D_c]) + g^T[D_c, P^b] + K[δD_c].
    let mut rotated = u.mul(v)?;
    rotated.add_assign(&v.mul(&u.transpose())?)?;
    let rotated_ao = c.mul(&rotated)?.mul(&c.transpose())?;
    let (delta_sym, _) = split_symmetric_antisymmetric(&rotated_ao);
    let k_delta = {
        let state = &generated.electronic_state;
        apply_triplet_kernel(state, &generated.scc_potential, &delta_sym, false)?
            .scaled(kappa / 2.0)
    };
    let mut m = kernel_geometry_sym_triplet.scaled(kappa);
    {
        let state = &generated.electronic_state;
        let potential = &generated.scc_potential;
        // Mixed triplet-charge: the direct arm (no mirror term, no VSH).
        // `triplet_g_mixed(Sym,P)` returns `2·[direct diff]` at `Sym`;
        // `g_unscaled[D_c,P]` with `D_c = κ·Sym` is `κ·[direct diff]`, i.e.
        // `mixed·κ/2` (κ = 2 for TDA needs no scaling, κ = 4 for `(A+B)^T`
        // needs ×2).
        let d_unscaled = d_c.scaled(1.0 / kappa);
        let mixed = super::third_derivative::triplet_g_mixed(
            state,
            potential,
            options,
            &d_unscaled,
            &leg.density,
        )?
        .scaled(kappa / 2.0);
        m.add_assign(&mixed)?;
    }
    m.add_assign(&k_delta)?;
    let term3 = mask_vo(propagator, &propagator.fock_to_mo(&m)?);
    let mut out = term1;
    out.add_assign(&term2)?;
    out.add_assign(&term3)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// The unrestricted (UHF-TDA) operator geometry derivative and amplitude response
// ---------------------------------------------------------------------------

/// `𝒜^{b,σ}[V^α, V^β]` (theory §20 open-shell arm, §14.1 per-spin form): the
/// total geometry derivative of the coupled UHF-TDA operator at fixed
/// amplitudes, one `vo` matrix per spin.
///
/// ```text
///   𝒜^{b,σ}[V] = [𝓕^{b,σ}_vv V^σ − V^σ 𝓕^{b,σ}_oo] + [U^{b,σᵀ}K̂^σ + K̂^σU^{b,σ}]_vo
///               + P_ov[ K^{σ,(b)}[D^α,D^β] + g^σ[D,P^b] + K^σ[δ_bD] ],
///   D^σ = Sym(C^σ V^σ C^{σᵀ}),  K̂^σ = C^{σᵀ}K^σ[D^α,D^β]C^σ,
///   δ_bD^σ = Sym(C^σ(U^{b,σ}Ṽ^σ + Ṽ^σU^{b,σᵀ})C^{σᵀ}).
/// ```
///
/// `legs` are the per-spin completed legs, `v` the per-spin amplitudes in the
/// `vo` `norb × norb` layout, `k_geo` the per-spin `K^{σ,(b)}[D]` (`[1,0]`
/// slot of `fock_p_directions_unrestricted`), `base`/`dirs` the spin-density
/// pairs for the kernel actions (`ucphf_analytic_kernel_apply`,
/// `unrestricted_g_bilinear`). Convention `κ = 1` per spin for the TDA
/// operator (`tda_sigma_uhf`), `κ = 2` per spin for the coupled CPHF
/// `(A+B)^UHF` operator (`δP = 2·Sym(C_v U C_oᵀ)` at `f = 1`; contrast
/// `KAPPA_CPHF_RESTRICTED = 4` at `f = 2`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn operator_geometry_derivative_uhf(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    system: &UcphfSystem,
    legs: [&CompletedLeg; 2],
    v: [&Matrix; 2],
    kappa: f64,
    k_geo: [&Matrix; 2],
    base_alpha: &Matrix,
    base_beta: &Matrix,
) -> Result<[Matrix; 2]> {
    use super::third_derivative::{SpinDensities, unrestricted_g_bilinear};
    use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
    let propagators = [&system.alpha, &system.beta];
    // D^σ = κ·Sym(C^σ V^σ C^{σᵀ}) and its coupled kernel image K̂^σ.
    let mut d_sym: Vec<Matrix> = Vec::with_capacity(2);
    for (propagator, vv) in propagators.iter().zip(v.iter()) {
        d_sym.push(symmetric_transition_density(propagator, vv)?.scaled(kappa));
    }
    let (k_alpha, k_beta) = {
        let state = &generated.electronic_state;
        ucphf_analytic_kernel_apply(
            state,
            &mut generated.scc_potential,
            options,
            base_alpha,
            base_beta,
            &d_sym[0],
            &d_sym[1],
        )?
    };
    let k_hat = [k_alpha, k_beta];
    // g^σ[D, P^b].
    let (g_alpha, g_beta) = {
        let state = &generated.electronic_state;
        let potential = &generated.scc_potential;
        unrestricted_g_bilinear(
            state,
            potential,
            options,
            SpinDensities {
                alpha: base_alpha,
                beta: base_beta,
            },
            SpinDensities {
                alpha: &d_sym[0],
                beta: &d_sym[1],
            },
            SpinDensities {
                alpha: &legs[0].density,
                beta: &legs[1].density,
            },
        )?
    };
    let g_pair = [g_alpha, g_beta];
    let mut out: Vec<Matrix> = Vec::with_capacity(2);
    for s in 0..2 {
        let propagator = propagators[s];
        let leg = legs[s];
        let vv = v[s];
        let norb = propagator.num_orbitals();
        if vv.nrows() != norb || vv.ncols() != norb {
            return Err(GxtbError::DimensionMismatch {
                context: format!("td_response::operator_geometry_derivative_uhf: V^{s}"),
                expected: format!("{norb}x{norb}"),
                actual: format!("{}x{}", vv.nrows(), vv.ncols()),
            });
        }
        let c = &propagator.orbital_coefficients;
        let u = &leg.rotation;
        let k_hat_mo = propagator.fock_to_mo(&k_hat[s])?;
        // Term 1: transported Fock oo/vv blocks.
        let f = &leg.transported_fock;
        let mut term1 = f.mul(vv)?;
        term1.add_scaled_assign(&vv.mul(f)?, -1.0)?;
        let term1 = mask_vo(propagator, &term1);
        // Term 2: rotation of the projection.
        let mut term2 = u.transpose().mul(&k_hat_mo)?;
        term2.add_assign(&k_hat_mo.mul(u)?)?;
        let term2 = mask_vo(propagator, &term2);
        // Term 3: kernel geometry + density dependence + rotated direction.
        let mut rotated = u.mul(vv)?;
        rotated.add_assign(&vv.mul(&u.transpose())?)?;
        let rotated_ao = c.mul(&rotated)?.mul(&c.transpose())?;
        let (delta_one, _) = split_symmetric_antisymmetric(&rotated_ao);
        let mut m = k_geo[s].scaled(kappa);
        m.add_assign(&g_pair[s])?;
        // K^σ[δ_bD^α, δ_bD^β]: build both rotated directions (κ-scaled), apply coupled kernel.
        let mut delta_pair: Vec<Matrix> = Vec::with_capacity(2);
        for t in 0..2 {
            let prop_t = propagators[t];
            let v_t = v[t];
            let leg_t = legs[t];
            let ct = &prop_t.orbital_coefficients;
            let ut = &leg_t.rotation;
            let mut rot_t = ut.mul(v_t)?;
            rot_t.add_assign(&v_t.mul(&ut.transpose())?)?;
            let ao_t = ct.mul(&rot_t)?.mul(&ct.transpose())?;
            let (sym_t, _) = split_symmetric_antisymmetric(&ao_t);
            delta_pair.push(sym_t.scaled(kappa));
        }
        {
            let state = &generated.electronic_state;
            let (kd_a, kd_b) = ucphf_analytic_kernel_apply(
                state,
                &mut generated.scc_potential,
                options,
                base_alpha,
                base_beta,
                &delta_pair[0],
                &delta_pair[1],
            )?;
            m.add_assign(if s == 0 { &kd_a } else { &kd_b })?;
        }
        // Silence unused delta_one (kept for the symmetric derivation record).
        let _ = delta_one;
        let term3 = mask_vo(propagator, &propagator.fock_to_mo(&m)?);
        let mut total = term1;
        total.add_assign(&term2)?;
        total.add_assign(&term3)?;
        out.push(total);
    }
    Ok([out.remove(0), out.remove(0)])
}

/// Reorthogonalize once to remove roundoff parallel to the reference,
/// including when the original vector is almost a multiple of the root.
fn project_tda_root(vector: &mut [f64], root: &[f64]) {
    let squared_norm: f64 = root.iter().map(|value| value * value).sum();
    for _ in 0..2 {
        let overlap = vector.iter().zip(root).map(|(a, b)| a * b).sum::<f64>() / squared_norm;
        for (value, &component) in vector.iter_mut().zip(root) {
            *value -= overlap * component;
        }
    }
}

/// Normalize a projected forcing before the iterative linear solve. The
/// response scales with this norm; relative convergence does not.
fn normalize_tda_rhs(rhs: &mut [f64]) -> f64 {
    let norm = rhs.iter().fold(0.0_f64, |n, &v| n.hypot(v));
    if norm > 0.0 {
        for v in rhs {
            *v /= norm;
        }
    }
    norm
}

fn tda_residual(applied: &[f64], normalized_rhs: &[f64]) -> f64 {
    applied
        .iter()
        .zip(normalized_rhs)
        .fold(0.0_f64, |norm, (a, b)| norm.hypot(a - b))
}

/// The per-spin amplitude response of one UHF-TDA root along one coordinate
/// (theory §20 open-shell arm): `(𝒜_UHF − ω)X^{b} = −P_⊥(𝒜^{b}X)`,
/// `XᵀX^{b} = 0` over the combined `α ⊕ β` space, `ω^{b} = Xᵀ𝒜^{b}X`.
#[derive(Clone, Debug)]
pub struct UhfAmplitudeResponse {
    /// `X^{b,α}`, `X^{b,β}` in the `vo` layouts, orthogonal to `X`.
    pub amplitudes: [Matrix; 2],
    /// `ω^{b}` by the `U^{b}` route (no Z-vector).
    pub omega_derivative: f64,
    /// `‖(𝒜 − ω)X^{b} + P_⊥𝒜^{b}X‖ / ‖P_⊥𝒜^{b}X‖` at exit.
    pub residual: f64,
    /// Operator applications taken.
    pub iterations: usize,
    /// `residual ≤ config.accept_residual` (design §2.2).
    pub converged: bool,
    /// `|XᵀX^{b}|` over the combined space, measured.
    pub orthogonality: f64,
    /// The `WARNING [cpscf]` lines of this solve.
    pub warnings: Vec<String>,
}

/// Solve the coupled linearized UHF-TDA eigenproblem for `X^{b}` on `X^⊥`.
///
/// `x` is the unit-normalized root per spin in the `vo` layout, `omega` its
/// energy, `k_geo` the per-spin `K^{σ,(b)}[D]` objects. The operator
/// `𝒜_UHF − ω` is singular along `X` and positive definite on `X^⊥` for the
/// lowest root (`lowest_root = true`); above it the operator is INDEFINITE
/// there and the solve is the projected split-preconditioned MINRES the
/// closed-shell TDA higher roots use ([`projected_minres`], theory §20.8).
/// The lowest root runs projected CG with the
/// per-spin Jacobi preconditioner `P_⊥ diag(|Δε^σ − ω|)⁻¹ P_⊥`; a
/// non-positive curvature is an error (the chi-wave beta-pi rotation on e.g.
/// OH goes indefinite here — correct physics, not a gap — so 2Pi cases are
/// avoided as fixtures).
#[allow(clippy::too_many_arguments)]
pub(crate) fn uhf_amplitude_geometry_response(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    system: &UcphfSystem,
    alpha_space: &super::tda::OvSpace,
    beta_space: &super::tda::OvSpace,
    legs: [&CompletedLeg; 2],
    x: [&Matrix; 2],
    omega: f64,
    lowest_root: bool,
    k_geo: [&Matrix; 2],
    base_alpha: &Matrix,
    base_beta: &Matrix,
    config: &ResponseSolverConfig,
) -> Result<UhfAmplitudeResponse> {
    config.validate()?;
    let norb_alpha = system.alpha.num_orbitals();
    let norb_beta = system.beta.num_orbitals();
    let x_flat_alpha = alpha_space.flatten(x[0]);
    let x_flat_beta = beta_space.flatten(x[1]);
    let mut x_flat = x_flat_alpha.clone();
    x_flat.extend_from_slice(&x_flat_beta);
    let norm2: f64 = x_flat.iter().map(|v| v * v).sum();
    if !((norm2 - 1.0).abs() <= 1.0e-8) {
        return Err(GxtbError::InvalidInput(format!(
            "td_response: the UHF-TDA root must be unit-normalized (XᵀX = {norm2:.12e})"
        )));
    }
    // 𝒜^{b}X and ω^{b} (TDA convention κ = 1 per spin).
    let ax = operator_geometry_derivative_uhf(
        generated, options, system, legs, x, 1.0, k_geo, base_alpha, base_beta,
    )?;
    let ax_flat_alpha = alpha_space.flatten(&ax[0]);
    let ax_flat_beta = beta_space.flatten(&ax[1]);
    let mut ax_flat = ax_flat_alpha.clone();
    ax_flat.extend_from_slice(&ax_flat_beta);
    let omega_derivative: f64 = x_flat.iter().zip(ax_flat.iter()).map(|(a, b)| a * b).sum();
    let project = |v: &mut [f64]| project_tda_root(v, &x_flat);
    let mut rhs: Vec<f64> = ax_flat.iter().map(|v| -v).collect();
    project(&mut rhs);
    let rhs_scale = normalize_tda_rhs(&mut rhs);
    let b_norm = 1.0;
    let dim_alpha = alpha_space.dim();
    let dim_beta = beta_space.dim();
    let dim = dim_alpha + dim_beta;
    let floor = config.preconditioner_floor;
    let mut precond = Vec::with_capacity(dim);
    for gap in alpha_space.gaps.iter().chain(beta_space.gaps.iter()) {
        precond.push(1.0 / (gap - omega).abs().max(floor));
    }
    let mut warnings = Vec::new();
    let label = if lowest_root {
        format!(
            "UHF-TDA amplitude response (coordinate {})",
            legs[0].coordinate
        )
    } else {
        format!(
            "UHF-TDA-MINRES amplitude response (coordinate {})",
            legs[0].coordinate
        )
    };
    if rhs_scale == 0.0 {
        return Ok(UhfAmplitudeResponse {
            amplitudes: [
                Matrix::zeros(norb_alpha, norb_alpha),
                Matrix::zeros(norb_beta, norb_beta),
            ],
            omega_derivative,
            residual: 0.0,
            iterations: 0,
            converged: true,
            orthogonality: 0.0,
            warnings,
        });
    }
    if !lowest_root {
        // Above the lowest root `𝒜_UHF − ω` is INDEFINITE on `X^⊥` (a negative
        // curvature direction near every lower root), so the projected CG
        // below does not apply: the same projected split-preconditioned
        // MINRES as the closed-shell TDA higher roots (theory §20.8), over the
        // combined α ⊕ β space, removing ONLY the root itself.
        let split: Vec<f64> = alpha_space
            .gaps
            .iter()
            .chain(beta_space.gaps.iter())
            .map(|gap| 1.0 / (gap - omega).abs().max(floor).sqrt())
            .collect();
        let mut b_hat: Vec<f64> = rhs.iter().zip(split.iter()).map(|(a, s)| a * s).collect();
        project(&mut b_hat);
        let mut shifted_apply = |v: &[f64]| -> Result<Vec<f64>> {
            let state = &generated.electronic_state;
            let mut sigma = super::tda::tda_sigma_uhf(
                state,
                &mut generated.scc_potential,
                options,
                system,
                alpha_space,
                beta_space,
                base_alpha,
                base_beta,
                v,
            )?;
            for (s, vk) in sigma.iter_mut().zip(v.iter()) {
                *s -= omega * vk;
            }
            Ok(sigma)
        };
        let ProjectedMinres {
            solution: mut u,
            residual,
            iterations,
            converged,
            warnings,
        } = projected_minres(
            &mut shifted_apply,
            &x_flat,
            &split,
            &rhs,
            &b_hat,
            b_norm,
            config,
            &label,
        )?;
        for v in &mut u {
            *v *= rhs_scale;
        }
        let orthogonality: f64 = u
            .iter()
            .zip(x_flat.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>()
            .abs();
        let (u_alpha, u_beta) = u.split_at(dim_alpha);
        return Ok(UhfAmplitudeResponse {
            amplitudes: [
                alpha_space.unflatten(u_alpha, norb_alpha),
                beta_space.unflatten(u_beta, norb_beta),
            ],
            omega_derivative,
            residual,
            iterations,
            converged,
            orthogonality,
            warnings,
        });
    }
    let mut apply = |v: &[f64]| -> Result<Vec<f64>> {
        let state = &generated.electronic_state;
        let mut sigma = super::tda::tda_sigma_uhf(
            state,
            &mut generated.scc_potential,
            options,
            system,
            alpha_space,
            beta_space,
            base_alpha,
            base_beta,
            v,
        )?;
        for (s, vk) in sigma.iter_mut().zip(v.iter()) {
            *s -= omega * vk;
        }
        project(&mut sigma);
        Ok(sigma)
    };
    let mut u = vec![0.0; dim];
    let mut r = rhs.clone();
    let mut z: Vec<f64> = r.iter().zip(precond.iter()).map(|(a, b)| a * b).collect();
    project(&mut z);
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
    let mut iterations = 0;
    while iterations < config.max_iterations {
        let ap = apply(&p)?;
        iterations += 1;
        let pap: f64 = p.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
        if !(pap > 0.0) {
            let residual = tda_residual(&apply(&u)?, &rhs);
            if residual <= config.accept_residual {
                break;
            }
            return Err(GxtbError::InvalidInput(format!(
                "{label}: non-positive curvature ⟨p, (𝒜_UHF − ω)p⟩ = {pap:.3e} on X^⊥ at CG step \
                 {iterations}, true relative residual {residual:.3e}; the root is not the lowest of a stable reference (or the TD \
                 spectrum is not converged), and the projected CG is not applicable"
            )));
        }
        let alpha = rz / pap;
        for k in 0..dim {
            u[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        let residual = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !residual.is_finite() || residual > config.divergence_factor {
            return Err(GxtbError::InvalidInput(format!(
                "{label}: the projected CG diverged (relative residual {residual:.3e} at step \
                 {iterations})"
            )));
        }
        if residual <= config.tolerance {
            break;
        }
        z = r.iter().zip(precond.iter()).map(|(a, b)| a * b).collect();
        project(&mut z);
        let rz_new: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
        let beta = rz_new / rz;
        rz = rz_new;
        for k in 0..dim {
            p[k] = z[k] + beta * p[k];
        }
    }
    let residual = tda_residual(&apply(&u)?, &rhs);
    let mut converged = residual <= config.tolerance;
    if !converged {
        if residual <= config.accept_residual {
            converged = true;
            warnings.push(format!(
                "WARNING [cpscf] {label}: loosely converged, relative residual {residual:.3e} \
                 after {iterations} steps (tolerance {:.1e})",
                config.tolerance
            ));
        } else {
            warnings.push(format!(
                "WARNING [cpscf] {label}: NOT converged, relative residual {residual:.3e} after \
                 {iterations} steps (accept threshold {:.1e}); the response is returned as is",
                config.accept_residual
            ));
        }
    }
    project(&mut u);
    for v in &mut u {
        *v *= rhs_scale;
    }
    let orthogonality: f64 = u
        .iter()
        .zip(x_flat.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        .abs();
    let (u_alpha, u_beta) = u.split_at(dim_alpha);
    Ok(UhfAmplitudeResponse {
        amplitudes: [
            alpha_space.unflatten(u_alpha, norb_alpha),
            beta_space.unflatten(u_beta, norb_beta),
        ],
        omega_derivative,
        residual,
        iterations,
        converged,
        orthogonality,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// The amplitude response
// ---------------------------------------------------------------------------

/// The amplitude response of one TDA root along one coordinate (theory
/// (20.8)).
#[derive(Clone, Debug)]
pub struct AmplitudeResponse {
    /// `X^b` in the `vo` `norb × norb` layout, orthogonal to `X`.
    pub amplitude: Matrix,
    /// `ω^b = Xᵀ𝒜^bX` — the excitation-energy gradient by the `U^b` route.
    pub omega_derivative: f64,
    /// `‖(𝒜 − ω)X^b + P_⊥𝒜^bX‖ / ‖P_⊥𝒜^bX‖` at exit.
    pub residual: f64,
    /// Operator applications taken.
    pub iterations: usize,
    /// `residual ≤ config.accept_residual` (design §2.2 convergence policy:
    /// an unconverged-but-finite solve is RETURNED with `false`).
    pub converged: bool,
    /// `|XᵀX^b|` — the normalization constraint, measured.
    pub orthogonality: f64,
    /// The `WARNING [cpscf]` lines of this solve (empty when clean).
    pub warnings: Vec<String>,
}

/// Solve the linearized TDA eigenproblem for `X^b` on `X^⊥`:
/// `(𝒜 − ω) X^b = −P_⊥(𝒜^b X)`, `XᵀX^b = 0`, and return `ω^b = Xᵀ𝒜^bX`.
///
/// `x` is the unit-normalized root in the `vo` layout; `omega` its
/// excitation energy; `kernel_geometry_sym` is `K^{(b)}[Sym(C_v X C_oᵀ)]`
/// (`response::kernel_jet`, `[1, 0]` slot) for singlets and the spin-embedded
/// `K^{T,(b)}[D_c]` (α channel at `(P/2,P/2)` with `(+D,−D)`) for triplets.
/// The operator `𝒜 − ω` is
/// singular along `X` and positive definite on `X^⊥` for the LOWEST root;
/// `lowest_root` must be `true` today (a higher root is indefinite there and
/// refused naming `IndefiniteStrategy`). Preconditioned conjugate gradients
/// with the projected Jacobi preconditioner `P_⊥ diag(|Δε − ω|)⁻¹ P_⊥`; a
/// non-positive curvature is an error (the operator is not what the
/// derivation assumed), a finite but unconverged solve is returned with
/// `converged = false` and a warning.
///
/// # Errors
/// A higher root, a non-finite or diverging iteration, shape mismatches
/// (singlet and triplet TDA lowest roots are both in scope; the triplet
/// entry takes the spin-embedded `K^{T,(b)}[D_c]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn amplitude_geometry_response(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    space: &OvSpace,
    spin: TdSpin,
    leg: &CompletedLeg,
    x: &Matrix,
    omega: f64,
    lowest_root: bool,
    kernel_geometry_sym: &Matrix,
    config: &ResponseSolverConfig,
) -> Result<AmplitudeResponse> {
    amplitude_geometry_response_in_complement(
        generated,
        options,
        propagator,
        space,
        spin,
        leg,
        x,
        omega,
        lowest_root,
        kernel_geometry_sym,
        None,
        config,
    )
}

/// Use the complement of the complete lowest spectral subspace when it is degenerate.
#[allow(clippy::too_many_arguments)]
pub(crate) fn amplitude_geometry_response_in_complement(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    space: &OvSpace,
    spin: TdSpin,
    leg: &CompletedLeg,
    x: &Matrix,
    omega: f64,
    lowest_root: bool,
    kernel_geometry_sym: &Matrix,
    manifold: Option<&[Vec<f64>]>,
    config: &ResponseSolverConfig,
) -> Result<AmplitudeResponse> {
    // Triplet TDA is in scope (the triplet arm of (20.9),
    // `operator_geometry_derivative_triplet` with the spin-embedded
    // `K^{T,(b)}[D_c]`); higher roots stay refused below.
    if !lowest_root {
        return Err(GxtbError::NotImplemented {
            feature: "the amplitude geometry response of a root above the lowest: `𝒜 − ω` is \
                      indefinite on `X^⊥` there and the projected CG assumes positive \
                      curvature"
                .to_string(),
            stage:
                "the excited-state Hessian: higher roots (design §2.2 IndefiniteStrategy::Minres)"
                    .to_string(),
        });
    }
    config.validate()?;
    let norb = propagator.num_orbitals();
    let x_flat = space.flatten(x);
    let norm2: f64 = x_flat.iter().map(|v| v * v).sum();
    if !((norm2 - 1.0).abs() <= 1.0e-8) {
        return Err(GxtbError::InvalidInput(format!(
            "td_response: the TDA root must be unit-normalized (XᵀX = {norm2:.12e})"
        )));
    }
    // 𝒜^b X and ω^b (singlet vs triplet arm; the triplet entry takes
    // `K^{T,(b)}_unscaled[Sym]` — the spin-embedded α channel HALVED — scaled
    // by `κ` inside, exactly like the singlet entry).
    let ax = match spin {
        TdSpin::Singlet => operator_geometry_derivative(
            generated,
            options,
            propagator,
            leg,
            x,
            KAPPA_TDA_SINGLET,
            kernel_geometry_sym,
        )?,
        TdSpin::Triplet => operator_geometry_derivative_triplet(
            generated,
            options,
            propagator,
            leg,
            x,
            KAPPA_TDA_SINGLET,
            kernel_geometry_sym,
        )?,
    };
    let ax_flat = space.flatten(&ax);
    let omega_derivative: f64 = x_flat.iter().zip(ax_flat.iter()).map(|(a, b)| a * b).sum();
    let project = |v: &mut [f64]| {
        if let Some(manifold) = manifold {
            for root in manifold {
                project_tda_root(v, root);
            }
        } else {
            project_tda_root(v, &x_flat);
        }
    };
    let mut rhs: Vec<f64> = ax_flat.iter().map(|v| -v).collect();
    project(&mut rhs);
    let rhs_scale = normalize_tda_rhs(&mut rhs);
    let dim = rhs.len();
    let floor = config.preconditioner_floor;
    let precond: Vec<f64> = space
        .gaps
        .iter()
        .map(|gap| 1.0 / (gap - omega).abs().max(floor))
        .collect();
    let mut warnings = Vec::new();
    let label = format!("TDA amplitude response (coordinate {})", leg.coordinate);
    if rhs_scale == 0.0 {
        return Ok(AmplitudeResponse {
            amplitude: Matrix::zeros(norb, norb),
            omega_derivative,
            residual: 0.0,
            iterations: 0,
            converged: true,
            orthogonality: 0.0,
            warnings,
        });
    }
    let mut apply = |v: &[f64]| -> Result<Vec<f64>> {
        let state = &generated.electronic_state;
        let mut sigma = tda_sigma(
            state,
            &mut generated.scc_potential,
            options,
            propagator,
            space,
            spin,
            false,
            v,
        )?;
        for (s, vk) in sigma.iter_mut().zip(v.iter()) {
            *s -= omega * vk;
        }
        project(&mut sigma);
        Ok(sigma)
    };
    let mut u = vec![0.0; dim];
    let mut r = rhs.clone();
    let mut z: Vec<f64> = r.iter().zip(precond.iter()).map(|(a, b)| a * b).collect();
    project(&mut z);
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
    let mut iterations = 0;
    while iterations < config.max_iterations {
        let ap = apply(&p)?;
        iterations += 1;
        let pap: f64 = p.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
        if !(pap > 0.0) {
            let residual = tda_residual(&apply(&u)?, &rhs);
            if residual <= config.accept_residual {
                break;
            }
            return Err(GxtbError::InvalidInput(format!(
                "{label}: non-positive curvature ⟨p, (𝒜 − ω)p⟩ = {pap:.3e} on X^⊥ at CG step \
                 {iterations}, true relative residual {residual:.3e}; the root is not the lowest of a stable reference (or the TD \
                 spectrum is not converged), and the projected CG is not applicable"
            )));
        }
        let alpha = rz / pap;
        for k in 0..dim {
            u[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        let residual = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !residual.is_finite() || residual > config.divergence_factor {
            return Err(GxtbError::InvalidInput(format!(
                "{label}: the projected CG diverged (relative residual {residual:.3e} at step \
                 {iterations})"
            )));
        }
        if residual <= config.tolerance {
            break;
        }
        z = r.iter().zip(precond.iter()).map(|(a, b)| a * b).collect();
        project(&mut z);
        let rz_new: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
        let beta = rz_new / rz;
        rz = rz_new;
        for k in 0..dim {
            p[k] = z[k] + beta * p[k];
        }
    }
    let residual = tda_residual(&apply(&u)?, &rhs);
    let mut converged = residual <= config.tolerance;
    if !converged {
        if residual <= config.accept_residual {
            converged = true;
            warnings.push(format!(
                "WARNING [cpscf] {label}: loosely converged, relative residual {residual:.3e} \
                 after {iterations} steps (tolerance {:.1e})",
                config.tolerance
            ));
        } else {
            warnings.push(format!(
                "WARNING [cpscf] {label}: NOT converged, relative residual {residual:.3e} after \
                 {iterations} steps (accept threshold {:.1e}); the response is returned as is",
                config.accept_residual
            ));
        }
    }
    project(&mut u);
    for v in &mut u {
        *v *= rhs_scale;
    }
    let overlap = |root: &[f64]| {
        u.iter()
            .zip(root.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>()
            .abs()
    };
    let orthogonality = match manifold {
        Some(manifold) => manifold
            .iter()
            .map(|root| overlap(root))
            .fold(0.0, f64::max),
        None => overlap(&x_flat),
    };
    Ok(AmplitudeResponse {
        amplitude: space.unflatten(&u, norb),
        omega_derivative,
        residual,
        iterations,
        converged,
        orthogonality,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// The amplitude response above the lowest root (MINRES)
// ---------------------------------------------------------------------------

/// Solve the linearized TDA eigenproblem for `X^b` of a root ABOVE the
/// lowest (theory §20.8): `(𝒜 − ω_k) X^b = −P_⊥(𝒜^b X_k)` with `P_⊥`
/// removing ONLY `X_k` itself (the normalization `X_kᵀX^b = 0`).
///
/// `𝒜 − ω_k` is INDEFINITE on that complement — it has a negative curvature
/// direction close to every lower root (`(𝒜−ω_k)X_j = (ω_j−ω_k)X_j`) — so the
/// projected CG of [`amplitude_geometry_response`] is not applicable (its
/// curvature guard fires by design). This runs MINRES instead: the Lanczos
/// basis is built explicitly with the same projected `(𝒜 − ω_k)` apply and
/// the same Jacobi preconditioner in split form (`Â = (P S P)(𝒜−ω_k)(P S P)`,
/// `S_ii² = precond_i`), and the minimizer of `‖β₁e₁ − T̄y‖` over the
/// Krylov space is taken in the small dense system (Givens QR rebuilt per
/// step — `O(m²)` in the subspace dimension, negligible beside the operator
/// applies).
///
/// The lower roots are DELIBERATELY left inside the space: `X_jᵀX^b =
/// ⟨X_j|𝒜^b|X_k⟩/(ω_k−ω_j)` is ordinary non-degenerate perturbation theory,
/// not a gauge choice — projecting it out would answer a different equation
/// from the one the finite-difference reference differentiates. Only the
/// root's own direction is removed (normalization).
///
/// # Errors
/// The triplet arm (the excited-state Hessian triplet), a non-finite or diverging
/// iteration, shape mismatches. A Lanczos breakdown (`β ≈ 0`) is an exact
/// solution in the Krylov space, not an error.
#[allow(clippy::too_many_arguments)]
pub(crate) fn amplitude_geometry_response_minres(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    space: &OvSpace,
    spin: TdSpin,
    leg: &CompletedLeg,
    x: &Matrix,
    omega: f64,
    kernel_geometry_sym: &Matrix,
    config: &ResponseSolverConfig,
) -> Result<AmplitudeResponse> {
    if spin != TdSpin::Singlet {
        return Err(GxtbError::NotImplemented {
            feature: "the TDA amplitude geometry response of a TRIPLET root above the lowest \
                      (the triplet kernel arm comes first)"
                .to_string(),
            stage: "the excited-state Hessian triplet (design §10, theory §20.6)".to_string(),
        });
    }
    config.validate()?;
    let norb = propagator.num_orbitals();
    if x.nrows() != norb || x.ncols() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "td_response: MINRES amplitude root layout".to_string(),
            expected: format!("{norb}x{norb}"),
            actual: format!("{}x{}", x.nrows(), x.ncols()),
        });
    }
    let x_flat = space.flatten(x);
    let norm2: f64 = x_flat.iter().map(|v| v * v).sum();
    if !((norm2 - 1.0).abs() <= 1.0e-8) {
        return Err(GxtbError::InvalidInput(format!(
            "td_response: the MINRES TDA root must be unit-normalized (XᵀX = {norm2:.12e})"
        )));
    }
    // 𝒜^b X and ω^b — identical to the CG route.
    let ax = operator_geometry_derivative(
        generated,
        options,
        propagator,
        leg,
        x,
        KAPPA_TDA_SINGLET,
        kernel_geometry_sym,
    )?;
    let ax_flat = space.flatten(&ax);
    let omega_derivative: f64 = x_flat.iter().zip(ax_flat.iter()).map(|(a, b)| a * b).sum();
    // The projector removes ONLY the root itself (normalization); lower
    // roots stay inside the space with their perturbative components.
    let project = |v: &mut [f64]| project_tda_root(v, &x_flat);
    let mut rhs: Vec<f64> = ax_flat.iter().map(|v| -v).collect();
    project(&mut rhs);
    let floor = config.preconditioner_floor;
    // Restrict the diagonal positive Jacobi split S to the root complement.
    let split: Vec<f64> = space
        .gaps
        .iter()
        .map(|gap| 1.0 / (gap - omega).abs().max(floor).sqrt())
        .collect();
    let rhs_scale = normalize_tda_rhs(&mut rhs);
    let mut b_hat: Vec<f64> = rhs.iter().zip(split.iter()).map(|(a, s)| a * s).collect();
    project(&mut b_hat);
    let b_norm = 1.0;
    let label = format!(
        "TDA-MINRES amplitude response (coordinate {})",
        leg.coordinate
    );
    if rhs_scale == 0.0 {
        return Ok(AmplitudeResponse {
            amplitude: Matrix::zeros(norb, norb),
            omega_derivative,
            residual: 0.0,
            iterations: 0,
            converged: true,
            orthogonality: 0.0,
            warnings: Vec::new(),
        });
    }
    // (𝒜 − ω_k)v, unprojected and unpreconditioned: the helper applies the
    // split preconditioner and the projector around it.
    let mut shifted_apply = |v: &[f64]| -> Result<Vec<f64>> {
        let state = &generated.electronic_state;
        let mut sigma = tda_sigma(
            state,
            &mut generated.scc_potential,
            options,
            propagator,
            space,
            spin,
            false,
            v,
        )?;
        for (s, vk) in sigma.iter_mut().zip(v.iter()) {
            *s -= omega * vk;
        }
        Ok(sigma)
    };
    let ProjectedMinres {
        solution: mut u_flat,
        residual,
        iterations,
        converged,
        warnings,
    } = projected_minres(
        &mut shifted_apply,
        &x_flat,
        &split,
        &rhs,
        &b_hat,
        b_norm,
        config,
        &label,
    )?;
    for v in &mut u_flat {
        *v *= rhs_scale;
    }
    let orthogonality: f64 = u_flat
        .iter()
        .zip(x_flat.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        .abs();
    Ok(AmplitudeResponse {
        amplitude: space.unflatten(&u_flat, norb),
        omega_derivative,
        residual,
        iterations,
        converged,
        orthogonality,
        warnings,
    })
}

/// The outcome of [`projected_minres`].
pub(crate) struct ProjectedMinres {
    /// The solution `u = S·V·y`, projected onto `X^⊥`.
    pub(crate) solution: Vec<f64>,
    /// The TRUE relative residual `‖P(𝒜−ω)u − b‖/‖b‖`, one explicit apply.
    pub(crate) residual: f64,
    /// Operator applications inside the Lanczos loop.
    pub(crate) iterations: usize,
    /// design §2.2 verdict on the TRUE residual.
    pub(crate) converged: bool,
    /// The `WARNING [cpscf]` lines of this solve.
    pub(crate) warnings: Vec<String>,
}

/// MINRES on the projected, split-preconditioned operator
/// `Â = (P S P)(𝒜−ω)(P S P)` (theory §20.8), shared by the closed-shell TDA
/// higher-root amplitude response and its UHF twin. `shifted_apply(v)`
/// returns `(𝒜 − ω)v` UNPROJECTED; `x_flat` is the unit root the projector
/// `P = 1 − x xᵀ` removes (and ONLY it: lower roots stay in the space);
/// `split` the diagonal `S`; `rhs` the projected right-hand side, `b_hat =
/// P·S·rhs` and `b_norm = ‖rhs‖ > 0`.
///
/// The Lanczos basis is built explicitly and the minimizer of
/// `‖β₁e₁ − T̄y‖` taken in the small dense system (Givens QR rebuilt per
/// step, `O(m²)`). The loop stops on the PRECONDITIONED residual; the
/// reported one is the TRUE residual, measured by one explicit apply, so
/// the CG and MINRES routes are compared like with like.
///
/// The symmetric minimum-residual iteration is described by
/// [Paige and Saunders (1975)](https://doi.org/10.1137/0712047). Here the
/// projected operator and right-hand side define the physical response system.
/// The final residual is evaluated in that system after restoring the perturbation scale.
///
/// # Errors
/// A non-finite or diverging iteration, a numerically singular Krylov solve,
/// or an error from the shifted operator.
#[allow(clippy::too_many_arguments)]
pub(crate) fn projected_minres(
    shifted_apply: &mut dyn FnMut(&[f64]) -> Result<Vec<f64>>,
    x_flat: &[f64],
    split: &[f64],
    rhs: &[f64],
    b_hat: &[f64],
    b_norm: f64,
    config: &ResponseSolverConfig,
    label: &str,
) -> Result<ProjectedMinres> {
    let dim = rhs.len();
    let project = |v: &mut [f64]| project_tda_root(v, x_flat);
    let mut apply_hat = |v_hat: &[f64]| -> Result<Vec<f64>> {
        let mut v: Vec<f64> = v_hat.iter().zip(split.iter()).map(|(a, s)| a * s).collect();
        // A diagonal split need not preserve the orthogonal complement.
        // Restrict the split on both sides of the physical operator.
        project(&mut v);
        let mut sigma = shifted_apply(&v)?;
        project(&mut sigma);
        for (s, sv) in sigma.iter_mut().zip(split.iter()) {
            *s *= sv;
        }
        project(&mut sigma);
        Ok(sigma)
    };
    let mut warnings = Vec::new();
    let beta1 = b_hat.iter().map(|v| v * v).sum::<f64>().sqrt();
    // Lanczos basis V (columns), tridiagonal T (alphas/betas).
    let mut v_basis: Vec<Vec<f64>> = vec![b_hat.iter().map(|v| v / beta1).collect()];
    let mut alphas: Vec<f64> = Vec::new();
    let mut betas: Vec<f64> = vec![beta1];
    let mut iterations = 0;
    // The Lanczos recursion's own stopping flag: it measures the
    // PRECONDITIONED residual. `converged` (the reported one) is decided from
    // the true residual after the loop; the two are kept apart on purpose.
    let mut precond_converged = false;
    // Small-dense least squares min ‖β₁e₁ − T̄y‖ by Givens QR rebuilt per
    // step; returns (y, residual norm).
    let solve_ls = |alphas: &[f64], betas: &[f64]| -> Result<(Vec<f64>, f64)> {
        let m = alphas.len();
        // T̄ is (m+1) × m: diagonal alphas, sub/super-diagonal betas[1..].
        let mut r = vec![vec![0.0; m]; m + 1];
        for j in 0..m {
            r[j][j] = alphas[j];
            r[j + 1][j] = betas[j + 1];
            if j > 0 {
                r[j - 1][j] = betas[j];
            }
        }
        let mut rhs_q = vec![0.0; m + 1];
        rhs_q[0] = betas[0];
        for j in 0..m {
            // Zero r[j+1][j] with rows j, j+1.
            let (a, b) = (r[j][j], r[j + 1][j]);
            let hyp = a.hypot(b);
            if hyp == 0.0 {
                continue;
            }
            let (c, s) = (a / hyp, b / hyp);
            for k in j..m {
                let (x0, x1) = (r[j][k], r[j + 1][k]);
                r[j][k] = c * x0 + s * x1;
                r[j + 1][k] = -s * x0 + c * x1;
            }
            let (y0, y1) = (rhs_q[j], rhs_q[j + 1]);
            rhs_q[j] = c * y0 + s * y1;
            rhs_q[j + 1] = -s * y0 + c * y1;
        }
        let scale = r.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
        let rank_resolution = f64::EPSILON * m as f64 * scale;
        let mut y = vec![0.0; m];
        for j in (0..m).rev() {
            let pivot = r[j][j];
            if !pivot.is_finite() || pivot.abs() <= rank_resolution {
                return Err(GxtbError::InvalidInput(format!(
                    "{label}: the projected amplitude equation is numerically singular \
                     (Lanczos QR pivot {pivot:.3e} at resolution {rank_resolution:.3e}); \
                     a degenerate excitation may require coupled-state derivatives"
                )));
            }
            let mut acc = rhs_q[j];
            for k in (j + 1)..m {
                acc -= r[j][k] * y[k];
            }
            y[j] = acc / pivot;
        }
        Ok((y, rhs_q[m].abs()))
    };
    let mut y_best: Vec<f64> = Vec::new();
    while iterations < config.max_iterations {
        let j = v_basis.len() - 1;
        let mut w = apply_hat(&v_basis[j])?;
        let alpha: f64 = v_basis[j].iter().zip(w.iter()).map(|(a, b)| a * b).sum();
        for k in 0..dim {
            w[k] -= alpha * v_basis[j][k] + betas[j] * if j > 0 { v_basis[j - 1][k] } else { 0.0 };
        }
        // Re-project (keeps the Krylov space inside the complement against
        // rounding; the operator itself is already projected).
        project(&mut w);
        let beta_next = w.iter().map(|v| v * v).sum::<f64>().sqrt();
        alphas.push(alpha);
        betas.push(beta_next);
        iterations += 1;
        let (y, res_hat) = solve_ls(&alphas, &betas)?;
        y_best = y;
        let precond_residual = res_hat / beta1;
        if !precond_residual.is_finite() || precond_residual > config.divergence_factor {
            return Err(GxtbError::InvalidInput(format!(
                "{label}: MINRES diverged (preconditioned relative residual \
                 {precond_residual:.3e} at step {iterations})"
            )));
        }
        if precond_residual <= config.tolerance {
            precond_converged = true;
            break;
        }
        if beta_next <= 1.0e-300 * beta1.max(1.0) {
            // Lanczos breakdown: the exact minimizer lives in the Krylov
            // space built so far; the true-residual measurement below
            // confirms it instead of trusting the flag.
            break;
        }
        v_basis.push(w.iter().map(|v| v / beta_next).collect());
    }
    // x̂ = V·y, x = S·x̂, projected once more for safety. The breakdown
    // column (if any) carries no coefficient: zip stops at y_best's length,
    // which spans exactly the Krylov minimizer.
    let mut x_hat = vec![0.0; dim];
    for (col, coeff) in v_basis.iter().zip(y_best.iter()) {
        for k in 0..dim {
            x_hat[k] += coeff * col[k];
        }
    }
    let mut u_flat: Vec<f64> = x_hat.iter().zip(split.iter()).map(|(a, s)| a * s).collect();
    project(&mut u_flat);
    // True residual by one explicit apply — the same measure the CG route
    // reports, so gates compare like with like.
    let residual = {
        let mut ax = shifted_apply(&u_flat)?;
        project(&mut ax);
        let diff: f64 = rhs
            .iter()
            .zip(ax.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        diff / b_norm
    };
    // design §2.2: `converged` reports the TRUE residual, not the
    // preconditioned one the Lanczos recursion minimizes (the RPA twin's
    // defect showed what the difference can be).
    let mut converged = residual <= config.tolerance;
    if precond_converged && !converged {
        warnings.push(format!(
            "WARNING [cpscf] {label}: the preconditioned Lanczos residual met the tolerance \
             while the TRUE residual is {residual:.3e} — the split-preconditioned operator does \
             not represent the physical one"
        ));
    }
    if !converged {
        if residual <= config.accept_residual {
            converged = true;
            warnings.push(format!(
                "WARNING [cpscf] {label}: loosely converged, relative residual {residual:.3e} \
                 after {iterations} steps (tolerance {:.1e})",
                config.tolerance
            ));
        } else {
            warnings.push(format!(
                "WARNING [cpscf] {label}: NOT converged, relative residual {residual:.3e} after \
                 {iterations} steps (accept threshold {:.1e}); the response is returned as is",
                config.accept_residual
            ));
        }
    }
    Ok(ProjectedMinres {
        solution: u_flat,
        residual,
        iterations,
        converged,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// The paired RPA amplitude response
// ---------------------------------------------------------------------------

/// `ℛ̇V`, the basis-rotation rate of `vo` components from the transported to
/// the canonical orbitals (theory §20.6): with `C_can = C_t·(1 + h𝒲^b)`,
/// `V_can = R_vv⁻¹·V_trans·R_oo⁻ᵀ`, so on `vo` entries
/// `(ℛ̇V)_ai = −Σ_b 𝒲^b_ab V_bi + Σ_j V_aj 𝒲^b_ji` — the `vv` part negated,
/// the `oo` part NOT (the `R_oo⁻ᵀ = 1 + h𝒲^b_oo` transpose flips it back).
/// A plain `−𝒲^b·V` product gets the `oo` part backwards; that error is
/// invisible in `ω^b` (it contracts to ~0 with `Z`) but breaks the decoupled
/// pairs of the amplitude response at O(1e-2).
pub(crate) fn canonical_basis_rate_action(
    propagator: &OccVirtResponsePropagator,
    w_rate: &Matrix,
    v: &Matrix,
) -> Result<Matrix> {
    let norb = propagator.num_orbitals();
    if v.nrows() != norb || v.ncols() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "td_response::canonical_basis_rate_action: V".to_string(),
            expected: format!("{norb}x{norb}"),
            actual: format!("{}x{}", v.nrows(), v.ncols()),
        });
    }
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let mut out = Matrix::zeros(norb, norb);
    for &i in &occupied {
        for &a in &virtuals {
            let mut acc = 0.0;
            for &b in &virtuals {
                acc -= w_rate[(a, b)] * v[(b, i)];
            }
            for &j in &occupied {
                acc += v[(a, j)] * w_rate[(j, i)];
            }
            out[(a, i)] = acc;
        }
    }
    Ok(out)
}

/// Move a canonical paired amplitude response to the transported gauge
/// (theory §20.6): `V^b_trans = V^b_can − ℛ̇V` with [`canonical_basis_rate_action`].
/// The Hessian assembly contracts the amplitude response against the
/// full-`U^b` rotation pieces in the transported split (the TDA structure,
/// theory (20.6)–(20.7)), so it needs the transported response; the spike
/// gates the canonical one against re-converged roots.
pub(crate) fn rpa_to_transport_gauge(
    propagator: &OccVirtResponsePropagator,
    leg: &CompletedLeg,
    v: &Matrix,
    v_b_canonical: &Matrix,
) -> Result<Matrix> {
    let w_rate = canonical_rotation_rate(propagator, leg)?;
    let mut out = v_b_canonical.clone();
    out.add_scaled_assign(&canonical_basis_rate_action(propagator, &w_rate, v)?, -1.0)?;
    Ok(out)
}

/// `Δ^b_ai = 𝓕^b_aa − 𝓕^b_ii` on the flat ov layout: the geometry derivative
/// of the `(A−B) = Δ` diagonal from the transported Fock diagonal (the
/// B-geometry piece shared by `Ω^b` and the `V₋` recovery).
pub(crate) fn delta_b_gaps(space: &OvSpace, leg: &CompletedLeg) -> Vec<f64> {
    let transported = &leg.transported_fock;
    let n_virt = space.virtuals.len();
    let mut delta_b = vec![0.0; space.dim()];
    for (pos_i, &i) in space.occupied.iter().enumerate() {
        for (pos_a, &a) in space.virtuals.iter().enumerate() {
            delta_b[pos_i * n_virt + pos_a] = transported[(a, a)] - transported[(i, i)];
        }
    }
    delta_b
}

/// `𝒲^b`, the `oo`/`vv`-block rotation rate from the transported orbitals to
/// the canonical orbitals at `R + h·e_b` (theory §20.6): the canonical
/// orbitals diagonalize `F(R')`, the transported ones carry the off-diagonal
/// `𝓕^b`, so `𝒲^b_pq = −𝓕^b_pq / (ε_p − ε_q)` for `p ≠ q` in the same block
/// (`oo` or `vv`), `𝒲^b_pp = 0`, and zero on the `vo`/`ov` blocks (the `vo`
/// block of `𝓕^b` vanishes by the CPHF equation, so no `vo` rotation is
/// needed). Anti-Hermitian by construction. Needed because `Ω(R)`'s middle
/// factor is the CANONICAL `(A+B)` matrix while
/// [`operator_geometry_derivative`] is the transported-gauge derivative.
///
/// # Errors
/// A degenerate same-block orbital pair (the canonical rotation rate is
/// singular there; the excited-state Hessian RPA).
pub(crate) fn canonical_rotation_rate(
    propagator: &OccVirtResponsePropagator,
    leg: &CompletedLeg,
) -> Result<Matrix> {
    let norb = propagator.num_orbitals();
    let eps = &propagator.orbital_energies;
    let transported = &leg.transported_fock;
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let mut w = Matrix::zeros(norb, norb);
    for block in [&occupied, &virtuals] {
        for &p in block.iter() {
            for &q in block.iter() {
                if p != q {
                    let gap = eps[p] - eps[q];
                    if gap.abs() <= 1.0e-12 {
                        return Err(GxtbError::NotImplemented {
                            feature: format!(
                                "the RPA canonical rotation rate with a degenerate same-block \
                                 orbital pair ({p}, {q}): the canonical orbitals are not unique \
                                 there"
                            ),
                            stage: "the excited-state Hessian RPA (theory §20.6)".to_string(),
                        });
                    }
                    w[(p, q)] = -transported[(p, q)] / gap;
                }
            }
        }
    }
    Ok(w)
}

/// `Ω^bZ` for the paired RPA response (theory §20.6) with
/// `ω^b = ZᵀΩ^bZ / 2ω`: with `S = Δ^{½}`, `S^b = Δ^b/2S`,
/// `W₊ = SZ` and `Δ^b_ai = 𝓕^b_aa − 𝓕^b_ii` (the transported Fock diagonal),
///
/// ```text
///   Ω^bZ = S^b(A+B)W₊ + S·(A+B)^b_can[W₊] + S·(A+B)(S^bZ),
///   (A+B)^b_can[V] = (A+B)^b_trans[V] + [ℛ̇, (A+B)]V.
/// ```
///
/// `(A+B)^b_trans[W₊]` is [`operator_geometry_derivative`] with the CPHF
/// convention (`κ = 4`); `W₊ = √ω·V₊` elementwise (Z was defined off V₊), so
/// the kernel geometry contract `K^{(b)}[Sym(C_v W₊ C_oᵀ)]` is
/// `√ω·K^{(b)}[D_s]` by linearity. `kernel_geometry_sym` is the caller's
/// `K^{(b)}[D_s]`.
///
/// The canonical commutator is load-bearing, not bookkeeping: `(A+B)^b_trans`
/// alone gives an `ω^b` off by 7 % on distorted water (the TDA route is
/// immune because `Xᵀ[𝒲^b, 𝒜]X = 0` in the expectation, theory §20.6).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rpa_omega_b_times_z(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    space: &OvSpace,
    leg: &CompletedLeg,
    z_flat: &[f64],
    omega: f64,
    kernel_geometry_sym: &Matrix,
) -> Result<(Vec<f64>, f64)> {
    let norb = propagator.num_orbitals();
    let dim = space.dim();
    if z_flat.len() != dim {
        return Err(GxtbError::DimensionMismatch {
            context: "td_response::rpa_omega_b_times_z: Z".to_string(),
            expected: format!("{dim} vector"),
            actual: format!("{} vector", z_flat.len()),
        });
    }
    let gaps = &space.gaps;
    let sqrt_gaps: Vec<f64> = gaps.iter().map(|gap| gap.sqrt()).collect();
    let sqrt_omega = omega.sqrt();
    let delta_b = delta_b_gaps(space, leg);
    // W₊ = SZ and its (A+B) images.
    let w_flat: Vec<f64> = z_flat
        .iter()
        .zip(sqrt_gaps.iter())
        .map(|(z, s)| z * s)
        .collect();
    let w_mat = space.unflatten(&w_flat, norb);
    let k_geo_w = kernel_geometry_sym.scaled(sqrt_omega);
    let apbw_trans = operator_geometry_derivative(
        generated,
        options,
        propagator,
        leg,
        &w_mat,
        KAPPA_CPHF_RESTRICTED,
        &k_geo_w,
    )?;
    let sigma_plus = aplusb_sigma(generated, options, propagator, space, &w_flat)?;
    // The canonical commutator: (A+B)^b_can[W₊] = (A+B)^b_trans[W₊] +
    // [ℛ̇, (A+B)]W₊ = trans + ℛ̇(A+B)W₊ − (A+B)(ℛ̇W₊), with ℛ̇ from
    // canonical_basis_rate_action (the oo part is NOT negated).
    let w_rate = canonical_rotation_rate(propagator, leg)?;
    let sigma_plus_mat = space.unflatten(&sigma_plus, norb);
    let wact_sigma_flat = space.flatten(&canonical_basis_rate_action(
        propagator,
        &w_rate,
        &sigma_plus_mat,
    )?);
    let wact_wplus_flat = space.flatten(&canonical_basis_rate_action(propagator, &w_rate, &w_mat)?);
    let a_wact_wplus = aplusb_sigma(generated, options, propagator, space, &wact_wplus_flat)?;
    let mut apbw_flat = space.flatten(&apbw_trans);
    for (entry, (ws, aws)) in apbw_flat
        .iter_mut()
        .zip(wact_sigma_flat.iter().zip(a_wact_wplus.iter()))
    {
        *entry += ws - aws;
    }
    // (A+B)(S^b Z), still elementwise-flat.
    let sb_z_flat: Vec<f64> = z_flat
        .iter()
        .zip(sqrt_gaps.iter())
        .zip(delta_b.iter())
        .map(|((z, s), d)| d / (2.0 * s) * z)
        .collect();
    let a_sb_z = aplusb_sigma(generated, options, propagator, space, &sb_z_flat)?;
    // Ω^b Z, elementwise: S^b(A+B)W₊ + S(A+B)^bW₊ + S(A+B)(S^bZ).
    let mut obz = vec![0.0; dim];
    for k in 0..dim {
        let s = sqrt_gaps[k];
        let sb = delta_b[k] / (2.0 * s);
        obz[k] = sb * sigma_plus[k] + s * apbw_flat[k] + s * a_sb_z[k];
    }
    let omega_derivative: f64 = z_flat
        .iter()
        .zip(obz.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        / (2.0 * omega);
    Ok((obz, omega_derivative))
}

/// `Ω^{T,b}Z` for the paired TRIPLET RPA response (theory §20.6 triplet arm):
/// same `Ω^bZ` structure as [`rpa_omega_b_times_z`] with `(A+B)^T` in place
/// of `(A+B)` — `(A+B)^{T,b}_trans[W₊]` via
/// [`operator_geometry_derivative_triplet`] with the CPHF convention
/// (`κ = 4`), `(A+B)^T` sigmas via [`aplusb_triplet_sigma`]. The canonical
/// commutator `+ [ℛ̇, (A+B)^T]` is identical in form (it only uses the
/// `(A+B)^T` sigmas). `kernel_geometry_sym_triplet` is the caller's
/// `K^{T,(b)}_unscaled[D_s]` (spin-embedded α channel halved).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rpa_omega_b_times_z_triplet(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    space: &OvSpace,
    leg: &CompletedLeg,
    z_flat: &[f64],
    omega: f64,
    kernel_geometry_sym_triplet: &Matrix,
) -> Result<(Vec<f64>, f64)> {
    let norb = propagator.num_orbitals();
    let dim = space.dim();
    if z_flat.len() != dim {
        return Err(GxtbError::DimensionMismatch {
            context: "td_response::rpa_omega_b_times_z_triplet: Z".to_string(),
            expected: format!("{dim} vector"),
            actual: format!("{} vector", z_flat.len()),
        });
    }
    let gaps = &space.gaps;
    let sqrt_gaps: Vec<f64> = gaps.iter().map(|gap| gap.sqrt()).collect();
    let sqrt_omega = omega.sqrt();
    let delta_b = delta_b_gaps(space, leg);
    let w_flat: Vec<f64> = z_flat
        .iter()
        .zip(sqrt_gaps.iter())
        .map(|(z, s)| z * s)
        .collect();
    let w_mat = space.unflatten(&w_flat, norb);
    let k_geo_w = kernel_geometry_sym_triplet.scaled(sqrt_omega);
    let apbw_trans = operator_geometry_derivative_triplet(
        generated,
        options,
        propagator,
        leg,
        &w_mat,
        KAPPA_CPHF_RESTRICTED,
        &k_geo_w,
    )?;
    let sigma_plus = aplusb_triplet_sigma(generated, options, propagator, space, &w_flat)?;
    let w_rate = canonical_rotation_rate(propagator, leg)?;
    let sigma_plus_mat = space.unflatten(&sigma_plus, norb);
    let wact_sigma_flat = space.flatten(&canonical_basis_rate_action(
        propagator,
        &w_rate,
        &sigma_plus_mat,
    )?);
    let wact_wplus_flat = space.flatten(&canonical_basis_rate_action(propagator, &w_rate, &w_mat)?);
    let a_wact_wplus =
        aplusb_triplet_sigma(generated, options, propagator, space, &wact_wplus_flat)?;
    let mut apbw_flat = space.flatten(&apbw_trans);
    for (entry, (ws, aws)) in apbw_flat
        .iter_mut()
        .zip(wact_sigma_flat.iter().zip(a_wact_wplus.iter()))
    {
        *entry += ws - aws;
    }
    let sb_z_flat: Vec<f64> = z_flat
        .iter()
        .zip(sqrt_gaps.iter())
        .zip(delta_b.iter())
        .map(|((z, s), d)| d / (2.0 * s) * z)
        .collect();
    let a_sb_z = aplusb_triplet_sigma(generated, options, propagator, space, &sb_z_flat)?;
    let mut obz = vec![0.0; dim];
    for k in 0..dim {
        let s = sqrt_gaps[k];
        let sb = delta_b[k] / (2.0 * s);
        obz[k] = sb * sigma_plus[k] + s * apbw_flat[k] + s * a_sb_z[k];
    }
    let omega_derivative: f64 = z_flat
        .iter()
        .zip(obz.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        / (2.0 * omega);
    Ok((obz, omega_derivative))
}

/// `(A+B)v` on a flat ov vector for the closed-shell SINGLET Casida sector:
/// `Δv + K[4·Sym(C_v v C_oᵀ)]`, formed as `2·tda_sigma(v) − Δv` (the TDA
/// singlet sigma carries `κ = 2`, the CPHF operator — which IS the
/// spin-adapted singlet `(A+B)` (gradient module header, THEORY.md §5) —
/// carries `κ = 4`; both act through the same spin-adapted kernel, so they
/// differ by exactly one coupling block by linearity).
pub(crate) fn aplusb_sigma(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    space: &OvSpace,
    flat: &[f64],
) -> Result<Vec<f64>> {
    let state = &generated.electronic_state;
    let mut sigma = tda_sigma(
        state,
        &mut generated.scc_potential,
        options,
        propagator,
        space,
        TdSpin::Singlet,
        false,
        flat,
    )?;
    for (s, (x, gap)) in sigma.iter_mut().zip(flat.iter().zip(space.gaps.iter())) {
        *s = 2.0 * *s - gap * x;
    }
    Ok(sigma)
}

/// `(A+B)^T v` on a flat ov vector for the closed-shell TRIPLET Casida
/// sector: `Δv + K^T[4·Sym]/2`? In unscaled terms `Δv + 4·K_unscaled[Sym]`,
/// formed as `2·tda_sigma_triplet(v) − Δv` (the triplet TDA sigma carries the
/// scaled `𝒦^T = 2·K_unscaled`, the triplet `(A+B)^T` carries twice its
/// coupling block — the same `κ = 2 → 4` doubling as the singlet entry, by
/// linearity of the shared direct/W kernel).
pub(crate) fn aplusb_triplet_sigma(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    space: &OvSpace,
    flat: &[f64],
) -> Result<Vec<f64>> {
    let state = &generated.electronic_state;
    let mut sigma = tda_sigma(
        state,
        &mut generated.scc_potential,
        options,
        propagator,
        space,
        TdSpin::Triplet,
        false,
        flat,
    )?;
    for (s, (x, gap)) in sigma.iter_mut().zip(flat.iter().zip(space.gaps.iter())) {
        *s = 2.0 * *s - gap * x;
    }
    Ok(sigma)
}

/// The paired amplitude response of one RPA root along one coordinate
/// (theory §20.6): `V₊^b = d(X+Y)/dR_b`, `V₋^b = d(X−Y)/dR_b`.
///
/// Under the frozen default convention (`rpa` module header) `(A−B) = Δ` is
/// diagonal, so with `V₊ = X+Y`, `V₋ = X−Y` the Casida equations read
/// `(A+B)V₊ = ωV₋`, `ΔV₋ = ωV₊` (`V₋ = ωΔ⁻¹V₊`, `⟨V₊, V₋⟩ = 1`), and the
/// Hermitian form `Ω = Δ^{½}(A+B)Δ^{½}`, `ΩZ = ω²Z` (`V₊ = ω^{−½}Δ^{½}Z`,
/// `V₋ = ω^{½}Δ^{−½}Z`, `ZᵀZ = 1`) carries the whole geometry dependence.
/// Differentiating `ΩZ = ω²Z`, `ZᵀZ = 1` totally:
///
/// ```text
///   (Ω − ω²) Z^b = −P_⊥ (Ω^b Z),      ZᵀZ^b = 0,      ω^b = ZᵀΩ^bZ / 2ω,      P_⊥ = 1 − ZZᵀ,
///   Ω^bZ = S^b(A+B)W₊ + S·(A+B)^b[W₊] + S·(A+B)(S^bZ),
///   S = Δ^{½},   S^b = Δ^b/2S,   W₊ = SZ,   Δ^b_ai = 𝓕^b_aa − 𝓕^b_ii.
/// ```
///
/// `(A+B)^b[W₊]` is [`operator_geometry_derivative`] with the CPHF
/// convention (`κ = 4`), `(A+B)` sigmas go through `aplusb_sigma`, and the
/// `Ω − ω²` solve is the same projected CG as the TDA response (on `Z^⊥`,
/// Jacobi preconditioner `P_⊥ diag(|Δε² − ω²|)⁻¹ P_⊥`, positive definite
/// there for the LOWEST root). `V₊^b`, `V₋^b` are recovered from `Z^b` by
/// the product rule on `V₊ = ω^{−½}SZ`, `V₋ = ω^{½}S⁻¹Z`.
///
/// `vplus` is the root's property vector `X+Y` in the `vo` layout;
/// `kernel_geometry_sym` is `K^{(b)}[Sym(C_v V₊ C_oᵀ)]` (the same
/// `K^{(b)}[D_s]` object the TDA response takes) for singlets and the
/// spin-embedded `K^{T,(b)}_unscaled[D_s]` (α channel halved) for triplets.
///
/// The paired amplitude response of one RPA root along one coordinate
/// (theory §20.6): `V₊^b` and `V₋^b` in the `vo` `norb × norb` layout,
/// `ω^b = ZᵀΩ^bZ/2ω`, the CG residual, and the measured `|ZᵀZ^b|` and
/// `|V₊^bᵀV₋ + V₊ᵀV₋^b|` constraints (design §2.2).
#[derive(Clone, Debug)]
pub struct RpaAmplitudeResponse {
    /// `V₊^b = d(X+Y)/dR_b` in the `vo` layout.
    pub vplus: Matrix,
    /// `V₋^b = d(X−Y)/dR_b` in the `vo` layout.
    pub vminus: Matrix,
    /// `ω^b` by the `U^b` route (no Z-vector).
    pub omega_derivative: f64,
    /// `‖(Ω − ω²)Z^b + P_⊥Ω^bZ‖ / ‖P_⊥Ω^bZ‖` at exit.
    pub residual: f64,
    /// Operator applications taken.
    pub iterations: usize,
    /// `residual ≤ config.accept_residual` (design §2.2 convergence policy).
    pub converged: bool,
    /// `|ZᵀZ^b|` — the normalization constraint, measured.
    pub orthogonality: f64,
    /// `|V₊^bᵀV₋ + V₊ᵀV₋^b|` — the `⟨V₊, V₋⟩ = 1` constraint, measured.
    pub normalization_defect: f64,
    /// The `WARNING [cpscf]` lines of this solve (empty when clean).
    pub warnings: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rpa_amplitude_geometry_response(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    space: &OvSpace,
    spin: TdSpin,
    leg: &CompletedLeg,
    vplus: &Matrix,
    omega: f64,
    lowest_root: bool,
    kernel_geometry_sym: &Matrix,
    config: &ResponseSolverConfig,
) -> Result<RpaAmplitudeResponse> {
    // Triplet RPA is in scope (the triplet `(A+B)^T` arm,
    // `rpa_omega_b_times_z_triplet` + `aplusb_triplet_sigma` with the
    // spin-embedded `K^{T,(b)}_unscaled[D_s]`); higher roots go to the
    // MINRES twin below.
    if !lowest_root {
        return rpa_amplitude_geometry_response_minres(
            generated,
            options,
            propagator,
            space,
            spin,
            leg,
            vplus,
            omega,
            kernel_geometry_sym,
            config,
        );
    }
    config.validate()?;
    let norb = propagator.num_orbitals();
    if vplus.nrows() != norb || vplus.ncols() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "td_response::rpa_amplitude_geometry_response: V₊".to_string(),
            expected: format!("{norb}x{norb}"),
            actual: format!("{}x{}", vplus.nrows(), vplus.ncols()),
        });
    }
    if !(omega > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "td_response: the RPA root must have positive ω, got {omega:.6e}"
        )));
    }
    let dim = space.dim();
    let gaps = &space.gaps;
    for (k, gap) in gaps.iter().enumerate() {
        if !(*gap > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "td_response: the RPA response needs positive orbital-energy gaps; pair {k} \
                 has Δε = {gap:.6e}"
            )));
        }
    }
    let vplus_flat = space.flatten(vplus);
    // V₋ = ωΔ⁻¹V₊ and the ⟨V₊, V₋⟩ = 1 normalization check (the RPA analogue
    // of the TDA unit-norm check: the Hessian must NOT rescale V₊).
    let vminus_flat: Vec<f64> = vplus_flat
        .iter()
        .zip(gaps.iter())
        .map(|(v, gap)| omega / gap * v)
        .collect();
    let biorthogonal: f64 = vplus_flat
        .iter()
        .zip(vminus_flat.iter())
        .map(|(a, b)| a * b)
        .sum();
    if !((biorthogonal - 1.0).abs() <= 1.0e-8) {
        return Err(GxtbError::InvalidInput(format!(
            "td_response: the RPA root must satisfy ⟨V₊, V₋⟩ = 1 (V₋ = ωΔ⁻¹V₊), got \
             {biorthogonal:.12e}"
        )));
    }
    // Z = √ω Δ^{−½} V₊, ‖Z‖ = 1 by the same biorthogonality.
    let sqrt_omega = omega.sqrt();
    let sqrt_gaps: Vec<f64> = gaps.iter().map(|gap| gap.sqrt()).collect();
    let z_flat: Vec<f64> = vplus_flat
        .iter()
        .zip(sqrt_gaps.iter())
        .map(|(v, s)| sqrt_omega * v / s)
        .collect();
    // Δ^b from the transported Fock diagonal (shared with the V± product
    // rule via `delta_b_gaps`).
    let (obz, omega_derivative) = match spin {
        TdSpin::Singlet => rpa_omega_b_times_z(
            generated,
            options,
            propagator,
            space,
            leg,
            &z_flat,
            omega,
            kernel_geometry_sym,
        )?,
        TdSpin::Triplet => rpa_omega_b_times_z_triplet(
            generated,
            options,
            propagator,
            space,
            leg,
            &z_flat,
            omega,
            kernel_geometry_sym,
        )?,
    };
    let project = |v: &mut [f64]| {
        let overlap: f64 = v.iter().zip(z_flat.iter()).map(|(a, b)| a * b).sum();
        for (entry, zk) in v.iter_mut().zip(z_flat.iter()) {
            *entry -= overlap * zk;
        }
    };
    let mut rhs: Vec<f64> = obz.iter().map(|v| -v).collect();
    project(&mut rhs);
    let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    let floor = config.preconditioner_floor;
    let precond: Vec<f64> = gaps
        .iter()
        .map(|gap| 1.0 / (gap * gap - omega * omega).abs().max(floor))
        .collect();
    let mut warnings = Vec::new();
    let label = format!("RPA amplitude response (coordinate {})", leg.coordinate);
    if b_norm == 0.0 {
        // A zero projected Casida response still has the orbital-gap
        // and excitation-frequency derivatives of the V± normalization.
        let (vplus_b, vminus_b, orthogonality, normalization_defect) =
            finish_rpa_amplitude_response(
                space,
                leg,
                &z_flat,
                &rhs,
                &vplus_flat,
                &vminus_flat,
                omega,
                omega_derivative,
            )?;
        return Ok(RpaAmplitudeResponse {
            vplus: space.unflatten(&vplus_b, norb),
            vminus: space.unflatten(&vminus_b, norb),
            omega_derivative,
            residual: 0.0,
            iterations: 0,
            converged: true,
            orthogonality,
            normalization_defect,
            warnings,
        });
    }
    let mut apply = |v: &[f64]| -> Result<Vec<f64>> {
        let sv: Vec<f64> = v.iter().zip(sqrt_gaps.iter()).map(|(a, s)| a * s).collect();
        let a = match spin {
            TdSpin::Singlet => aplusb_sigma(generated, options, propagator, space, &sv)?,
            TdSpin::Triplet => aplusb_triplet_sigma(generated, options, propagator, space, &sv)?,
        };
        let mut sigma: Vec<f64> = a.iter().zip(sqrt_gaps.iter()).map(|(x, s)| x * s).collect();
        for (s, vk) in sigma.iter_mut().zip(v.iter()) {
            *s -= omega * omega * vk;
        }
        project(&mut sigma);
        Ok(sigma)
    };
    let mut u = vec![0.0; dim];
    let mut r = rhs.clone();
    let mut z: Vec<f64> = r.iter().zip(precond.iter()).map(|(a, b)| a * b).collect();
    project(&mut z);
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
    let mut residual = 1.0;
    let mut iterations = 0;
    let mut converged = false;
    while iterations < config.max_iterations {
        let ap = apply(&p)?;
        iterations += 1;
        let pap: f64 = p.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
        // Tiny `|pap|` (≈ 1e-27) is rounding after an essentially-converged
        // step (the Lanczos-breakdown analogue: the exact minimizer already
        // lives in the Krylov space), not an indefinite `Ω − ω²` — the large
        // negative curvature of a truly higher root is O(1).
        if pap <= 0.0 && pap.abs() > 1.0e-20 {
            return Err(GxtbError::InvalidInput(format!(
                "{label}: non-positive curvature ⟨p, (Ω − ω²)p⟩ = {pap:.3e} on Z^⊥ at CG step \
                 {iterations}; the root is not the lowest of a stable reference (or the RPA \
                 spectrum is not converged), and the projected CG is not applicable"
            )));
        }
        if !(pap > 0.0) {
            // Breakdown: `p` is (numerically) in the nullspace — the current
            // `u` is the Krylov minimizer; measure the true residual below.
            break;
        }
        let alpha = rz / pap;
        for k in 0..dim {
            u[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        residual = r.iter().map(|v| v * v).sum::<f64>().sqrt() / b_norm;
        if !residual.is_finite() || residual > config.divergence_factor {
            return Err(GxtbError::InvalidInput(format!(
                "{label}: the projected CG diverged (relative residual {residual:.3e} at step \
                 {iterations})"
            )));
        }
        if residual <= config.tolerance {
            converged = true;
            break;
        }
        z = r.iter().zip(precond.iter()).map(|(a, b)| a * b).collect();
        project(&mut z);
        let rz_new: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
        let beta = rz_new / rz;
        rz = rz_new;
        for k in 0..dim {
            p[k] = z[k] + beta * p[k];
        }
    }
    if !converged {
        if residual <= config.accept_residual {
            converged = true;
            warnings.push(format!(
                "WARNING [cpscf] {label}: loosely converged, relative residual {residual:.3e} \
                 after {iterations} steps (tolerance {:.1e})",
                config.tolerance
            ));
        } else {
            warnings.push(format!(
                "WARNING [cpscf] {label}: NOT converged, relative residual {residual:.3e} after \
                 {iterations} steps (accept threshold {:.1e}); the response is returned as is",
                config.accept_residual
            ));
        }
    }
    project(&mut u);
    let (vplus_b, vminus_b, orthogonality, normalization_defect) = finish_rpa_amplitude_response(
        space,
        leg,
        &z_flat,
        &u,
        &vplus_flat,
        &vminus_flat,
        omega,
        omega_derivative,
    )?;
    Ok(RpaAmplitudeResponse {
        vplus: space.unflatten(&vplus_b, norb),
        vminus: space.unflatten(&vminus_b, norb),
        omega_derivative,
        residual,
        iterations,
        converged,
        orthogonality,
        normalization_defect,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// The paired RPA amplitude response above the lowest root (MINRES)
// ---------------------------------------------------------------------------

/// The MINRES twin of [`rpa_amplitude_geometry_response`] for a singlet RPA
/// root above the lowest (theory §20.8): `(Ω − ω_k²) Z^b = −P_⊥(Ω^b Z_k)`
/// with `P_⊥` removing ONLY `Z_k` itself — lower roots stay inside the space
/// with their perturbative components (same argument as the TDA twin).
///
/// `(Ω − ω_k²)` is indefinite there, so the projected CG is not applicable.
/// Same explicit-Lanczos + small-dense-Givens-QR machinery as
/// [`amplitude_geometry_response_minres`], with the Z-space operator
/// (`aplusb_sigma` in √Δ sandwich, `−ω²` shift) and the same split Jacobi
/// preconditioner (`1/|Δε² − ω²|`), converging to the same
/// [`finish_rpa_amplitude_response`] tail as the CG route. Triplet RPA
/// higher roots stay refused (CG-only triplet arm).
///
/// `vplus` is the `⟨V₊, V₋⟩ = 1` root in the `vo` layout; `omega` its `ω_k`.
/// Everything else (the `Ω^b Z` right-hand side, `ω^b`, the design §2.2
/// convergence policy) is identical to the CG route, so on the lowest root
/// the two agree to solver tolerance — the regression gate.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rpa_amplitude_geometry_response_minres(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    space: &OvSpace,
    spin: TdSpin,
    leg: &CompletedLeg,
    vplus: &Matrix,
    omega: f64,
    kernel_geometry_sym: &Matrix,
    config: &ResponseSolverConfig,
) -> Result<RpaAmplitudeResponse> {
    if spin != TdSpin::Singlet {
        return Err(GxtbError::NotImplemented {
            feature: "the RPA amplitude geometry response of a TRIPLET root above the lowest \
                      (the triplet kernel arm comes first)"
                .to_string(),
            stage:
                "the excited-state Hessian: higher roots (design §2.2 IndefiniteStrategy::Minres)"
                    .to_string(),
        });
    }
    config.validate()?;
    let norb = propagator.num_orbitals();
    if vplus.nrows() != norb || vplus.ncols() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "td_response::rpa_amplitude_geometry_response_minres: V₊".to_string(),
            expected: format!("{norb}x{norb}"),
            actual: format!("{}x{}", vplus.nrows(), vplus.ncols()),
        });
    }
    if !(omega > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "td_response: the RPA root must have positive ω, got {omega:.6e}"
        )));
    }
    let dim = space.dim();
    let gaps = &space.gaps;
    for (k, gap) in gaps.iter().enumerate() {
        if !(*gap > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "td_response: the RPA response needs positive orbital-energy gaps; pair {k} \
                 has Δε = {gap:.6e}"
            )));
        }
    }
    let vplus_flat = space.flatten(vplus);
    let vminus_flat: Vec<f64> = vplus_flat
        .iter()
        .zip(gaps.iter())
        .map(|(v, gap)| omega / gap * v)
        .collect();
    let biorthogonal: f64 = vplus_flat
        .iter()
        .zip(vminus_flat.iter())
        .map(|(a, b)| a * b)
        .sum();
    if !((biorthogonal - 1.0).abs() <= 1.0e-8) {
        return Err(GxtbError::InvalidInput(format!(
            "td_response: the RPA root must satisfy ⟨V₊, V₋⟩ = 1 (V₋ = ωΔ⁻¹V₊), got \
             {biorthogonal:.12e}"
        )));
    }
    let sqrt_omega = omega.sqrt();
    let sqrt_gaps: Vec<f64> = gaps.iter().map(|gap| gap.sqrt()).collect();
    let z_flat: Vec<f64> = vplus_flat
        .iter()
        .zip(sqrt_gaps.iter())
        .map(|(v, s)| sqrt_omega * v / s)
        .collect();
    let (obz, omega_derivative) = rpa_omega_b_times_z(
        generated,
        options,
        propagator,
        space,
        leg,
        &z_flat,
        omega,
        kernel_geometry_sym,
    )?;
    // Projector removes ONLY Z_k (normalization); lower roots stay inside.
    let project = |v: &mut [f64]| {
        let overlap: f64 = v.iter().zip(z_flat.iter()).map(|(a, b)| a * b).sum();
        for (entry, zk) in v.iter_mut().zip(z_flat.iter()) {
            *entry -= overlap * zk;
        }
    };
    let mut rhs: Vec<f64> = obz.iter().map(|v| -v).collect();
    project(&mut rhs);
    let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    let floor = config.preconditioner_floor;
    let precond: Vec<f64> = gaps
        .iter()
        .map(|gap| 1.0 / (gap * gap - omega * omega).abs().max(floor))
        .collect();
    let split: Vec<f64> = precond.iter().map(|p| p.sqrt()).collect();
    let mut warnings = Vec::new();
    let label = format!(
        "RPA-MINRES amplitude response (coordinate {})",
        leg.coordinate
    );
    if b_norm == 0.0 {
        let (vplus_b, vminus_b, orthogonality, normalization_defect) =
            finish_rpa_amplitude_response(
                space,
                leg,
                &z_flat,
                &vec![0.0; dim],
                &vplus_flat,
                &vminus_flat,
                omega,
                omega_derivative,
            )?;
        return Ok(RpaAmplitudeResponse {
            vplus: space.unflatten(&vplus_b, norb),
            vminus: space.unflatten(&vminus_b, norb),
            omega_derivative,
            residual: 0.0,
            iterations: 0,
            converged: true,
            orthogonality,
            normalization_defect,
            warnings,
        });
    }
    let apply_hat = |generated: &mut GeneratedScfState,
                     v_hat: &[f64],
                     project: &dyn Fn(&mut [f64])|
     -> Result<Vec<f64>> {
        // Split-preconditioned Z-space operator `Â = S(Ω − ω²)S` with the
        // physical `Ω = √Δ (A+B) √Δ` (the same sandwich the CG route applies)
        // and the Jacobi split `S`.
        //
        // THE ORDER MATTERS AND WAS WRONG: the second `S`
        // must multiply the operator AFTER the `−ω²` shift, exactly as the
        // TDA twin `amplitude_geometry_response_minres` does it. Folding it
        // into the `Ω` product and then subtracting `ω²·v` (with `v = S v̂`)
        // builds `SΩS − ω²S` instead of `SΩS − ω²S²`. That matrix is still
        // symmetric, so MINRES converged happily on it — to the solution of
        // `Ωu − ω²S⁻¹u = rhs`, a different equation. Measured on root 1 of
        // distorted water: the preconditioned residual reached the 1e-10
        // tolerance while the TRUE residual stood at 1.27e0, the assembled
        // `d²ω` was 1.06 off a 7.53 scale with a Richardson ratio of 1.000
        // (h-independent, i.e. not finite-difference error), and the
        // permutation asymmetry was 3.6e-2 instead of ≤1e-10. The lowest root
        // never saw it because it routes to the CG twin.
        let v: Vec<f64> = v_hat.iter().zip(split.iter()).map(|(a, s)| a * s).collect();
        let sv: Vec<f64> = v.iter().zip(sqrt_gaps.iter()).map(|(a, s)| a * s).collect();
        let a = aplusb_sigma(generated, options, propagator, space, &sv)?;
        // Ω v = √Δ (A+B) √Δ v, then the physical shift, then the second S.
        let mut sigma: Vec<f64> = a.iter().zip(sqrt_gaps.iter()).map(|(x, g)| x * g).collect();
        for (s, vk) in sigma.iter_mut().zip(v.iter()) {
            *s -= omega * omega * vk;
        }
        for (s, sk) in sigma.iter_mut().zip(split.iter()) {
            *s *= sk;
        }
        project(&mut sigma);
        Ok(sigma)
    };
    let mut b_hat: Vec<f64> = rhs.iter().zip(split.iter()).map(|(a, s)| a * s).collect();
    project(&mut b_hat);
    let beta1 = b_hat.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut v_basis: Vec<Vec<f64>> = vec![b_hat.iter().map(|v| v / beta1).collect()];
    let mut alphas: Vec<f64> = Vec::new();
    let mut betas: Vec<f64> = vec![beta1];
    let mut iterations = 0;
    // The Lanczos recursion's own flag (PRECONDITIONED residual); the
    // reported `converged` is decided from the true residual after the loop.
    let mut precond_converged = false;
    let solve_ls = |alphas: &[f64], betas: &[f64]| -> (Vec<f64>, f64) {
        let m = alphas.len();
        let mut r = vec![vec![0.0; m]; m + 1];
        for j in 0..m {
            r[j][j] = alphas[j];
            r[j + 1][j] = betas[j + 1];
            if j > 0 {
                r[j - 1][j] = betas[j];
            }
        }
        let mut rhs_q = vec![0.0; m + 1];
        rhs_q[0] = betas[0];
        for j in 0..m {
            let (a, b) = (r[j][j], r[j + 1][j]);
            let hyp = (a * a + b * b).sqrt();
            if hyp == 0.0 {
                continue;
            }
            let (c, s) = (a / hyp, b / hyp);
            for k in j..m {
                let (x0, x1) = (r[j][k], r[j + 1][k]);
                r[j][k] = c * x0 + s * x1;
                r[j + 1][k] = -s * x0 + c * x1;
            }
            let (y0, y1) = (rhs_q[j], rhs_q[j + 1]);
            rhs_q[j] = c * y0 + s * y1;
            rhs_q[j + 1] = -s * y0 + c * y1;
        }
        let mut y = vec![0.0; m];
        for j in (0..m).rev() {
            let mut acc = rhs_q[j];
            for k in (j + 1)..m {
                acc -= r[j][k] * y[k];
            }
            y[j] = if r[j][j] != 0.0 { acc / r[j][j] } else { 0.0 };
        }
        (y, rhs_q[m].abs())
    };
    let mut y_best: Vec<f64> = Vec::new();
    while iterations < config.max_iterations {
        let j = v_basis.len() - 1;
        let mut w = apply_hat(generated, &v_basis[j], &project)?;
        let alpha: f64 = v_basis[j].iter().zip(w.iter()).map(|(a, b)| a * b).sum();
        for k in 0..dim {
            w[k] -= alpha * v_basis[j][k] + betas[j] * if j > 0 { v_basis[j - 1][k] } else { 0.0 };
        }
        project(&mut w);
        let beta_next = w.iter().map(|v| v * v).sum::<f64>().sqrt();
        alphas.push(alpha);
        betas.push(beta_next);
        iterations += 1;
        let (y, res_hat) = solve_ls(&alphas, &betas);
        y_best = y;
        let precond_residual = res_hat / beta1;
        if !precond_residual.is_finite() || precond_residual > config.divergence_factor {
            return Err(GxtbError::InvalidInput(format!(
                "{label}: MINRES diverged (preconditioned relative residual \
                 {precond_residual:.3e} at step {iterations})"
            )));
        }
        if precond_residual <= config.tolerance {
            precond_converged = true;
            break;
        }
        if beta_next <= 1.0e-300 * beta1.max(1.0) {
            break;
        }
        v_basis.push(w.iter().map(|v| v / beta_next).collect());
    }
    let mut x_hat = vec![0.0; dim];
    for (col, coeff) in v_basis.iter().zip(y_best.iter()) {
        for k in 0..dim {
            x_hat[k] += coeff * col[k];
        }
    }
    let mut u_flat: Vec<f64> = x_hat.iter().zip(split.iter()).map(|(a, s)| a * s).collect();
    project(&mut u_flat);
    // True residual by one explicit Z-space apply (same operator and
    // measure as the CG route).
    let residual = {
        let sv: Vec<f64> = u_flat
            .iter()
            .zip(sqrt_gaps.iter())
            .map(|(a, s)| a * s)
            .collect();
        let a = aplusb_sigma(generated, options, propagator, space, &sv)?;
        let mut ax: Vec<f64> = a.iter().zip(sqrt_gaps.iter()).map(|(x, s)| x * s).collect();
        for (s, vk) in ax.iter_mut().zip(u_flat.iter()) {
            *s -= omega * omega * vk;
        }
        project(&mut ax);
        let diff: f64 = rhs
            .iter()
            .zip(ax.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        diff / b_norm
    };
    // design §2.2: `converged` reports the TRUE residual, never the
    // preconditioned one the Lanczos recursion minimizes. The Krylov loop
    // above stops on `res_hat/β₁`, the residual of `Â x̂ = b̂`; a defect in
    // the preconditioned operator can drive that to zero while the physical
    // residual stays O(1) — which is exactly what the missing split factor
    // did (preconditioned 1e-10, physical 1.27). Deciding
    // here means the report cannot certify a wrong operator.
    let mut converged = residual <= config.tolerance;
    if precond_converged && !converged {
        warnings.push(format!(
            "WARNING [cpscf] {label}: the preconditioned Lanczos residual met the tolerance \
             while the TRUE residual is {residual:.3e} — the split-preconditioned operator does \
             not represent the physical one"
        ));
    }
    if !converged {
        if residual <= config.accept_residual {
            converged = true;
            warnings.push(format!(
                "WARNING [cpscf] {label}: loosely converged, relative residual {residual:.3e} \
                 after {iterations} steps (tolerance {:.1e})",
                config.tolerance
            ));
        } else {
            warnings.push(format!(
                "WARNING [cpscf] {label}: NOT converged, relative residual {residual:.3e} after \
                 {iterations} steps (accept threshold {:.1e}); the response is returned as is",
                config.accept_residual
            ));
        }
    }
    let (vplus_b, vminus_b, orthogonality, normalization_defect) = finish_rpa_amplitude_response(
        space,
        leg,
        &z_flat,
        &u_flat,
        &vplus_flat,
        &vminus_flat,
        omega,
        omega_derivative,
    )?;
    Ok(RpaAmplitudeResponse {
        vplus: space.unflatten(&vplus_b, norb),
        vminus: space.unflatten(&vminus_b, norb),
        omega_derivative,
        residual,
        iterations,
        converged,
        orthogonality,
        normalization_defect,
        warnings,
    })
}

/// Shared tail of the paired RPA amplitude responses (CG and MINRES): the
/// `|ZᵀZ^b|` orthogonality, the product rule on `V₊ = ω^{−½}SZ` and
/// `V₋ = ω^{½}S⁻¹Z` for `(V₊^b, V₋^b)`, and the `⟨V₊, V₋⟩ = 1` defect.
/// Identical for both solvers by construction — a single function, so the
/// two routes cannot drift apart.
#[allow(clippy::too_many_arguments)]
fn finish_rpa_amplitude_response(
    space: &OvSpace,
    leg: &CompletedLeg,
    z_flat: &[f64],
    u: &[f64],
    vplus_flat: &[f64],
    vminus_flat: &[f64],
    omega: f64,
    omega_derivative: f64,
) -> Result<(Vec<f64>, Vec<f64>, f64, f64)> {
    let delta_b = delta_b_gaps(space, leg);
    Ok(finish_rpa_amplitude_response_on(
        &space.gaps,
        &delta_b,
        z_flat,
        u,
        vplus_flat,
        vminus_flat,
        omega,
        omega_derivative,
    ))
}

/// [`finish_rpa_amplitude_response`] on explicit gap and `Δ^b` arrays — the
/// UHF twin passes the combined `α ⊕ β` arrays.
#[allow(clippy::too_many_arguments)]
fn finish_rpa_amplitude_response_on(
    gaps: &[f64],
    delta_b: &[f64],
    z_flat: &[f64],
    u: &[f64],
    vplus_flat: &[f64],
    vminus_flat: &[f64],
    omega: f64,
    omega_derivative: f64,
) -> (Vec<f64>, Vec<f64>, f64, f64) {
    let orthogonality: f64 = u
        .iter()
        .zip(z_flat.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        .abs();
    // The product rule on V₊ = ω^{−½}SZ and V₋ = ω^{½}S⁻¹Z.
    let sqrt_omega = omega.sqrt();
    let sqrt_gaps: Vec<f64> = gaps.iter().map(|gap| gap.sqrt()).collect();
    let omega_rate = omega_derivative / (2.0 * omega);
    let mut vplus_b = vec![0.0; u.len()];
    let mut vminus_b = vec![0.0; u.len()];
    for k in 0..u.len() {
        let s = sqrt_gaps[k];
        let sb = delta_b[k] / (2.0 * s);
        let zk = z_flat[k];
        let uk = u[k];
        vplus_b[k] = (s * uk + sb * zk - omega_rate * s * zk) / sqrt_omega;
        vminus_b[k] = sqrt_omega * (uk / s - sb / (s * s) * zk + omega_rate * zk / s);
    }
    let normalization_defect: f64 = (vplus_b
        .iter()
        .zip(vminus_flat.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        + vplus_flat
            .iter()
            .zip(vminus_b.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>())
    .abs();
    (vplus_b, vminus_b, orthogonality, normalization_defect)
}

// ---------------------------------------------------------------------------
// The UHF paired RPA amplitude response
// ---------------------------------------------------------------------------

/// The per-spin paired amplitude response of one UHF-RPA root along one
/// coordinate (theory §20.6 on the open-shell arm): the closed-shell
/// [`RpaAmplitudeResponse`] over the combined `α ⊕ β` space.
#[derive(Clone, Debug)]
pub struct UhfRpaAmplitudeResponse {
    /// `V₊^{b,σ}` per spin in the `vo` layout, CANONICAL gauge (the caller
    /// moves it with `rpa_to_transport_gauge` per spin).
    pub vplus: [Matrix; 2],
    /// `V₋^{b,σ}` per spin, canonical gauge.
    pub vminus: [Matrix; 2],
    /// `ω^b = ZᵀΩ^bZ/(2ω)`.
    pub omega_derivative: f64,
    /// The TRUE relative residual of the projected solve.
    pub residual: f64,
    /// Operator applications taken.
    pub iterations: usize,
    /// design §2.2 verdict on the true residual.
    pub converged: bool,
    /// `|ZᵀZ^b|` over the combined space.
    pub orthogonality: f64,
    /// `|V₊^bᵀV₋ + V₊ᵀV₋^b|` over the combined space.
    pub normalization_defect: f64,
    /// The `WARNING [cpscf]` lines of this solve.
    pub warnings: Vec<String>,
}

/// `(A+B)^UHF v` on the combined flat `α ⊕ β` vector: `2·𝒜^UHF v − Δ v`
/// (the UHF Casida driver's own `(A+B) = Δ + 2·coupling`, with the TDA
/// operator `𝒜^UHF = Δ + coupling` of [`super::tda::tda_sigma_uhf`]).
#[allow(clippy::too_many_arguments)]
fn aplusb_sigma_uhf(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    system: &UcphfSystem,
    alpha_space: &OvSpace,
    beta_space: &OvSpace,
    base_alpha: &Matrix,
    base_beta: &Matrix,
    flat: &[f64],
) -> Result<Vec<f64>> {
    let state = &generated.electronic_state;
    let mut sigma = super::tda::tda_sigma_uhf(
        state,
        &mut generated.scc_potential,
        options,
        system,
        alpha_space,
        beta_space,
        base_alpha,
        base_beta,
        flat,
    )?;
    let gaps = alpha_space.gaps.iter().chain(beta_space.gaps.iter());
    for (s, (x, gap)) in sigma.iter_mut().zip(flat.iter().zip(gaps)) {
        *s = 2.0 * *s - gap * x;
    }
    Ok(sigma)
}

/// `ℛ̇V` per spin on a combined flat vector (each spin's own canonical rate,
/// [`canonical_basis_rate_action`]), returned flat.
fn canonical_rate_action_uhf(
    propagators: [&OccVirtResponsePropagator; 2],
    spaces: [&OvSpace; 2],
    rates: &[Matrix; 2],
    flat: &[f64],
) -> Result<Vec<f64>> {
    let dim_alpha = spaces[0].dim();
    let mut out = Vec::with_capacity(flat.len());
    for s in 0..2 {
        let part = if s == 0 {
            &flat[..dim_alpha]
        } else {
            &flat[dim_alpha..]
        };
        let v = spaces[s].unflatten(part, propagators[s].num_orbitals());
        out.extend(spaces[s].flatten(&canonical_basis_rate_action(propagators[s], &rates[s], &v)?));
    }
    Ok(out)
}

/// Solve the paired UHF-RPA eigenproblem's geometry derivative for one root
/// along one coordinate (theory §20.6, open-shell arm):
///
/// ```text
///   Ω = Δ^½ (A+B)^UHF Δ^½  on the combined α ⊕ β space,   Z = √ω Δ^{−½} V₊,
///   (Ω − ω²) Z^b = −P_⊥(Ω^b Z),   ZᵀZ^b = 0,   ω^b = ZᵀΩ^bZ / (2ω),
/// ```
///
/// with `Ω^b Z` formed exactly as the closed-shell [`rpa_omega_b_times_z`]
/// forms it — the transported-gauge `(A+B)^{b}` (the per-spin
/// [`operator_geometry_derivative_uhf`] at `κ = 2`), the canonical-gauge
/// commutator `+ ℛ̇(A+B)W₊ − (A+B)ℛ̇W₊` with EACH spin's own rotation rate, and
/// the `S^b = Δ^b/(2√Δ)` product-rule terms from each spin's transported Fock
/// diagonal — and finished by the shared product rule
/// ([`finish_rpa_amplitude_response_on`]) for `(V₊^b, V₋^b)`.
///
/// ONE solver for every root: the projected split-preconditioned MINRES
/// ([`projected_minres`], split `1/√|Δ² − ω²|`) is exact on the positive
/// definite lowest-root operator as well as on the indefinite higher-root
/// one, so the lowest and the higher roots share one code path (the
/// closed-shell RPA keeps its historical CG for the lowest root).
///
/// `vplus` is the root's `V₊ = X+Y` per spin (`vo` layout) with
/// `⟨V₊, V₋⟩ = 1` over the combined space; `k_geo` the per-spin
/// `K^{σ,(b)}[Sym(C^σ V₊^σ C^{σᵀ})]`.
///
/// # Errors
/// A non-positive `ω` or orbital-energy gap; a root that violates the
/// biorthogonal normalization; a degenerate same-block orbital pair (the
/// canonical rotation rate is singular); a diverging solve; shape mismatches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn uhf_rpa_amplitude_geometry_response(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    system: &UcphfSystem,
    alpha_space: &OvSpace,
    beta_space: &OvSpace,
    legs: [&CompletedLeg; 2],
    vplus: [&Matrix; 2],
    omega: f64,
    k_geo: [&Matrix; 2],
    base_alpha: &Matrix,
    base_beta: &Matrix,
    config: &ResponseSolverConfig,
) -> Result<UhfRpaAmplitudeResponse> {
    config.validate()?;
    if !(omega > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "td_response: the UHF-RPA root must have positive ω, got {omega:.6e}"
        )));
    }
    let propagators = [&system.alpha, &system.beta];
    let spaces = [alpha_space, beta_space];
    let norbs = [system.alpha.num_orbitals(), system.beta.num_orbitals()];
    for s in 0..2 {
        if vplus[s].nrows() != norbs[s] || vplus[s].ncols() != norbs[s] {
            return Err(GxtbError::DimensionMismatch {
                context: format!("td_response::uhf_rpa_amplitude_geometry_response: V₊^{s}"),
                expected: format!("{0}x{0}", norbs[s]),
                actual: format!("{}x{}", vplus[s].nrows(), vplus[s].ncols()),
            });
        }
    }
    let dim_alpha = alpha_space.dim();
    let gaps: Vec<f64> = alpha_space
        .gaps
        .iter()
        .chain(beta_space.gaps.iter())
        .copied()
        .collect();
    let dim = gaps.len();
    for (k, gap) in gaps.iter().enumerate() {
        if !(*gap > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "td_response: the UHF-RPA response needs positive orbital-energy gaps; pair {k} \
                 has Δε = {gap:.6e}"
            )));
        }
    }
    let mut vplus_flat = alpha_space.flatten(vplus[0]);
    vplus_flat.extend(beta_space.flatten(vplus[1]));
    let vminus_flat: Vec<f64> = vplus_flat
        .iter()
        .zip(gaps.iter())
        .map(|(v, gap)| omega / gap * v)
        .collect();
    let biorthogonal: f64 = vplus_flat
        .iter()
        .zip(vminus_flat.iter())
        .map(|(a, b)| a * b)
        .sum();
    if !((biorthogonal - 1.0).abs() <= 1.0e-8) {
        return Err(GxtbError::InvalidInput(format!(
            "td_response: the UHF-RPA root must satisfy ⟨V₊, V₋⟩ = 1 over α ⊕ β (V₋ = ωΔ⁻¹V₊), \
             got {biorthogonal:.12e}"
        )));
    }
    let sqrt_omega = omega.sqrt();
    let sqrt_gaps: Vec<f64> = gaps.iter().map(|gap| gap.sqrt()).collect();
    let z_flat: Vec<f64> = vplus_flat
        .iter()
        .zip(sqrt_gaps.iter())
        .map(|(v, s)| sqrt_omega * v / s)
        .collect();
    let mut delta_b = delta_b_gaps(alpha_space, legs[0]);
    delta_b.extend(delta_b_gaps(beta_space, legs[1]));

    // --- Ω^b Z (the closed-shell construction, spin block by spin block) ---
    let w_flat: Vec<f64> = z_flat
        .iter()
        .zip(sqrt_gaps.iter())
        .map(|(z, s)| z * s)
        .collect();
    let w_alpha = alpha_space.unflatten(&w_flat[..dim_alpha], norbs[0]);
    let w_beta = beta_space.unflatten(&w_flat[dim_alpha..], norbs[1]);
    let k_geo_w = [k_geo[0].scaled(sqrt_omega), k_geo[1].scaled(sqrt_omega)];
    let apbw_trans = operator_geometry_derivative_uhf(
        generated,
        options,
        system,
        legs,
        [&w_alpha, &w_beta],
        2.0,
        [&k_geo_w[0], &k_geo_w[1]],
        base_alpha,
        base_beta,
    )?;
    let mut apbw_flat = alpha_space.flatten(&apbw_trans[0]);
    apbw_flat.extend(beta_space.flatten(&apbw_trans[1]));
    let sigma_plus = aplusb_sigma_uhf(
        generated,
        options,
        system,
        alpha_space,
        beta_space,
        base_alpha,
        base_beta,
        &w_flat,
    )?;
    let rates = [
        canonical_rotation_rate(propagators[0], legs[0])?,
        canonical_rotation_rate(propagators[1], legs[1])?,
    ];
    let wact_sigma = canonical_rate_action_uhf(propagators, spaces, &rates, &sigma_plus)?;
    let wact_wplus = canonical_rate_action_uhf(propagators, spaces, &rates, &w_flat)?;
    let a_wact_wplus = aplusb_sigma_uhf(
        generated,
        options,
        system,
        alpha_space,
        beta_space,
        base_alpha,
        base_beta,
        &wact_wplus,
    )?;
    for (entry, (ws, aws)) in apbw_flat
        .iter_mut()
        .zip(wact_sigma.iter().zip(a_wact_wplus.iter()))
    {
        *entry += ws - aws;
    }
    let sb_z: Vec<f64> = z_flat
        .iter()
        .zip(sqrt_gaps.iter())
        .zip(delta_b.iter())
        .map(|((z, s), d)| d / (2.0 * s) * z)
        .collect();
    let a_sb_z = aplusb_sigma_uhf(
        generated,
        options,
        system,
        alpha_space,
        beta_space,
        base_alpha,
        base_beta,
        &sb_z,
    )?;
    let mut obz = vec![0.0; dim];
    for k in 0..dim {
        let s = sqrt_gaps[k];
        let sb = delta_b[k] / (2.0 * s);
        obz[k] = sb * sigma_plus[k] + s * apbw_flat[k] + s * a_sb_z[k];
    }
    let omega_derivative: f64 = z_flat
        .iter()
        .zip(obz.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        / (2.0 * omega);

    // --- (Ω − ω²) Z^b = −P(Ω^b Z) on Z^⊥, MINRES --------------------------
    let project = |v: &mut [f64]| {
        let overlap: f64 = v.iter().zip(z_flat.iter()).map(|(a, b)| a * b).sum();
        for (entry, zk) in v.iter_mut().zip(z_flat.iter()) {
            *entry -= overlap * zk;
        }
    };
    let mut rhs: Vec<f64> = obz.iter().map(|v| -v).collect();
    project(&mut rhs);
    let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    let floor = config.preconditioner_floor;
    let split: Vec<f64> = gaps
        .iter()
        .map(|gap| (1.0 / (gap * gap - omega * omega).abs().max(floor)).sqrt())
        .collect();
    let label = format!(
        "UHF-RPA-MINRES amplitude response (coordinate {})",
        legs[0].coordinate
    );
    let (u, residual, iterations, converged, warnings) = if b_norm == 0.0 {
        (vec![0.0; dim], 0.0, 0, true, Vec::new())
    } else {
        let mut b_hat: Vec<f64> = rhs.iter().zip(split.iter()).map(|(a, s)| a * s).collect();
        project(&mut b_hat);
        let mut shifted_apply = |v: &[f64]| -> Result<Vec<f64>> {
            let sv: Vec<f64> = v.iter().zip(sqrt_gaps.iter()).map(|(a, s)| a * s).collect();
            let a = aplusb_sigma_uhf(
                generated,
                options,
                system,
                alpha_space,
                beta_space,
                base_alpha,
                base_beta,
                &sv,
            )?;
            let mut sigma: Vec<f64> = a.iter().zip(sqrt_gaps.iter()).map(|(x, s)| x * s).collect();
            for (s, vk) in sigma.iter_mut().zip(v.iter()) {
                *s -= omega * omega * vk;
            }
            Ok(sigma)
        };
        let ProjectedMinres {
            solution,
            residual,
            iterations,
            converged,
            warnings,
        } = projected_minres(
            &mut shifted_apply,
            &z_flat,
            &split,
            &rhs,
            &b_hat,
            b_norm,
            config,
            &label,
        )?;
        (solution, residual, iterations, converged, warnings)
    };
    let (vplus_b, vminus_b, orthogonality, normalization_defect) = finish_rpa_amplitude_response_on(
        &gaps,
        &delta_b,
        &z_flat,
        &u,
        &vplus_flat,
        &vminus_flat,
        omega,
        omega_derivative,
    );
    Ok(UhfRpaAmplitudeResponse {
        vplus: [
            alpha_space.unflatten(&vplus_b[..dim_alpha], norbs[0]),
            beta_space.unflatten(&vplus_b[dim_alpha..], norbs[1]),
        ],
        vminus: [
            alpha_space.unflatten(&vminus_b[..dim_alpha], norbs[0]),
            beta_space.unflatten(&vminus_b[dim_alpha..], norbs[1]),
        ],
        omega_derivative,
        residual,
        iterations,
        converged,
        orthogonality,
        normalization_defect,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// The Z-adjoint
// ---------------------------------------------------------------------------

/// `G_{a,Z}` (theory (20.11)), the derivative of the excited-state gradient
/// expression with respect to the Z-vector at fixed `(X, C)`:
///
/// ```text
///   G_{a,Z} = 2[C_vᵀF_R,aC_o]_vo − (ε_a + ε_i)∘𝔰^a_vo − 2[C_vᵀ K[Sym(C n 𝔰^a Cᵀ)] C_o]_vo ,
/// ```
///
/// with `F_R,a` the analytic frozen Fock geometry column (`hessian::fock_geometry`)
/// and `n` the occupation diagonal; the last two terms are `−W_Zᵀ[𝔰^a]`.
///
/// # Errors
/// Shape mismatches; a kernel action that fails.
pub fn z_adjoint_rhs(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    leg: &CompletedLeg,
    fock_geometry: &Matrix,
) -> Result<Matrix> {
    let norb = propagator.num_orbitals();
    let c = &propagator.orbital_coefficients;
    let eps = &propagator.orbital_energies;
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let s = &leg.overlap_mo;
    // 2[CᵀF_R C]_vo.
    let mut out = mask_vo(propagator, &propagator.fock_to_mo(fock_geometry)?).scaled(2.0);
    // −(ε_a + ε_i) 𝔰_ai.
    for &i in &occupied {
        for &a in &virtuals {
            out[(a, i)] -= (eps[a] + eps[i]) * s[(a, i)];
        }
    }
    // −2[Cᵀ K[Sym(C n 𝔰 Cᵀ)] C]_vo.
    let mut n_s = Matrix::zeros(norb, norb);
    for &i in &occupied {
        for q in 0..norb {
            n_s[(i, q)] = 2.0 * s[(i, q)];
        }
    }
    let weighted_ao = c.mul(&n_s)?.mul(&c.transpose())?;
    let (weighted_sym, _) = split_symmetric_antisymmetric(&weighted_ao);
    let k_w = {
        let state = &generated.electronic_state;
        cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, options, &weighted_sym)?
    };
    let k_w_vo = mask_vo(propagator, &propagator.fock_to_mo(&k_w)?);
    out.add_scaled_assign(&k_w_vo, -2.0)?;
    Ok(out)
}

/// The Z-adjoint solve `(A+B)Λ = rhs` with the production CPHF operator
/// (the same solver call as the Z-vector and the Hessian legs). Returns
/// `Λ` in the `vo` layout with the solve's report.
///
/// # Errors
/// Whatever the unified solver refuses (a diverging or non-finite solve).
pub fn z_adjoint_solve(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    system: &ResponseSystem<f64>,
    rhs: &Matrix,
    label: &str,
    config: &ResponseSolverConfig,
) -> Result<(Matrix, solver::ResponseSolution<f64>)> {
    let state = &generated.electronic_state;
    let mut kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
        Ok(Density::restricted(cpscf_analytic_kernel_apply(
            state,
            &mut generated.scc_potential,
            options,
            dp.single()?,
        )?))
    };
    let solution = solver::solve(
        system,
        &mut kernel,
        &Amplitude::from_ov_matrices(system, &[rhs])?,
        label,
        config,
    )?;
    let lambda = solution.amplitudes.to_ov_matrices(system)?.remove(0);
    Ok((lambda, solution))
}

/// `G^σ_{a,Z}` (theory §20 open-shell arm), the derivative of the UHF-TDA
/// gradient expression with respect to the per-spin Z-vectors at fixed
/// `(X, C)`:
///
/// ```text
///   G^σ_{a,Z} = 2[C^{σᵀ}_v F^σ_R,a C^σ_o]_vo − (ε^σ_a + ε^σ_i)∘𝔰^{a,σ}_vo
///             − 2[C^{σᵀ} K^σ[Y^α, Y^β] C^σ_o]_vo,
///   Y^σ = Sym(C^σ n^σ 𝔰^{a,σ} C^{σᵀ}),  n^σ = 1 on occupied (contrast n = 2
///   closed-shell),  𝔰^{a,σ} = C^{σᵀ}S^{(a)}C^σ.
/// ```
///
/// with `F^σ_R,a` the per-spin frozen Fock geometry column
/// (`analytic_spin_fock_geometry_derivatives`) and `K^σ` the coupled UCPHF
/// kernel; the last two terms are `−W_Zᵀ[𝔰^a]` with the cross-spin kernel
/// folded in (the `W^τ` of spin `τ` depends on both `Z^α_s, Z^β_s`).
pub(crate) fn z_adjoint_rhs_uhf(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    system: &UcphfSystem,
    legs: [&CompletedLeg; 2],
    fock_geometry: [&Matrix; 2],
    base_alpha: &Matrix,
    base_beta: &Matrix,
) -> Result<[Matrix; 2]> {
    use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
    let propagators = [&system.alpha, &system.beta];
    // Y^σ = Sym(C^σ n^σ 𝔰^{a,σ} C^{σᵀ}) per spin (n = 1).
    let mut y_sym: Vec<Matrix> = Vec::with_capacity(2);
    for (propagator, leg) in propagators.iter().zip(legs.iter()) {
        let norb = propagator.num_orbitals();
        let c = &propagator.orbital_coefficients;
        let s = &leg.overlap_mo;
        let mut n_s = Matrix::zeros(norb, norb);
        for &i in propagator.occupied() {
            for q in 0..norb {
                n_s[(i, q)] = s[(i, q)];
            }
        }
        let weighted_ao = c.mul(&n_s)?.mul(&c.transpose())?;
        let (sym, _) = split_symmetric_antisymmetric(&weighted_ao);
        y_sym.push(sym);
    }
    let (k_alpha, k_beta) = {
        let state = &generated.electronic_state;
        ucphf_analytic_kernel_apply(
            state,
            &mut generated.scc_potential,
            options,
            base_alpha,
            base_beta,
            &y_sym[0],
            &y_sym[1],
        )?
    };
    let k_pair = [k_alpha, k_beta];
    let mut out: Vec<Matrix> = Vec::with_capacity(2);
    for s in 0..2 {
        let propagator = propagators[s];
        let leg = legs[s];
        let eps = &propagator.orbital_energies;
        let occupied = propagator.occupied_indices();
        let virtuals = propagator.virtual_indices();
        let mo = &leg.overlap_mo;
        let mut rhs = mask_vo(propagator, &propagator.fock_to_mo(fock_geometry[s])?).scaled(2.0);
        for &i in &occupied {
            for &a in &virtuals {
                rhs[(a, i)] -= (eps[a] + eps[i]) * mo[(a, i)];
            }
        }
        let k_vo = mask_vo(propagator, &propagator.fock_to_mo(&k_pair[s])?);
        rhs.add_scaled_assign(&k_vo, -2.0)?;
        out.push(rhs);
    }
    Ok([out.remove(0), out.remove(0)])
}

/// The coupled UHF Z-adjoint solve `(A+B)^UHF Λ = rhs` with the production
/// UCPHF operator (`ResponseSystem::molecular_unrestricted`). Returns the
/// per-spin `Λ^σ` in the `vo` layout with the solve's report.
pub(crate) fn z_adjoint_solve_uhf(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    system: &ResponseSystem<f64>,
    rhs: [&Matrix; 2],
    label: &str,
    config: &ResponseSolverConfig,
) -> Result<([Matrix; 2], solver::ResponseSolution<f64>)> {
    use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
    let state = &generated.electronic_state;
    // Base densities for the coupled kernel (cloned once; the closure borrows them).
    let (pa, pb) = {
        (
            state.alpha_density.clone().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "z_adjoint_solve_uhf: the converged α density is missing".to_string(),
                )
            })?,
            state.beta_density.clone().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "z_adjoint_solve_uhf: the converged β density is missing".to_string(),
                )
            })?,
        )
    };
    let mut kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
        let (da, db) = dp.pair()?;
        let (ka, kb) = ucphf_analytic_kernel_apply(
            state,
            &mut generated.scc_potential,
            options,
            &pa,
            &pb,
            da,
            db,
        )?;
        Ok(Density::unrestricted(ka, kb))
    };
    let solution = solver::solve(
        system,
        &mut kernel,
        &Amplitude::from_ov_matrices(system, &[rhs[0], rhs[1]])?,
        label,
        config,
    )?;
    let mut lambdas = solution.amplitudes.to_ov_matrices(system)?;
    let beta = lambdas.remove(1);
    let alpha = lambdas.remove(0);
    Ok(([alpha, beta], solution))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::assembly_2np1::nuclear_first_order_legs;
    use crate::response::gradient::excited_state_gradient;
    use crate::response::kernel_jet::FrozenKernelJet;
    use crate::response::{TdMethod, TdOptions, excitations_from_state};

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// Water with every symmetry element removed (no accidental zero in any
    /// coordinate of the gates).
    fn distorted_water() -> Molecule {
        let atom = |z: u8, position: [f64; 3]| Atom {
            atomic_number: z,
            position,
        };
        Molecule::new(
            vec![
                atom(8, [0.03, 0.05, 0.10]),
                atom(1, [1.45, 1.10, -0.20]),
                atom(1, [-1.52, 1.04, 0.17]),
            ],
            0,
        )
        .expect("water")
    }

    /// The analytic-Hessian SCF tolerances (the wave-11 lesson: a loose SCF
    /// puts a SMOOTH bias into every finite-difference reference).
    fn options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;
        options.include_derivative_buffers = true;
        options
    }

    fn td() -> TdOptions {
        TdOptions {
            n_states: 1,
            method: TdMethod::Tda,
            spin: TdSpin::Singlet,
            tolerance: 1.0e-10,
            max_iterations: 200,
            include_antisym_exchange: false,
        }
    }

    fn rpa_td() -> TdOptions {
        TdOptions {
            n_states: 1,
            method: TdMethod::Rpa,
            spin: TdSpin::Singlet,
            tolerance: 1.0e-10,
            max_iterations: 200,
            include_antisym_exchange: false,
        }
    }

    /// The converged pieces one gate needs: the state, the lowest TDA root
    /// (unit-normalized, `vo` layout), its energy, the propagator and the
    /// ov space.
    struct Root {
        generated: GeneratedScfState,
        propagator: OccVirtResponsePropagator,
        space: OvSpace,
        x: Matrix,
        omega: f64,
    }

    fn lowest_root(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> Root {
        let (root, _) = root_k(calculator, molecule, options, 0);
        root
    }

    /// The SCF pieces (root-independent) plus every solved normalized root.
    struct RootBasis {
        generated: GeneratedScfState,
        propagator: OccVirtResponsePropagator,
        space: OvSpace,
        roots: Vec<(Matrix, f64)>,
    }

    fn root_basis(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        n_states: usize,
    ) -> RootBasis {
        let mut generated = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        let mut td_n = td();
        td_n.n_states = n_states;
        let spectrum = excitations_from_state(&mut generated, options, &td_n).expect("TDA");
        assert!(
            spectrum.states.len() >= n_states,
            "TDA returned {} states, asked {n_states}",
            spectrum.states.len()
        );
        let (fock, overlap, electrons) = {
            let s = &generated.electronic_state;
            (
                s.fock.clone().expect("Fock"),
                s.overlap.clone().expect("overlap"),
                s.electron_count.expect("electrons"),
            )
        };
        let propagator =
            OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)
                .expect("propagator");
        let space = OvSpace::from_propagator(&propagator);
        let norb = propagator.num_orbitals();
        let roots = spectrum.states[..n_states]
            .iter()
            .map(|s| {
                let norm = s.amplitudes.iter().map(|v| v * v).sum::<f64>().sqrt();
                let scaled: Vec<f64> = s.amplitudes.iter().map(|v| v / norm).collect();
                (space.unflatten(&scaled, norb), s.omega)
            })
            .collect();
        RootBasis {
            generated,
            propagator,
            space,
            roots,
        }
    }

    /// The k-th TDA root (unit-normalized, `vo` layout) plus the normalized
    /// lower roots `X_0..X_{k-1}` (kept for diagnostics; the MINRES projector
    /// removes only the root itself).
    fn root_k(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        k: usize,
    ) -> (Root, Vec<Matrix>) {
        let basis = root_basis(calculator, molecule, options, k + 1);
        let lower = basis.roots[..k].iter().map(|(x, _)| x.clone()).collect();
        let (x, omega) = basis.roots[k].clone();
        (
            Root {
                generated: basis.generated,
                propagator: basis.propagator,
                space: basis.space,
                x,
                omega,
            },
            lower,
        )
    }

    /// Gate 0 for the MINRES route (theory §20.8): on the lowest root the
    /// indefinite solver must reproduce the projected-CG response to solver
    /// tolerance — same right-hand side, same projector.
    #[test]
    fn projected_response_keeps_the_exact_scaled_solution() {
        let root = [0.6, 0.8, 0.0];
        let perpendicular = [-0.8, 0.6, 0.0];
        let split = [1.0, 2.0, 3.0];
        for factor in [1.0, 1e-16, 1e-150] {
            let mut rhs = [-2.4 * factor, 1.8 * factor, 5.0 * factor];
            let magnitude = normalize_tda_rhs(&mut rhs);
            let mut preconditioned = [rhs[0], 2.0 * rhs[1], 3.0 * rhs[2]];
            project_tda_root(&mut preconditioned, &root);
            let result = projected_minres(
                &mut |v| {
                    let y: f64 = v.iter().zip(perpendicular).map(|(a, b)| a * b).sum();
                    Ok(vec![
                        2.0 * y * perpendicular[0],
                        2.0 * y * perpendicular[1],
                        -4.0 * v[2],
                    ])
                },
                &root,
                &split,
                &rhs,
                &preconditioned,
                1.0,
                &Default::default(),
                "two-state complement",
            )
            .unwrap();
            let expected = [-1.2, 0.9, -1.25];
            let error = result
                .solution
                .iter()
                .zip(expected)
                .map(|(actual, reference)| (actual * magnitude / factor - reference).abs())
                .fold(0.0, f64::max);
            println!(
                "projected forcing scale {factor:.1e}, analytic solution error {error:.3e}, residual {:.3e}",
                result.residual
            );
            assert!(
                result.converged
                    && result.iterations > 0
                    && error < 1e-12
                    && result.residual < 1e-12
            );
        }
    }

    #[test]
    fn a_near_degenerate_root_amplifies_a_resolvable_weak_perturbation() {
        let root = [1., 0., 0.];
        let gap = 2f64.powi(-30);
        let forcing = 2f64.powi(-50);
        let mut rhs = [0., -forcing, 0.];
        let scale = normalize_tda_rhs(&mut rhs);
        let result = projected_minres(
            &mut |v| Ok(vec![0.0, gap * v[1], 0.5 * v[2]]),
            &root,
            &[1.; 3],
            &rhs,
            &rhs,
            1.0,
            &Default::default(),
            "near-degenerate TDA",
        )
        .unwrap();
        let x: Vec<_> = result.solution.iter().map(|u| u * scale).collect();
        let measured = (gap * x[1] + forcing).abs() / forcing;
        println!(
            "TDA gap {gap:.12e}, forcing {forcing:.12e}, amplitude {:.12e}, true residual {measured:.3e}",
            x[1]
        );
        assert_eq!(x, [0.0, -2f64.powi(-20), 0.0]);
        assert_eq!(result.residual, measured);
        assert!(result.iterations > 0 && result.converged);
    }


    #[test]
    fn approaching_an_excitation_degeneracy_preserves_resolved_amplitude_response() {
        let root = [1.0, 0.0, 0.0];
        let config = ResponseSolverConfig {
            tolerance: 1.0e-11,
            accept_residual: 1.0e-10,
            ..Default::default()
        };
        let omega = 0.2;
        let upper_gap = 0.8 - omega;
        let solve = |gap: f64, neighbor_coupling: f64| {
            let mut rhs = [0.0, -neighbor_coupling, 0.02];
            let scale = normalize_tda_rhs(&mut rhs);
            let mut answer = projected_minres(
                &mut |v| Ok(vec![0.0, gap * v[1], upper_gap * v[2]]),
                &root,
                &[1.0; 3],
                &rhs,
                &rhs,
                1.0,
                &config,
                "TDA excitation separation",
            )?;
            for component in &mut answer.solution {
                *component *= scale;
            }
            Ok::<_, GxtbError>(answer)
        };
        for separation in [0.01, 0.0001, 1.0e-6] {
            let gap = (omega + separation) - omega;
            let response = solve(gap, 0.03).unwrap();
            let exact = [0.0, -0.03 / gap, 0.02 / upper_gap];
            let vector_error = tda_residual(&response.solution, &exact) / exact[1].abs();
            let residual = (gap * response.solution[1] + 0.03)
                .hypot(upper_gap * response.solution[2] - 0.02)
                / 0.03_f64.hypot(0.02);
            println!(
                "gap {gap:.6e} Eh, amplitude {:.9e} per unit displacement, relative vector error {vector_error:.3e}, true residual {residual:.3e}",
                response.solution[1]
            );
            assert!(response.converged && response.iterations > 0);
            assert!(vector_error <= 1.0e-10_f64.max(32.0 * f64::EPSILON * upper_gap / gap));
            assert!(residual <= 1.0e-10, "{residual:.3e}");
            assert_eq!(response.solution[0], 0.0);
        }

        let failure = solve(0.0, 0.03)
            .err()
            .expect("the repeated root is coupled to the nuclear perturbation");
        assert!(failure.to_string().contains("singular"), "{failure}");
        println!("incompatible repeated root: {failure}");
        let compatible = solve(0.0, 0.0).unwrap();
        assert!(compatible.converged, "{:.3e}", compatible.residual);
        assert!(compatible.warnings.is_empty());
        assert_eq!(compatible.solution[..2], [0.0, 0.0]);
        assert!((compatible.solution[2] - 0.02 / upper_gap).abs() < 1.0e-13);
    }

    #[test]
    fn minres_reproduces_the_cg_response_on_the_lowest_root() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let b = 4usize;
        let mut root = lowest_root(&calculator, &molecule, &options);
        let density = root
            .generated
            .electronic_state
            .density
            .clone()
            .expect("density");
        let d_sym = symmetric_transition_density(&root.propagator, &root.x).expect("D_s");
        let kernel_geometry = {
            let engine =
                FrozenKernelJet::new(&calculator, &molecule, &options, &root.generated, &density);
            engine
                .fock_p_coordinates(b, b, &d_sym)
                .expect("K^(b)[D_s]")
                .derivative([1, 0])
                .expect("[1,0]")
                .clone()
        };
        let system = ResponseSystem::molecular_restricted(&root.propagator).expect("system");
        let (legs, _) = nuclear_first_order_legs(
            &calculator,
            &molecule,
            &options,
            &mut root.generated,
            &root.propagator,
            &system,
            &config,
        )
        .expect("CPHF legs");
        let leg = complete_leg(&root.propagator, &legs[b], b).expect("completed leg");
        let cg = amplitude_geometry_response(
            &mut root.generated,
            &options,
            &root.propagator,
            &root.space,
            TdSpin::Singlet,
            &leg,
            &root.x,
            root.omega,
            true,
            &kernel_geometry,
            &config,
        )
        .expect("CG response");
        assert!(cg.converged);
        for factor in [1e-10, 1e-16, 1e-25] {
            let tiny = CompletedLeg {
                coordinate: leg.coordinate,
                rotation: leg.rotation.scaled(factor),
                transported_fock: leg.transported_fock.scaled(factor),
                overlap_mo: leg.overlap_mo.scaled(factor),
                fock_mo: leg.fock_mo.scaled(factor),
                density: leg.density.scaled(factor),
                brillouin_residual: leg.brillouin_residual * factor,
            };
            let response = amplitude_geometry_response(
                &mut root.generated,
                &options,
                &root.propagator,
                &root.space,
                TdSpin::Singlet,
                &tiny,
                &root.x,
                root.omega,
                true,
                &kernel_geometry.scaled(factor),
                &config,
            )
            .unwrap();
            let relative = response
                .amplitude
                .scaled(1.0 / factor)
                .sub(&cg.amplitude)
                .unwrap()
                .max_abs()
                / cg.amplitude.max_abs();
            println!(
                "TDA forcing scaled by {factor:.1e}, amplitude relative error {relative:.3e}, residual {:.3e}",
                response.residual
            );
            assert!(response.converged && response.iterations > 0 && relative < 1e-8);
        }
        let minres = amplitude_geometry_response_minres(
            &mut root.generated,
            &options,
            &root.propagator,
            &root.space,
            TdSpin::Singlet,
            &leg,
            &root.x,
            root.omega,
            &kernel_geometry,
            &config,
        )
        .expect("MINRES response");
        assert!(
            minres.converged,
            "MINRES did not converge on the lowest root"
        );
        let scale = cg.amplitude.max_abs().max(1.0e-300);
        let diff = cg
            .amplitude
            .sub(&minres.amplitude)
            .expect("shape")
            .max_abs();
        let domega = (cg.omega_derivative - minres.omega_derivative).abs();
        eprintln!(
            "the excited-state Hessian gate 0 (coordinate {b}): MINRES vs CG |X^b| diff {diff:.3e} on scale \
             {scale:.3e}; |dω| diff {domega:.3e}; MINRES residual {res:.3e} in {it} steps",
            res = minres.residual,
            it = minres.iterations,
        );
        assert!(
            diff <= 1.0e-10 * scale,
            "MINRES deviates from CG by {diff:.3e} on {scale:.3e}"
        );
        assert!(
            domega <= 1.0e-10 * domega.max(cg.omega_derivative.abs()).max(1.0e-300),
            "ω^b deviates by {domega:.3e}"
        );
    }

    /// Gate 2 for a root above the lowest (theory §20.8): the MINRES `X^b`
    /// against the Richardson difference of the RE-CONVERGED root-1 `D_s`,
    /// with the root followed by amplitude overlap across displacements.
    #[test]
    fn minres_amplitude_response_matches_the_richardson_difference_of_root_one() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let b = 4usize;
        let (mut root, lower) = root_k(&calculator, &molecule, &options, 1);
        assert_eq!(lower.len(), 1, "need X_0 alongside X_1");
        eprintln!(
            "the excited-state Hessian gate 2-higher: ω_0 vs ω_1 separation is {:.6} Eh (root following needs a gap)",
            root.omega - lower_omega(&calculator, &molecule, &options)
        );
        let density = root
            .generated
            .electronic_state
            .density
            .clone()
            .expect("density");
        let d_sym = symmetric_transition_density(&root.propagator, &root.x).expect("D_s");
        let kernel_geometry = {
            let engine =
                FrozenKernelJet::new(&calculator, &molecule, &options, &root.generated, &density);
            engine
                .fock_p_coordinates(b, b, &d_sym)
                .expect("K^(b)[D_s]")
                .derivative([1, 0])
                .expect("[1,0]")
                .clone()
        };
        let system = ResponseSystem::molecular_restricted(&root.propagator).expect("system");
        let (legs, _) = nuclear_first_order_legs(
            &calculator,
            &molecule,
            &options,
            &mut root.generated,
            &root.propagator,
            &system,
            &config,
        )
        .expect("CPHF legs");
        let leg = complete_leg(&root.propagator, &legs[b], b).expect("completed leg");
        let response = amplitude_geometry_response_minres(
            &mut root.generated,
            &options,
            &root.propagator,
            &root.space,
            TdSpin::Singlet,
            &leg,
            &root.x,
            root.omega,
            &kernel_geometry,
            &config,
        )
        .expect("MINRES root-1 response");
        assert!(
            response.converged,
            "MINRES root-1 response did not converge"
        );
        // Analytic dD_s/dR_b (transported-gauge response + rotation).
        let c = &root.propagator.orbital_coefficients;
        let mut analytic = symmetric_transition_density(&root.propagator, &response.amplitude)
            .expect("Sym(C X^b Cᵀ)");
        let mut rotated = leg.rotation.mul(&root.x).expect("U X");
        rotated
            .add_assign(&root.x.mul(&leg.rotation.transpose()).expect("X Uᵀ"))
            .expect("shape");
        let rotated_ao = c
            .mul(&rotated)
            .expect("C ·")
            .mul(&c.transpose())
            .expect("· Cᵀ");
        let (rotated_sym, _) = split_symmetric_antisymmetric(&rotated_ao);
        analytic.add_assign(&rotated_sym).expect("shape");
        // Reference root amplitudes for following (three roots solved at
        // every displacement; the followed root is the one with the largest
        // |overlap|, so a flip is tracked rather than trusted by index).
        let x_ref: Vec<f64> = root.space.flatten(&root.x);
        let followed = |step: f64| -> Matrix {
            let mut atoms = molecule.atoms().to_vec();
            atoms[b / 3].position[b % 3] += step;
            let moved = Molecule::new(atoms, 0).expect("displaced water");
            let shifted = root_basis(&calculator, &moved, &options, 3);
            let (best, overlap) = shifted
                .roots
                .iter()
                .map(|(x, _)| {
                    let ov: f64 = shifted
                        .space
                        .flatten(x)
                        .iter()
                        .zip(x_ref.iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    (x, ov)
                })
                .max_by(|(_, a), (_, b)| a.abs().partial_cmp(&b.abs()).expect("finite overlap"))
                .expect("a solved root");
            let d = symmetric_transition_density(&shifted.propagator, best).expect("D_s");
            eprintln!(
                "the excited-state Hessian gate 2-higher: displacement {step:+.1e} root overlap {overlap:+.6}"
            );
            assert!(
                overlap.abs() > 0.9,
                "root following lost: best overlap {overlap:.3} at step {step:e}"
            );
            d.scaled(overlap.signum())
        };
        let central = |h: f64| -> Matrix {
            let mut fd = followed(h);
            fd.add_scaled_assign(&followed(-h), -1.0).expect("shape");
            fd.scaled(1.0 / (2.0 * h))
        };
        let h = 1.0e-3;
        let fd_2h = central(2.0 * h);
        let fd_h = central(h);
        let fd_half = central(0.5 * h);
        let nao = analytic.nrows();
        let scale = analytic.max_abs();
        let mut err_2h = 0.0_f64;
        let mut err_h = 0.0_f64;
        let mut err_r = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                let richardson = (4.0 * fd_half[(i, j)] - fd_h[(i, j)]) / 3.0;
                err_2h = err_2h.max((fd_2h[(i, j)] - analytic[(i, j)]).abs());
                err_h = err_h.max((fd_h[(i, j)] - analytic[(i, j)]).abs());
                err_r = err_r.max((richardson - analytic[(i, j)]).abs());
            }
        }
        let ratio = err_2h / err_h.max(1.0e-300);
        let fd_smooth = fd_h.sub(&fd_half).expect("shape").max_abs();
        let fd_scale = fd_h.max_abs();
        let an_scale = analytic.max_abs();
        eprintln!(
            "the excited-state Hessian gate 2-higher (coordinate {b}): root-1 dD_s/dR analytic scale {scale:.3e}; FD \
             error at 2h / h = {err_2h:.3e} / {err_h:.3e} (ratio {ratio:.3}); vs Richardson \
             {err_r:.3e}; MINRES residual {res:.3e}; |fd_h| {fd_scale:.3e} |analytic| \
             {an_scale:.3e} |fd_h - fd_half| {fd_smooth:.3e}",
            res = response.residual,
        );
        assert!(scale > 1.0e-3, "vacuous: root-1 |dD_s/dR| = {scale:.3e}");
        if err_h > 1.0e-8 * scale {
            assert!(
                (3.5..=4.5).contains(&ratio),
                "Richardson ratio {ratio:.3} outside [3.5, 4.5]"
            );
        }
        assert!(
            err_r <= 1.0e-6 * scale,
            "root-1 dD_s/dR: {err_r:.3e} > 1e-6 × {scale:.3e}"
        );
        // Orthogonality against the root itself is measured, not imposed.
        eprintln!(
            "the excited-state Hessian gate 2-higher: |X_1ᵀX^b| {orth:.3e}",
            orth = response.orthogonality
        );
        assert!(
            response.orthogonality <= 1.0e-8,
            "MINRES response not orthogonal to its root"
        );
    }

    /// The ω_0 of the reference geometry, for the gap diagnostic above.
    fn lower_omega(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> f64 {
        lowest_root(calculator, molecule, options).omega
    }

    /// Gate 1 (theory §20.7 (1)): `ω^b = Xᵀ𝒜^bX` from the completed CPHF
    /// legs against the analytic excited-state gradient of
    /// `response::gradient` — two routes sharing no response solve (the
    /// Z-vector route forms no `U^b`; this route forms no `Z`).
    #[test]
    fn omega_derivative_by_the_orbital_response_matches_the_z_vector_gradient() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let mut root = lowest_root(&calculator, &molecule, &options);
        let nat = molecule.len();
        let ndof = 3 * nat;
        let density = root
            .generated
            .electronic_state
            .density
            .clone()
            .expect("density");
        let d_sym = symmetric_transition_density(&root.propagator, &root.x).expect("D_s");
        // K^{(b)}[D_s] for every coordinate (the engine borrows the state
        // immutably; the legs and the responses need it mutably afterwards).
        let kernel_geometry: Vec<Matrix> = {
            let engine =
                FrozenKernelJet::new(&calculator, &molecule, &options, &root.generated, &density);
            (0..ndof)
                .map(|b| {
                    engine
                        .fock_p_coordinates(b, b, &d_sym)
                        .expect("K^(b)[D_s]")
                        .derivative([1, 0])
                        .expect("[1,0]")
                        .clone()
                })
                .collect()
        };
        let system = ResponseSystem::molecular_restricted(&root.propagator).expect("system");
        let (legs, status) = nuclear_first_order_legs(
            &calculator,
            &molecule,
            &options,
            &mut root.generated,
            &root.propagator,
            &system,
            &config,
        )
        .expect("CPHF legs");
        assert!(status.converged, "the CPHF legs did not converge");
        let (_, reference) = excited_state_gradient(&calculator, &molecule, &options, &td(), 0)
            .expect("analytic excited-state gradient");
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        let mut worst_brillouin = 0.0_f64;
        let mut worst_orthogonality = 0.0_f64;
        for b in 0..ndof {
            let leg = complete_leg(&root.propagator, &legs[b], b).expect("completed leg");
            worst_brillouin = worst_brillouin.max(leg.brillouin_residual);
            let response = amplitude_geometry_response(
                &mut root.generated,
                &options,
                &root.propagator,
                &root.space,
                TdSpin::Singlet,
                &leg,
                &root.x,
                root.omega,
                true,
                &kernel_geometry[b],
                &config,
            )
            .expect("amplitude response");
            assert!(
                response.converged,
                "coordinate {b}: the amplitude response did not converge: {:?}",
                response.warnings
            );
            worst_orthogonality = worst_orthogonality.max(response.orthogonality);
            let expected = reference.excitation_gradient[b / 3][b % 3];
            let delta = (response.omega_derivative - expected).abs();
            eprintln!(
                "the excited-state Hessian gate 1 coordinate {b}: ω^b (U^b route) {:+.12e} vs Z-vector gradient \
                 {expected:+.12e} (Δ {delta:.3e}; X^b residual {:.2e} in {} steps)",
                response.omega_derivative, response.residual, response.iterations
            );
            worst = worst.max(delta);
            scale = scale.max(expected.abs());
        }
        eprintln!(
            "the excited-state Hessian gate 1: worst |Δω^b| {worst:.3e} on scale {scale:.3e}; Brillouin residual of \
             the transported Fock {worst_brillouin:.3e}; |XᵀX^b| {worst_orthogonality:.3e}"
        );
        assert!(scale > 1.0e-3, "vacuous gate: |dω/dR| = {scale:.3e}");
        assert!(
            worst_brillouin <= 1.0e-8,
            "𝓕^b_vo does not vanish: {worst_brillouin:.3e}"
        );
        assert!(worst_orthogonality <= 1.0e-12);
        assert!(
            worst <= 1.0e-9 * scale,
            "ω^b: {worst:.3e} > 1e-9 × {scale:.3e}"
        );
    }

    fn td_triplet() -> TdOptions {
        TdOptions {
            n_states: 1,
            method: TdMethod::Tda,
            spin: TdSpin::Triplet,
            tolerance: 1.0e-10,
            max_iterations: 200,
            include_antisym_exchange: false,
        }
    }

    fn rpa_td_triplet() -> TdOptions {
        TdOptions {
            n_states: 1,
            method: TdMethod::Rpa,
            spin: TdSpin::Triplet,
            tolerance: 1.0e-10,
            max_iterations: 200,
            include_antisym_exchange: false,
        }
    }

    fn lowest_triplet_root(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> Root {
        let mut generated = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        let spectrum =
            excitations_from_state(&mut generated, options, &td_triplet()).expect("triplet TDA");
        let state = &spectrum.states[0];
        let (fock, overlap, electrons) = {
            let s = &generated.electronic_state;
            (
                s.fock.clone().expect("Fock"),
                s.overlap.clone().expect("overlap"),
                s.electron_count.expect("electrons"),
            )
        };
        let propagator =
            OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)
                .expect("propagator");
        let space = OvSpace::from_propagator(&propagator);
        let norb = propagator.num_orbitals();
        let norm = state.amplitudes.iter().map(|v| v * v).sum::<f64>().sqrt();
        let scaled: Vec<f64> = state.amplitudes.iter().map(|v| v / norm).collect();
        let x = space.unflatten(&scaled, norb);
        Root {
            generated,
            propagator,
            space,
            x,
            omega: state.omega,
        }
    }

    /// Gate 1T (theory §20.7 (1) adapted to triplets): `ω^b = Xᵀ𝒜^{T,b}X`
    /// from the triplet operator arm (`operator_geometry_derivative_triplet`
    /// with the spin-embedded `K^{T,(b)}_unscaled[D_s]`) against the SHIPPED
    /// triplet TDA gradient (wave-11 oracle, ratio 3.999).
    #[test]
    fn triplet_tda_omega_derivative_matches_the_triplet_gradient() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let mut root = lowest_triplet_root(&calculator, &molecule, &options);
        let nat = molecule.len();
        let ndof = 3 * nat;
        let density = root
            .generated
            .electronic_state
            .density
            .clone()
            .expect("density");
        let d_sym = symmetric_transition_density(&root.propagator, &root.x).expect("D_s");
        // Triplet K^{(b)}_unscaled[D_s] per coordinate: spin α at (+D,−D) halved.
        let kernel_geometry: Vec<Matrix> = {
            let half = density.scaled(0.5);
            let mut fake = root.generated.clone();
            fake.electronic_state.alpha_density = Some(half.clone());
            fake.electronic_state.beta_density = Some(half.clone());
            if let Some(fock) = root.generated.electronic_state.fock.clone() {
                fake.electronic_state.alpha_fock = Some(fock.clone());
                fake.electronic_state.beta_fock = Some(fock);
            }
            let spin_engine =
                FrozenKernelJet::new(&calculator, &molecule, &options, &fake, &density);
            let minus_d = d_sym.scaled(-1.0);
            let nat_pat = molecule.len();
            let unit = |coordinate: usize| -> Vec<[f64; 3]> {
                let mut pattern = vec![[0.0; 3]; nat_pat];
                pattern[coordinate / 3][coordinate % 3] = 1.0;
                pattern
            };
            (0..ndof)
                .map(|b| {
                    let (alpha_out, _) = spin_engine
                        .fock_p_directions_unrestricted(&unit(b), &unit(b), &d_sym, &minus_d)
                        .expect("K^{T,(b)}");
                    alpha_out
                        .derivative([1, 0])
                        .expect("[1,0]")
                        .clone()
                        .scaled(0.5)
                })
                .collect()
        };
        let system = ResponseSystem::molecular_restricted(&root.propagator).expect("system");
        let (legs, status) = nuclear_first_order_legs(
            &calculator,
            &molecule,
            &options,
            &mut root.generated,
            &root.propagator,
            &system,
            &config,
        )
        .expect("CPHF legs");
        assert!(status.converged, "the CPHF legs did not converge");
        let (_, reference) =
            excited_state_gradient(&calculator, &molecule, &options, &td_triplet(), 0)
                .expect("triplet gradient");
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        let mut worst_brillouin = 0.0_f64;
        let mut worst_orthogonality = 0.0_f64;
        for b in 0..ndof {
            let leg = complete_leg(&root.propagator, &legs[b], b).expect("completed leg");
            worst_brillouin = worst_brillouin.max(leg.brillouin_residual);
            let response = amplitude_geometry_response(
                &mut root.generated,
                &options,
                &root.propagator,
                &root.space,
                TdSpin::Triplet,
                &leg,
                &root.x,
                root.omega,
                true,
                &kernel_geometry[b],
                &config,
            )
            .expect("triplet amplitude response");
            assert!(
                response.converged,
                "coordinate {b}: triplet response did not converge: {:?}",
                response.warnings
            );
            worst_orthogonality = worst_orthogonality.max(response.orthogonality);
            let expected = reference.excitation_gradient[b / 3][b % 3];
            let delta = (response.omega_derivative - expected).abs();
            eprintln!(
                "the excited-state Hessian gate 1T coordinate {b}: ω^b (triplet U^b) {:+.12e} vs triplet gradient \
                 {expected:+.12e} (Δ {delta:.3e}; residual {:.2e})",
                response.omega_derivative, response.residual
            );
            worst = worst.max(delta);
            scale = scale.max(expected.abs());
        }
        eprintln!(
            "the excited-state Hessian gate 1T: worst |Δω^b| {worst:.3e} on scale {scale:.3e}; Brillouin \
             {worst_brillouin:.3e}; |XᵀX^b| {worst_orthogonality:.3e}"
        );
        assert!(
            scale > 1.0e-3,
            "vacuous triplet gate: |dω/dR| = {scale:.3e}"
        );
        assert!(worst_brillouin <= 1.0e-8);
        assert!(worst_orthogonality <= 1.0e-12);
        assert!(
            worst <= 1.0e-9 * scale,
            "triplet ω^b: {worst:.3e} > 1e-9 × {scale:.3e}"
        );
    }

    struct RpaTripletRoot {
        generated: GeneratedScfState,
        propagator: OccVirtResponsePropagator,
        space: OvSpace,
        vplus: Matrix,
        omega: f64,
    }

    fn lowest_rpa_triplet_root(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> RpaTripletRoot {
        let mut generated = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        let spectrum = excitations_from_state(&mut generated, options, &rpa_td_triplet())
            .expect("RPA triplet");
        let state = &spectrum.states[0];
        let (fock, overlap, electrons) = {
            let s = &generated.electronic_state;
            (
                s.fock.clone().expect("Fock"),
                s.overlap.clone().expect("overlap"),
                s.electron_count.expect("electrons"),
            )
        };
        let propagator =
            OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)
                .expect("propagator");
        let space = OvSpace::from_propagator(&propagator);
        let norb = propagator.num_orbitals();
        assert_eq!(state.amplitudes.len(), space.dim());
        let vplus_flat = state.amplitudes.clone();
        let vminus_flat: Vec<f64> = vplus_flat
            .iter()
            .zip(space.gaps.iter())
            .map(|(v, gap)| state.omega / gap * v)
            .collect();
        let biorthogonal: f64 = vplus_flat
            .iter()
            .zip(vminus_flat.iter())
            .map(|(a, b)| a * b)
            .sum();
        assert!(
            (biorthogonal - 1.0).abs() <= 1.0e-6,
            "triplet RPA root not ⟨V₊,V₋⟩-normalized: {biorthogonal:.12e}"
        );
        let vplus = space.unflatten(&vplus_flat, norb);
        RpaTripletRoot {
            generated,
            propagator,
            space,
            vplus,
            omega: state.omega,
        }
    }

    /// Gate 1RT (theory §20.7 (1) adapted to triplet RPA): `ω^b = ZᵀΩ^{T,b}Z/2ω`
    /// from the triplet paired response (`rpa_omega_b_times_z_triplet` +
    /// `aplusb_triplet_sigma` with the spin-embedded `K^{T,(b)}`) against the
    /// SHIPPED triplet RPA gradient.
    #[test]
    fn triplet_rpa_omega_derivative_matches_the_triplet_rpa_gradient() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let mut root = lowest_rpa_triplet_root(&calculator, &molecule, &options);
        let nat = molecule.len();
        let ndof = 3 * nat;
        let density = root
            .generated
            .electronic_state
            .density
            .clone()
            .expect("density");
        let d_sym = symmetric_transition_density(&root.propagator, &root.vplus).expect("D_s");
        let kernel_geometry: Vec<Matrix> = {
            let half = density.scaled(0.5);
            let mut fake = root.generated.clone();
            fake.electronic_state.alpha_density = Some(half.clone());
            fake.electronic_state.beta_density = Some(half.clone());
            if let Some(fock) = root.generated.electronic_state.fock.clone() {
                fake.electronic_state.alpha_fock = Some(fock.clone());
                fake.electronic_state.beta_fock = Some(fock);
            }
            let spin_engine =
                FrozenKernelJet::new(&calculator, &molecule, &options, &fake, &density);
            let minus_d = d_sym.scaled(-1.0);
            let nat_pat = molecule.len();
            let unit = |coordinate: usize| -> Vec<[f64; 3]> {
                let mut pattern = vec![[0.0; 3]; nat_pat];
                pattern[coordinate / 3][coordinate % 3] = 1.0;
                pattern
            };
            (0..ndof)
                .map(|b| {
                    let (alpha_out, _) = spin_engine
                        .fock_p_directions_unrestricted(&unit(b), &unit(b), &d_sym, &minus_d)
                        .expect("K^{T,(b)}");
                    alpha_out
                        .derivative([1, 0])
                        .expect("[1,0]")
                        .clone()
                        .scaled(0.5)
                })
                .collect()
        };
        let system = ResponseSystem::molecular_restricted(&root.propagator).expect("system");
        let (legs, status) = nuclear_first_order_legs(
            &calculator,
            &molecule,
            &options,
            &mut root.generated,
            &root.propagator,
            &system,
            &config,
        )
        .expect("CPHF legs");
        assert!(status.converged);
        let (_, reference) =
            excited_state_gradient(&calculator, &molecule, &options, &rpa_td_triplet(), 0)
                .expect("triplet RPA gradient");
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        let mut worst_ortho = 0.0_f64;
        let mut worst_norm = 0.0_f64;
        for b in 0..ndof {
            let leg = complete_leg(&root.propagator, &legs[b], b).expect("leg");
            let response = rpa_amplitude_geometry_response(
                &mut root.generated,
                &options,
                &root.propagator,
                &root.space,
                TdSpin::Triplet,
                &leg,
                &root.vplus,
                root.omega,
                true,
                &kernel_geometry[b],
                &config,
            )
            .expect("triplet RPA response");
            assert!(response.converged, "coordinate {b}: {response:?}");
            worst_ortho = worst_ortho.max(response.orthogonality);
            worst_norm = worst_norm.max(response.normalization_defect);
            let expected = reference.excitation_gradient[b / 3][b % 3];
            let delta = (response.omega_derivative - expected).abs();
            eprintln!(
                "the excited-state Hessian gate 1RT coordinate {b}: ω^b (triplet RPA) {:+.12e} vs gradient \
                 {expected:+.12e} (Δ {delta:.3e})",
                response.omega_derivative
            );
            worst = worst.max(delta);
            scale = scale.max(expected.abs());
        }
        eprintln!(
            "the excited-state Hessian gate 1RT: worst |Δω^b| {worst:.3e} on scale {scale:.3e}; |ZᵀZ^b| \
             {worst_ortho:.3e}; |V₊^bᵀV₋+V₊ᵀV₋^b| {worst_norm:.3e}"
        );
        assert!(scale > 1.0e-3, "vacuous triplet RPA gate {scale:.3e}");
        assert!(worst_ortho <= 1.0e-12);
        assert!(worst <= 1.0e-9 * scale, "triplet RPA ω^b: {worst:.3e}");
    }

    /// Theory §20.5: the Z-adjoint `Λ^a` solved with the production CPHF
    /// operator, and the MEASUREMENT of the candidate closed form
    /// `Λ^a = −2U^a_vo + κ𝔰^a_vo` for `κ ∈ {0, 1, 2}` — reported, and the
    /// closed form is adopted only if one of them reproduces the solve at
    /// CG tolerance (today it is not adopted; the test only records the
    /// residuals so the claim stays honest).
    #[test]
    fn z_adjoint_solves_and_the_candidate_closed_form_is_measured() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let mut root = lowest_root(&calculator, &molecule, &options);
        let density = root
            .generated
            .electronic_state
            .density
            .clone()
            .expect("density");
        let system = ResponseSystem::molecular_restricted(&root.propagator).expect("system");
        let (legs, _) = nuclear_first_order_legs(
            &calculator,
            &molecule,
            &options,
            &mut root.generated,
            &root.propagator,
            &system,
            &config,
        )
        .expect("CPHF legs");
        let a = 4usize;
        let leg = complete_leg(&root.propagator, &legs[a], a).expect("completed leg");
        let f_r = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_for(
            &calculator,
            &molecule,
            &options,
            &root.generated,
            &density,
            &[a],
        )
        .expect("F_R column")
        .remove(0);
        let rhs = z_adjoint_rhs(&mut root.generated, &options, &root.propagator, &leg, &f_r)
            .expect("G_{a,Z}");
        let (lambda, solution) = z_adjoint_solve(
            &mut root.generated,
            &options,
            &system,
            &rhs,
            "Z-adjoint gate",
            &config,
        )
        .expect("Λ^a");
        assert!(solution.converged, "{:?}", solution.warnings);
        let scale = lambda.max_abs();
        assert!(scale > 1.0e-6, "vacuous Λ^a: {scale:.3e}");
        let u_vo = mask_vo(&root.propagator, &leg.rotation);
        let s_vo = mask_vo(&root.propagator, &leg.overlap_mo);
        for kappa in [0.0, 1.0, 2.0] {
            let mut candidate = u_vo.scaled(-2.0);
            candidate.add_scaled_assign(&s_vo, kappa).expect("shape");
            let mut worst = 0.0_f64;
            for &i in root.propagator.occupied() {
                for &v in root.propagator.virtuals() {
                    worst = worst.max((candidate[(v, i)] - lambda[(v, i)]).abs());
                }
            }
            eprintln!(
                "the excited-state Hessian Z-adjoint (coordinate {a}): |Λ − (−2U_vo + {kappa}·𝔰_vo)| = {worst:.3e} on \
                 scale {scale:.3e} (CG residual {:.2e}, {} steps)",
                solution.residual, solution.iterations
            );
        }
    }

    /// Gate 2 (theory §20.7 (2)), gauge-free: the symmetric AO transition
    /// density of the lowest root, `D_s(R) = Sym(C_v(R) X(R) C_o(R)ᵀ)`, is a
    /// physical object (the amplitudes are not — the canonical orbitals of a
    /// displaced geometry differ from the transported ones by an oo/vv
    /// rotation); its analytic derivative `Sym(C X^b Cᵀ) + Sym(C(U^bX + XU^{bᵀ})Cᵀ)`
    /// against the Richardson-arbitrated difference of re-converged SCF+TD
    /// runs, the sign of the root fixed by `⟨D_s(R), D_s(R ± h)⟩ > 0`.
    #[test]
    fn transition_density_response_matches_the_richardson_difference_of_the_td_root() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let b = 4usize;
        let mut root = lowest_root(&calculator, &molecule, &options);
        let density = root
            .generated
            .electronic_state
            .density
            .clone()
            .expect("density");
        let d_sym = symmetric_transition_density(&root.propagator, &root.x).expect("D_s");
        let kernel_geometry = {
            let engine =
                FrozenKernelJet::new(&calculator, &molecule, &options, &root.generated, &density);
            engine
                .fock_p_coordinates(b, b, &d_sym)
                .expect("K^(b)[D_s]")
                .derivative([1, 0])
                .expect("[1,0]")
                .clone()
        };
        let system = ResponseSystem::molecular_restricted(&root.propagator).expect("system");
        let (legs, _) = nuclear_first_order_legs(
            &calculator,
            &molecule,
            &options,
            &mut root.generated,
            &root.propagator,
            &system,
            &config,
        )
        .expect("CPHF legs");
        let leg = complete_leg(&root.propagator, &legs[b], b).expect("completed leg");
        let response = amplitude_geometry_response(
            &mut root.generated,
            &options,
            &root.propagator,
            &root.space,
            TdSpin::Singlet,
            &leg,
            &root.x,
            root.omega,
            true,
            &kernel_geometry,
            &config,
        )
        .expect("amplitude response");
        assert!(response.converged);
        // Analytic dD_s/dR_b.
        let c = &root.propagator.orbital_coefficients;
        let mut analytic = symmetric_transition_density(&root.propagator, &response.amplitude)
            .expect("Sym(C X^b Cᵀ)");
        let mut rotated = leg.rotation.mul(&root.x).expect("U X");
        rotated
            .add_assign(&root.x.mul(&leg.rotation.transpose()).expect("X Uᵀ"))
            .expect("shape");
        let rotated_ao = c
            .mul(&rotated)
            .expect("C ·")
            .mul(&c.transpose())
            .expect("· Cᵀ");
        let (rotated_sym, _) = split_symmetric_antisymmetric(&rotated_ao);
        analytic.add_assign(&rotated_sym).expect("shape");
        // Finite differences of the re-converged root.
        let displaced = |step: f64| -> Matrix {
            let mut atoms = molecule.atoms().to_vec();
            atoms[b / 3].position[b % 3] += step;
            let moved = Molecule::new(atoms, 0).expect("displaced water");
            let shifted = lowest_root(&calculator, &moved, &options);
            let d = symmetric_transition_density(&shifted.propagator, &shifted.x).expect("D_s");
            let sign = d.trace_product(&d_sym).expect("shape").signum();
            d.scaled(sign)
        };
        let central = |h: f64| -> Matrix {
            let mut fd = displaced(h);
            fd.add_scaled_assign(&displaced(-h), -1.0).expect("shape");
            fd.scaled(1.0 / (2.0 * h))
        };
        let h = 1.0e-3;
        let fd_2h = central(2.0 * h);
        let fd_h = central(h);
        let fd_half = central(0.5 * h);
        let nao = analytic.nrows();
        let scale = analytic.max_abs();
        let mut err_2h = 0.0_f64;
        let mut err_h = 0.0_f64;
        let mut err_r = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                let richardson = (4.0 * fd_half[(i, j)] - fd_h[(i, j)]) / 3.0;
                err_2h = err_2h.max((fd_2h[(i, j)] - analytic[(i, j)]).abs());
                err_h = err_h.max((fd_h[(i, j)] - analytic[(i, j)]).abs());
                err_r = err_r.max((richardson - analytic[(i, j)]).abs());
            }
        }
        let ratio = err_2h / err_h.max(1.0e-300);
        eprintln!(
            "the excited-state Hessian gate 2 (coordinate {b}): dD_s/dR analytic scale {scale:.3e}; FD error at 2h / h \
             = {err_2h:.3e} / {err_h:.3e} (ratio {ratio:.3}); vs Richardson {err_r:.3e}"
        );
        assert!(scale > 1.0e-3, "vacuous: |dD_s/dR| = {scale:.3e}");
        if err_h > 1.0e-8 * scale {
            assert!(
                (3.5..=4.5).contains(&ratio),
                "Richardson ratio {ratio:.3} outside [3.5, 4.5]"
            );
        }
        assert!(
            err_r <= 1.0e-6 * scale,
            "dD_s/dR: {err_r:.3e} > 1e-6 × {scale:.3e}"
        );
    }

    /// `(A+B) = 2·tda_sigma − Δε`: the Casida `(A+B)` sigma used by the RPA
    /// response against the direct construction `Δv + P_ov[K[4·Sym(C_v v
    /// C_oᵀ)]]` through the production kernel — the `κ = 2 → 4` identity the
    /// whole paired response stands on, pinned before the spike uses it.
    #[test]
    fn aplusb_sigma_matches_the_direct_cphf_construction() {
        use crate::response::kernel::project_occ_virt;
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let mut root = lowest_root(&calculator, &molecule, &options);
        // A deterministic non-trivial ov vector (not an eigenvector).
        let dim = root.space.dim();
        let probe: Vec<f64> = (0..dim)
            .map(|k| (1.7 * k as f64 + 0.3).sin() + 0.5 * (0.3 * k as f64).cos())
            .collect();
        let via_identity = aplusb_sigma(
            &mut root.generated,
            &options,
            &root.propagator,
            &root.space,
            &probe,
        )
        .expect("aplusb sigma");
        let probe_mat = root.space.unflatten(&probe, root.propagator.num_orbitals());
        let direction = symmetric_transition_density(&root.propagator, &probe_mat)
            .expect("Sym")
            .scaled(4.0);
        let kernel = {
            let state = &root.generated.electronic_state;
            cpscf_analytic_kernel_apply(
                state,
                &mut root.generated.scc_potential,
                &options,
                &direction,
            )
            .expect("production kernel")
        };
        let coupling = project_occ_virt(&root.propagator, &kernel).expect("projection");
        let mut direct = root.space.flatten(&coupling);
        for (value, (x, gap)) in direct
            .iter_mut()
            .zip(probe.iter().zip(root.space.gaps.iter()))
        {
            *value += gap * x;
        }
        let scale = direct.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let mut worst = 0.0_f64;
        for (a, b) in via_identity.iter().zip(direct.iter()) {
            worst = worst.max((a - b).abs());
        }
        eprintln!("(A+B) sigma identity: |2·tda_sigma − Δ − direct| {worst:.3e} on {scale:.3e}");
        assert!(scale > 1.0e-3, "vacuous probe: {scale:.3e}");
        assert!(
            worst <= 1.0e-10 * scale,
            "(A+B) identity broken: {worst:.3e} on {scale:.3e}"
        );
    }

    /// The converged pieces one RPA gate needs: the state, the lowest RPA
    /// root's property vector `V₊ = X+Y` (flat + `vo` layout), `V₋ = X−Y`
    /// (flat, `ωΔ⁻¹V₊`), its energy, the propagator and the ov space.
    struct RpaRoot {
        generated: GeneratedScfState,
        propagator: OccVirtResponsePropagator,
        space: OvSpace,
        vplus: Matrix,
        vplus_flat: Vec<f64>,
        vminus_flat: Vec<f64>,
        omega: f64,
    }

    fn lowest_rpa_root(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> RpaRoot {
        rpa_root_k(calculator, molecule, options, 0)
    }

    /// The k-th RPA root's property vector `V₊` (flat + `vo` layout) and
    /// `V₋ = ωΔ⁻¹V₊` (flat), with the `⟨V₊, V₋⟩ = 1` check the Hessian
    /// relies on (it must NOT rescale `V₊`).
    fn rpa_root_k(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        k: usize,
    ) -> RpaRoot {
        let mut generated = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        let mut td_k = rpa_td();
        td_k.n_states = k + 1;
        let spectrum = excitations_from_state(&mut generated, options, &td_k).expect("RPA");
        assert!(
            spectrum.states.len() > k,
            "RPA returned {} states, need root {k}",
            spectrum.states.len()
        );
        let state = &spectrum.states[k];
        let (fock, overlap, electrons) = {
            let s = &generated.electronic_state;
            (
                s.fock.clone().expect("Fock"),
                s.overlap.clone().expect("overlap"),
                s.electron_count.expect("electrons"),
            )
        };
        let propagator =
            OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)
                .expect("propagator");
        let space = OvSpace::from_propagator(&propagator);
        let norb = propagator.num_orbitals();
        assert_eq!(state.amplitudes.len(), space.dim());
        let vplus_flat = state.amplitudes.clone();
        let vminus_flat: Vec<f64> = vplus_flat
            .iter()
            .zip(space.gaps.iter())
            .map(|(v, gap)| state.omega / gap * v)
            .collect();
        let biorthogonal: f64 = vplus_flat
            .iter()
            .zip(vminus_flat.iter())
            .map(|(a, b)| a * b)
            .sum();
        assert!(
            (biorthogonal - 1.0).abs() <= 1.0e-6,
            "the RPA root is not ⟨V₊,V₋⟩-normalized: {biorthogonal:.12e}"
        );
        let vplus = space.unflatten(&vplus_flat, norb);
        RpaRoot {
            generated,
            propagator,
            space,
            vplus,
            vplus_flat,
            vminus_flat,
            omega: state.omega,
        }
    }

    /// Gate 2RPA (theory §20.7, the RPA analogue of TDA gate 2): the
    /// gauge-free symmetric transition densities `D_s^± = Sym(C V± Cᵀ)` and
    /// their analytic derivatives (transported `V±^b` via
    /// [`rpa_to_transport_gauge`] plus the full-`U^b` rotation) against the
    /// Richardson difference of re-converged Davidson RPA roots. `D_s^±` live
    /// in the populated block (the Davidson roots get them right), so this
    /// FD is valid where the raw-amplitude FD is blind.
    #[test]
    fn rpa_transition_density_response_matches_richardson_difference() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let b = 4usize;
        let mut root = lowest_rpa_root(&calculator, &molecule, &options);
        let density = root
            .generated
            .electronic_state
            .density
            .clone()
            .expect("density");
        let d_sym = symmetric_transition_density(&root.propagator, &root.vplus).expect("D_s");
        let kernel_geometry = {
            let engine =
                FrozenKernelJet::new(&calculator, &molecule, &options, &root.generated, &density);
            engine
                .fock_p_coordinates(b, b, &d_sym)
                .expect("K^(b)[D_s]")
                .derivative([1, 0])
                .expect("[1,0]")
                .clone()
        };
        let system = ResponseSystem::molecular_restricted(&root.propagator).expect("system");
        let (legs, _) = nuclear_first_order_legs(
            &calculator,
            &molecule,
            &options,
            &mut root.generated,
            &root.propagator,
            &system,
            &config,
        )
        .expect("CPHF legs");
        let leg = complete_leg(&root.propagator, &legs[b], b).expect("completed leg");
        let response = rpa_amplitude_geometry_response(
            &mut root.generated,
            &options,
            &root.propagator,
            &root.space,
            TdSpin::Singlet,
            &leg,
            &root.vplus,
            root.omega,
            true,
            &kernel_geometry,
            &config,
        )
        .expect("RPA amplitude response");
        assert!(response.converged, "{:?}", response.warnings);
        // Transported V±^b + rotation = analytic dD_s^±/dR_b.
        let c = &root.propagator.orbital_coefficients;
        let vminus_mat = {
            let flat = root.vminus_flat.clone();
            root.space.unflatten(&flat, root.propagator.num_orbitals())
        };
        let mut worst = 0.0_f64;
        let mut scale_all = 0.0_f64;
        for (v, vb_can, what) in [
            (&root.vplus, &response.vplus, "D_s^+"),
            (&vminus_mat, &response.vminus, "D_s^-"),
        ] {
            let vb_trans =
                rpa_to_transport_gauge(&root.propagator, &leg, v, vb_can).expect("transport gauge");
            let mut analytic =
                symmetric_transition_density(&root.propagator, &vb_trans).expect("Sym");
            let mut rotated = leg.rotation.mul(v).expect("U V");
            rotated
                .add_assign(&v.mul(&leg.rotation.transpose()).expect("V Uᵀ"))
                .expect("shape");
            let rotated_ao = c
                .mul(&rotated)
                .expect("C .")
                .mul(&c.transpose())
                .expect(". Cᵀ");
            let (rotated_sym, _) = split_symmetric_antisymmetric(&rotated_ao);
            analytic.add_assign(&rotated_sym).expect("shape");
            // FD of the re-converged Davidson D_s^± (phase-fixed by X-overlap).
            let x_ref: Vec<f64> = root
                .vplus_flat
                .iter()
                .zip(root.vminus_flat.iter())
                .map(|(p, m)| 0.5 * (p + m))
                .collect();
            let displaced = |step: f64| -> Matrix {
                let mut atoms = molecule.atoms().to_vec();
                atoms[b / 3].position[b % 3] += step;
                let moved = Molecule::new(atoms, 0).expect("displaced water");
                let shifted = lowest_rpa_root(&calculator, &moved, &options);
                let xp: Vec<f64> = shifted
                    .vplus_flat
                    .iter()
                    .zip(shifted.vminus_flat.iter())
                    .map(|(p, m)| 0.5 * (p + m))
                    .collect();
                let sg: f64 = xp
                    .iter()
                    .zip(x_ref.iter())
                    .map(|(a, c)| a * c)
                    .sum::<f64>()
                    .signum();
                let vsh: Matrix = if what == "D_s^+" {
                    shifted.space.unflatten(
                        &shifted
                            .vplus_flat
                            .iter()
                            .map(|a| sg * a)
                            .collect::<Vec<_>>(),
                        shifted.propagator.num_orbitals(),
                    )
                } else {
                    let vm: Vec<f64> = shifted.vminus_flat.iter().map(|a| sg * a).collect();
                    shifted
                        .space
                        .unflatten(&vm, shifted.propagator.num_orbitals())
                };
                symmetric_transition_density(&shifted.propagator, &vsh).expect("D_s")
            };
            let central = |h: f64| -> Matrix {
                let mut fd = displaced(h);
                fd.add_scaled_assign(&displaced(-h), -1.0).expect("shape");
                fd.scaled(1.0 / (2.0 * h))
            };
            let h = 1.0e-3;
            let fd_h = central(h);
            let fd_half = central(0.5 * h);
            let nao = analytic.nrows();
            let scale = analytic.max_abs();
            scale_all = scale_all.max(scale);
            let mut err_h = 0.0_f64;
            let mut err_r = 0.0_f64;
            for i in 0..nao {
                for j in 0..nao {
                    let rich = (4.0 * fd_half[(i, j)] - fd_h[(i, j)]) / 3.0;
                    err_h = err_h.max((fd_h[(i, j)] - analytic[(i, j)]).abs());
                    err_r = err_r.max((rich - analytic[(i, j)]).abs());
                }
            }
            let ratio = err_h / err_r.max(1.0e-300);
            // Note: ratio here is err(h)/err(Richardson), ~4/3 for clean O(h²).
            eprintln!(
                "the excited-state Hessian gate 2RPA {what} (coordinate {b}): scale {scale:.3e}, FD(h) err \
                 {err_h:.3e}, Richardson err {err_r:.3e}"
            );
            worst = worst.max(err_r / scale.max(1.0e-300));
            assert!(scale > 1.0e-3, "vacuous {what}: {scale:.3e}");
            assert!(
                err_r <= 1.0e-6 * scale,
                "{what}: {err_r:.3e} > 1e-6 × {scale:.3e}"
            );
            let _ = ratio;
        }
        eprintln!("the excited-state Hessian gate 2RPA: worst relative {worst:.3e}");
    }

    /// THE SPIKE (theory §20.6): the paired RPA amplitude geometry response
    /// `(V₊^b, V₋^b)` — reported as `(X^b, Y^b)` — against the
    /// Richardson-arbitrated central difference of RE-CONVERGED RPA roots at
    /// `R ± h`, the phase fixed by `⟨X(R), X(R±h)⟩ > 0` with `Y` slaved to
    /// `X`'s sign, plus the measured `|ZᵀZ^b|`, `|V₊^bᵀV₋ + V₊ᵀV₋^b|` and
    /// `Δ^b`-vs-FD constraints, and `ω^b` against the shipped analytic RPA
    /// gradient. Tight SCF throughout (the wave-11 lesson).
    #[test]
    fn rpa_amplitude_response_matches_richardson_difference_of_reconverged_roots() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = options();
        let config = ResponseSolverConfig::default();
        let mut root = lowest_rpa_root(&calculator, &molecule, &options);
        let nat = molecule.len();
        let ndof = 3 * nat;
        let n_virt = root.space.virtuals.len();
        let density = root
            .generated
            .electronic_state
            .density
            .clone()
            .expect("density");
        let d_sym = symmetric_transition_density(&root.propagator, &root.vplus).expect("D_s");
        let kernel_geometry: Vec<Matrix> = {
            let engine =
                FrozenKernelJet::new(&calculator, &molecule, &options, &root.generated, &density);
            (0..ndof)
                .map(|b| {
                    engine
                        .fock_p_coordinates(b, b, &d_sym)
                        .expect("K^(b)[D_s]")
                        .derivative([1, 0])
                        .expect("[1,0]")
                        .clone()
                })
                .collect()
        };
        let system = ResponseSystem::molecular_restricted(&root.propagator).expect("system");
        let (legs, status) = nuclear_first_order_legs(
            &calculator,
            &molecule,
            &options,
            &mut root.generated,
            &root.propagator,
            &system,
            &config,
        )
        .expect("CPHF legs");
        assert!(status.converged, "the CPHF legs did not converge");
        let (_, reference) = excited_state_gradient(&calculator, &molecule, &options, &rpa_td(), 0)
            .expect("analytic RPA gradient");
        // One displaced re-converged RPA root: (X, Y, ω, gaps) with the phase
        // fixed by ⟨X(R), X(R±h)⟩ > 0, Y slaved to X's sign.
        let x_ref: Vec<f64> = root
            .vplus_flat
            .iter()
            .zip(root.vminus_flat.iter())
            .map(|(p, m)| 0.5 * (p + m))
            .collect();
        let displaced = |coordinate: usize, step: f64| -> (Vec<f64>, Vec<f64>, f64, Vec<f64>) {
            let mut atoms = molecule.atoms().to_vec();
            atoms[coordinate / 3].position[coordinate % 3] += step;
            let moved = Molecule::new(atoms, 0).expect("displaced water");
            let shifted = lowest_rpa_root(&calculator, &moved, &options);
            let x: Vec<f64> = shifted
                .vplus_flat
                .iter()
                .zip(shifted.vminus_flat.iter())
                .map(|(p, m)| 0.5 * (p + m))
                .collect();
            let y: Vec<f64> = shifted
                .vplus_flat
                .iter()
                .zip(shifted.vminus_flat.iter())
                .map(|(p, m)| 0.5 * (p - m))
                .collect();
            let overlap: f64 = x.iter().zip(x_ref.iter()).map(|(a, b)| a * b).sum();
            assert!(overlap != 0.0, "the displaced RPA root lost overlap");
            let sign = overlap.signum();
            let vp_sign: f64 = shifted
                .vplus_flat
                .iter()
                .zip(root.vplus_flat.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .signum();
            eprintln!(
                "RPA spike coordinate {coordinate} step {step:+.1e}: sign(X) {sign:+}, sign(V₊) {vp_sign:+}"
            );
            assert_eq!(
                sign, vp_sign,
                "the X-based phase and the V₊-based phase disagree"
            );
            (
                x.iter().map(|v| sign * v).collect(),
                y.iter().map(|v| sign * v).collect(),
                shifted.omega,
                shifted.space.gaps.clone(),
            )
        };
        let mut worst_omega = 0.0_f64;
        let mut gradient_scale = 0.0_f64;
        let mut worst_ortho = 0.0_f64;
        let mut worst_normdefect = 0.0_f64;
        let mut worst_gap = 0.0_f64;
        let mut worst_x = 0.0_f64;
        let mut worst_y = 0.0_f64;
        let mut worst_ratio_dev = 0.0_f64;
        for b in 0..ndof {
            let leg = complete_leg(&root.propagator, &legs[b], b).expect("completed leg");
            let response = rpa_amplitude_geometry_response(
                &mut root.generated,
                &options,
                &root.propagator,
                &root.space,
                TdSpin::Singlet,
                &leg,
                &root.vplus,
                root.omega,
                true,
                &kernel_geometry[b],
                &config,
            )
            .expect("RPA amplitude response");
            assert!(
                response.converged,
                "coordinate {b}: the RPA response did not converge: {:?}",
                response.warnings
            );
            worst_ortho = worst_ortho.max(response.orthogonality);
            worst_normdefect = worst_normdefect.max(response.normalization_defect);
            let expected = reference.excitation_gradient[b / 3][b % 3];
            gradient_scale = gradient_scale.max(expected.abs());
            worst_omega = worst_omega.max((response.omega_derivative - expected).abs());
            let vp_b = root.space.flatten(&response.vplus);
            let vm_b = root.space.flatten(&response.vminus);
            let analytic_x: Vec<f64> = vp_b
                .iter()
                .zip(vm_b.iter())
                .map(|(p, m)| 0.5 * (p + m))
                .collect();
            let analytic_y: Vec<f64> = vp_b
                .iter()
                .zip(vm_b.iter())
                .map(|(p, m)| 0.5 * (p - m))
                .collect();
            // Δ^b from the transported Fock diagonal (the B-geometry piece).
            let transported = &leg.transported_fock;
            let analytic_gaps: Vec<f64> = root
                .space
                .occupied
                .iter()
                .flat_map(|&i| {
                    root.space
                        .virtuals
                        .iter()
                        .map(move |&a| transported[(a, a)] - transported[(i, i)])
                })
                .collect();
            let h = 1.0e-3;
            let central = |hh: f64| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
                let (xp, yp, _, gaps_p) = displaced(b, hh);
                let (xm, ym, _, gaps_m) = displaced(b, -hh);
                let dx: Vec<f64> = xp
                    .iter()
                    .zip(xm.iter())
                    .map(|(p, m)| (p - m) / (2.0 * hh))
                    .collect();
                let dy: Vec<f64> = yp
                    .iter()
                    .zip(ym.iter())
                    .map(|(p, m)| (p - m) / (2.0 * hh))
                    .collect();
                let dg: Vec<f64> = gaps_p
                    .iter()
                    .zip(gaps_m.iter())
                    .map(|(p, m)| (p - m) / (2.0 * hh))
                    .collect();
                (dx, dy, dg)
            };
            let (dx_h, dy_h, dg_h) = central(h);
            let (dx_half, dy_half, dg_half) = central(0.5 * h);
            let check = |analytic: &[f64], fd_h: &[f64], fd_half: &[f64]| -> (f64, f64, f64, f64) {
                let scale = analytic.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                let err_h = analytic
                    .iter()
                    .zip(fd_h.iter())
                    .map(|(a, f)| (a - f).abs())
                    .fold(0.0_f64, f64::max);
                let err_half = analytic
                    .iter()
                    .zip(fd_half.iter())
                    .map(|(a, f)| (a - f).abs())
                    .fold(0.0_f64, f64::max);
                let err_r = analytic
                    .iter()
                    .zip(fd_h.iter())
                    .zip(fd_half.iter())
                    .map(|((a, fh), fh2)| ((4.0 * fh2 - fh) / 3.0 - a).abs())
                    .fold(0.0_f64, f64::max);
                let ratio = err_h / err_half.max(1.0e-300);
                (scale, err_h, err_r, ratio)
            };
            let (scale_x, err_h_x, err_r_x, ratio_x) = check(&analytic_x, &dx_h, &dx_half);
            let (scale_y, err_h_y, err_r_y, ratio_y) = check(&analytic_y, &dy_h, &dy_half);
            let (scale_g, _err_h_g, err_r_g, ratio_g) = check(&analytic_gaps, &dg_h, &dg_half);
            eprintln!(
                "RPA spike coordinate {b}: X^b scale {scale_x:.3e} err {err_r_x:.3e} ratio {ratio_x:.3}, \
                 Y^b scale {scale_y:.3e} err {err_r_y:.3e} ratio {ratio_y:.3}, \
                 Δ^b scale {scale_g:.3e} err {err_r_g:.3e} ratio {ratio_g:.3}, \
                 ω^b {:+.12e} (residual {:.2e}, {} steps)",
                response.omega_derivative, response.residual, response.iterations
            );
            worst_x = worst_x.max(err_r_x / scale_x.max(1.0e-300));
            worst_y = worst_y.max(err_r_y / scale_y.max(1.0e-300));
            worst_gap = worst_gap.max(err_r_g);
            assert!(
                scale_x > 1.0e-4,
                "vacuous X^b at coordinate {b}: {scale_x:.3e}"
            );
            assert!(
                scale_y > 1.0e-4,
                "vacuous Y^b at coordinate {b}: {scale_y:.3e}"
            );
            assert!(
                err_r_x <= 1.0e-6 * scale_x,
                "coordinate {b}: X^b vs FD {err_r_x:.3e} > 1e-6 × {scale_x:.3e}"
            );
            assert!(
                err_r_y <= 1.0e-6 * scale_y,
                "coordinate {b}: Y^b vs FD {err_r_y:.3e} > 1e-6 × {scale_y:.3e}"
            );
            for (what, err_h, ratio) in [("X", err_h_x, ratio_x), ("Y", err_h_y, ratio_y)] {
                if err_h > 1.0e-8 * scale_x {
                    assert!(
                        (3.5..=4.5).contains(&ratio),
                        "coordinate {b} {what}: Richardson ratio {ratio:.3} outside [3.5, 4.5]"
                    );
                    worst_ratio_dev = worst_ratio_dev.max((ratio - 4.0).abs());
                }
            }
            assert!(
                err_r_g <= 1.0e-7 * scale_g.max(1.0e-300),
                "coordinate {b}: Δ^b vs FD {err_r_g:.3e} on {scale_g:.3e}"
            );
            let _ = n_virt;
        }
        eprintln!(
            "RPA spike: worst relative X^b {worst_x:.3e}, Y^b {worst_y:.3e}, worst |ratio − 4| \
             {worst_ratio_dev:.3}; |ZᵀZ^b| {worst_ortho:.3e}, |V₊^bᵀV₋ + V₊ᵀV₋^b| \
             {worst_normdefect:.3e}, worst |Δ^b − FD| {worst_gap:.3e}; ω^b vs analytic gradient \
             {worst_omega:.3e} on {gradient_scale:.3e}"
        );
        assert!(
            gradient_scale > 1.0e-3,
            "vacuous gradient: {gradient_scale:.3e}"
        );
        assert!(
            worst_omega <= 1.0e-9 * gradient_scale,
            "ω^b vs analytic RPA gradient: {worst_omega:.3e} > 1e-9 × {gradient_scale:.3e}"
        );
        assert!(worst_ortho <= 1.0e-12, "|ZᵀZ^b| = {worst_ortho:.3e}");
        assert!(
            worst_normdefect <= 1.0e-8,
            "|V₊^bᵀV₋ + V₊ᵀV₋^b| = {worst_normdefect:.3e}"
        );
    }

    /// Slightly distorted planar CH3 radical (bohr), doublet — the shared
    /// open-shell fixture of `hessian::cpscf_uhf` and `response::tda` (NOT a
    /// 2Pi case like OH, whose beta-pi rotation goes indefinite).
    fn ch3() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.02, -0.01, 0.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [2.05, 0.11, -0.04],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.00, 1.76, 0.02],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.06, -1.73, -0.01],
                },
            ],
            0,
            2,
        )
        .expect("CH3 radical")
    }

    /// THE UHF-TDA SPIKE (theory §20 open-shell arm): one per-spin CPHF leg
    /// plus the per-spin amplitude response on CH3 at tight SCF — the
    /// gauge-free symmetric transition densities `D_s^σ(R)` and their analytic
    /// derivatives against the Richardson-arbitrated difference of
    /// re-converged UHF-TDA roots, plus `ω^b` against the shipped UHF-TDA
    /// gradient. A structurally blocked amplitude solve must surface here as
    /// an error (non-positive curvature / divergence), never as FD in
    /// production code.
    #[test]
    fn uhf_amplitude_response_matches_richardson_difference_on_ch3() {
        use crate::hessian::cpscf_uhf::UcphfSystem;
        use crate::response::assembly_2np1::nuclear_first_order_legs_unrestricted;
        use crate::response::tda::OvSpace;
        let calculator = calculator();
        let molecule = ch3();
        // Spike-tight SCF (one notch above the analytic-Hessian defaults: the
        // Richardson FD of D_s needs the SCF noise below 1e-6 rel).
        let mut tight = options();
        tight.scf.energy_tolerance = 1.0e-12;
        tight.scf.density_tolerance = 1.0e-10;
        tight.scf.residual_tolerance = 1.0e-10;
        let options = tight;
        let mut td_tight = td();
        td_tight.tolerance = 1.0e-11;
        let td_ref = td_tight.clone();
        let config = ResponseSolverConfig::default();
        let b = 1usize;
        // Reference SCF + UHF-TDA root.
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("CH3 SCF");
        let spectrum = excitations_from_state(&mut generated, &options, &td_ref).expect("UHF-TDA");
        assert!(
            spectrum.unrestricted,
            "the CH3 doublet must take the UHF-TDA path"
        );
        let root = &spectrum.states[0];
        let omega = root.omega;
        let flat = &root.amplitudes;
        let (alpha_fock, beta_fock, overlap, na, nb, pa, pb) = {
            let s = &generated.electronic_state;
            (
                s.alpha_fock.clone().expect("alpha Fock"),
                s.beta_fock.clone().expect("beta Fock"),
                s.overlap.clone().expect("overlap"),
                s.alpha_electron_count.expect("na"),
                s.beta_electron_count.expect("nb"),
                s.alpha_density.clone().expect("pa"),
                s.beta_density.clone().expect("pb"),
            )
        };
        let system = UcphfSystem::from_converged(&alpha_fock, &beta_fock, &overlap, na, nb)
            .expect("UCPHF system");
        let alpha_space = OvSpace::from_propagator(&system.alpha);
        let beta_space = OvSpace::from_propagator(&system.beta);
        let dim_a = alpha_space.dim();
        let norb_a = system.alpha.num_orbitals();
        let norb_b = system.beta.num_orbitals();
        assert_eq!(flat.len(), dim_a + beta_space.dim());
        let norm2: f64 = flat.iter().map(|v| v * v).sum();
        assert!(
            (norm2 - 1.0).abs() <= 1.0e-6,
            "UHF-TDA root not normalized: XᵀX = {norm2:.12e}"
        );
        let x_alpha = alpha_space.unflatten(&flat[..dim_a], norb_a);
        let x_beta = beta_space.unflatten(&flat[dim_a..], norb_b);
        // Per-spin CPHF legs (coupled solve) + completion.
        let response_system =
            ResponseSystem::molecular_unrestricted(&system).expect("response system");
        let (legs, status) = nuclear_first_order_legs_unrestricted(
            &calculator,
            &molecule,
            &options,
            &mut generated,
            &system,
            &response_system,
            &config,
        )
        .expect("UHF CPHF legs");
        assert!(status.converged, "UHF CPHF legs unconverged: {:?}", status);
        let leg_a = complete_leg(&system.alpha, &legs[0][b], b).expect("completed α leg");
        let leg_b = complete_leg(&system.beta, &legs[1][b], b).expect("completed β leg");
        eprintln!(
            "UHF spike: Brillouin residuals α {:.3e} β {:.3e}",
            leg_a.brillouin_residual, leg_b.brillouin_residual
        );
        assert!(leg_a.brillouin_residual <= 1.0e-8);
        assert!(leg_b.brillouin_residual <= 1.0e-8);
        // Per-spin K^{(b)}[D] from the unrestricted frozen-kernel Jet.
        let d_alpha = symmetric_transition_density(&system.alpha, &x_alpha).expect("D_s^α");
        let d_beta = symmetric_transition_density(&system.beta, &x_beta).expect("D_s^β");
        let mut total = pa.clone();
        total.add_assign(&pb).expect("total density");
        let nat = molecule.len();
        let unit = |coordinate: usize| -> Vec<[f64; 3]> {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            pattern
        };
        let (k_geo_a, k_geo_b) = {
            let engine = FrozenKernelJet::new(&calculator, &molecule, &options, &generated, &total);
            let (ga, gb) = engine
                .fock_p_directions_unrestricted(&unit(b), &unit(b), &d_alpha, &d_beta)
                .expect("K^{(b)}[D]");
            (
                ga.derivative([1, 0]).expect("[1,0] α").clone(),
                gb.derivative([1, 0]).expect("[1,0] β").clone(),
            )
        };
        // The per-spin amplitude response.
        let response = uhf_amplitude_geometry_response(
            &mut generated,
            &options,
            &system,
            &alpha_space,
            &beta_space,
            [&leg_a, &leg_b],
            [&x_alpha, &x_beta],
            omega,
            true,
            [&k_geo_a, &k_geo_b],
            &pa,
            &pb,
            &config,
        )
        .expect("UHF amplitude response");
        assert!(
            response.converged,
            "UHF amplitude response unconverged: {:?}",
            response.warnings
        );
        eprintln!(
            "UHF spike: ω^b = {:+.12e}, residual {:.2e} in {} steps, |XᵀX^b| {:.3e}",
            response.omega_derivative,
            response.residual,
            response.iterations,
            response.orthogonality
        );
        assert!(response.orthogonality <= 1.0e-8);
        // ω^b against the shipped UHF-TDA gradient.
        let (_, reference) = excited_state_gradient(&calculator, &molecule, &options, &td_ref, 0)
            .expect("shipped UHF-TDA gradient");
        let ndof = 3 * nat;
        assert_eq!(ndof, 12);
        let expected = reference.excitation_gradient[b / 3][b % 3];
        let domega = (response.omega_derivative - expected).abs();
        let gscale = reference
            .excitation_gradient
            .iter()
            .flat_map(|g| g.iter().copied().map(|v| v.abs()))
            .fold(0.0_f64, f64::max);
        eprintln!("UHF spike: ω^b vs shipped gradient Δ {domega:.3e} on scale {gscale:.3e}");
        assert!(gscale > 1.0e-4, "vacuous gradient scale {gscale:.3e}");
        assert!(
            domega <= 1.0e-8 * gscale.max(1.0),
            "ω^b vs shipped gradient: {domega:.3e}"
        );
        // Gauge-free analytic dD_s^σ/dR_b.
        let analytic_ds = |propagator: &OccVirtResponsePropagator,
                           x: &Matrix,
                           xb: &Matrix,
                           leg: &CompletedLeg|
         -> Matrix {
            let c = &propagator.orbital_coefficients;
            let mut analytic = symmetric_transition_density(propagator, xb).expect("Sym(C X^b Cᵀ)");
            let mut rotated = leg.rotation.mul(x).expect("U X");
            rotated
                .add_assign(&x.mul(&leg.rotation.transpose()).expect("X Uᵀ"))
                .expect("shape");
            let rotated_ao = c
                .mul(&rotated)
                .expect("C .")
                .mul(&c.transpose())
                .expect(". Cᵀ");
            let (rotated_sym, _) = split_symmetric_antisymmetric(&rotated_ao);
            analytic.add_assign(&rotated_sym).expect("shape");
            analytic
        };
        let analytic_a = analytic_ds(&system.alpha, &x_alpha, &response.amplitudes[0], &leg_a);
        let analytic_b = analytic_ds(&system.beta, &x_beta, &response.amplitudes[1], &leg_b);
        // FD of re-converged UHF roots, sign-fixed by total overlap.
        let d_ref_total = {
            let mut s = d_alpha.clone();
            s.add_assign(&d_beta).expect("total D_s");
            s
        };
        let displaced = |step: f64| -> (Matrix, Matrix) {
            let mut atoms = molecule.atoms().to_vec();
            atoms[b / 3].position[b % 3] += step;
            let moved = Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("displaced CH3");
            let mut gen_state = calculator
                .generate_scf_state(&moved, options.clone())
                .expect("displaced SCF");
            let spec =
                excitations_from_state(&mut gen_state, &options, &td_ref).expect("displaced TDA");
            let st = &spec.states[0];
            let fa = &st.amplitudes[..dim_a];
            let fb = &st.amplitudes[dim_a..];
            // Rebuild propagators at the displaced geometry for D_s.
            let (af, bf, ov, ana, bnb) = {
                let s = &gen_state.electronic_state;
                (
                    s.alpha_fock.clone().expect("af"),
                    s.beta_fock.clone().expect("bf"),
                    s.overlap.clone().expect("ov"),
                    s.alpha_electron_count.expect("na"),
                    s.beta_electron_count.expect("nb"),
                )
            };
            let sys = UcphfSystem::from_converged(&af, &bf, &ov, ana, bnb).expect("sys");
            let spa = OvSpace::from_propagator(&sys.alpha);
            let spb = OvSpace::from_propagator(&sys.beta);
            let xa = spa.unflatten(fa, sys.alpha.num_orbitals());
            let xb = spb.unflatten(fb, sys.beta.num_orbitals());
            let da = symmetric_transition_density(&sys.alpha, &xa).expect("da");
            let db = symmetric_transition_density(&sys.beta, &xb).expect("db");
            let mut tot = da.clone();
            tot.add_assign(&db).expect("tot");
            let sign = tot.trace_product(&d_ref_total).expect("overlap").signum();
            (da.scaled(sign), db.scaled(sign))
        };
        let central = |h: f64| -> (Matrix, Matrix) {
            let (pa_p, pb_p) = displaced(h);
            let (pa_m, pb_m) = displaced(-h);
            let mut fa = pa_p;
            fa.add_scaled_assign(&pa_m, -1.0).expect("shape");
            let mut fb = pb_p;
            fb.add_scaled_assign(&pb_m, -1.0).expect("shape");
            (fa.scaled(1.0 / (2.0 * h)), fb.scaled(1.0 / (2.0 * h)))
        };
        let h = 8.0e-4;
        let (fd_2h_a, fd_2h_b) = central(2.0 * h);
        let (fd_h_a, fd_h_b) = central(h);
        let (fd_half_a, fd_half_b) = central(0.5 * h);
        for (what, analytic, fd_2h, fd_h, fd_half) in [
            ("α", &analytic_a, &fd_2h_a, &fd_h_a, &fd_half_a),
            ("β", &analytic_b, &fd_2h_b, &fd_h_b, &fd_half_b),
        ] {
            let nao = analytic.nrows();
            let scale = analytic.max_abs();
            let mut err_2h = 0.0_f64;
            let mut err_h = 0.0_f64;
            let mut err_r = 0.0_f64;
            for i in 0..nao {
                for j in 0..nao {
                    let rich = (4.0 * fd_half[(i, j)] - fd_h[(i, j)]) / 3.0;
                    err_2h = err_2h.max((fd_2h[(i, j)] - analytic[(i, j)]).abs());
                    err_h = err_h.max((fd_h[(i, j)] - analytic[(i, j)]).abs());
                    err_r = err_r.max((rich - analytic[(i, j)]).abs());
                }
            }
            let ratio = err_2h / err_h.max(1.0e-300);
            let ratio_half = err_h / err_r.max(1.0e-300);
            eprintln!(
                "UHF spike dD_s^{what}/dR (coord {b}): scale {scale:.3e}, FD err 2h/h/Rich {err_2h:.3e}/{err_h:.3e}/{err_r:.3e}, ratios {ratio:.3}/{ratio_half:.3}"
            );
            assert!(scale > 1.0e-4, "vacuous dD_s^{what}/dR scale {scale:.3e}");
            // Richardson ratio in [3.5, 4.5] on the non-trivial leg.
            if err_h > 1.0e-8 * scale {
                assert!(
                    (3.5..=4.5).contains(&ratio),
                    "UHF spike {what}: Richardson ratio {ratio:.3} outside [3.5, 4.5]"
                );
            }
            assert!(
                err_r <= 1.0e-6 * scale,
                "UHF spike {what}: dD_s/dR vs FD {err_r:.3e} > 1e-6 × {scale:.3e}"
            );
        }
    }
}
