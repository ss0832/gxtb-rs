// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Strain-perturbation first-order objects (design §7 (strain response)): the matrix-level
//! `S^{(ε)}` and `F^{(ε)} = ∂F/∂ε|_P`, the six strain CPHF solves `U^ε`
//! (`P^{(ε)}`, `W^{(ε)}`), the `StrainBasis`-aware bridge to the Jet strain
//! seed, and the TYPED the development record of what still blocks the analytic `Λ` and `C`.
//!
//! # What exists and what does not (read before wiring a strain solve)
//!
//! - **`S^{(ε)}` — analytic.** [`strain_overlap_derivatives`] folds the direct
//!   primitive leg (`integrals::periodic_raw_overlap_strain_derivatives`) and
//!   the q-vSZP basis-coefficient leg (`dCN` + `dq_EEQ`) into the nine
//!   `∂S_Γ/∂ε_αβ`, exactly the pair the analytic periodic stress consumes.
//! - **`F^{(ε)}` — ANALYTIC UNDER DEFAULT PHYSICS (the periodic Jet seed),
//!   [`strain_fock_derivatives`].** It is the production `F_R` assembly of
//!   `hessian::fock_geometry` driven by STRAIN CARRIERS instead of the
//!   Cartesian ones: the same per-term potential derivatives, the same
//!   `−½(v_i + v_j)S_ij` mapping (`charge_term_fock_derivative`), the same
//!   unified-exchange product rule, the same ACP product rule — nothing here is
//!   a second Fock assembly (the single-convention ownership work lesson). The carriers, all nine
//!   `∂/∂ε_αβ` (index `3α+β`):
//!
//!   | sector | strain carrier | source |
//!   |---|---|---|
//!   | `h0` | `∂H0_Γ/∂ε` | the Jet `MatrixKind::H0` on a strain seed (the periodic Jet seed A; value gated against the state's `H0_Γ`) |
//!   | overlap / Mulliken `dq = −Tr_sh(P ∂S)` | `S^{(ε)}` | [`strain_overlap_derivatives`] |
//!   | `charge.second`, `charge.first_offsite` (γ2 + reference) | `∂γ2/∂ε` (Ewald + SR + η(CN)) | `integrals::periodic_second_order_gamma2_strain_derivatives` |
//!   | `charge.third_twobody` (τ3) | `∂τ3/∂ε` (image virial + η(CN) chain) | `periodic_tau3_strain_derivatives` (mirrors `build_charge_tau3`) |
//!   | `charge.first_onsite` (μ(CN)) | `dμ/dCN · dCN/∂ε` | `first_order_mu_strain_derivatives` (mirrors `build_charge_first_order_mu_derivatives`) |
//!   | `charge.third_onsite`, `charge.fourth` | none (per-shell constants) | the `dq` chain only |
//!   | `charge.repulsion` | `∂M/∂ε` at frozen `zeff` (image virial + α(CN) chain) | `repulsion_strain_potentials` (mirrors `fock_geometry::repulsion_potentials`) |
//!   | `charge.d4` | `∂dispmat/∂ε` (image virial, self-images included) + D4-erf CN chain | `d4_strain_potentials` (mirrors `fock_geometry::d4_potentials`) |
//!   | `acp` | `∂S_proj/∂ε` | `integrals::periodic_acp_projector_overlap_strain_derivatives` |
//!   | `exchange.direct`, `exchange.vsh` (MFX + BOCORR + OFX unified) | `S^{(ε)}`, `∂γ_MFX/∂ε`, `∂κ_BOCORR/∂ε`, `λ(q)` through `dq` | `integrals::periodic_mfx_gamma_strain_derivatives`, `periodic_bocorr_kernel_strain_derivatives` |
//!
//!   | `aes_mult` (the periodic Jet seed) | `map_deriv(V) + map(∂V/∂ε\|_P)` | `integrals::aes_fock_from_potential_strain_derivative` (the moment blocks' own strain derivative, the periodic form production has never had) + `jet::builder::aes_interaction` on a strain seed (the kernel at fixed multipoles, short-range image sum AND Ewald long range both carrying the lattice strain, `S_mu(CN)` chain on) + `integrals::aes_atomic_multipole_strain_derivatives` (`∂y/∂ε\|_P`) |
//!   | `charge.aes` (the periodic Jet seed) | the AES charge potential and its strain derivative | the same `∂V/∂ε\|_P`, through `charge_term_fock_derivative` |
//!   | `h0_anisotropy` (the periodic Jet seed) | `∂H_aniso/∂ε` | `integrals::periodic_h0_anisotropy_strain_derivatives` (the OPERATOR sibling of the production virial `periodic_h0_anisotropy_strain_stress`: position channel `B'_α·u_β` over every pair/image displacement, the pair-field strain, and the q-vSZP basis-CN + EEQ-BC charge chains, merged with the production `add_symmetric_block`). The term is DENSITY-INDEPENDENT, so this matrix IS its whole contribution to `∂F/∂ε\|_P` — no potential and no `dq` chain |
//!
//!   **`F^{(ε)}` is therefore analytic under DEFAULT physics** (the periodic Jet seed):
//!   every sector `GeneratedScfOptions::default()` turns on has its strain
//!   carrier. **Refused by name, never approximated** (a partial `F^{(ε)}`
//!   produces a plausible, wrong `U^ε` that every symmetry gate passes) are
//!   only the NON-default configurations: the open-shell spin channel (the periodic open-shell response), an
//!   external field under PBC (the periodic electric-field response), ALPB solvation (the generic solvation value paths), and the non-unified
//!   exchange configurations (standalone MFX / MFX+BOCORR, whose `F_R` the
//!   production assembly does not cover either).
//!
//!   The AES sector was on that list until the periodic Jet seed and the H0 anisotropy
//!   until the periodic Jet seed. Covering them makes the periodic `F^{(ε)}` MORE analytic
//!   than the production Cartesian `F_R`, whose periodic `aes_mult` /
//!   `charge.aes` rows are still a cell-preserving finite difference
//!   (`hessian::fock_geometry` module ledger) because the analytic Cartesian
//!   AES chain is a home-cell pair loop with no image sum and no Ewald long
//!   range — the strain route has both, so it needed no such row.
//! # The OPEN-SHELL `F^{(ε)}_σ`: the derivation, before any code (periodic open-shell response)
//!
//! The open-shell refusal below is honest — there is no per-spin strain Fock
//! derivative anywhere in this crate. Verified from the CONSUMER rather than by
//! name: `strain_fock_derivatives_for_state` takes ONE total `density` and
//! returns a `StrainFockDerivatives` whose `tensor` has no spin slot; a
//! structural sweep for routines taking a per-spin density PAIR finds only
//! `hessian::fock_geometry::analytic_spin_fock_geometry_derivatives` and
//! `frozen_density_spin_focks_at`, both NUCLEAR; and this module contains no
//! spin handling at all.
//!
//! ## The production per-spin Fock
//!
//! ```text
//!   F^s = h_core + G[P_tot] − K_uni[P_tot] + 2 K_direct[P_s]
//!         + 2 (resp[P_α] + resp[P_β]) + spin^s(m) ,
//!
//!   m_sh = Tr_sh( (P_α − P_β) S )        the shell magnetization
//!   v^α  = +W m ,   v^β = −W m           the spin potential, LINEAR in m
//! ```
//!
//! ## Which terms acquire a spin index under `∂/∂ε|_P`, and which do not
//!
//! | term | spin index? | why |
//! |---|---|---|
//! | `h_core + G[P_tot] − K_uni[P_tot]` | **no** | every slot is the TOTAL density; the assembly is the restricted one at `P_tot` with the unified-exchange sector REMOVED, because the breakdown's total-density exchange cancels exactly against the `−K_uni[P_tot]` swap |
//! | `2 K_direct[P_s]` | **yes** | its density slot is `P_s`, not `P_tot`. The `λ(q)` chain still runs on the TOTAL-density shell charges, exactly as production evaluates `unified_exchange_components(P_s, variables.shell_charges)` |
//! | `2 (resp[P_α] + resp[P_β])` | **no** | a sum over BOTH spins, added to BOTH Focks; its strain derivative is shared verbatim |
//! | `spin^s(m)` | **yes**, with OPPOSITE SIGN | the only sector with no restricted counterpart at all |
//!
//! ## What `W_spin` contributes, and why it is absent from the restricted form
//!
//! At frozen density the strain derivative reaches `spin^s` only through the
//! OVERLAP, because `m` is the only density-independent thing in it that moves:
//!
//! ```text
//!   dm_sh = Tr_sh( (P_α − P_β) ∂S/∂ε )          (P frozen; only S moves)
//!   ∂F^s_spin/∂ε = map_S( dv^s ) + map_{∂S/∂ε}( v^s )
//! ```
//!
//! — the product rule on `v^s ⊗ S`, with `dv^s` the PRODUCTION spin potential
//! evaluated at `dm_sh` and `map_{∂S/∂ε}` the same population map built on the
//! strain overlap derivative. This is the strain sibling of what
//! `analytic_spin_fock_geometry_derivatives` does with `∂S/∂R`, and the carrier
//! swap is the only difference — nothing here is a second Fock assembly (the
//! the single-convention ownership work lesson that shapes this whole module).
//!
//! **It is absent from the restricted expression because it VANISHES there, not
//! because it was dropped.** At `P_α = P_β` the magnetization `m` is identically
//! zero, so `v^s = 0` and `dm = 0` and BOTH terms of the product rule vanish.
//! That is exactly why a containment gate at `α = β` cannot see an error in
//! this sector — the same blindness that let a CLOSED-SHELL `F_R` column set
//! sit inside the open-shell Born-charge route until a non-vacuous oracle
//! caught it (the development record, and the `SpinDisplacementColumns` docs).
//!
//! ## The gate this needs is a RATE, not a value
//!
//! In the DIFFERENCE `F^{(ε)}_α − F^{(ε)}_β` the two shared rows cancel
//! identically, leaving
//!
//! ```text
//!   F^{(ε)}_α − F^{(ε)}_β = 2[ K'_direct[P_α] − K'_direct[P_β] ]  +  2 ∂F_spin/∂ε
//! ```
//!
//! and BOTH survivors are **exactly first order in the magnetization**:
//! `K_direct` is linear in its density slot, and `v^s` and `dv^s` are linear in
//! `m`. So scaling `(P_α − P_β) → t(P_α − P_β)` must scale that difference as
//! `t¹`, and the gate asserts the measured EXPONENT — the way the `ζ → 0` limit
//! is asserted as a rate. A gate that only checked "equals the restricted
//! result at `α = β`" would pass with the sector at the wrong order, with the
//! wrong `W` coefficient, or missing one leg of the product rule.
//!
//! ## The overlap has NO spin slot, and that is asserted
//!
//! `∂S/∂ε` is one object serving both channels. `SpinDisplacementColumns` makes
//! the same point for the nuclear case and ASSERTS that the two channels'
//! overlap legs agree to the last bit rather than assuming it; the strain
//! assembly follows that pattern.
//!
//! ## Order of work, and what must NOT move first
//!
//! First-order strain legs alone do not make an elastic tensor. The elastic
//! entry points must keep refusing an open shell until the SECOND-order pair
//! (`F^{(εε)}_σ`) is there too — the same structural rule `strain_slot_refusal`
//! already applies one order up for `C⁽⁴⁾`. Opening the first-order door alone
//! would let `--elastic` return a plausible, wrong `C` that every symmetry gate
//! passes.
//!
//! - **`U^ε` — [`strain_density_response`]**: the six Voigt strain CPHF
//!   solves through the unified solver (`response::solver`, design §2.2) with
//!   the geometry RHS builder (`cphf_geometry_rhs` is generic in
//!   `(F^{(a)}, S^{(a)})`), returning `P^{(ε)}` and `W^{(ε)}` with the
//!   convergence report.
//! - **`S^{(εε)}` — analytic**, [`strain_overlap_second_derivatives`]: the
//!   `6 × 6` Voigt table `∂²S_Γ/∂v_I∂v_J` from the Jet builder's ORDER-2
//!   periodic fold. It is the first brick of `E^{(εε)}_frozen` and, at frozen
//!   `P`, the WHOLE second-order Mulliken chain
//!   (`∂²q_sh = −Tr_sh(P ∂²S_Γ)`), which every charge-family sector below
//!   needs before its own kernel second derivative is worth writing. Its gate
//!   subtracts the exact LINEAR-vs-MULTIPLICATIVE frame term
//!   `Σ_αβ (ε^I ε^J)_αβ ∂S_Γ/∂ε_αβ` (design §1.4(e)) and asserts it non-vacuous
//!   — the seed applies ONE deformation, a finite difference of
//!   [`strain_overlap_derivatives`] composes two.
//! - **`E^{(εε)}_frozen`, `E^{(Rε)}_frozen` — ANALYTIC (strain response)**, and with
//!   them the analytic `Λ` and the analytic clamped-ion `C`: the whole frozen
//!   functional — every sector of the module table above plus the Pulay
//!   `−Tr[W S]`, the Mulliken chain and the AES moments at fixed `P` — is
//!   evaluated ONCE on an order-2 Jet seed ([`super::strain_frozen`], the design notes
//!   §1.4(b) Route A), so the second derivative of each sector's periodic
//!   energy assembly is read off rather than derived by hand. The DESCRIPTOR
//!   half was parameter-direction frozen-Fock derivatives (`d²CN/dε²`, `d²q_EEQ/dε²`) and mixed strain-displacement descriptor derivatives (the
//!   cross tables `∂²x/∂R∂ε`); the ASSEMBLY half is the sector list of
//!   [`frozen_strain_second_ledger`], every entry now `covered`, with the
//!   per-sector value / first-derivative / finite-difference gates in
//!   `strain_frozen::tests`. [`analytic_internal_strain`] is the `2n+1` mixed
//!   form with `R` as the Hellmann–Feynman index (six `U^ε`, no `U^R`),
//!   converted to the requested [`MixedDerivativeFrame`](crate::response::strain_frame::MixedDerivativeFrame)
//!   through the registry rule; [`analytic_clamped_ion_elastic_constants`] is
//!   the `(ε, ε)` form, non-symmetrised. The finite-difference routes of
//!   [`crate::elastic::internal_strain`] and [`crate::elastic::elastic_constants`]
//!   remain the cross gates (design §15(a)).
//!
//! # Conventions
//!
//! Tensor components are indexed `3α+β = ∂/∂ε_αβ`; Voigt amplitudes go
//! through [`StrainBasis`] (`CONV-VOIGT`) and never through a second
//! hand-written ½. Mixed `(R, ε)` derivatives carry
//! [`MixedDerivativeFrame`](crate::response::strain_frame::MixedDerivativeFrame)
//! (`CONV-FRAME`); the Jet seed layer is documented as
//! `MixedDerivativeFrame::PostStrainCartesian` (`jet::seed` module docs), so a
//! consumer of a mixed Jet coefficient owes the conversion.

use crate::calculator::{ElectronicState, GxtbCalculator};
use crate::coordination::{
    CoordinationResult, GXTB_ERF_CN_CUTOFF, GXTB_ERF_CN_KCN, d4_erf_count,
    d4_erf_count_radial_derivative, periodic_coordination_strain_derivatives,
};
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{
    OccVirtResponsePropagator, cphf_geometry_rhs, cpscf_analytic_kernel_apply,
    refuse_smeared_reference,
};
use crate::hessian::fock_geometry::{
    ChargeContext, acp_geometry_derivative, atom_sums, charge_term_fock_derivative,
    first_offsite_potentials, first_onsite_potentials, fourth_order_potentials,
    h0_geometry_derivative, second_order_potentials, shell_charge_geometry_response,
    third_onsite_potentials, third_twobody_potentials, unified_exchange_geometry_terms,
};
use crate::integrals::{
    GeneratedScfOptions, GeneratedScfState, QVSZP_BASIS_CN_PERIODIC_CUTOFF, ShellBasis,
    build_ao_shell_map, charge_second_order_hardness_inputs, charge_shell_active,
    eeqbc2025_basis_input, gxtb_periodic_gamma_sr_cutoff,
    periodic_acp_projector_overlap_strain_derivatives, periodic_band_cutoff,
    periodic_bocorr_kernel_strain_derivatives, periodic_mfx_gamma_strain_derivatives,
    periodic_raw_overlap_basis_strain_derivatives, periodic_raw_overlap_strain_derivatives,
    periodic_second_order_gamma2_strain_derivatives, qvszp_mctc_erf_coordination_count,
    qvszp_mctc_erf_coordination_radial_derivative,
};
use crate::jet::builder::{
    CartesianOverlapSeed, JetDirections, MaterializeMask, MatrixKind, aes_interaction, materialize,
};
use crate::jet::seed::Direction;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::periodic::ewald::ReciprocalPhase;
use crate::periodic::{Lattice, LatticeImage, lattice_translations_within, pair_margin};
use crate::response::ResponseSolverConfig;
use crate::response::assembly_2np1::first_order_energy_weighted_density;
use crate::response::parallel_transport::ParallelTransport;
use crate::response::perturbation::{PerturbationId, Provenance};
use crate::response::second_order::FirstOrderLeg;
use crate::response::solver::{self, Amplitude, Density, ResponseReport, ResponseSystem};
use crate::response::strain_frame::{StrainBasis, VOIGT_PAIRS};

// ---------------------------------------------------------------------------
// Nine-component strain tensors of AO matrices
// ---------------------------------------------------------------------------

fn tensor_component_of<'a>(
    tensor: &'a [Matrix],
    alpha: usize,
    beta: usize,
    what: &str,
) -> Result<&'a Matrix> {
    if alpha > 2 || beta > 2 {
        return Err(GxtbError::InvalidInput(format!(
            "strain tensor component indices must be 0..=2, got ({alpha},{beta})"
        )));
    }
    tensor
        .get(3 * alpha + beta)
        .ok_or_else(|| GxtbError::DimensionMismatch {
            context: what.to_string(),
            expected: "9 tensor components".to_string(),
            actual: format!("{} components", tensor.len()),
        })
}

/// `∂X/∂v_I` for Voigt component `I` in `basis` (`CONV-VOIGT`): `∂/∂ε_ii`
/// for a normal component, `w_I(∂/∂ε_ij + ∂/∂ε_ji)` for a shear.
fn voigt_of(tensor: &[Matrix], basis: StrainBasis, voigt: usize, what: &str) -> Result<Matrix> {
    let (i, j) = *VOIGT_PAIRS.get(voigt).ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "Voigt component must be 0..=5 (xx, yy, zz, yz, xz, xy), got {voigt}"
        ))
    })?;
    if i == j {
        return Ok(tensor_component_of(tensor, i, i, what)?.clone());
    }
    let weight = basis.shear_weight(voigt)?;
    let mut out = tensor_component_of(tensor, i, j, what)?.clone();
    out.add_assign(tensor_component_of(tensor, j, i, what)?)?;
    Ok(out.scaled(weight))
}

/// The nine `∂S_Γ/∂ε_αβ` of the Γ-folded raw AO overlap.
#[derive(Clone, Debug)]
pub struct StrainOverlapDerivatives {
    tensor: Vec<Matrix>,
    nao: usize,
    provenance: Provenance,
}

impl StrainOverlapDerivatives {
    /// `∂S_Γ/∂ε_αβ` (`α`, `β` in `0..3`).
    pub fn tensor_component(&self, alpha: usize, beta: usize) -> Result<&Matrix> {
        tensor_component_of(&self.tensor, alpha, beta, "strain overlap derivatives")
    }

    /// `∂S_Γ/∂v_I` for Voigt component `I` in `basis` (`CONV-VOIGT`):
    /// `∂/∂ε_ii` for a normal component, `w_I(∂/∂ε_ij + ∂/∂ε_ji)` for a
    /// shear with `w_I` = [`StrainBasis::shear_weight`].
    pub fn voigt(&self, basis: StrainBasis, voigt: usize) -> Result<Matrix> {
        voigt_of(&self.tensor, basis, voigt, "strain overlap derivatives")
    }

    /// AO dimension.
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// Always [`Provenance::Analytic`] — every leg is a closed-form
    /// derivative (module docs).
    pub fn provenance(&self) -> Provenance {
        self.provenance
    }

    /// `max |∂S/∂ε|` over every component — the non-vacuity measure a gate
    /// must clear before comparing to a reference.
    pub fn max_abs(&self) -> f64 {
        self.tensor
            .iter()
            .fold(0.0_f64, |worst, matrix| worst.max(matrix.max_abs()))
    }
}

/// The nine `∂F/∂ε_αβ |_P` of the Γ Fock at the converged density (stage
/// The periodic Jet seed), with the sector ledger that went into them.
#[derive(Clone, Debug)]
pub struct StrainFockDerivatives {
    tensor: Vec<Matrix>,
    nao: usize,
    sectors: Vec<&'static str>,
    provenance: Provenance,
}

impl StrainFockDerivatives {
    /// `∂F/∂ε_αβ |_P` (`α`, `β` in `0..3`), symmetrized in the AO indices
    /// exactly like the production `F_R` columns.
    pub fn tensor_component(&self, alpha: usize, beta: usize) -> Result<&Matrix> {
        tensor_component_of(&self.tensor, alpha, beta, "strain Fock derivatives")
    }

    /// `∂F/∂v_I |_P` for Voigt component `I` in `basis` (`CONV-VOIGT`).
    pub fn voigt(&self, basis: StrainBasis, voigt: usize) -> Result<Matrix> {
        voigt_of(&self.tensor, basis, voigt, "strain Fock derivatives")
    }

    /// AO dimension.
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// The Fock sectors this tensor covers, in assembly order (the
    /// `fock_geometry` term names).
    pub fn sectors(&self) -> &[&'static str] {
        &self.sectors
    }

    /// Always [`Provenance::Analytic`]: every uncovered sector is a typed
    /// refusal of the builder, never a finite-difference row.
    pub fn provenance(&self) -> Provenance {
        self.provenance
    }

    /// `max |∂F/∂ε|` over every component.
    pub fn max_abs(&self) -> f64 {
        self.tensor
            .iter()
            .fold(0.0_f64, |worst, matrix| worst.max(matrix.max_abs()))
    }
}

// ---------------------------------------------------------------------------
// The strain foundations shared by every carrier
// ---------------------------------------------------------------------------

/// The production first-order strain tables every strain carrier is built on
/// — the SAME foundations `calculator::periodic_stress` builds, in the same
/// form, so `S^{(ε)}`, `F^{(ε)}` and the virial cannot disagree about which CN
/// / charge response is meant.
struct StrainFoundations {
    /// The g-xTB erf coordination number (H0 levels, η(CN), μ(CN), α(CN)).
    cn: CoordinationResult,
    /// `∂CN^{gxtb}_A/∂ε_αβ`.
    dcn_gxtb: Vec<[[f64; 3]; 3]>,
    /// `∂CN^{qvszp}_A/∂ε_αβ` (the MCTC-erf basis CN of the q-vSZP contraction).
    dcn_qvszp: Vec<[[f64; 3]; 3]>,
    /// `∂q^{EEQ}_A/∂ε_αβ`.
    dq_eeq: Vec<[[f64; 3]; 3]>,
}

fn strain_foundations(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    cell: &Lattice,
) -> Result<StrainFoundations> {
    let parameters = &calculator.parameters;
    let view = parameters.gxtb();
    let cn = crate::coordination::gxtb_erf_coordination_numbers(parameters, molecule)?;
    let nat = molecule.len();
    let mut rcov_gxtb = Vec::with_capacity(nat);
    let mut rcov_qvszp = Vec::with_capacity(nat);
    for atom in molecule.atoms() {
        let z = atom.atomic_number;
        rcov_gxtb.push(view.cn_rcov(z)?);
        rcov_qvszp.push(view.qvszp_cov_radius(z)?);
    }
    let dcn_gxtb =
        periodic_coordination_strain_derivatives(cell, molecule, GXTB_ERF_CN_CUTOFF, |i, j, r| {
            let rc = rcov_gxtb[i] + rcov_gxtb[j];
            (
                d4_erf_count(r, rc, GXTB_ERF_CN_KCN, 1.0),
                d4_erf_count_radial_derivative(r, rc, GXTB_ERF_CN_KCN, 1.0),
            )
        })?;
    let dcn_qvszp = periodic_coordination_strain_derivatives(
        cell,
        molecule,
        QVSZP_BASIS_CN_PERIODIC_CUTOFF,
        |i, j, r| {
            let rc = rcov_qvszp[i] + rcov_qvszp[j];
            (
                qvszp_mctc_erf_coordination_count(r, rc),
                qvszp_mctc_erf_coordination_radial_derivative(r, rc),
            )
        },
    )?;
    let dq_eeq = crate::formula::eeqbc2025_charge_strain_derivatives_periodic(
        &eeqbc2025_basis_input(parameters, molecule)?,
    )?;
    Ok(StrainFoundations {
        cn,
        dcn_gxtb,
        dcn_qvszp,
        dq_eeq,
    })
}

/// The nine `∂S_Γ/∂ε` over `shells`: direct primitive leg + q-vSZP
/// basis-coefficient leg, on the given foundations.
fn overlap_strain_tensor(
    molecule: &Molecule,
    cell: &Lattice,
    shells: &[ShellBasis],
    options: &GeneratedScfOptions,
    foundations: &StrainFoundations,
) -> Result<Vec<Matrix>> {
    let cutoff = periodic_band_cutoff(shells);
    let mut tensor = periodic_raw_overlap_strain_derivatives(molecule, cell, shells, cutoff)?;
    let basis_leg = periodic_raw_overlap_basis_strain_derivatives(
        molecule,
        cell,
        shells,
        options,
        cutoff,
        &foundations.dcn_qvszp,
        Some(&foundations.dq_eeq),
    )?;
    for (total, leg) in tensor.iter_mut().zip(basis_leg.iter()) {
        total.add_assign(leg)?;
    }
    Ok(tensor)
}

fn require_cold_basis(options: &GeneratedScfOptions, what: &str) -> Result<()> {
    if options.iterate_qvszp_basis_charges {
        return Err(GxtbError::InvalidInput(format!(
            "{what} assumes the cold EEQ-BC q-vSZP basis (iterate_qvszp_basis_charges = false); \
             with the iterated basis the shells depend on the converged density and this cold \
             rebuild would desynchronize (the same guard periodic_analytic_stress carries)"
        )));
    }
    Ok(())
}

/// The ANALYTIC matrix-level `S^{(ε)}`: the nine `∂S_Γ/∂ε_αβ` of the folded
/// raw overlap, direct primitive leg PLUS the q-vSZP basis-coefficient leg
/// (`dCN` + `dq_EEQ`).
///
/// Needs no converged density — with the cold EEQ-BC basis the q-vSZP shells
/// are a pure geometric functional, so this is a one-pass integral job. The
/// iterated-basis configuration is refused for exactly the reason
/// `calculator::periodic_stress` refuses it: the converged basis
/// would depend on the SCF density and a cold rebuild would silently
/// desynchronize.
pub fn strain_overlap_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<StrainOverlapDerivatives> {
    use crate::integrals::{
        build_shell_basis, eeqbc2025_basis_charges, qvszp_basis_coordination_numbers,
        qvszp_mctc_erf_coordination_numbers,
    };

    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the strain overlap derivative requires a periodic input (a cell): S^(ε) is the \
             derivative under an affine cell deformation, and a molecule has no cell to \
             strain"
                .to_string(),
        )
    })?;
    require_cold_basis(options, "the analytic S^(ε)")?;

    let parameters = &calculator.parameters;
    let foundations = strain_foundations(calculator, molecule, cell)?;
    let basis_cn = if options.use_mctc_erf_coordination_for_qvszp_basis_cn {
        qvszp_mctc_erf_coordination_numbers(parameters, molecule)?
    } else if options.use_global_coordination_for_qvszp_basis_cn {
        foundations.cn.clone()
    } else {
        qvszp_basis_coordination_numbers(
            parameters,
            molecule,
            options.coordination_steepness,
            options.qvszp_basis_cn_pair_cutoff,
        )?
    };
    let eeq_charges = eeqbc2025_basis_charges(parameters, molecule)?;
    let shells = build_shell_basis(
        parameters,
        molecule,
        &basis_cn.values,
        &foundations.cn.values,
        &eeq_charges,
        options,
    )?;
    let tensor = overlap_strain_tensor(molecule, cell, &shells, options, &foundations)?;
    let nao = tensor.first().map(|m| m.nrows()).unwrap_or(0);
    Ok(StrainOverlapDerivatives {
        tensor,
        nao,
        provenance: Provenance::Analytic,
    })
}

/// The `6 × 6` Voigt table of `∂²S_Γ/∂v_I∂v_J` — the metric leg of
/// `E^{(εε)}_frozen`, and at frozen `P` the WHOLE second-order Mulliken charge
/// chain every charge-family sector needs
/// (`∂²q_sh/∂v_I∂v_J = −Tr_sh(P · ∂²S_Γ/∂v_I∂v_J)`, linear in this object
/// because `q` is linear in `S` at fixed `P`).
///
/// # The strain FRAME this object lives in (`CONV-FRAME`, design §1.4(e))
/// The Jet seed is LINEAR: the deformation at Voigt amplitudes `v` is
/// `1 + Σ_I v_I ε^I` applied ONCE to the reference cell and positions, so
/// `∂²/∂v_I∂v_J` is the second derivative of the SINGLE-SHOT deformation —
/// the parametrization the `2n+1` elastic form wants. A finite difference
/// built by straining and then asking [`strain_overlap_derivatives`] again
/// composes deformations MULTIPLICATIVELY, `(1 + δε^I)(1 + t ε^J)`, and so
/// measures this object PLUS the closed-form frame term
/// `Σ_αβ (ε^I ε^J)_αβ · ∂S_Γ/∂ε_αβ`. That is not a tolerance: it is an exact
/// identity, it is what the gate
/// `strain_overlap_second_derivatives_match_the_analytic_first_richardson`
/// subtracts, and on a shear-shear pair (`ε² = ¼(e_yy + e_zz)` for the yz
/// engineering shear) it is the same size as the answer.
#[derive(Clone, Debug)]
pub struct StrainOverlapSecondDerivatives {
    /// Row-major `6 × 6`, `[6·I + J]`. Symmetric in `(I, J)` by construction:
    /// both slots hold the SAME Jet coefficient, so `[I][J] == [J][I]` bit for
    /// bit and the symmetry is not a gate here (the gate that matters is
    /// against the finite difference below).
    tensor: Vec<Matrix>,
    basis: StrainBasis,
    nao: usize,
    provenance: Provenance,
}

impl StrainOverlapSecondDerivatives {
    /// `∂²S_Γ/∂v_I∂v_J` in this table's own [`StrainBasis`].
    ///
    /// # Errors
    /// A Voigt index outside `0..6`.
    pub fn voigt_pair(&self, i: usize, j: usize) -> Result<&Matrix> {
        if i >= 6 || j >= 6 {
            return Err(GxtbError::InvalidInput(format!(
                "strain overlap second derivatives: Voigt indices must be in 0..6, got \
                 ({i}, {j})"
            )));
        }
        Ok(&self.tensor[6 * i + j])
    }

    /// The amplitude convention the table was built in (`CONV-VOIGT`).
    pub fn basis(&self) -> StrainBasis {
        self.basis
    }

    /// AO dimension.
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// Always [`Provenance::Analytic`]: every entry is a Jet coefficient of
    /// the production periodic fold, never a finite difference.
    pub fn provenance(&self) -> Provenance {
        self.provenance
    }

    /// `max |∂²S/∂v_I∂v_J|` over the whole table — the non-vacuity measure a
    /// gate must clear before comparing to a reference.
    pub fn max_abs(&self) -> f64 {
        self.tensor
            .iter()
            .fold(0.0_f64, |worst, matrix| worst.max(matrix.max_abs()))
    }
}

/// The ANALYTIC `∂²S_Γ/∂v_I∂v_J` of [`StrainOverlapSecondDerivatives`], from
/// the Jet builder's ORDER-2 periodic fold of [`MatrixKind::RawOverlap`]
/// (exact since parameter-direction frozen-Fock derivatives gave the pure-strain seed `d²CN/dε²` and
/// `d²q_EEQ/dε²`, so the q-vSZP coefficient legs ride along).
///
/// 21 folds — the diagonal `I = I` through a ONE-direction seed's `∂²/∂t²`,
/// the 15 off-diagonal pairs through a TWO-direction seed's `∂²/∂t_I∂t_J` —
/// mirrored into both `(I, J)` slots.
///
/// Needs no converged density: with the cold EEQ-BC q-vSZP basis the shells
/// are a pure geometric functional, exactly as [`strain_overlap_derivatives`]
/// is a one-pass integral job. The iterated-basis configuration is refused for
/// the same reason it is there.
///
/// # Errors
/// A molecule without a cell; the iterated-basis configuration; a Jet seed or
/// fold that refuses (its own typed stage).
pub fn strain_overlap_second_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    basis: StrainBasis,
) -> Result<StrainOverlapSecondDerivatives> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "the strain overlap second derivative requires a periodic input (a cell): \
             S^(εε) is the second derivative under an affine cell deformation, and a \
             molecule has no cell to strain"
                .to_string(),
        ));
    }
    require_cold_basis(options, "the analytic S^(εε)")?;
    // Range-check every Voigt index through the registry BEFORE any fold, so a
    // bad basis is reported in microseconds rather than after 21 image sums.
    for voigt in 0..6 {
        basis.shear_weight(voigt)?;
    }
    let seed = CartesianOverlapSeed::build(&calculator.parameters, molecule, options)?;
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!(
            "the Jet raw-overlap fold returned no {what} matrix for the strain second \
             derivative"
        ))
    };
    let mut slots: Vec<Option<Matrix>> = (0..36).map(|_| None).collect();
    for i in 0..6 {
        for j in i..6 {
            let block = if i == j {
                let directions =
                    JetDirections::new(vec![voigt_strain_direction(basis, i, 1.0)?], 2)?;
                let geometry = seed.seed::<1, 2, 3>(&directions)?;
                let builder = seed.builder(&geometry, MatrixKind::RawOverlap)?;
                let set = materialize(&builder, &MaterializeMask::<1>::exactly(vec![[2]])?)?;
                set.derivative(&[2])
                    .cloned()
                    .ok_or_else(|| missing("degree-2"))?
            } else {
                let directions = JetDirections::new(
                    vec![
                        voigt_strain_direction(basis, i, 1.0)?,
                        voigt_strain_direction(basis, j, 1.0)?,
                    ],
                    2,
                )?;
                let geometry = seed.seed::<2, 2, 6>(&directions)?;
                let builder = seed.builder(&geometry, MatrixKind::RawOverlap)?;
                let set = materialize(&builder, &MaterializeMask::<2>::exactly(vec![[1, 1]])?)?;
                set.derivative(&[1, 1])
                    .cloned()
                    .ok_or_else(|| missing("cross"))?
            };
            slots[6 * j + i] = Some(block.clone());
            slots[6 * i + j] = Some(block);
        }
    }
    let tensor: Vec<Matrix> = slots
        .into_iter()
        .map(|slot| slot.ok_or_else(|| missing("complete-table")))
        .collect::<Result<Vec<_>>>()?;
    let nao = tensor[0].nrows();
    Ok(StrainOverlapSecondDerivatives {
        tensor,
        basis,
        nao,
        provenance: Provenance::Analytic,
    })
}

/// The Jet seed direction of one Voigt strain amplitude, built through
/// [`StrainBasis`] (`CONV-VOIGT`).
///
/// [`Direction::Strain`] carries a RAW, not necessarily symmetric `[[f64;3];3]`
/// and applies no amplitude map of its own — the Jet layer has no notion of a
/// Voigt index. Every strain response strain seed must therefore come through here (or
/// through [`crate::elastic::voigt_strain_in`], which is the same map), or the
/// ½ that separates the engineering from the tensor shear amplitude is
/// silently the caller's private choice and `C_44` moves by 2 to 4.
pub fn voigt_strain_direction(
    basis: StrainBasis,
    voigt: usize,
    amplitude: f64,
) -> Result<Direction> {
    Ok(Direction::Strain(crate::elastic::voigt_strain_in(
        basis, voigt, amplitude,
    )?))
}

// ---------------------------------------------------------------------------
// Strain carriers (the periodic Jet seed)
// ---------------------------------------------------------------------------

/// `E_ab`: the unit (not necessarily symmetric) strain tensor of component
/// `3a+b`.
fn unit_strain(component: usize) -> [[f64; 3]; 3] {
    let mut strain = [[0.0; 3]; 3];
    strain[component / 3][component % 3] = 1.0;
    strain
}

/// The nine `∂H0_Γ/∂ε_αβ` through the Jet `MatrixKind::H0` on nine
/// first-order strain seeds (the periodic Jet seed A). The Jet fold's VALUE is checked
/// against the state's `H0_Γ` first: the seed rebuilds the q-vSZP shells from
/// the cold EEQ-BC basis, and a mismatch would mean it differentiates a
/// different Hamiltonian than the one the density was converged in.
fn h0_strain_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    h0_state: &Matrix,
) -> Result<Vec<Matrix>> {
    let seed = CartesianOverlapSeed::build(&calculator.parameters, molecule, options)?;
    let mask = MaterializeMask::<1>::up_to_degree(1)?;
    let mut out = Vec::with_capacity(9);
    for component in 0..9 {
        let dirs = JetDirections::new(vec![Direction::Strain(unit_strain(component))], 1)?;
        let geometry = seed.seed::<1, 1, 2>(&dirs)?;
        let builder = seed.builder(&geometry, MatrixKind::H0)?;
        let set = materialize(&builder, &mask)?;
        if component == 0 {
            let value = set.derivative(&[0]).ok_or_else(|| {
                GxtbError::InvalidInput("Jet H0 build returned no value matrix".to_string())
            })?;
            let deviation = value.sub(h0_state)?.max_abs();
            let scale = h0_state.max_abs().max(1.0e-12);
            // `atol + rtol * scale`, for the reason spelled out at the AES
            // guard below: `.max(1e-12)` floors the SCALE so it cannot be
            // vacuous, but multiplying that floor by the relative tolerance
            // would make the threshold `1e-22`, below f64 round-off. Latent
            // here rather than live — H0 is never identically zero for a real
            // system, so the floor is not reached — but the same shape, and
            // the AES sibling DID fire on a symmetry-zero fixture.
            if !(deviation <= 1.0e-15 + 1.0e-10 * scale) {
                return Err(GxtbError::InvalidInput(format!(
                    "the Jet H0 fold does not reproduce the converged state's H0_Γ (max |Δ| = \
                     {deviation:.3e} against max |H0| = {scale:.3e}): the strain seed's shells \
                     are not the shells the density was converged in, so its strain derivative \
                     would be of a different Hamiltonian"
                )));
            }
        }
        out.push(set.derivative(&[1]).cloned().ok_or_else(|| {
            GxtbError::InvalidInput("Jet H0 build returned no first-order matrix".to_string())
        })?);
    }
    Ok(out)
}

/// The nine shell-resolved `∂τ3_ij/∂ε_αβ` of the periodic two-body third-order
/// kernel — the strain sibling of the Cartesian derivatives
/// `integrals::build_charge_tau3` stores on the state, mirroring its periodic
/// branch term by term: `τ_ij = −COEFF·h²·δ_same-atom + Σ_T' τ_off(|r_ij+T|, h)`
/// with `h = 2η_iη_j/(η_i+η_j)`, the image virial
/// `(dτ/dr) s_α s_β / r` (same-atom pairs skip only the home image — their
/// `±T` self-images cancel in the Cartesian derivative but NOT under strain,
/// where the weight `s⊗s` is even in `T`, exactly as
/// `integrals::periodic_third_order_twobody_stress` keeps them), and the
/// `η(CN)` chain `(dτ/dh)(∂h/∂η_side)(dη_side/dCN)(dCN_{atom(side)}/dε)` over
/// the ACCUMULATED `dτ/dh` of the onsite term and every image. Inactive
/// (zero-reference-occupation) shells are skipped like the value builder.
pub(crate) fn periodic_tau3_strain_derivatives(
    shells: &[ShellBasis],
    eta: &[f64],
    d_eta_dcn: &[f64],
    cn_strain: &[[[f64; 3]; 3]],
    cutoff: f64,
    images: &[LatticeImage],
) -> Result<Vec<Matrix>> {
    use crate::formula::thirdorder::{TAU3_OFFSITE_DECAY, TAU3_OFFSITE_PREF, TAU3_ONSITE_COEFF};
    let nshell = shells.len();
    if eta.len() != nshell || d_eta_dcn.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "periodic tau3 strain derivatives".to_string(),
            expected: format!("{nshell} shell hardnesses and dEta/dCN values"),
            actual: format!(
                "{} hardnesses, {} dEta/dCN values",
                eta.len(),
                d_eta_dcn.len()
            ),
        });
    }
    let mut out = vec![Matrix::zeros(nshell, nshell); 9];
    for i in 0..nshell {
        if !charge_shell_active(&shells[i]) {
            continue;
        }
        for j in i..nshell {
            if !charge_shell_active(&shells[j]) {
                continue;
            }
            let sum = eta[i] + eta[j];
            if sum <= 1.0e-12 {
                continue;
            }
            let h = 2.0 * eta[i] * eta[j] / sum;
            let same_atom = shells[i].atom_index == shells[j].atom_index;
            let mut dt_dh_total = 0.0;
            let mut strain = [[0.0; 3]; 3];
            if same_atom {
                dt_dh_total += -2.0 * TAU3_ONSITE_COEFF * h;
            }
            let base = [
                shells[i].center[0] - shells[j].center[0],
                shells[i].center[1] - shells[j].center[1],
                shells[i].center[2] - shells[j].center[2],
            ];
            for image in images {
                if same_atom && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let s = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                if !(1.0e-12..=cutoff).contains(&r) {
                    continue;
                }
                let u = r / h;
                let x = TAU3_OFFSITE_DECAY * u;
                let exp_term = (-x).exp();
                // dτ/du = PREF·e^{−x}(1 − 2x + ½x²); du/dh = −u/h; du/dr = 1/h.
                let dt_du = TAU3_OFFSITE_PREF * exp_term * (1.0 - 2.0 * x + 0.5 * x * x);
                dt_dh_total += dt_du * (-u / h);
                let dt_dr = dt_du / h;
                for (a, row) in strain.iter_mut().enumerate() {
                    for (b, value) in row.iter_mut().enumerate() {
                        *value += dt_dr * s[a] * s[b] / r;
                    }
                }
            }
            let dh_dei = 2.0 * eta[j] * eta[j] / (sum * sum);
            let dh_dej = 2.0 * eta[i] * eta[i] / (sum * sum);
            let chain_i = dt_dh_total * dh_dei * d_eta_dcn[i];
            let chain_j = dt_dh_total * dh_dej * d_eta_dcn[j];
            let atom_i = shells[i].atom_index;
            let atom_j = shells[j].atom_index;
            for (a, row) in strain.iter_mut().enumerate() {
                for (b, value) in row.iter_mut().enumerate() {
                    *value += chain_i * cn_strain[atom_i][a][b] + chain_j * cn_strain[atom_j][a][b];
                }
            }
            for (c, matrix) in out.iter_mut().enumerate() {
                matrix[(i, j)] = strain[c / 3][c % 3];
                matrix[(j, i)] = strain[c / 3][c % 3];
            }
        }
    }
    Ok(out)
}

/// The nine per-shell `∂μ_s/∂ε_αβ = (dμ_s/dCN)(dCN_{atom(s)}/dε_αβ)` of the
/// first-order onsite chemical potential — the strain sibling of
/// `integrals::build_charge_first_order_mu_derivatives` (same `dμ/dCN`, same
/// active-shell skip).
pub(crate) fn first_order_mu_strain_derivatives(
    view: &crate::parameters::GxtbParameterView<'_>,
    shells: &[ShellBasis],
    coordination: &[f64],
    include_legacy_cn_scaling: bool,
    cn_strain: &[[[f64; 3]; 3]],
) -> Result<Vec<Vec<f64>>> {
    let nshell = shells.len();
    let mut out = vec![vec![0.0; nshell]; 9];
    for (shell_index, shell) in shells.iter().enumerate() {
        if !charge_shell_active(shell) {
            continue;
        }
        let atom = shell.atom_index;
        let dmu_dcn = if include_legacy_cn_scaling {
            view.shell_ipea_legacy_cn_derivative(
                shell.atomic_number,
                shell.shell0,
                coordination[atom],
            )?
        } else {
            view.shell_ipea_cn_derivative(shell.atomic_number, shell.shell0, coordination[atom])?
        };
        for (c, row) in out.iter_mut().enumerate() {
            row[shell_index] = dmu_dcn * cn_strain[atom][c / 3][c % 3];
        }
    }
    Ok(out)
}

/// The strain twins of every geometry carrier the `F_R` assembly reads.
struct StrainCarriers {
    overlap: Vec<Matrix>,
    h0: Vec<Matrix>,
    gamma2: Option<Vec<Matrix>>,
    tau3: Option<Vec<Matrix>>,
    mu: Option<Vec<Vec<f64>>>,
    acp: Option<Vec<Matrix>>,
    mfx_gamma: Option<Vec<Matrix>>,
    mfx_bocorr: Option<Vec<Matrix>>,
}

impl StrainCarriers {
    /// A copy of the converged state whose PER-COORDINATE derivative buffers
    /// hold the nine strain carriers instead of the `3N` Cartesian ones, so
    /// that the production per-term assemblers of `hessian::fock_geometry`
    /// (which index `state.*_derivatives[coordinate]`) evaluate the strain
    /// derivative when handed `coordinate = 3α+β`. Every carrier that has NO
    /// strain twin here is set to `None`, so any assembler that reaches for
    /// it fails loudly instead of silently reading a Cartesian buffer.
    fn state(&self, base: &ElectronicState) -> ElectronicState {
        let mut state = base.clone();
        state.overlap_derivatives = Some(self.overlap.clone());
        state.h0_hamiltonian_derivatives = Some(self.h0.clone());
        state.h0_scaled_overlap_derivatives = None;
        state.h0_pair_distance_derivatives = None;
        state.h0_shell_level_derivatives = None;
        // The anisotropy strain matrix is NOT a state buffer: the production
        // `analytic_fock_geometry_terms_inner` reads
        // `h0_anisotropy_derivatives` OUTSIDE `h0_geometry_derivative` (the
        // only H0 assembler the strain loop calls), so leaving this `None`
        // cannot silently leak the Cartesian buffer into a strain column —
        // the strain loop pushes the `h0_anisotropy` term itself, from
        // `integrals::periodic_h0_anisotropy_strain_derivatives`.
        state.h0_anisotropy_derivatives = None;
        state.charge_first_order_mu_derivatives = self.mu.clone();
        state.charge_gamma2_derivatives = self.gamma2.clone();
        state.charge_gamma3_shell_derivatives = None;
        state.charge_tau3_derivatives = self.tau3.clone();
        state.charge_atom_derivatives = None;
        state.acp_projector_overlap_derivatives = self.acp.clone();
        state.aes_atomic_multipole_derivatives = None;
        state.aes_kernel_derivatives = None;
        state.aes_multipole_derivatives = None;
        state.spin_moment_derivatives = None;
        state.mfx_overlap_derivatives = Some(self.overlap.clone());
        state.mfx_gamma_derivatives = self.mfx_gamma.clone();
        state.mfx_bocorr_derivatives = self.mfx_bocorr.clone();
        state.ofx_dual_density_derivatives = None;
        state.ofx_lambda_derivatives = None;
        state
    }
}

/// Repulsion charge channel under STRAIN: `v_A = dzeff_A (M z)_A` with the
/// image-summed kernel matrix `M` moving through `|r_ij + T|` and `α(CN)`;
/// `zeff` is linear in `q`, so the charge chain is `M dzeff dq`. The strain
/// sibling of `fock_geometry::repulsion_potentials` — same cutoff option,
/// same margin-widened image list, same `α(CN)` chain; the position leg is
/// the pair virial `(dK/dr) s_α s_β / r`, which same-atom self-images DO
/// carry (their `±T` copies cancel only in the Cartesian derivative).
fn repulsion_strain_potentials(
    ctx: &ChargeContext<'_>,
    molecule: &Molecule,
    cell: &Lattice,
    options: &GeneratedScfOptions,
    component: usize,
    foundations: &StrainFoundations,
) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
    use crate::formula::repulsion::{
        pair_kernel_derivatives, repulsion_scaled_alpha, repulsion_scaled_zeff,
    };
    let potential = ctx.potential;
    let (Some(elements), Some(matrix), Some(pair)) = (
        potential.repulsion_elements.as_ref(),
        potential.repulsion_matrix.as_ref(),
        potential.repulsion_pair.as_ref(),
    ) else {
        return Ok(None);
    };
    let nat = ctx.nat;
    let (a, b) = (component / 3, component % 3);
    let mut alpha = vec![0.0; nat];
    let mut dalpha_dcn = vec![0.0; nat];
    let mut zeff = vec![0.0; nat];
    let mut dzeff_dq = vec![0.0; nat];
    for atom in 0..nat {
        let scaled_alpha = repulsion_scaled_alpha(elements[atom], foundations.cn.values[atom]);
        alpha[atom] = scaled_alpha.alpha;
        dalpha_dcn[atom] = scaled_alpha.dalpha_dcn;
        let scaled_zeff = repulsion_scaled_zeff(elements[atom], ctx.q_atom[atom]);
        zeff[atom] = scaled_zeff.zeff;
        dzeff_dq[atom] = scaled_zeff.dzeff_dq;
    }
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let cutoff = options.repulsion_scc_cutoff_bohr;
    let images = lattice_translations_within(cell, cutoff, pair_margin(cell, molecule.atoms()))?;
    let mut d_matrix = Matrix::zeros(nat, nat);
    for i in 0..nat {
        for j in i..nat {
            let rij = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let mut value = 0.0;
            for image in &images {
                if i == j && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let s = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
                let r = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                if r <= 1.0e-14 || r > cutoff {
                    continue;
                }
                let derivatives =
                    pair_kernel_derivatives(r, alpha[i], alpha[j], elements[i], elements[j], pair);
                value += derivatives.dkernel_dr * s[a] * s[b] / r;
                value +=
                    derivatives.dkernel_dalpha_i * dalpha_dcn[i] * foundations.dcn_gxtb[i][a][b];
                value +=
                    derivatives.dkernel_dalpha_j * dalpha_dcn[j] * foundations.dcn_gxtb[j][a][b];
            }
            d_matrix[(i, j)] = value;
            d_matrix[(j, i)] = value;
        }
    }
    let m_z = matrix.mul_vec(&zeff)?;
    let dm_z = d_matrix.mul_vec(&zeff)?;
    let dz: Vec<f64> = (0..nat)
        .map(|atom| dzeff_dq[atom] * ctx.dq_atom[atom])
        .collect();
    let m_dz = matrix.mul_vec(&dz)?;
    let nshell = ctx.q.len();
    let mut v = vec![0.0; nshell];
    let mut dv = vec![0.0; nshell];
    for shell in 0..nshell {
        let atom = potential.shell_atoms[shell];
        v[shell] = dzeff_dq[atom] * m_z[atom];
        dv[shell] = dzeff_dq[atom] * (dm_z[atom] + m_dz[atom]);
    }
    Ok(Some((v, dv)))
}

/// D4 SCF charge channel under STRAIN — the strain sibling of
/// `fock_geometry::d4_potentials`: the image-summed screened-damping radial
/// scale strains through `(d dispmat/dr) s_α s_β / r` over EVERY image of
/// the pair set (a self-image `|T|` is displacement-rigid but strains
/// with the cell), the reference weights carry the frozen-`P` Mulliken
/// response `dq` and the D4 erf CN chain (steepness 7.5, cutoff 40 — the
/// production D4 SCF CN, NOT the g-xTB erf CN) on the strain table
/// `∂CN^{D4}/∂ε`.
fn d4_strain_potentials(
    ctx: &ChargeContext<'_>,
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    cell: &Lattice,
    component: usize,
) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
    let potential = ctx.potential;
    let Some(d4_bundle) = potential.d4srev() else {
        return Ok(None);
    };
    let (Some(frequencies), Some(reference_tables)) = (
        d4_bundle.frequencies.as_ref(),
        d4_bundle.reference_tables.as_ref(),
    ) else {
        return Ok(None);
    };
    let params = &d4_bundle.parameters;
    let nat = ctx.nat;
    let (a, b) = (component / 3, component % 3);
    let parameters = calculator.parameters();
    let view = parameters.gxtb();
    let coordination =
        crate::coordination::d4_erf_coordination_numbers(parameters, molecule, 7.5, 40.0)?;
    let mut rcov_d4 = Vec::with_capacity(nat);
    for atom in molecule.atoms() {
        rcov_d4.push(view.d4_erf_cov_radius(atom.atomic_number)?);
    }
    let d4_denom = view.d4_erf_denominator_exponent()?;
    let dcn_d4 = periodic_coordination_strain_derivatives(cell, molecule, 40.0, |i, j, r| {
        let rc = rcov_d4[i] + rcov_d4[j];
        (
            d4_erf_count(r, rc, 7.5, d4_denom),
            d4_erf_count_radial_derivative(r, rc, 7.5, d4_denom),
        )
    })?;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let numbers = molecule.atomic_numbers();
    let tables: Vec<&crate::formula::D4ElementReferenceTable> = numbers
        .iter()
        .map(|&z| {
            reference_tables
                .iter()
                .find(|table| table.atomic_number == z)
                .ok_or_else(|| GxtbError::MissingParameter(format!("D4 reference table for Z={z}")))
        })
        .collect::<Result<_>>()?;
    const GWCUT: f64 = 1.0e-7;
    let images = lattice_translations_within(
        cell,
        crate::formula::D4_SCF_PAIR_CUTOFF,
        pair_margin(cell, molecule.atoms()),
    )?;
    let mut v_atom = vec![0.0; nat];
    let mut dv_atom = vec![0.0; nat];
    for iat in 0..nat {
        let dq_i = ctx.dq_atom[iat];
        let dcn_i = dcn_d4[iat][a][b];
        for jat in 0..nat {
            let rij = [
                positions[iat][0] - positions[jat][0],
                positions[iat][1] - positions[jat][1],
                positions[iat][2] - positions[jat][2],
            ];
            let r4r2_i = tables[iat]
                .states
                .first()
                .map(|state| state.r4r2)
                .unwrap_or(0.0);
            let r4r2_j = tables[jat]
                .states
                .first()
                .map(|state| state.r4r2)
                .unwrap_or(0.0);
            let rdamp = (3.0 * r4r2_i * r4r2_j).sqrt();
            let mut dispmat_scale = 0.0;
            let mut dscale_strain = 0.0;
            for image in &images {
                if iat == jat && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let s = [rij[0] - t[0], rij[1] - t[1], rij[2] - t[2]];
                let r = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                if r <= 1.0e-14 || r > crate::formula::D4_SCF_PAIR_CUTOFF {
                    continue;
                }
                let damp = crate::formula::d4srev::d4_screened_damping(r, rdamp, *params);
                dispmat_scale +=
                    -(params.base.s6 * damp.inv_reff6 + params.base.s8 * damp.inv_reff8);
                let d_dispmat_scale_dr = (6.0 * params.base.s6 * damp.inv_reff6 * damp.inv_reff
                    + 8.0 * params.base.s8 * damp.inv_reff8 * damp.inv_reff)
                    * damp.dreff_dr;
                dscale_strain += d_dispmat_scale_dr * s[a] * s[b] / r;
            }
            if dispmat_scale == 0.0 && dscale_strain == 0.0 {
                continue;
            }
            let dq_j = ctx.dq_atom[jat];
            let dcn_j = dcn_d4[jat][a][b];
            let weights_i =
                crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives(
                    coordination.values[iat],
                    ctx.q_atom[iat],
                    tables[iat],
                    numbers[jat],
                );
            let weights_j =
                crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives(
                    coordination.values[jat],
                    ctx.q_atom[jat],
                    tables[jat],
                    numbers[iat],
                );
            for (iref, state_i) in tables[iat].states.iter().enumerate() {
                for (jref, state_j) in tables[jat].states.iter().enumerate() {
                    let wi = &weights_i[iref];
                    let wj = &weights_j[jref];
                    if wi.weight.abs() * wj.weight.abs() < GWCUT {
                        continue;
                    }
                    let ref_c6 = crate::formula::d4_dynamic_polarizability_integral(
                        frequencies,
                        &state_i.polarizability,
                        &state_j.polarizability,
                    )?;
                    let dispmat = dispmat_scale * ref_c6;
                    v_atom[iat] += dispmat * wi.d_q * wj.weight;
                    dv_atom[iat] += dscale_strain * ref_c6 * wi.d_q * wj.weight
                        + dispmat
                            * ((wi.d_q2 * dq_i + wi.d_cndq * dcn_i) * wj.weight
                                + wi.d_q * (wj.d_q * dq_j + wj.d_cn * dcn_j));
                }
            }
        }
    }
    let nshell = ctx.q.len();
    let mut v = vec![0.0; nshell];
    let mut dv = vec![0.0; nshell];
    for shell in 0..nshell {
        let atom = potential.shell_atoms[shell];
        v[shell] = v_atom[atom];
        dv[shell] = dv_atom[atom];
    }
    Ok(Some((v, dv)))
}

// ---------------------------------------------------------------------------
// The AES sector (the periodic Jet seed)
// ---------------------------------------------------------------------------

/// The Jet the AES interaction's strain seed rides: ONE first-order strain
/// direction, the same instantiation the `MatrixKind::H0` strain carrier uses
/// ([`h0_strain_derivatives`]). One seed per component rather than nine
/// directions at once because [`crate::jet::builder::MAX_DIRECTIONS`] is the
/// design §1.5 variable budget of the coefficient tables.
pub(crate) type AesStrainJet = crate::jet::Jet<1, 1, 2>;

/// The AES sector's two `F^(ε)` terms, built ONCE for all nine components.
struct AesStrainSector {
    /// Nine `∂F(aes_mult)/∂ε_αβ|_P = map_deriv(V) + map(∂V/∂ε|_P)`.
    fock: Vec<Matrix>,
    /// The shell-mapped AES charge potential `v_s` and its nine strain
    /// derivatives — the `charge.aes` product-rule pair.
    v_shell: Vec<f64>,
    dv_shell: Vec<Vec<f64>>,
}

/// The seeded direction's `f64` derivative out of an order-1 Jet potential.
pub(crate) fn aes_jet_potential_derivative(
    jet: &crate::formula::multipole::AesAtomicMultipolePotentialT<AesStrainJet>,
) -> Result<crate::formula::AesAtomicMultipolePotential> {
    let pick = |value: &AesStrainJet| -> Result<f64> {
        value.derivative(&[1]).ok_or_else(|| {
            GxtbError::InvalidInput(
                "the Jet AES interaction carries no order-1 strain coefficient".to_string(),
            )
        })
    };
    let nat = jet.charge_potential.len();
    let mut out = crate::formula::AesAtomicMultipolePotential {
        energy: pick(&jet.energy)?,
        charge_potential: Vec::with_capacity(nat),
        dipole_potential: Vec::with_capacity(nat),
        quadrupole_potential: Vec::with_capacity(nat),
    };
    for atom in 0..nat {
        out.charge_potential
            .push(pick(&jet.charge_potential[atom])?);
        let mut dipole = [0.0; 3];
        for (axis, slot) in dipole.iter_mut().enumerate() {
            *slot = pick(&jet.dipole_potential[atom][axis])?;
        }
        out.dipole_potential.push(dipole);
        let mut quadrupole = [[0.0; 3]; 3];
        for (row, columns) in quadrupole.iter_mut().enumerate() {
            for (col, slot) in columns.iter_mut().enumerate() {
                *slot = pick(&jet.quadrupole_potential[atom][row][col])?;
            }
        }
        out.quadrupole_potential.push(quadrupole);
    }
    Ok(out)
}

/// `lhs += rhs`, slot by slot.
pub(crate) fn aes_add_potential(
    lhs: &mut crate::formula::AesAtomicMultipolePotential,
    rhs: &crate::formula::AesAtomicMultipolePotential,
) {
    lhs.energy += rhs.energy;
    for atom in 0..lhs.charge_potential.len() {
        lhs.charge_potential[atom] += rhs.charge_potential[atom];
        for axis in 0..3 {
            lhs.dipole_potential[atom][axis] += rhs.dipole_potential[atom][axis];
            for other in 0..3 {
                lhs.quadrupole_potential[atom][axis][other] +=
                    rhs.quadrupole_potential[atom][axis][other];
            }
        }
    }
}

/// The AES sector of `F^(ε) = ∂F/∂ε|_P` (the periodic Jet seed) — the periodic
/// `aes_mult` and `charge.aes` strain carriers, in the SCF's own construction
/// order.
///
/// The SCF (`integrals::charge_stage`) builds the AES Fock as `map(V_fock)`
/// with `map` the moment-block contraction and
/// `V_fock = aes_atomic_multipole_energy_potential_periodic(.., true)`, and
/// adds `V_base.charge_potential` (the `false` flavour) to the shell
/// potential. Differentiating that construction at frozen `P`:
///
/// ```text
///   ∂F(aes_mult)/∂ε  = map_deriv(V_fock) + map(∂V_fock/∂ε|_P)
///   ∂F(charge.aes)/∂ε = charge_term_fock_derivative(v_s, ∂v_s/∂ε; ∂S/∂ε)
/// ```
///
/// with the three ingredients:
///
/// - `map_deriv(V)` — [`crate::integrals::aes_fock_from_potential_strain_derivative`],
///   the moment blocks' own strain derivative (geometric virial + q-vSZP
///   coefficient response) contracted with the frozen potential. This is the
///   piece production has never had under PBC: its Cartesian AES `F_R` takes a
///   cell-preserving FD row because the analytic Cartesian chain is a
///   home-cell pair loop.
/// - `∂V/∂ε|_P = (∂T/∂ε)·y + T·(∂y/∂ε|_P)`, the two halves of the potential's
///   linearity in the multipoles. The KERNEL half is the periodic Jet seed Jet exit
///   [`aes_interaction`] on a nine-direction first-order strain seed — the
///   short-range image sum AND the Ewald long range both carry the lattice
///   strain (the periodic and strain Jet seeds made `periodic::{ewald, ewald_q, lattice}`
///   `Scalar`-generic), and the `S_mu(CN^H0)` dipole-kernel chain rides the
///   seeded g-xTB erf CN. The MOMENT half is
///   [`crate::integrals::aes_atomic_multipole_strain_derivatives`] fed the
///   Mulliken charge response `dq_A/dε|_P` from `∂S/∂ε`.
///
/// Nothing here is a second AES assembly (the single-convention ownership work lesson): both the map and
/// the potential are the production functions.
#[allow(clippy::too_many_arguments)]
fn aes_strain_sector(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    cell: &Lattice,
    options: &GeneratedScfOptions,
    potential: &crate::integrals::GeneratedSccPotential,
    multipoles: &crate::formula::AesAtomicMultipoles,
    density: &Matrix,
    foundations: &StrainFoundations,
    overlap: &[Matrix],
) -> Result<AesStrainSector> {
    let nat = molecule.len();
    let parameters = &calculator.parameters;
    let view = parameters.gxtb();
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let aes_parameters = crate::integrals::build_aes_multipole_parameters(molecule, &view)?;

    // --- ∂y/∂ε|_P: the atomic multipole strain response at frozen density. ---
    let mut charge_strain = vec![[[0.0f64; 3]; 3]; nat];
    for (component, ds) in overlap.iter().enumerate() {
        let dq_shell = shell_charge_geometry_response(potential, density, ds)?;
        let dq_atom = atom_sums(&dq_shell, &potential.shell_atoms, nat);
        for (atom, value) in dq_atom.iter().enumerate() {
            charge_strain[atom][component / 3][component % 3] = *value;
        }
    }
    let dy = crate::integrals::aes_atomic_multipole_strain_derivatives(
        molecule,
        &potential.shells,
        density,
        multipoles,
        &aes_parameters.dipole_scales,
        &charge_strain,
        &foundations.dcn_qvszp,
        &foundations.dq_eeq,
    )?;

    // --- The frozen potentials the SCF's own AES construction uses. ---
    // `charge_stage` adds `V_base.charge_potential` (the `false` flavour) to
    // the shell potential and maps `V_fock` (the `true` flavour, or `V_base`
    // under AES_FOCK_FULL) through the moment blocks. The two flavours differ
    // ONLY under DIAG_AES_FOCK_2ND_ONLY, but both are carried here so the
    // derivative is of the operator the SCF actually built.
    let fock_full = crate::diagnostics::env_flag("AES_FOCK_FULL");
    let base_potential = crate::formula::aes_atomic_multipole_energy_potential_periodic(
        &positions, multipoles, cell, false,
    )?;
    let fock_potential = if fock_full {
        base_potential.clone()
    } else {
        crate::formula::aes_atomic_multipole_energy_potential_periodic(
            &positions, multipoles, cell, true,
        )?
    };

    // --- ∂V/∂ε|_P and the two terms. ---
    let map_strain = crate::integrals::aes_fock_from_potential_strain_derivative(
        &view,
        molecule,
        &potential.shells,
        &fock_potential,
        &foundations.dcn_qvszp,
        &foundations.dq_eeq,
    )?;
    let built_cache;
    let cache = match potential.aes_moment_block_cache.as_ref() {
        Some(cache) => cache,
        None => {
            built_cache =
                crate::integrals::build_aes_moment_block_cache(&potential.shells, Some(cell))?;
            &built_cache
        }
    };
    let v_shell: Vec<f64> = potential
        .shell_atoms
        .iter()
        .map(|&atom| base_potential.charge_potential[atom])
        .collect();
    let seed = CartesianOverlapSeed::build(parameters, molecule, options)?;
    let value_scale = base_potential
        .charge_potential
        .iter()
        .fold(base_potential.energy.abs(), |acc, v| acc.max(v.abs()))
        .max(1.0e-12);
    let mut fock = Vec::with_capacity(9);
    let mut dv_shell = Vec::with_capacity(9);
    for (component, map_deriv) in map_strain.into_iter().enumerate() {
        // (∂T/∂ε)·y: the interaction kernel at FIXED multipoles with the
        // S_mu(CN^H0) chain, through the periodic Jet seed Jet exit.
        let dirs = JetDirections::new(vec![Direction::Strain(unit_strain(component))], 1)?;
        let geometry = seed.seed::<1, 1, 2>(&dirs)?;
        let base_jet = aes_interaction::<1, 1, 2>(
            &geometry,
            multipoles,
            Some(&aes_parameters.dipole_scales),
            false,
            ReciprocalPhase::StrainInvariant,
        )?;
        if component == 0 {
            // The Jet's VALUE must be the production potential: a seed built on
            // other shells or another CN would differentiate a different kernel.
            let mut worst = (base_jet.energy.value() - base_potential.energy).abs();
            for atom in 0..nat {
                worst = worst.max(
                    (base_jet.charge_potential[atom].value()
                        - base_potential.charge_potential[atom])
                        .abs(),
                );
                for axis in 0..3 {
                    worst = worst.max(
                        (base_jet.dipole_potential[atom][axis].value()
                            - base_potential.dipole_potential[atom][axis])
                            .abs(),
                    );
                    for other in 0..3 {
                        worst = worst.max(
                            (base_jet.quadrupole_potential[atom][axis][other].value()
                                - base_potential.quadrupole_potential[atom][axis][other])
                                .abs(),
                        );
                    }
                }
            }
            // `atol + rtol * scale`, NOT `rtol * scale` alone.
            //
            // `value_scale` carries a `.max(1e-12)` floor so a vacuous scale
            // cannot make this gate trivially pass. But multiplying that FLOOR
            // by the relative tolerance turns it into an absolute threshold of
            // `1e-10 * 1e-12 = 1e-22`, which is eleven decades below f64
            // round-off — so on a fixture where the AES potential is
            // SYMMETRY-ZERO (ideal rocksalt: every atom on an inversion
            // centre) the guard refused its own agreement, measuring
            // `2.629e-18` against a threshold of `1e-22`. A floor on the SCALE
            // is not a floor on the TOLERANCE.
            //
            // The absolute term is sized from what these accumulations can
            // round to: the AES image sums carry intermediates of order 1e-3
            // to 1, so `eps_mach * O(1) ~ 2.2e-16`, and `1e-15` sits about
            // 380x above the measured symmetry-zero residual while staying far
            // below any real kernel mismatch — which would be at least
            // `1e-10 * scale` on a non-degenerate fixture and orders larger if
            // the two kernels genuinely differed. For every fixture with a
            // resolvable potential the relative term still dominates and this
            // gate is unchanged.
            if !(worst <= 1.0e-15 + 1.0e-10 * value_scale) {
                return Err(GxtbError::InvalidInput(format!(
                    "F^(ε): the Jet AES interaction does not reproduce the production periodic \
                     AES potential (max |Δ| = {worst:.3e} against scale {value_scale:.3e}), so \
                     its strain derivative would be of a different kernel"
                )));
            }
        }
        let mut base_strain = aes_jet_potential_derivative(&base_jet)?;
        aes_add_potential(
            &mut base_strain,
            &crate::formula::aes_atomic_multipole_energy_potential_periodic(
                &positions,
                &dy[component],
                cell,
                false,
            )?,
        );
        let fock_strain = if fock_full {
            base_strain.clone()
        } else {
            let jet = aes_interaction::<1, 1, 2>(
                &geometry,
                multipoles,
                Some(&aes_parameters.dipole_scales),
                true,
                ReciprocalPhase::StrainInvariant,
            )?;
            let mut strain = aes_jet_potential_derivative(&jet)?;
            aes_add_potential(
                &mut strain,
                &crate::formula::aes_atomic_multipole_energy_potential_periodic(
                    &positions,
                    &dy[component],
                    cell,
                    true,
                )?,
            );
            strain
        };
        let mut term = map_deriv;
        term.add_assign(&crate::integrals::aes_multipole_fock_from_potential(
            &view,
            &potential.shells,
            cache,
            &fock_strain,
        )?)?;
        fock.push(term);
        dv_shell.push(
            potential
                .shell_atoms
                .iter()
                .map(|&atom| base_strain.charge_potential[atom])
                .collect(),
        );
    }
    Ok(AesStrainSector {
        fock,
        v_shell,
        dv_shell,
    })
}

/// A typed sector refusal of the strain Fock derivative. Named so the
/// `not_implemented(` construction shape of the `error.rs` stage audit sees
/// its stage literal (the LAST quoted argument of every call).
fn sector_not_implemented(sector: &str, why: &str, stage: &str) -> GxtbError {
    GxtbError::NotImplemented {
        feature: format!(
            "the strain Fock derivative F^(ε) of the {sector} sector: {why}. A partial F^(ε) \
             would produce a plausible, wrong U^ε and elastic tensor that every symmetry gate \
             passes, so the builder refuses instead of dropping the sector — disable it \
             (GeneratedScfOptions) to build F^(ε) for the remaining physics"
        ),
        stage: stage.to_string(),
    }
}

/// The matrix-level `F^{(ε)} = ∂F/∂ε|_P` on a converged periodic state
/// (the periodic Jet seed) — see the module docs for the sector ledger.
///
/// `generated` must be the converged state (derivative buffers on) and
/// `density` its converged density. Every uncovered ACTIVE sector is a typed
/// refusal naming its stage; the AO matrices are symmetrized exactly like the
/// production `F_R` columns.
///
/// # Errors
/// A molecule without a cell; the iterated-basis configuration; an open-shell
/// state; an active external-field, solvation or non-unified-exchange sector
/// (none of them default physics); a Jet H0 fold that does not reproduce the
/// state's `H0_Γ`.
pub(crate) fn strain_fock_derivatives_for_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
) -> Result<StrainFockDerivatives> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the strain Fock derivative requires a periodic input (a cell): F^(ε) is the \
             derivative under an affine cell deformation, and a molecule has no cell to strain"
                .to_string(),
        )
    })?;
    require_cold_basis(options, "the analytic F^(ε)")?;
    let potential = &generated.scc_potential;
    let state = &generated.electronic_state;

    // --- Sector refusals (typed, named; never a dropped sector). ---
    if state.alpha_density.is_some() {
        return Err(sector_not_implemented(
            "open-shell spin",
            "the unrestricted strain response (per-spin F^(ε) with the W_spin magnetization \
             channel) is not wired",
            "periodic open-shell response (design §9.1)",
        ));
    }
    if potential.electric_field.is_some() {
        return Err(sector_not_implemented(
            "external field",
            "the uniform field under PBC is a d/dk perturbation whose strain response is not \
             defined through the molecular −F·R_A channel",
            "the periodic electric-field response (design §6)",
        ));
    }
    if options.solvation.is_some() {
        return Err(sector_not_implemented(
            "ALPB solvation",
            "the solvation operator's strain response (Born radii, SASA, shape descriptor) is \
             not derived",
            "the generic solvation value paths (design §1.3)",
        ));
    }
    if potential.mfx_gamma.is_some()
        && (potential.ofx_lambda.is_none()
            || potential.ofx_kq.is_none()
            || potential.mfx_bocorr.is_none())
    {
        return Err(sector_not_implemented(
            "non-unified exchange (standalone MFX or MFX+BOCORR without OFX)",
            "the production F_R assembly differentiates the UNIFIED kfock pipeline only \
             (hessian::fock_geometry::unified_exchange_geometry_terms)",
            "strain response (design §7): non-unified exchange F^(ε)",
        ));
    }

    // The assembly below reads the elements' own parameters. Shifted ones, and
    // the way they follow the structure, are in the frozen kernel's seed.
    if options.nn_shifts.is_some() {
        let tensor = crate::nn::path::strain_fock_columns(
            calculator, molecule, options, generated, density,
        )?;
        return Ok(StrainFockDerivatives {
            nao: density.nrows(),
            tensor,
            sectors: vec!["frozen kernel Jet along the NN path"],
            provenance: Provenance::Analytic,
        });
    }
    let shells = &potential.shells;
    let nat = molecule.len();
    let parameters = &calculator.parameters;
    let view = parameters.gxtb();
    let foundations = strain_foundations(calculator, molecule, cell)?;

    // --- The strain carriers. ---
    let overlap = overlap_strain_tensor(molecule, cell, shells, options, &foundations)?;
    let h0_state = state
        .h0_hamiltonian
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("F^(ε) needs the state's H0".to_string()))?;
    let h0 = h0_strain_derivatives(calculator, molecule, options, h0_state)?;
    let charge_kernels_active = potential.gamma2.is_some() || potential.tau3.is_some();
    let (gamma2, tau3) = if charge_kernels_active {
        let (hardness, d_eta_dcn, gexp) = charge_second_order_hardness_inputs(
            &view,
            shells,
            &foundations.cn.values,
            options.include_second_order_hubbard_cn_scaling,
        )?;
        let sr_cutoff = gxtb_periodic_gamma_sr_cutoff();
        let gamma_images =
            lattice_translations_within(cell, sr_cutoff, pair_margin(cell, molecule.atoms()))?;
        let gamma2 = if potential.gamma2.is_some() {
            let shell_centers: Vec<[f64; 3]> = shells.iter().map(|s| s.center).collect();
            let shell_active: Vec<bool> = shells.iter().map(charge_shell_active).collect();
            Some(periodic_second_order_gamma2_strain_derivatives(
                molecule,
                cell,
                &shell_centers,
                &potential.shell_atoms,
                &shell_active,
                &hardness,
                &d_eta_dcn,
                &foundations.dcn_gxtb,
                gexp,
                sr_cutoff,
                &gamma_images,
            )?)
        } else {
            None
        };
        let tau3 = if potential.tau3.is_some() {
            Some(periodic_tau3_strain_derivatives(
                shells,
                &hardness,
                &d_eta_dcn,
                &foundations.dcn_gxtb,
                sr_cutoff,
                &gamma_images,
            )?)
        } else {
            None
        };
        (gamma2, tau3)
    } else {
        (None, None)
    };
    let mu = if potential.first_order_mu.is_some() {
        Some(first_order_mu_strain_derivatives(
            &view,
            shells,
            &foundations.cn.values,
            options.include_first_order_ipea_legacy_cn_scaling,
            &foundations.dcn_gxtb,
        )?)
    } else {
        None
    };
    let acp = if potential.acp_projector_overlap.is_some() {
        let strain = periodic_acp_projector_overlap_strain_derivatives(
            &view,
            molecule,
            shells,
            options,
            &foundations.dcn_qvszp,
            &foundations.dq_eeq,
        )?;
        if strain.is_none() {
            return Err(GxtbError::InvalidInput(
                "F^(ε): the state carries an ACP projector overlap but the periodic ACP strain \
                 builder returned nothing"
                    .to_string(),
            ));
        }
        strain
    } else {
        None
    };
    let (mfx_gamma, mfx_bocorr) = if potential.mfx_gamma.is_some() {
        let ao_shell = build_ao_shell_map(shells);
        (
            Some(periodic_mfx_gamma_strain_derivatives(
                &view, molecule, shells, &ao_shell,
            )?),
            Some(periodic_bocorr_kernel_strain_derivatives(
                &view, molecule, shells, &ao_shell,
            )?),
        )
    } else {
        (None, None)
    };
    let carriers = StrainCarriers {
        overlap,
        h0,
        gamma2,
        tau3,
        mu,
        acp,
        mfx_gamma,
        mfx_bocorr,
    };
    let strain_state = carriers.state(state);
    // The AES sector is not a per-pair matrix carrier but an atom-multipole
    // object, so it is built whole (both terms, all nine components) before
    // the loop — see [`aes_strain_sector`].
    let aes = match state.aes_atomic_multipoles.as_ref() {
        Some(multipoles) => Some(aes_strain_sector(
            calculator,
            molecule,
            cell,
            options,
            potential,
            multipoles,
            density,
            &foundations,
            &carriers.overlap,
        )?),
        None => None,
    };

    // --- The assembly: the production per-term assemblers on the strain carriers. ---
    let nao = potential.overlap.nrows();
    // The H0-anisotropy operator is density-INDEPENDENT (a geometry-only
    // core-Hamiltonian dipole–field term with no Mulliken-charge channel), so
    // its whole contribution to ∂F/∂ε|_P is its own strain matrix — no
    // potential, no `dq` chain. It is not a per-pair carrier of the H0 fold
    // either (its own image cutoff and onsite/offsite routing), so like the
    // AES sector it is built whole before the loop.
    let h0_anisotropy = match state.h0_anisotropy.as_ref() {
        Some(_) => Some(crate::integrals::periodic_h0_anisotropy_strain_derivatives(
            &view,
            molecule,
            shells,
            nao,
            &foundations.dcn_qvszp,
            &foundations.dq_eeq,
        )?),
        None => None,
    };
    let population_sign_common = potential.use_population_sign_for_charge_potential_ao_mapping;
    let q = potential.charge_shell_charges_for_density(density)?;
    let mut sectors: Vec<&'static str> = Vec::new();
    let mut tensor = Vec::with_capacity(9);
    for component in 0..9 {
        let ds = &carriers.overlap[component];
        let mut total = Matrix::zeros(nao, nao);
        let mut push =
            |sectors: &mut Vec<&'static str>, name: &'static str, term: Matrix| -> Result<()> {
                if component == 0 {
                    sectors.push(name);
                }
                total.add_assign(&term)
            };
        push(
            &mut sectors,
            "h0",
            h0_geometry_derivative(&strain_state, component)?,
        )?;
        if let Some(anisotropy) = h0_anisotropy.as_ref() {
            push(&mut sectors, "h0_anisotropy", anisotropy[component].clone())?;
        }

        let dq = shell_charge_geometry_response(potential, density, ds)?;
        let ctx = ChargeContext {
            q_atom: atom_sums(&q, &potential.shell_atoms, nat),
            dq_atom: atom_sums(&dq, &potential.shell_atoms, nat),
            q: q.clone(),
            dq,
            nat,
            potential,
            state: &strain_state,
        };
        let charge_term = |v: Vec<f64>, dv: Vec<f64>, population_sign: bool| -> Result<Matrix> {
            charge_term_fock_derivative(potential, &v, &dv, ds, population_sign)
        };
        if let Some((v, dv)) = first_onsite_potentials(&ctx, component)? {
            push(
                &mut sectors,
                "charge.first_onsite",
                charge_term(
                    v,
                    dv,
                    potential.use_population_sign_for_first_order_onsite_potential_ao_mapping,
                )?,
            )?;
        }
        if let Some((v, dv)) = first_offsite_potentials(&ctx, component)? {
            push(
                &mut sectors,
                "charge.first_offsite",
                charge_term(v, dv, population_sign_common)?,
            )?;
        }
        if let Some((v, dv)) = second_order_potentials(&ctx, component)? {
            push(
                &mut sectors,
                "charge.second",
                charge_term(
                    v,
                    dv,
                    potential.use_population_sign_for_second_order_charge_potential_ao_mapping,
                )?,
            )?;
        }
        if let Some((v, dv)) = third_onsite_potentials(&ctx) {
            push(
                &mut sectors,
                "charge.third_onsite",
                charge_term(v, dv, population_sign_common)?,
            )?;
        }
        if let Some((v, dv)) = third_twobody_potentials(&ctx, component)? {
            push(
                &mut sectors,
                "charge.third_twobody",
                charge_term(v, dv, population_sign_common)?,
            )?;
        }
        if let Some((v, dv)) = fourth_order_potentials(&ctx)? {
            push(
                &mut sectors,
                "charge.fourth",
                charge_term(v, dv, population_sign_common)?,
            )?;
        }
        if let Some((v, dv)) =
            repulsion_strain_potentials(&ctx, molecule, cell, options, component, &foundations)?
        {
            push(
                &mut sectors,
                "charge.repulsion",
                charge_term(v, dv, population_sign_common)?,
            )?;
        }
        if let Some((v, dv)) = d4_strain_potentials(&ctx, calculator, molecule, cell, component)? {
            push(
                &mut sectors,
                "charge.d4",
                charge_term(v, dv, population_sign_common)?,
            )?;
        }
        if let Some(acp) = acp_geometry_derivative(potential, &strain_state, component)? {
            push(&mut sectors, "acp", acp)?;
        }
        if let Some(exchange) = unified_exchange_geometry_terms(
            potential,
            &strain_state,
            density,
            ds,
            &ctx.q,
            &ctx.dq,
            component,
        )? {
            push(&mut sectors, "exchange.direct", exchange.direct)?;
            push(&mut sectors, "exchange.vsh", exchange.vsh)?;
        }
        if let Some(aes) = aes.as_ref() {
            push(&mut sectors, "aes_mult", aes.fock[component].clone())?;
            push(
                &mut sectors,
                "charge.aes",
                charge_term(
                    aes.v_shell.clone(),
                    aes.dv_shell[component].clone(),
                    population_sign_common,
                )?,
            )?;
        }
        total.symmetrize();
        tensor.push(total);
    }
    Ok(StrainFockDerivatives {
        tensor,
        nao,
        sectors,
        provenance: Provenance::Analytic,
    })
}

/// The nine `∂S_Γ/∂ε_αβ` over the shells of a converged state — the
/// [`strain_overlap_derivatives`] object on the SCC's own shells, the pair
/// `strain_fock_derivatives_for_state` belongs with.
///
/// # Errors
/// A molecule without a cell; the iterated-basis configuration.
pub(crate) fn strain_overlap_derivatives_for_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
) -> Result<StrainOverlapDerivatives> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the strain overlap derivative requires a periodic input (a cell)".to_string(),
        )
    })?;
    require_cold_basis(options, "the analytic S^(ε)")?;
    if options.nn_shifts.is_some() {
        let tensor = crate::nn::path::strain_overlap_columns(calculator, molecule, options)?;
        return Ok(StrainOverlapDerivatives {
            nao: tensor.first().map_or(0, Matrix::nrows),
            tensor,
            provenance: Provenance::Analytic,
        });
    }
    let foundations = strain_foundations(calculator, molecule, cell)?;
    let tensor = overlap_strain_tensor(
        molecule,
        cell,
        &generated.scc_potential.shells,
        options,
        &foundations,
    )?;
    Ok(StrainOverlapDerivatives {
        nao: tensor.first().map(|m| m.nrows()).unwrap_or(0),
        tensor,
        provenance: Provenance::Analytic,
    })
}

/// The matrix-level `F^{(ε)} = ∂F/∂ε|_P` (the periodic Jet seed): converges the
/// cell once (derivative buffers on) and calls
/// `strain_fock_derivatives_for_state` — module docs for the sector ledger
/// and the typed refusals. ANALYTIC under default physics since the periodic Jet seed; the
/// remaining refusals are all non-default configurations.
pub fn strain_fock_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<StrainFockDerivatives> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "the strain Fock derivative requires a periodic input (a cell): F^(ε) is the \
             derivative under an affine cell deformation, and a molecule has no cell to strain"
                .to_string(),
        ));
    }
    let mut scf_options = crate::nn::path::fitted(options, molecule)?;
    scf_options.include_derivative_buffers = true;
    let generated = calculator.generate_scf_state(molecule, scf_options.clone())?;
    let density =
        generated.electronic_state.density.clone().ok_or_else(|| {
            GxtbError::InvalidInput("F^(ε) needs a converged density".to_string())
        })?;
    strain_fock_derivatives_for_state(calculator, molecule, &scf_options, &generated, &density)
}

// ---------------------------------------------------------------------------
// The strain CPHF: U^ε, P^(ε), W^(ε)
// ---------------------------------------------------------------------------

/// The six Voigt strain responses of the converged Γ state (the periodic Jet seed C,
/// first half): `P^{(ε)} = dP(U^ε) + P^{S,ε}` and the first-order
/// energy-weighted density `W^{(ε)}`, from the unified solver with the
/// convergence report.
#[derive(Clone, Debug)]
pub struct StrainDensityResponse {
    /// The Voigt amplitude convention of the six components (`CONV-VOIGT`).
    pub basis: StrainBasis,
    /// `dP/dv_I` (AO), `I = 0..6` in the crate's Voigt order.
    pub density: Vec<Matrix>,
    /// `dW/dv_I` (AO), the first-order energy-weighted density (theory §4).
    pub energy_weighted: Vec<Matrix>,
    /// The nine-component `F^{(ε)}` the right-hand sides were built from.
    pub fock: StrainFockDerivatives,
    /// The nine-component `S^{(ε)}`.
    pub overlap: StrainOverlapDerivatives,
    /// The solver report of the six solves (design §2.2): `converged` is the
    /// conjunction, `warnings` the `WARNING [cpscf]` lines, kept (not
    /// forwarded to the sink).
    pub report: ResponseReport,
    /// [`Provenance::Analytic`] when every solve converged, else
    /// [`Provenance::Unconverged`].
    pub provenance: Provenance,
}

impl StrainDensityResponse {
    /// Every solve converged.
    pub fn converged(&self) -> bool {
        self.report.converged
    }

    /// The `WARNING [cpscf]` lines of the solves.
    pub fn warnings(&self) -> &[String] {
        &self.report.warnings
    }
}

/// Solve the six strain CPHF systems on a converged closed-shell periodic
/// state and return `P^{(ε)}`, `W^{(ε)}` (the periodic Jet seed C, the `U^ε` solves).
///
/// The right-hand side is the geometry one with the strain carriers
/// (`cphf_geometry_rhs` is generic in `(F^{(a)}, S^{(a)})`), the kernel the
/// production analytic CPSCF kernel, the loop the unified solver of
/// `response::solver` (design §2.2). An unconverged-but-finite solve is RETURNED
/// with its warning; the caller reads `report.converged`.
///
/// # Errors
/// Everything `strain_fock_derivatives_for_state` refuses; an open-shell
/// state; a solver divergence.
pub fn strain_density_response(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    basis: StrainBasis,
    solver_config: &ResponseSolverConfig,
) -> Result<StrainDensityResponse> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "the strain density response requires a periodic input (a cell)".to_string(),
        ));
    }
    let mut scf_options = crate::nn::path::fitted(options, molecule)?;
    scf_options.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, scf_options.clone())?;
    strain_density_response_for_state(
        calculator,
        molecule,
        &scf_options,
        &mut generated,
        basis,
        solver_config,
    )
}

/// [`strain_density_response`] on a state the caller already converged
/// (derivative buffers ON): the `2n+1` strain assemblies of
/// [`super::strain_frozen`] share one SCF between the frozen functional, the
/// Cartesian `F^{(R)}` columns and these six solves.
///
/// # Errors
/// As [`strain_density_response`]; a state generated without derivative
/// buffers.
pub(crate) fn strain_density_response_for_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    basis: StrainBasis,
    solver_config: &ResponseSolverConfig,
) -> Result<StrainDensityResponse> {
    // design §2.2 / §15. The propagator built below is the aufbau one, so a
    // smeared reference would give the strain response of a different
    // occupation structure. Guarded here rather than left to the caller
    // because the strain CPHF is reached from several entry points.
    crate::calculator::require_converged_probe(generated, "strain response reference")?;
    refuse_smeared_reference(&generated.electronic_state, "the strain density response")?;
    let scf_options = scf_options.clone();
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!("the strain density response requires {what}"))
    };
    let density = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| missing("the converged density"))?;
    let fock =
        strain_fock_derivatives_for_state(calculator, molecule, &scf_options, generated, &density)?;
    let overlap =
        strain_overlap_derivatives_for_state(calculator, molecule, &scf_options, generated)?;

    let converged_fock = generated
        .electronic_state
        .fock
        .clone()
        .ok_or_else(|| missing("the converged Fock"))?;
    let converged_overlap = generated
        .electronic_state
        .overlap
        .clone()
        .ok_or_else(|| missing("the overlap"))?;
    let mut trace = 0.0;
    for i in 0..density.nrows() {
        for j in 0..density.ncols() {
            trace += density[(i, j)] * converged_overlap[(j, i)];
        }
    }
    let electrons = trace.round() as usize;
    let propagator = OccVirtResponsePropagator::from_converged_restricted(
        &converged_fock,
        &converged_overlap,
        electrons,
    )?;
    let system = ResponseSystem::molecular_restricted(&propagator)?;

    let (legs, report) = strain_legs_on_propagator(
        generated,
        &scf_options,
        &propagator,
        &system,
        &fock,
        &overlap,
        basis,
        solver_config,
    )?;
    let responses: Vec<Matrix> = legs.iter().map(|leg| leg.density.clone()).collect();
    let weighted: Vec<Matrix> = legs
        .iter()
        .map(|leg| first_order_energy_weighted_density(&propagator, leg))
        .collect::<Result<_>>()?;
    let provenance = report.provenance();
    Ok(StrainDensityResponse {
        basis,
        density: responses,
        energy_weighted: weighted,
        fock,
        overlap,
        report,
        provenance,
    })
}

/// The six Voigt strain `FirstOrderLeg`s on a propagator the CALLER owns —
/// the `U^ε` solves of [`strain_density_response_for_state`] lifted out so the
/// `2n+1` mixed engines (`response::cubic_force`'s strain slots) can assemble
/// strain legs beside nuclear ones on ONE propagator.
///
/// The loop is the strain route's own, unchanged: the same right-hand side,
/// the same solver, the same parallel-transported `oo` block, the same
/// `FirstOrderLeg::new`. `strain_density_response_for_state` reads its
/// `density` and `energy_weighted` off the legs this returns, so there is one
/// implementation of the strain response and not two.
///
/// # Errors
/// A solver failure; any shape mismatch `FirstOrderLeg::new` refuses.
#[allow(clippy::too_many_arguments)]
pub(crate) fn strain_legs_on_propagator(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    system: &ResponseSystem<f64>,
    fock: &StrainFockDerivatives,
    overlap: &StrainOverlapDerivatives,
    basis: StrainBasis,
    solver_config: &ResponseSolverConfig,
) -> Result<(Vec<FirstOrderLeg>, ResponseReport)> {
    let norb = propagator.num_orbitals();
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let state = &generated.electronic_state;
    let mut kernel = |dp: &Matrix| {
        cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, scf_options, dp)
    };

    let mut report = ResponseReport::new();
    let mut legs = Vec::with_capacity(6);
    for voigt in 0..6 {
        let f_component = fock.voigt(basis, voigt)?;
        let s_component = overlap.voigt(basis, voigt)?;
        let rhs =
            cphf_geometry_rhs(propagator, &mut kernel, &f_component, &s_component)?.scaled(-1.0);
        let (i, j) = VOIGT_PAIRS[voigt];
        let label = format!("{}", PerturbationId::Strain { a: i, b: j });
        let solution = {
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                Ok(Density::restricted(kernel(dp.single()?)?))
            };
            solver::solve(
                system,
                &mut solver_kernel,
                &Amplitude::from_ov_matrices(system, &[&rhs])?,
                &label,
                solver_config,
            )?
        };
        report.absorb(&solution);
        let u = solution.amplitudes.to_ov_matrices(system)?.remove(0);
        let mut response = propagator.amplitudes_to_ao_density(&u)?;
        response.add_assign(&propagator.metric_density_response(&s_component)?)?;

        // W^(ε) through the first-order leg (theory §3.2/§4): the full
        // first-order Fock 𝔉 = Cᵀ(F^(ε) + K[P^(ε)])C, the completed rotation
        // (oo = −½ 𝔰_oo, vo = U), the metric 𝔰 = Cᵀ S^(ε) C.
        let mut fock_ao = f_component.clone();
        fock_ao.add_assign(&kernel(&response)?)?;
        let fock_mo = propagator.fock_to_mo(&fock_ao)?;
        let overlap_mo = propagator.fock_to_mo(&s_component)?;
        let mut metric_oo = Matrix::zeros(occupied.len(), occupied.len());
        for (r, &oi) in occupied.iter().enumerate() {
            for (c, &oj) in occupied.iter().enumerate() {
                metric_oo[(r, c)] = overlap_mo[(oi, oj)];
            }
        }
        let rotation_oo = ParallelTransport::first_order::<f64>(&metric_oo);
        let mut rotation = Matrix::zeros(norb, norb);
        for (r, &oi) in occupied.iter().enumerate() {
            for (c, &oj) in occupied.iter().enumerate() {
                rotation[(oi, oj)] = rotation_oo[(r, c)];
            }
        }
        for &v in &virtuals {
            for &o in &occupied {
                rotation[(v, o)] = u[(v, o)];
            }
        }
        let leg = FirstOrderLeg::new(
            propagator,
            PerturbationId::Strain { a: i, b: j },
            rotation,
            fock_mo,
            overlap_mo,
            response,
        )?;
        legs.push(leg);
    }
    Ok((legs, report))
}

/// The six Voigt strain first-order legs of a converged closed-shell cell on
/// a propagator the caller already built — the strain counterpart of
/// `assembly_2np1::nuclear_first_order_legs`, and the one seam the `2n+1`
/// mixed engines need to treat a STRAIN slot exactly like a nuclear one.
///
/// It gathers `F^{(ε)}` and `S^{(ε)}` on the state (the same builders the
/// production `--elastic` route uses) and hands them to
/// [`strain_legs_on_propagator`]; the legs it returns are bit-identical to the
/// ones `strain_density_response_for_state` builds, because they are the same
/// call.
///
/// # Errors
/// A molecule (no cell); a smeared reference; everything
/// `strain_fock_derivatives_for_state` refuses (the strain response configuration
/// screen); a solver failure.
pub(crate) fn strain_first_order_legs(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    propagator: &OccVirtResponsePropagator,
    system: &ResponseSystem<f64>,
    basis: StrainBasis,
    solver_config: &ResponseSolverConfig,
) -> Result<(Vec<FirstOrderLeg>, ResponseReport)> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "the strain first-order legs require a periodic input (a cell)".to_string(),
        ));
    }
    refuse_smeared_reference(&generated.electronic_state, "the strain first-order legs")?;
    let density = generated.electronic_state.density.clone().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the strain first-order legs require the converged density".to_string(),
        )
    })?;
    let fock =
        strain_fock_derivatives_for_state(calculator, molecule, scf_options, generated, &density)?;
    let overlap =
        strain_overlap_derivatives_for_state(calculator, molecule, scf_options, generated)?;
    strain_legs_on_propagator(
        generated,
        scf_options,
        propagator,
        system,
        &fock,
        &overlap,
        basis,
        solver_config,
    )
}

// ---------------------------------------------------------------------------
// The remaining typed ledger: the frozen second strain derivatives
// ---------------------------------------------------------------------------

/// One ENERGY SECTOR of the frozen second strain derivative, with whether the
/// configuration turns it on and whether its `∂²/∂ε∂ε` geometry input exists
/// as a CALLABLE OBJECT today.
///
/// `covered` is deliberately a statement about an object that can be called,
/// not about derivability: every sector here is derivable in principle, and a
/// ledger that said so would say nothing. It is `true` exactly when the second
/// strain derivative of the sector's geometry input can be evaluated by an
/// existing routine (the Jet builder's order-2 periodic fold, for the matrix
/// kinds it covers), and `false` when the routine still has to be written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrozenStrainSector {
    /// The sector name, in the SAME vocabulary as
    /// [`StrainFockDerivatives::sectors`]. `overlap.pulay` is the one extra
    /// name: the metric leg has no Fock row of its own — it enters the energy
    /// as `−Tr[W ∂²S]` and the frozen Mulliken chain as
    /// `∂²q_sh = −Tr_sh(P ∂²S)`.
    pub name: &'static str,
    /// Whether the [`GeneratedScfOptions`] this ledger was built from turns
    /// the sector on. `charge.repulsion` and `overlap.pulay` are
    /// unconditional (there is no flag that removes them from the energy).
    pub active: bool,
    /// Whether the sector's second strain derivative exists today.
    pub covered: bool,
    /// Where the second derivative comes from when `covered`, or what has to
    /// be written when it does not.
    pub note: &'static str,
}

/// The per-sector ledger of `E^{(εε)}_frozen` (and of its mixed sibling
/// `E^{(Rε)}_frozen`, which is blocked by the SAME sectors) for one
/// configuration.
///
/// This exists because a HAND-WRITTEN ledger of this track has already gone
/// stale once in a way that cost real work: the AES sector was reported as the
/// blocker of `F^{(ε)}` under default physics long after the periodic Jet seed covered
/// it, while the refusal that actually fired named the H0-anisotropy operator.
/// Two refusals carried the same stage head, and prose kept the mix-up alive.
/// So the sector list of [`strain_frozen_second_derivative`] is DERIVED from
/// the live options, and `tests/internal_strain.rs` cross-checks it against
/// the sector list `strain_fock_derivatives` actually assembled on the same
/// configuration — a sector that appears in one and not the other is a test
/// failure, not a paragraph nobody re-read.
///
/// Since strain response closed the frozen blocks EVERY entry is `covered`: the Jet
/// builder's periodic order-2 fold (`∂²S_Γ`, `∂²S̃_Γ`, `∂²H0_Γ`, `∂²S_proj`,
/// the AES interaction at fixed multipoles — exact since parameter-direction frozen-Fock derivatives in
/// `(ε, ε)` and mixed strain-displacement descriptor derivatives in `(R, ε)`) plus the per-sector energy assemblies
/// of [`super::strain_frozen`] over the same seed. The `note` names the body;
/// `strain_frozen::tests` gates every body's value against the production
/// energy term, its first derivative against the production stress, and its
/// second derivatives against finite differences of its own first derivative.
/// The `covered` flag stays a live statement (a configuration could still
/// leave a sector uncovered), and [`strain_frozen_second_derivative`] refuses
/// by name if it ever reads `false`.
pub fn frozen_strain_second_ledger(options: &GeneratedScfOptions) -> Vec<FrozenStrainSector> {
    let first_order = options.include_first_order_charge;
    let exchange = options.include_mfx;
    vec![
        FrozenStrainSector {
            name: "overlap.pulay",
            active: true,
            covered: true,
            note: "response::strain_response::strain_overlap_second_derivatives (the Jet \
                   MatrixKind::RawOverlap order-2 periodic fold); the frozen Mulliken chain \
                   ∂²q_sh = −Tr_sh(P ∂²S_Γ) is linear in it at fixed P",
        },
        FrozenStrainSector {
            name: "h0",
            active: true,
            covered: true,
            note: "∂²H0_Γ from the Jet MatrixKind::H0 periodic fold",
        },
        FrozenStrainSector {
            name: "acp",
            active: options.include_acp,
            covered: true,
            note: "∂²S_proj from the Jet MatrixKind::AcpProjectorOverlap periodic fold",
        },
        FrozenStrainSector {
            name: "charge.third_onsite",
            // `integrals::cycle_build` gates this on
            // `need_gamma3 && include_third_order_onsite_charge`, and
            // `need_gamma3` is implied by the second factor.
            active: options.include_third_order_onsite_charge,
            covered: true,
            note: "a per-shell constant in q: no geometry input of its own, so its frozen \
                   second derivative is the overlap.pulay charge chain",
        },
        FrozenStrainSector {
            name: "charge.fourth",
            active: options.include_fourth_order_charge,
            covered: true,
            note: "a per-shell constant in q: no geometry input of its own, so its frozen \
                   second derivative is the overlap.pulay charge chain",
        },
        FrozenStrainSector {
            name: "charge.first_onsite",
            active: first_order && options.include_first_order_onsite_charge,
            covered: true,
            note: "Σ_s μ_s(CN(t))·switch(Q_A(t))·q_s(t) over the seed: \
                   strain_frozen::charge_family_jet (μ(CN) = shell_ipea over the Jet CN)",
        },
        FrozenStrainSector {
            name: "charge.first_offsite",
            active: first_order && options.include_first_order_offsite_charge,
            covered: true,
            note: "−Σ_{i≠j atoms} q_i δref_j γ2_ji(t) over the seed's γ2 \
                   (strain_frozen::gamma2_jet)",
        },
        FrozenStrainSector {
            name: "charge.second",
            active: options.include_second_order_charge,
            covered: true,
            note: "½ qᵀγ2(t)q (+ the reference-offsite form): γ2 = Γ_Ewald(t) (the periodic and strain Jet seeds lift) + \
                   Σ_T [γ(r, η(CN(t))) − 1/r] + the onsite kernel — strain_frozen::gamma2_jet",
        },
        FrozenStrainSector {
            name: "charge.third_twobody",
            active: options.include_third_order_charge,
            covered: true,
            note: "⅓ Σ γ3 q² (τ3(t) q) with τ3 the image sum over the seeded η(CN) — \
                   strain_frozen::tau3_jet",
        },
        FrozenStrainSector {
            name: "charge.repulsion",
            active: true,
            covered: true,
            note: "½ z(Q(t))ᵀ M(r(t), α(CN(t))) z(Q(t)) over the seed — \
                   strain_frozen::repulsion_energy_jet",
        },
        FrozenStrainSector {
            name: "charge.d4",
            active: options.include_d4,
            covered: true,
            note: "the SCF pairwise image sum on the seeded D4 CN and Mulliken charges plus \
                   the neutral ATM triple sum — strain_frozen::d4_energy_jet",
        },
        FrozenStrainSector {
            name: "exchange.direct",
            active: exchange,
            covered: true,
            note: "½ Tr[P K_unified(S(t), γ̄_MFX(t), κ̄_BOCORR(t), λ(q(t)), ri)] — the staged \
                   pipeline over Jet matrices with the softmin kernels on the seeded lattice \
                   (strain_frozen::unified_exchange_energy_jet)",
        },
        FrozenStrainSector {
            name: "exchange.vsh",
            active: exchange,
            covered: true,
            note: "the λ(q) and ri(q) legs of the same unified energy through the seeded \
                   Mulliken charges (no separate energy: the VSH field is the Fock of that \
                   dependence)",
        },
        FrozenStrainSector {
            name: "aes_mult",
            active: options.include_aes,
            covered: true,
            note: "½ M(t)ᵀT(t)M(t): the periodic Jet seed kernel exit at the base moments, its \
                   potentials against δM(t) from the Jet moment blocks (the Γ-folded \
                   two-gauge fold over the seed), and the bilinear completion — \
                   strain_frozen::aes_energy_jet",
        },
        FrozenStrainSector {
            name: "charge.aes",
            active: options.include_aes,
            covered: true,
            note: "the monopole leg of the same bilinear AES energy through the seeded \
                   Mulliken charges (no separate energy)",
        },
        FrozenStrainSector {
            name: "h0_anisotropy",
            active: options.include_h0_anisotropy,
            covered: true,
            note: "Tr[P H_aniso(t)]: the periodic Γ fold over Jet moment blocks and Jet pair \
                   fields — strain_frozen::aniso_energy_jet",
        },
    ]
}

/// The ACTIVE sector names of `ledger` on one side of the coverage split,
/// comma-joined for a refusal message.
fn ledger_names(ledger: &[FrozenStrainSector], covered: bool) -> String {
    ledger
        .iter()
        .filter(|sector| sector.active && sector.covered == covered)
        .map(|sector| sector.name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// The typed refusal a configuration whose ledger leaves an ACTIVE sector
/// uncovered earns, or `None` when every active sector is covered.
///
/// Its own function rather than an inline `if`, because strain response closed the last
/// pending sector: no configuration the crate can build reaches this branch
/// any more (`strain_frozen::ledger_is_complete` is `true` for every
/// [`GeneratedScfOptions`], which
/// `the_frozen_sector_ledger_is_live_and_complete` gates sector by sector).
/// A message no test can reach is a message that goes out of date, so the wording is
/// gated here on a SYNTHETIC ledger instead, and the production entry points
/// call this one function.
fn frozen_ledger_refusal(ledger: &[FrozenStrainSector]) -> Option<GxtbError> {
    let pending = ledger_names(ledger, false);
    if pending.is_empty() {
        return None;
    }
    Some(GxtbError::NotImplemented {
        feature: format!(
            "the frozen strain second derivative E^(εε)_frozen of the sectors [{pending}] \
             (covered: [{}])",
            ledger_names(ledger, true)
        ),
        stage: "strain response (design §7)".to_string(),
    })
}

/// The frozen second strain derivative `E^{(εε)}_frozen` of the ENGINEERING
/// Voigt amplitudes (Eh) — ANALYTIC since strain response closed the per-sector frozen
/// blocks: the whole frozen functional is evaluated ONCE on an order-2
/// six-direction strain Jet ([`super::strain_frozen`], design §1.4(b) Route A),
/// so no sector needs a hand-written second derivative.
///
/// The history this closes: with `F^{(ε)}` and `U^ε` in hand (the periodic Jet seed /
/// its later steps) the `2n+1` form
/// `E^{(ab)} = E^{(ab)}_frozen + Tr[F^{(a)} P^{(b)}] − Tr[S^{(a)} W^{(b)}]`
/// still needed the second derivative of every ENERGY SECTOR at fixed `P`,
/// `W`. The DESCRIPTOR half landed first (parameter-direction frozen-Fock derivatives gave the pure-strain seed
/// `d²CN/dε²` and `d²q_EEQ/dε²`, mixed strain-displacement descriptor derivatives the mixed cross tables, so a
/// periodic seed of either kind has `driver_order = 2`); the ASSEMBLY half —
/// the periodic energy loop of every sector the Jet matrix builder does not
/// cover (`γ2` with its Ewald and `η(CN)` chains, `τ3`, `μ(CN)`, the onsite
/// orders, the repulsion `M(zeff, α(CN))`, the D4 SCF pairwise and ATM
/// pieces, the unified MFX + BOCORR + OFX kernel, the AES moment legs, the
/// H0-anisotropy operator) — is [`super::strain_frozen`]. The per-sector
/// coverage is still read from [`frozen_strain_second_ledger`], and this
/// entry refuses by name should a configuration ever leave a sector
/// uncovered.
///
/// One SCF (derivative buffers on) and one `Jet<6, 2, 28>` pass. The richer
/// object — per-sector blocks, the first derivative, the mixed block in any
/// [`StrainBasis`] — is
/// `super::strain_frozen::frozen_strain_second_derivative_for_state`
/// (crate-private).
///
/// # Errors
/// A molecule without a cell; everything the frozen functional refuses (the
/// iterated basis, an open-shell state, an external field, solvation, the
/// non-unified exchange, the diagnostic energy rescalings).
pub fn strain_frozen_second_derivative(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<[[f64; 6]; 6]> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "the frozen strain second derivative requires a periodic input (a cell)".to_string(),
        ));
    }
    if let Some(refusal) = frozen_ledger_refusal(&frozen_strain_second_ledger(options)) {
        return Err(refusal);
    }
    let mut scf_options = crate::nn::path::fitted(options, molecule)?;
    scf_options.include_derivative_buffers = true;
    let generated = calculator.generate_scf_state(molecule, scf_options.clone())?;
    let density = generated.electronic_state.density.clone().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the frozen strain second derivative needs the converged density".to_string(),
        )
    })?;
    let frozen = super::strain_frozen::frozen_strain_second_derivative_for_state(
        calculator,
        molecule,
        &scf_options,
        &generated,
        &density,
        StrainBasis::Engineering,
        false,
    )?;
    Ok(frozen.pure)
}

/// The ANALYTIC internal-strain tensor `Λ_{κβ,I} = ∂²E/∂v_I ∂R_κβ` of design §7
/// (strain response): `R` as the Hellmann–Feynman index over the six `U^ε` solves,
/// `Λ = E^{(Rε)}_frozen + Tr[F^{(R)} P^{(ε)}] − Tr[S^{(R)} W^{(ε)}]`, with
/// `E^{(Rε)}_frozen` the mixed block of [`super::strain_frozen`] (one
/// `Jet<2, 2, 6>` per `(dof, Voigt)` pair, the post-strain Cartesian frame of
/// the seed) and the frame the options name reached through
/// [`MixedDerivativeFrame::convert`](crate::response::strain_frame::MixedDerivativeFrame::convert)
/// with the reference forces (theory §9, `CONV-FRAME`).
///
/// The cross-gate providers stay
/// [`crate::elastic::internal_strain::internal_strain_from_stress`] (the
/// Maxwell two-route reference, `Provenance::FiniteDifference`) and
/// [`crate::elastic::internal_strain::force_strain_routes`]; design §15(a)
/// forbids deleting them. `tests/internal_strain.rs` measures this tensor
/// against the stress route to `≤ 1e-5` Eh/bohr on the distorted-NaCl fixture,
/// where the frame term is non-vacuous.
///
/// `F^{(R)}` is the production `hessian::fock_geometry` column set; under
/// PBC its `aes_mult` / `charge.aes` rows are analytic since the periodic AES F_R ledger item
/// closed, as in the periodic Hessian.
///
/// # Errors
/// A molecule without a cell; a bad Voigt basis; everything the frozen
/// functional and the strain solves refuse.
pub fn analytic_internal_strain(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    strain_options: &crate::elastic::internal_strain::InternalStrainOptions,
) -> Result<crate::elastic::internal_strain::InternalStrain> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "the analytic internal-strain tensor requires a periodic input (a cell): it is a \
             mixed strain/position derivative of the crystal energy, and a molecule has no \
             cell to strain"
                .to_string(),
        ));
    }
    // Validate the convention arguments so a caller learns about a bad Voigt
    // basis before any SCF.
    for voigt in 0..6 {
        strain_options.basis.shear_weight(voigt)?;
    }
    super::strain_frozen::analytic_internal_strain_report(
        calculator,
        molecule,
        options,
        strain_options,
        &ResponseSolverConfig::default(),
    )
}

/// The ANALYTIC clamped-ion elastic constants `C_IJ` of design §7 (strain response): the
/// `2n+1` second-order form
/// `V·C_IJ = E^{(εε)}_frozen + Tr[F^{(I)} P^{(J)}] − Tr[S^{(I)} W^{(J)}]`
/// over the six `U^ε` solves, assembled in the engineering Voigt basis and
/// returned NON-symmetrised (`C_IJ = C_JI` is the interchange gate, the design notes
/// §15(c)). The frozen block is [`super::strain_frozen`]'s pure-strain Jet;
/// the response pieces are [`strain_density_response`].
///
/// The cross-gate provider stays [`crate::elastic::elastic_constants`]
/// (central differences of the analytic stress); `tests/internal_strain.rs`
/// meets it component by component to `≤ 1e-5` Eh/bohr³ and asserts
/// `C_IJ = C_JI ≤ 1e-8`, the cubic equalities and the axis-permutation
/// covariance. The richer report (frozen / response blocks, the interchange
/// residual, the solver verdict) is
/// [`super::strain_frozen::analytic_clamped_ion_elastic_report`].
///
/// # Errors
/// A molecule without a cell; `relax_ions = true` (the relaxed-ion tensor is
/// [`super::strain_frozen::analytic_relaxed_ion_elastic_constants`]);
/// everything the frozen functional and the strain solves refuse.
///
/// # VALIDATED
///
/// The acceptance gate stood at `max |C_analytic − C_FD| = 8.729e-4` Eh/bohr³
/// against the design §7 bound of `1e-5`, and all of it was the REFERENCE's
/// frame (`elastic::elastic_constants` differences the RAW `σ = W/V(ε)`).
/// Against the frame-corrected reference — the same `G(ε) = V(ε)σ(ε)(1+ε)⁻¹`
/// transform `elastic::third_order` uses — the miss is `9.456e-8` on distorted
/// NaCl and `1.510e-7` on ideal NaCl, with no tolerance loosened; the
/// interchange asymmetry is `9.439e-15`. See
/// [`super::strain_frozen::analytic_clamped_ion_elastic_report`] and
/// `docs/development.md` (§strain response).
///
/// The wired production entry is [`crate::elastic::analytic_elastic_constants`]
/// (`--elastic`); this function is the closed-shell clamped-ion shortcut that
/// returns the bare tensor.
pub fn analytic_clamped_ion_elastic_constants(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    elastic: &crate::elastic::ElasticOptions,
) -> Result<crate::elastic::ElasticConstants> {
    if molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "analytic elastic constants require a periodic input (a cell): C_IJ is the \
             second strain derivative of the crystal energy, and a molecule has no cell to \
             strain"
                .to_string(),
        ));
    }
    if elastic.relax_ions {
        return Err(GxtbError::InvalidInput(
            "analytic_clamped_ion_elastic_constants builds the CLAMPED-ion tensor; the \
             relaxed-ion one is C − (1/V) ΛᵀΦ⁺Λ (elastic::internal_strain::\
             relaxed_ion_elastic_constants), never a relaxation inside the 2n+1 form"
                .to_string(),
        ));
    }
    let report = super::strain_frozen::analytic_clamped_ion_elastic_report(
        calculator,
        molecule,
        options,
        StrainBasis::Engineering,
        &ResponseSolverConfig::default(),
    )?;
    Ok(report.constants)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elastic::{strained_molecule, voigt_strain};
    use crate::hessian::cpscf::frozen_density_fock_at;
    use crate::jet::gates::{RATIO_MAX, RATIO_MIN};
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::response::strain_frame::MixedDerivativeFrame;

    /// A smooth toy energy of `n` atoms with NO symmetry and non-zero
    /// forces — the closed-form stand-in that lets theory §9 be checked as
    /// ALGEBRA, with no SCF and no physics in the way.
    fn toy_energy(positions: &[[f64; 3]]) -> f64 {
        let mut energy = 0.0;
        for (k, rk) in positions.iter().enumerate() {
            // A one-body term: this is what makes the reference NOT a
            // stationary point, so the frame correction is non-zero.
            energy += 0.31 * rk[0] * rk[0] + 0.17 * rk[1] * rk[2] + 0.09 * rk[2];
            for rl in positions.iter().skip(k + 1) {
                let d = [rk[0] - rl[0], rk[1] - rl[1], rk[2] - rl[2]];
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                energy += (-0.5 * r2.sqrt()).exp() + 0.11 * r2;
            }
        }
        energy
    }

    fn toy_positions() -> Vec<[f64; 3]> {
        vec![
            [0.31, -0.72, 1.13],
            [1.47, 0.28, -0.61],
            [-0.93, 1.05, 0.44],
        ]
    }

    /// `E` at `r = (1+ε)(r⁰ + u)` (pre-strain affine) or
    /// `r = (1+ε)r⁰ + u` (post-strain Cartesian).
    fn toy_at(
        frame: MixedDerivativeFrame,
        strain: &[[f64; 3]; 3],
        atom: usize,
        beta: usize,
        displacement: f64,
    ) -> f64 {
        let mut positions = toy_positions();
        match frame {
            MixedDerivativeFrame::PreStrainAffine => {
                positions[atom][beta] += displacement;
                for r in positions.iter_mut() {
                    let base = *r;
                    for alpha in 0..3 {
                        r[alpha] = base[alpha]
                            + strain[alpha][0] * base[0]
                            + strain[alpha][1] * base[1]
                            + strain[alpha][2] * base[2];
                    }
                }
            }
            MixedDerivativeFrame::PostStrainCartesian => {
                for r in positions.iter_mut() {
                    let base = *r;
                    for alpha in 0..3 {
                        r[alpha] = base[alpha]
                            + strain[alpha][0] * base[0]
                            + strain[alpha][1] * base[1]
                            + strain[alpha][2] * base[2];
                    }
                }
                positions[atom][beta] += displacement;
            }
        }
        toy_energy(&positions)
    }

    /// THEORY §9, checked as algebra on a closed-form energy: the two
    /// displacement parametrizations give mixed `(v_I, u_κβ)` second
    /// derivatives that differ by EXACTLY
    /// [`MixedDerivativeFrame::affine_force_correction`], in BOTH
    /// [`StrainBasis`] conventions, on a fixture whose forces are large.
    ///
    /// ★ This is the gate that a factor-2 Voigt weight or a transposed
    /// `(i,j)` in the correction cannot survive, and it needs no SCF — so it
    /// separates "the formula is wrong" from "the periodic physics is
    /// wrong", which the crate-level gates cannot.
    #[test]
    fn theory_section_9_frame_difference_is_the_force_correction() {
        let positions = toy_positions();
        // Forces of the reference, by central differences of the toy energy.
        let hd = 1.0e-5;
        let mut forces = vec![[0.0; 3]; positions.len()];
        for (atom, force) in forces.iter_mut().enumerate() {
            for beta in 0..3 {
                let mut plus = positions.clone();
                let mut minus = positions.clone();
                plus[atom][beta] += hd;
                minus[atom][beta] -= hd;
                force[beta] = -(toy_energy(&plus) - toy_energy(&minus)) / (2.0 * hd);
            }
        }
        let max_force = forces
            .iter()
            .flatten()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        assert!(
            max_force > 0.1,
            "toy fixture must be pre-stressed for this gate to mean anything: max |F| = \
             {max_force:.3e}"
        );

        let h = 2.0e-4;
        for basis in [StrainBasis::Engineering, StrainBasis::Tensor] {
            let mut worst = 0.0_f64;
            let mut largest_correction = 0.0_f64;
            for voigt in 0..6 {
                let plus_strain = crate::elastic::voigt_strain_in(basis, voigt, h).expect("probe");
                let minus_strain =
                    crate::elastic::voigt_strain_in(basis, voigt, -h).expect("probe");
                for (atom, force) in forces.iter().enumerate() {
                    for beta in 0..3 {
                        let mixed = |frame: MixedDerivativeFrame| -> f64 {
                            let pp = toy_at(frame, &plus_strain, atom, beta, h);
                            let pm = toy_at(frame, &plus_strain, atom, beta, -h);
                            let mp = toy_at(frame, &minus_strain, atom, beta, h);
                            let mm = toy_at(frame, &minus_strain, atom, beta, -h);
                            (pp - pm - mp + mm) / (4.0 * h * h)
                        };
                        let pre = mixed(MixedDerivativeFrame::PreStrainAffine);
                        let post = mixed(MixedDerivativeFrame::PostStrainCartesian);
                        let correction = MixedDerivativeFrame::affine_force_correction(
                            basis, voigt, beta, *force,
                        )
                        .expect("correction");
                        largest_correction = largest_correction.max(correction.abs());
                        worst = worst.max((pre - post - correction).abs());
                    }
                }
            }
            // The correction must be LARGE here (non-vacuity) and the
            // identity must hold to the O(h²) floor of the 4-point stencil.
            assert!(
                largest_correction > 0.05,
                "{basis:?}: frame correction vacuous ({largest_correction:.3e})"
            );
            assert!(
                worst < 1.0e-6,
                "{basis:?}: theory §9 frame identity violated by {worst:.3e} \
                 (largest correction {largest_correction:.3e})"
            );
        }
    }

    /// The Voigt→Jet-seed bridge IS the amplitude map of `CONV-VOIGT`, and
    /// the two bases differ on shears by exactly the factor that moves
    /// `C_44`.
    #[test]
    fn voigt_strain_direction_goes_through_the_basis() {
        for voigt in 0..6 {
            let engineering =
                voigt_strain_direction(StrainBasis::Engineering, voigt, 0.02).expect("engineering");
            let tensor = voigt_strain_direction(StrainBasis::Tensor, voigt, 0.02).expect("tensor");
            let (Direction::Strain(e), Direction::Strain(t)) = (&engineering, &tensor) else {
                panic!("voigt_strain_direction must produce Direction::Strain");
            };
            let factor = if voigt < 3 { 1.0 } else { 2.0 };
            for i in 0..3 {
                for j in 0..3 {
                    assert_eq!(t[i][j], factor * e[i][j], "voigt {voigt} ({i},{j})");
                }
            }
            let expected = crate::elastic::voigt_strain_in(StrainBasis::Engineering, voigt, 0.02)
                .expect("map");
            assert_eq!(*e, expected);
        }
        assert!(voigt_strain_direction(StrainBasis::Engineering, 6, 0.01).is_err());
        assert!(voigt_strain_direction(StrainBasis::Engineering, 0, f64::NAN).is_err());
    }

    /// The Voigt read-out of a synthetic `S^{(ε)}` follows `CONV-VOIGT`:
    /// normal components verbatim, shears the basis-weighted symmetric sum.
    #[test]
    fn voigt_readout_of_the_overlap_derivatives_follows_the_basis() {
        let mut tensor = Vec::with_capacity(9);
        for c in 0..9 {
            let mut m = Matrix::zeros(2, 2);
            m[(0, 0)] = c as f64;
            m[(0, 1)] = 0.5 * c as f64;
            m[(1, 0)] = 0.5 * c as f64;
            m[(1, 1)] = -(c as f64);
            tensor.push(m);
        }
        let set = StrainOverlapDerivatives {
            tensor,
            nao: 2,
            provenance: Provenance::Analytic,
        };
        // xx = component 0 (index 0), yz = component 3 (indices 3*1+2 = 5 and
        // 3*2+1 = 7).
        assert_eq!(
            set.voigt(StrainBasis::Engineering, 0).expect("xx")[(0, 0)],
            0.0
        );
        assert_eq!(
            set.voigt(StrainBasis::Engineering, 1).expect("yy")[(0, 0)],
            4.0
        );
        let yz_eng = set.voigt(StrainBasis::Engineering, 3).expect("yz");
        let yz_ten = set.voigt(StrainBasis::Tensor, 3).expect("yz");
        assert_eq!(yz_eng[(0, 0)], 0.5 * (5.0 + 7.0));
        assert_eq!(yz_ten[(0, 0)], 5.0 + 7.0);
        assert_eq!(set.nao(), 2);
        assert_eq!(set.provenance(), Provenance::Analytic);
        assert!(set.max_abs() > 0.0);
        assert!(set.voigt(StrainBasis::Engineering, 6).is_err());
        assert!(set.tensor_component(3, 0).is_err());
    }

    /// The two design §7 deliverables and the frozen second derivative no
    /// longer DEFER — and this test says why that is honest.
    ///
    /// # What changed, and what did not
    ///
    /// This test used to require `NotImplemented` from all three entry
    /// points, because [`frozen_strain_second_ledger`] still listed pending
    /// sectors. Strain response closed the last of them: every ACTIVE sector is now
    /// `covered`, [`crate::response::strain_frozen::ledger_is_complete`] is
    /// `true` for every configuration (gated sector by sector in
    /// [`the_frozen_sector_ledger_is_live_and_complete`]), and the frozen
    /// functional is measured against the production energy, the analytic
    /// stress and per-sector finite differences in `strain_frozen`'s own
    /// gates. A deferral that no longer applies is not something to restore;
    /// what is left to gate is that the three entry points VALIDATE THEIR
    /// ARGUMENTS before doing any work, and that what they refuse on next is
    /// a statement about the INPUT (an empty parameter store) and not a
    /// `NotImplemented` about themselves.
    ///
    /// The empty [`ParameterStore`] is what proves the ordering: an argument
    /// that is refused here was refused before any parameter was read.
    #[test]
    fn the_strain_deliverables_validate_their_arguments_and_no_longer_defer() {
        let calculator = GxtbCalculator::new(ParameterStore::new());
        let gasphase = crate::molecule::Molecule::new(
            vec![Atom {
                atomic_number: 10,
                position: [0.0; 3],
            }],
            0,
        )
        .expect("atom");
        let crystal = gasphase.clone().with_cell(
            crate::periodic::Lattice::new([[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]])
                .expect("cell"),
        );
        let options = GeneratedScfOptions::default();
        let strain_options = crate::elastic::internal_strain::InternalStrainOptions::default();
        let elastic = crate::elastic::ElasticOptions::default();

        // (1) With a periodic input and a complete ledger the deferral does
        // not fire: all three walk on and stop at the PARAMETERS, which is a
        // statement about the store the caller handed in, not about a missing
        // implementation. `MissingParameter` (not `NotImplemented`) is the
        // assertion that carries this — if the frozen block were ever
        // amputated again, the ledger would report a pending sector and the
        // refusal below would come back as `NotImplemented`, failing here.
        for (what, error) in [
            (
                "strain_frozen_second_derivative",
                strain_frozen_second_derivative(&calculator, &crystal, &options).unwrap_err(),
            ),
            (
                "analytic_internal_strain",
                analytic_internal_strain(&calculator, &crystal, &options, &strain_options)
                    .unwrap_err(),
            ),
            (
                "analytic_clamped_ion_elastic_constants",
                analytic_clamped_ion_elastic_constants(&calculator, &crystal, &options, &elastic)
                    .unwrap_err(),
            ),
        ] {
            assert!(
                matches!(error, GxtbError::MissingParameter(_)),
                "{what} must now reach the parameter store instead of deferring: {error}"
            );
        }
        assert!(
            crate::response::strain_frozen::ledger_is_complete(&options),
            "the ledger claims a pending sector under default physics, so the deferral above \
             SHOULD have fired and this test is asserting the wrong thing"
        );

        // (2) The argument validation still comes FIRST, before any parameter
        // is read: a molecule has no cell to strain, and the relaxed-ion flag
        // is not a clamped-ion question. These stay `InvalidInput` —
        // statements about the input, never `NotImplemented`.
        let error = analytic_internal_strain(&calculator, &gasphase, &options, &strain_options)
            .unwrap_err();
        assert!(matches!(error, GxtbError::InvalidInput(_)), "{error}");
        let error = strain_frozen_second_derivative(&calculator, &gasphase, &options).unwrap_err();
        assert!(matches!(error, GxtbError::InvalidInput(_)), "{error}");
        let error = analytic_clamped_ion_elastic_constants(
            &calculator,
            &crystal,
            &options,
            &crate::elastic::ElasticOptions {
                relax_ions: true,
                ..crate::elastic::ElasticOptions::default()
            },
        )
        .unwrap_err();
        assert!(matches!(error, GxtbError::InvalidInput(_)), "{error}");
        let error = strain_fock_derivatives(&calculator, &gasphase, &options).unwrap_err();
        assert!(matches!(error, GxtbError::InvalidInput(_)), "{error}");
    }

    /// The ledger is LIVE (it follows the configuration) and COMPLETE (every
    /// active sector is covered), and the refusal it would produce if it ever
    /// stopped being complete is still correctly worded.
    ///
    /// This is the anti-regression for the failure that already cost this
    /// track a round — a hand-written refusal that kept naming a sector
    /// (AES) long after the stage covering it landed, while the refusal that
    /// actually fired named a different one (the H0 anisotropy). The message
    /// is `format!`ed from [`frozen_strain_second_ledger`] by
    /// [`frozen_ledger_refusal`], so a sector that stops being active stops
    /// being named.
    ///
    /// Since strain response there is no configuration that leaves a sector pending, so
    /// part (4) drives [`frozen_ledger_refusal`] on a SYNTHETIC ledger rather
    /// than stating that a production one can still produce the message. What
    /// would still pass if the coverage claim did not hold: nothing — part (2)
    /// walks every sector of every switched configuration and requires
    /// `active ⇒ covered`, which is exactly the claim `strain_frozen`'s
    /// value / stress / finite-difference gates measure.
    #[test]
    fn the_frozen_sector_ledger_is_live_and_complete() {
        // (1) The ledger's names are unique and every entry says where its
        // second derivative comes from.
        let ledger = frozen_strain_second_ledger(&GeneratedScfOptions::default());
        let mut names: Vec<&str> = ledger.iter().map(|sector| sector.name).collect();
        names.sort_unstable();
        let unique = names.len();
        names.dedup();
        assert_eq!(unique, names.len(), "duplicate sector name in the ledger");
        for sector in &ledger {
            assert!(!sector.note.is_empty(), "{} carries no note", sector.name);
        }

        // (2) Under DEFAULT physics every sector of the frozen functional is
        // present AND covered — the coverage claim itself, sector by sector.
        for expected in [
            "overlap.pulay",
            "h0",
            "acp",
            "charge.first_onsite",
            "charge.second",
            "charge.third_twobody",
            "charge.third_onsite",
            "charge.fourth",
            "charge.repulsion",
            "charge.d4",
            "exchange.direct",
            "exchange.vsh",
            "aes_mult",
            "charge.aes",
            "h0_anisotropy",
        ] {
            let sector = ledger
                .iter()
                .find(|sector| sector.name == expected)
                .unwrap_or_else(|| panic!("the ledger does not know {expected}"));
            assert!(sector.covered, "{expected} is not covered");
        }
        assert!(
            crate::response::strain_frozen::ledger_is_complete(&GeneratedScfOptions::default()),
            "an active sector is uncovered under default physics"
        );

        // (3) The ACTIVE set FOLLOWS the configuration: switching a sector off
        // deactivates exactly that sector and leaves the rest alone, and the
        // ledger stays complete under every switch (so the coverage claim is
        // not an accident of one configuration). `charge.repulsion` has no
        // flag — it is in the energy unconditionally — so it survives every
        // switch, which is why the ledger could never report the class closed
        // by disabling physics.
        let switches: [(&str, fn(&mut GeneratedScfOptions)); 4] = [
            ("aes_mult", |options| options.include_aes = false),
            ("charge.d4", |options| options.include_d4 = false),
            ("h0_anisotropy", |options| {
                options.include_h0_anisotropy = false
            }),
            ("exchange.direct", |options| options.include_mfx = false),
        ];
        for (name, switch) in switches {
            let mut options = GeneratedScfOptions::default();
            switch(&mut options);
            let reduced = frozen_strain_second_ledger(&options);
            let sector = reduced
                .iter()
                .find(|sector| sector.name == name)
                .unwrap_or_else(|| panic!("the ledger lost {name} instead of deactivating it"));
            assert!(!sector.active, "{name} still active after its switch");
            let repulsion = reduced
                .iter()
                .find(|sector| sector.name == "charge.repulsion")
                .expect("the unconditional repulsion sector");
            assert!(
                repulsion.active,
                "the unconditional repulsion sector went inactive"
            );
            assert!(
                crate::response::strain_frozen::ledger_is_complete(&options),
                "an active sector is uncovered once {name} is switched off"
            );
            assert!(
                frozen_ledger_refusal(&reduced).is_none(),
                "the deferral fires for a configuration whose sectors are all covered"
            );
        }

        // (4) The refusal WORDING, on a synthetic ledger: it names the pending
        // sector, names the covered ones, is `NotImplemented` (a statement
        // about the implementation, not the input) and carries the strain response stage.
        // An ACTIVE-and-covered sector must never appear on the pending side,
        // and an INACTIVE uncovered one must not be named at all.
        let synthetic = vec![
            FrozenStrainSector {
                name: "sector.pending",
                active: true,
                covered: false,
                note: "synthetic",
            },
            FrozenStrainSector {
                name: "sector.covered",
                active: true,
                covered: true,
                note: "synthetic",
            },
            FrozenStrainSector {
                name: "sector.off",
                active: false,
                covered: false,
                note: "synthetic",
            },
        ];
        match frozen_ledger_refusal(&synthetic).expect("a pending sector must refuse") {
            GxtbError::NotImplemented { feature, stage } => {
                assert!(
                    feature.contains("E^(εε)_frozen"),
                    "the refusal must name the frozen second derivative: {feature}"
                );
                let (pending_half, covered_half) = feature
                    .split_once("(covered:")
                    .expect("the refusal splits its two halves");
                assert!(
                    pending_half.contains("sector.pending"),
                    "the pending sector is not named: {feature}"
                );
                assert!(
                    !pending_half.contains("sector.covered"),
                    "a covered sector is named as pending: {feature}"
                );
                assert!(
                    covered_half.contains("sector.covered"),
                    "the covered sector is not named: {feature}"
                );
                assert!(
                    !feature.contains("sector.off"),
                    "an INACTIVE sector is named: {feature}"
                );
                assert_eq!(
                    stage, "strain response (design §7)",
                    "the stage must name the track"
                );
            }
            other => panic!("expected NotImplemented, got {other}"),
        }
        assert!(
            frozen_ledger_refusal(&synthetic[1..]).is_none(),
            "a ledger with nothing pending must not refuse"
        );
    }

    // -----------------------------------------------------------------------
    // the periodic Jet seed / C gates (real SCFs on the compact water cell)
    // -----------------------------------------------------------------------

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// The compact sheared water cell of `tests/internal_strain.rs`.
    fn water_cell() -> Molecule {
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
                    position: [-1.43, 0.25, 1.11],
                },
            ],
            0,
        )
        .expect("water")
        .with_cell(
            Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"),
        )
    }

    /// LITERAL default physics with a tight SCF and the derivative buffers on:
    /// all charge orders + reference, repulsion feedback, D4 SCF, ACP, the
    /// unified MFX + BOCORR + OFX exchange, the AES multipole sector (the periodic Jet seed)
    /// AND the H0 anisotropy (the periodic Jet seed). `F^(ε)` refuses NOTHING here — the two
    /// `assert!`s are the pins: if a future default flips either sector off,
    /// this fixture stops claiming to exercise it.
    fn default_physics_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        assert!(
            options.include_aes,
            "the AES sector is default physics and F^(ε) covers it"
        );
        assert!(
            options.include_h0_anisotropy,
            "the H0 anisotropy is default physics and F^(ε) covers it since the periodic Jet seed"
        );
        options.include_derivative_buffers = true;
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;
        options
    }

    /// strain response: `∂²S_Γ/∂v_I∂v_J` ([`strain_overlap_second_derivatives`])
    /// against Richardson-arbitrated central differences of the ANALYTIC first
    /// derivative — the strongest reference available, because the thing being
    /// differenced is itself closed form.
    ///
    /// # What makes this gate non-trivial: the frame term
    /// The Jet seed is LINEAR (one deformation `1 + Σ_I v_I ε^I` applied to the
    /// reference), the finite difference is MULTIPLICATIVE
    /// (`(1 + δε^I)(1 + t ε^J)`, because straining the molecule and asking
    /// [`strain_overlap_derivatives`] again composes deformations). The two
    /// differ by the EXACT term `Σ_αβ (ε^I ε^J)_αβ · ∂S_Γ/∂ε_αβ`, which this
    /// gate subtracts and then asserts is not vacuous — otherwise "the gate
    /// passes" would only mean "the term happened to be small here".
    ///
    /// The three pairs are chosen so the frame term takes all its shapes:
    /// `(xx, xx)` where `ε² = ε` and the correction is a FULL first-derivative
    /// matrix; `(xx, yy)` where the two probes multiply to EXACTLY zero and the
    /// two frames coincide; and `(yz, yz)`, the engineering shear, where
    /// `ε² = ¼(e_yy + e_zz)` — a correction that lives in components neither
    /// probe touches, which is precisely the mistake a hand-written second
    /// derivative makes.
    #[test]
    fn strain_overlap_second_derivatives_match_the_analytic_first_richardson() {
        use crate::jet::richardson_arbitrated;

        let calculator = calculator();
        let crystal = water_cell();
        let options = default_physics_options();
        let basis = StrainBasis::Engineering;

        let second = strain_overlap_second_derivatives(&calculator, &crystal, &options, basis)
            .expect("S^(eps eps)");
        assert_eq!(second.provenance(), Provenance::Analytic);
        assert_eq!(second.basis(), basis);
        assert!(second.voigt_pair(6, 0).is_err());
        assert!(second.voigt_pair(0, 6).is_err());
        let base = strain_overlap_derivatives(&calculator, &crystal, &options).expect("S^(eps)");
        assert_eq!(second.nao(), base.nao());
        let nao = second.nao();
        let scale = second.max_abs();
        assert!(scale > 1.0e-4, "vacuous S^(eps eps): {scale:.3e}");
        // The (I, J) store is symmetric; a transposed slot would still show.
        for i in 0..6 {
            for j in 0..6 {
                let direct = second.voigt_pair(i, j).expect("pair");
                let swapped = second.voigt_pair(j, i).expect("pair");
                assert_eq!(
                    direct.sub(swapped).expect("shape").max_abs(),
                    0.0,
                    "S^(eps eps) is not symmetric in ({i}, {j})"
                );
            }
        }

        // `Σ_αβ w_αβ ∂S/∂ε_αβ` of the first derivatives of `molecule`. No
        // `w == 0.0` skip: the accumulation order is the gate's reference.
        let contract = |first: &StrainOverlapDerivatives, w: &[[f64; 3]; 3]| -> Matrix {
            let mut out = Matrix::zeros(nao, nao);
            for (alpha, row) in w.iter().enumerate() {
                for (beta, weight) in row.iter().enumerate() {
                    out.add_assign(
                        &first
                            .tensor_component(alpha, beta)
                            .expect("component")
                            .scaled(*weight),
                    )
                    .expect("shape");
                }
            }
            out
        };
        let product = |a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]| -> [[f64; 3]; 3] {
            let mut c = [[0.0; 3]; 3];
            for alpha in 0..3 {
                for beta in 0..3 {
                    let mut sum = 0.0;
                    for k in 0..3 {
                        sum += a[alpha][k] * b[k][beta];
                    }
                    c[alpha][beta] = sum;
                }
            }
            c
        };

        let h = 2.0e-3;
        for (i, j, correction_is_zero) in [(0_usize, 0_usize, false), (0, 1, true), (3, 3, false)] {
            let ea = voigt_strain(i, 1.0).expect("probe I");
            let eb = voigt_strain(j, 1.0).expect("probe J");
            let frame = contract(&base, &product(&ea, &eb));
            if correction_is_zero {
                assert_eq!(
                    frame.max_abs(),
                    0.0,
                    "the ({i}, {j}) probes commute to zero, so the frames must coincide"
                );
            } else {
                assert!(
                    frame.max_abs() > 1.0e-3,
                    "the ({i}, {j}) frame term is vacuous ({:.3e}) — this gate would not be \
                     testing the frame",
                    frame.max_abs()
                );
            }

            // Six evaluations of the ANALYTIC first derivative on the
            // `t·ε^J`-deformed cell, contracted along `ε^I`.
            let mut samples: Vec<(f64, Matrix)> = Vec::new();
            for step in [h, 0.5 * h, 0.25 * h] {
                for sign in [1.0_f64, -1.0_f64] {
                    let t = sign * step;
                    let deformed = strained_molecule(&crystal, &voigt_strain(j, t).expect("probe"))
                        .expect("strained");
                    let first = strain_overlap_derivatives(&calculator, &deformed, &options)
                        .expect("S^(eps) on the strained cell");
                    samples.push((t, contract(&first, &ea)));
                }
            }
            let lookup = |t: f64, mu: usize, nu: usize| -> f64 {
                samples
                    .iter()
                    .find(|(key, _)| *key == t)
                    .map(|(_, matrix)| matrix[(mu, nu)])
                    .unwrap_or(f64::NAN)
            };

            let analytic = second.voigt_pair(i, j).expect("pair");
            let floor = 1.0e-6 * analytic.max_abs().max(1.0e-12);
            let mut arbitrated = 0_usize;
            let mut worst = 0.0_f64;
            let mut worst_ratio = 0.0_f64;
            let mut reference_scale = 0.0_f64;
            for mu in 0..nao {
                for nu in 0..nao {
                    let coarse = (lookup(h, mu, nu) - lookup(-h, mu, nu)) / (2.0 * h);
                    if !(coarse.abs() > floor) {
                        continue;
                    }
                    let Ok(estimate) = richardson_arbitrated(|t| lookup(t, mu, nu), h) else {
                        continue;
                    };
                    assert!(
                        (RATIO_MIN..=RATIO_MAX).contains(&estimate.ratio),
                        "arbitration accepted a ratio outside the window: {}",
                        estimate.ratio
                    );
                    arbitrated += 1;
                    worst_ratio = worst_ratio.max((estimate.ratio - 4.0).abs());
                    let reference = estimate.richardson - frame[(mu, nu)];
                    reference_scale = reference_scale.max(reference.abs());
                    worst = worst.max((analytic[(mu, nu)] - reference).abs());
                }
            }
            eprintln!(
                "strain response S^(eps eps) ({i},{j}): {arbitrated} elements arbitrated, worst \
                 |ratio - 4| = {worst_ratio:.3}, |frame term| = {:.3e}, worst |analytic - \
                 (richardson - frame)| = {worst:.3e} against a reference up to \
                 {reference_scale:.3e}",
                frame.max_abs()
            );
            assert!(
                arbitrated >= 20,
                "only {arbitrated} elements of the ({i}, {j}) block could be ratio-arbitrated"
            );
            assert!(
                reference_scale > 1.0e-4,
                "the ({i}, {j}) reference is vacuous ({reference_scale:.3e})"
            );
            assert!(
                worst <= 1.0e-6 * reference_scale.max(1.0e-6),
                "S^(eps eps) ({i}, {j}) off the analytic-first Richardson by {worst:.3e}"
            );
        }
    }

    /// [`default_physics_options`] with the H0 anisotropy OFF — the graded
    /// subset the periodic Jet seed tolerances were measured at, kept as its own
    /// configuration so that a regression in the anisotropy sector cannot hide
    /// inside a looser whole-physics number.
    fn covered_options() -> GeneratedScfOptions {
        let mut options = default_physics_options();
        options.include_h0_anisotropy = false;
        options
    }

    /// Element-wise Richardson extrapolation of a central difference of
    /// `sample(t)` (an AO matrix) at steps `h, h/2, h/4`, asserting the
    /// `jet::gates` ratio window on every element whose increments are above
    /// roundoff; returns the extrapolated matrix and the counts.
    fn richardson_matrix(
        sample: impl Fn(f64) -> Matrix,
        h: f64,
        floor: f64,
        label: &str,
    ) -> (Matrix, usize, usize) {
        let plus = [sample(h), sample(0.5 * h), sample(0.25 * h)];
        let minus = [sample(-h), sample(-0.5 * h), sample(-0.25 * h)];
        let n = plus[0].nrows();
        let mut out = Matrix::zeros(n, plus[0].ncols());
        let mut arbitrated = 0usize;
        let mut skipped = 0usize;
        let mut worst_ratio = 0.0_f64;
        for i in 0..n {
            for j in 0..out.ncols() {
                let d = [
                    (plus[0][(i, j)] - minus[0][(i, j)]) / (2.0 * h),
                    (plus[1][(i, j)] - minus[1][(i, j)]) / h,
                    (plus[2][(i, j)] - minus[2][(i, j)]) / (0.5 * h),
                ];
                let richardson = (4.0 * d[1] - d[0]) / 3.0;
                let increments = (d[0] - d[1]).abs().max((d[1] - d[2]).abs());
                if increments <= floor {
                    skipped += 1;
                } else {
                    let ratio = (d[0] - d[1]) / (d[1] - d[2]);
                    worst_ratio = worst_ratio.max((ratio - 4.0).abs());
                    assert!(
                        (RATIO_MIN..=RATIO_MAX).contains(&ratio),
                        "{label} [{i},{j}]: Richardson ratio {ratio:.3} outside [{RATIO_MIN}, \
                         {RATIO_MAX}] (D_h {:.6e}, D_h/2 {:.6e}, D_h/4 {:.6e})",
                        d[0],
                        d[1],
                        d[2]
                    );
                    arbitrated += 1;
                }
                out[(i, j)] = richardson;
            }
        }
        eprintln!(
            "{label}: {arbitrated} elements Richardson-arbitrated (worst |ratio − 4| = \
             {worst_ratio:.3}), {skipped} at the floor {floor:.3e}"
        );
        // An element at the floor has a central difference already converged
        // to the floor — its reference is fine; only a probe with NO
        // arbitrated element has proved nothing, which is why the count is
        // RETURNED and every caller asserts on it (some callers can only
        // require it in aggregate: see the periodic Jet seed gate, where the shear
        // columns of the frozen Fock have no element above the AES arbitration
        // floor at all).
        (out, arbitrated, skipped)
    }

    /// DIAGNOSTIC (ignored): the frozen-`P` Fock element `[0,0]` and the
    /// per-term nonlinear Fock along a fine strain path, to see whether the
    /// production kernels' image cutoffs put kinks into the FD reference.
    #[test]
    #[ignore = "diagnostic scan of the frozen-Fock strain path; run explicitly"]
    fn diagnostic_frozen_fock_strain_scan() {
        let calculator = calculator();
        let crystal = water_cell();
        let options = covered_options();
        let generated = calculator
            .generate_scf_state(&crystal, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let mut previous: Option<(f64, Vec<(String, f64)>)> = None;
        for k in -10..=10 {
            let t = 2.0e-4 * f64::from(k);
            let probe = strained_molecule(&crystal, &voigt_strain(0, t).expect("strain"))
                .expect("strained");
            let mut strained = calculator
                .generate_scf_state(&probe, options.clone())
                .expect("strained SCF");
            let h0 = strained
                .electronic_state
                .h0_hamiltonian
                .clone()
                .expect("H0")[(0, 0)];
            let breakdown = strained
                .scc_potential
                .nonlinear_energy_fock_breakdown(&density)
                .expect("breakdown");
            let mut terms: Vec<(String, f64)> = vec![("h0".to_string(), h0)];
            for term in &breakdown.terms {
                terms.push((term.name.clone(), term.fock[(0, 0)]));
            }
            for term in &breakdown.shell_terms {
                terms.push((term.name.clone(), term.fock[(0, 0)]));
            }
            let total = h0 + breakdown.fock[(0, 0)];
            let mut line = format!("t={t:+.4e} F00={total:.12e}");
            if let Some((prev_total, prev_terms)) = &previous {
                line.push_str(&format!(" dF00={:+.3e}", total - prev_total));
                for ((name, value), (_, prev)) in terms.iter().zip(prev_terms.iter()) {
                    line.push_str(&format!(" {name}:{:+.2e}", value - prev));
                }
            }
            eprintln!("{line}");
            previous = Some((total, terms));
        }
    }

    /// DIAGNOSTIC (ignored): the AES sector of `F^(ε)` ISOLATED — the two AES
    /// terms of [`aes_strain_sector`] against the Richardson central
    /// difference of the SAME two named terms of the frozen-`P` production
    /// Fock breakdown (`aes_mult` in `terms`, `charge.aes` in `shell_terms`),
    /// per raw component `∂/∂ε_αβ`. Where the assembled gate only says "the
    /// total is off by x", this says which of the two, and how much of x is
    /// the AES sector at all.
    #[test]
    #[ignore = "per-term isolation of the AES strain Fock; run explicitly"]
    fn diagnostic_aes_strain_fock_sector_isolation() {
        let calculator = calculator();
        let crystal = water_cell();
        let options = covered_options();
        let generated = calculator
            .generate_scf_state(&crystal, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let potential = &generated.scc_potential;
        let cell = crystal.cell().expect("cell");
        let multipoles = generated
            .electronic_state
            .aes_atomic_multipoles
            .clone()
            .expect("AES multipoles");
        let foundations = strain_foundations(&calculator, &crystal, cell).expect("foundations");
        let overlap =
            overlap_strain_tensor(&crystal, cell, &potential.shells, &options, &foundations)
                .expect("dS/de");
        let aes = aes_strain_sector(
            &calculator,
            &crystal,
            cell,
            &options,
            potential,
            &multipoles,
            &density,
            &foundations,
            &overlap,
        )
        .expect("AES strain sector");
        let population_sign = potential.use_population_sign_for_charge_potential_ao_mapping;

        let named =
            |breakdown: &crate::integrals::GeneratedSccFockBreakdown, name: &str| -> Matrix {
                if let Some(term) = breakdown.terms.iter().find(|term| term.name == name) {
                    return term.fock.clone();
                }
                breakdown
                    .shell_terms
                    .iter()
                    .find(|term| term.name == name)
                    .map(|term| term.fock.clone())
                    .unwrap_or_else(|| panic!("breakdown has no term {name}"))
            };
        for step in [9.6e-2, 4.8e-2, 2.4e-2, 1.2e-2] {
            for component in [0, 2, 8] {
                let sample = |t: f64| -> crate::integrals::GeneratedSccFockBreakdown {
                    let strain = unit_strain(component).map(|row| row.map(|v| t * v));
                    let probe = strained_molecule(&crystal, &strain).expect("strained");
                    let mut strained = calculator
                        .generate_scf_state(&probe, options.clone())
                        .expect("strained SCF");
                    strained
                        .scc_potential
                        .nonlinear_energy_fock_breakdown(&density)
                        .expect("breakdown")
                };
                let probes: Vec<crate::integrals::GeneratedSccFockBreakdown> =
                    [step, 0.5 * step, -step, -0.5 * step]
                        .iter()
                        .map(|&t| sample(t))
                        .collect();
                let analytic_charge = charge_term_fock_derivative(
                    potential,
                    &aes.v_shell,
                    &aes.dv_shell[component],
                    &overlap[component],
                    population_sign,
                )
                .expect("charge.aes term");
                for (name, analytic) in [
                    ("aes_mult", &aes.fock[component]),
                    ("charge.aes", &analytic_charge),
                ] {
                    let f = [
                        named(&probes[0], name),
                        named(&probes[1], name),
                        named(&probes[2], name),
                        named(&probes[3], name),
                    ];
                    let mut worst = 0.0_f64;
                    let mut scale = 0.0_f64;
                    for i in 0..analytic.nrows() {
                        for j in 0..analytic.ncols() {
                            let d0 = (f[0][(i, j)] - f[2][(i, j)]) / (2.0 * step);
                            let d1 = (f[1][(i, j)] - f[3][(i, j)]) / step;
                            let richardson = (4.0 * d1 - d0) / 3.0;
                            scale = scale.max(richardson.abs());
                            worst = worst.max((analytic[(i, j)] - richardson).abs());
                        }
                    }
                    eprintln!(
                        "  h={step:.1e} de_{}{} {name}: worst |analytic − FD| = {worst:.3e} \
                         (term scale {scale:.3e})",
                        component / 3,
                        component % 3
                    );
                }
            }
        }
    }

    /// DIAGNOSTIC (ignored): the STEP SWEEP behind the frozen-Fock FD step of
    /// the periodic Jet seed gate. For each candidate step it reports, per Voigt
    /// component, how many elements the Richardson triple can arbitrate, the
    /// worst `|ratio − 4|` among them, and the worst scaled deviation of the
    /// analytic `F^(ε)` from the extrapolated reference — the two competing
    /// errors (the `O(h⁴)` tail at large `h`, the per-probe Ewald-rebuild
    /// noise divided by `2h` at small `h`) in one table.
    #[test]
    #[ignore = "step sweep behind the periodic Jet seed gate's FD step; run explicitly"]
    fn diagnostic_frozen_fock_strain_step_sweep() {
        let calculator = calculator();
        let crystal = water_cell();
        let options = covered_options();
        let generated = calculator
            .generate_scf_state(&crystal, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let fock = strain_fock_derivatives_for_state(
            &calculator,
            &crystal,
            &options,
            &generated,
            &density,
        )
        .expect("F^(eps)");
        let scale = fock.max_abs();
        let frozen_fock = |strained: &mut GeneratedScfState, p0: &Matrix| -> Matrix {
            let h0 = strained
                .electronic_state
                .h0_hamiltonian
                .clone()
                .expect("H0");
            let (_energy, g) = strained
                .scc_potential
                .nonlinear_energy_and_fock(p0)
                .expect("nonlinear Fock at P0");
            let mut out = h0;
            out.add_assign(&g).expect("shape");
            out
        };
        eprintln!("the periodic Jet seed step sweep: F^(eps) scale {scale:.3e}");
        for (step, relative_floor) in [
            (2.4e-2, 1.0e-5),
            (2.4e-2, 1.0e-4),
            (2.4e-2, 3.0e-4),
            (2.4e-2, 1.0e-3),
            (1.6e-2, 3.0e-4),
            (1.6e-2, 1.0e-3),
        ] {
            for voigt in 0..6 {
                let analytic = fock.voigt(StrainBasis::Engineering, voigt).expect("voigt");
                let sample = |t: f64| -> Matrix {
                    let probe =
                        strained_molecule(&crystal, &voigt_strain(voigt, t).expect("strain"))
                            .expect("strained");
                    let mut strained = calculator
                        .generate_scf_state(&probe, options.clone())
                        .expect("strained SCF");
                    frozen_fock(&mut strained, &density)
                };
                let plus = [sample(step), sample(0.5 * step), sample(0.25 * step)];
                let minus = [sample(-step), sample(-0.5 * step), sample(-0.25 * step)];
                let floor = relative_floor * scale;
                let mut arbitrated = 0usize;
                let mut worst_ratio = 0.0_f64;
                let mut worst_dev = 0.0_f64;
                for i in 0..analytic.nrows() {
                    for j in 0..analytic.ncols() {
                        let d = [
                            (plus[0][(i, j)] - minus[0][(i, j)]) / (2.0 * step),
                            (plus[1][(i, j)] - minus[1][(i, j)]) / step,
                            (plus[2][(i, j)] - minus[2][(i, j)]) / (0.5 * step),
                        ];
                        let richardson = (4.0 * d[1] - d[0]) / 3.0;
                        worst_dev = worst_dev.max((analytic[(i, j)] - richardson).abs() / scale);
                        let increments = (d[0] - d[1]).abs().max((d[1] - d[2]).abs());
                        if increments > floor {
                            arbitrated += 1;
                            worst_ratio =
                                worst_ratio.max(((d[0] - d[1]) / (d[1] - d[2]) - 4.0).abs());
                        }
                    }
                }
                eprintln!(
                    "  h={step:.1e} floor={relative_floor:.0e} Voigt {voigt}: {arbitrated} \
                     arbitrated, worst |ratio − 4| = {worst_ratio:.3}, worst scaled \
                     |analytic − FD| = {worst_dev:.3e}"
                );
            }
        }
    }

    /// **The periodic Jet seed moment gate.** The UNCONTRACTED `∂y/∂ε|_P` of
    /// `integrals::aes_atomic_multipole_strain_derivatives`, contracted with
    /// the AES dipole/quadrupole potentials, must reproduce the SUM of the two
    /// production analytic-stress legs it was factored out of —
    /// `aes_moment_value_stress_periodic` (the geometric moment response) and
    /// `aes_moment_basis_strain_stress_periodic` (the q-vSZP coefficient
    /// response) — to machine precision. Those two legs are what the periodic
    /// analytic stress is gated on against finite differences, so this is the
    /// tie between the new uncontracted object and a measured reference; it
    /// also pins the same-atom home-pair rule (skipped in the geometric leg,
    /// kept in the response leg), which is the easiest thing to get wrong.
    ///
    /// The monopole slot is passed zero here on purpose: the two stress legs
    /// contract dipole and quadrupole potentials only, and the charge slot's
    /// own gate is the frozen-Fock FD of `charge.aes` below.
    #[test]
    fn aes_multipole_strain_derivatives_reproduce_the_production_stress_legs() {
        let calculator = calculator();
        let crystal = water_cell();
        let options = covered_options();
        let generated = calculator
            .generate_scf_state(&crystal, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let multipoles = generated
            .electronic_state
            .aes_atomic_multipoles
            .clone()
            .expect("the AES sector is active in covered_options");
        let potential = &generated.scc_potential;
        let cell = crystal.cell().expect("cell");
        let foundations = strain_foundations(&calculator, &crystal, cell).expect("foundations");
        let view = calculator.parameters.gxtb();
        let aes_parameters =
            crate::integrals::build_aes_multipole_parameters(&crystal, &view).expect("AES params");
        let positions: Vec<[f64; 3]> = crystal.atoms().iter().map(|atom| atom.position).collect();
        let aes = crate::formula::aes_atomic_multipole_energy_potential_periodic(
            &positions,
            &multipoles,
            cell,
            false,
        )
        .expect("periodic AES potential");

        let value_leg = crate::integrals::aes_moment_value_stress_periodic(
            &crystal,
            &potential.shells,
            &density,
            &aes.dipole_potential,
            &aes.quadrupole_potential,
        )
        .expect("moment-value stress leg");
        let basis_leg = crate::integrals::aes_moment_basis_strain_stress_periodic(
            &crystal,
            &potential.shells,
            &density,
            &aes.dipole_potential,
            &aes.quadrupole_potential,
            &foundations.dcn_qvszp,
            &foundations.dq_eeq,
        )
        .expect("moment-basis stress leg");

        let zero_charge_strain = vec![[[0.0f64; 3]; 3]; crystal.len()];
        let dy = crate::integrals::aes_atomic_multipole_strain_derivatives(
            &crystal,
            &potential.shells,
            &density,
            &multipoles,
            &aes_parameters.dipole_scales,
            &zero_charge_strain,
            &foundations.dcn_qvszp,
            &foundations.dq_eeq,
        )
        .expect("dy/de");

        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for alpha in 0..3 {
            for beta in 0..3 {
                let block = &dy[3 * alpha + beta];
                let mut contracted = 0.0;
                for atom in 0..crystal.len() {
                    for axis in 0..3 {
                        contracted += aes.dipole_potential[atom][axis] * block.dipoles[atom][axis];
                    }
                    for row in 0..3 {
                        for col in 0..3 {
                            contracted += aes.quadrupole_potential[atom][row][col]
                                * block.quadrupoles[atom][row][col];
                        }
                    }
                }
                let reference = value_leg[alpha][beta] + basis_leg[alpha][beta];
                scale = scale.max(reference.abs());
                worst = worst.max((contracted - reference).abs());
            }
        }
        eprintln!(
            "the periodic Jet seed moment gate: |contract(dy/de) − (value leg + basis leg)| worst = \
             {worst:.3e} (leg scale {scale:.3e})"
        );
        assert!(
            scale > 1.0e-7,
            "vacuous AES moment stress legs ({scale:.3e})"
        );
        assert!(
            worst <= 1.0e-12 * scale.max(1.0),
            "the uncontracted dy/de does not reproduce the production AES moment stress legs \
             ({worst:.3e} against scale {scale:.3e})"
        );
    }

    /// **The periodic Jet seed map gate.** `Σ_μν P_μν · map_deriv(V)_μν` — the density
    /// contraction of the new AO-matrix half of the AES strain Fock derivative
    /// (`integrals::aes_fock_from_potential_strain_derivative`, the periodic
    /// `Σ_A V_A ∂D^A/∂ε` production has never had) — against the SAME quantity
    /// computed on the ATOM-MULTIPOLE side,
    /// `Σ_A [∂μ_A/∂ε · V_dip(A) + ∂Θ_A/∂ε : V_quad(A)]`, which the moment gate
    /// above ties to the two production analytic-stress legs at `1e-17`.
    ///
    /// This is the exact, noise-free half of the AES coverage. The frozen-Fock
    /// FD gate below checks `map_deriv` element by element too, but only to
    /// the reference's own floor: the `aes_mult` column of the production Fock
    /// carries per-probe jumps of order `1e-7` (the Ewald evaluator and the
    /// moment-block image set are rebuilt at every strained geometry, and the
    /// dipole/quadrupole potentials are the slowest-converging Ewald channels),
    /// while `charge.aes` — the same chain mapped through `S` instead of the
    /// moment blocks — converges there as a clean `O(h⁴)` Richardson quotient
    /// to `1.2e-9` (measured by `diagnostic_aes_strain_fock_sector_isolation`).
    /// So the trace identity is what pins the map derivative to machine
    /// precision, and the FD gate is what pins it element by element.
    #[test]
    fn aes_strain_fock_map_derivative_matches_the_multipole_contraction() {
        let calculator = calculator();
        let crystal = water_cell();
        let options = covered_options();
        let generated = calculator
            .generate_scf_state(&crystal, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let potential = &generated.scc_potential;
        let cell = crystal.cell().expect("cell");
        let multipoles = generated
            .electronic_state
            .aes_atomic_multipoles
            .clone()
            .expect("AES multipoles");
        let foundations = strain_foundations(&calculator, &crystal, cell).expect("foundations");
        let view = calculator.parameters.gxtb();
        let aes_parameters =
            crate::integrals::build_aes_multipole_parameters(&crystal, &view).expect("AES params");
        let positions: Vec<[f64; 3]> = crystal.atoms().iter().map(|atom| atom.position).collect();
        // The map's own potential: the `fock_second_order_only = true` flavour
        // `integrals::charge_stage` feeds `aes_multipole_fock_from_potential`.
        let fock_potential = crate::formula::aes_atomic_multipole_energy_potential_periodic(
            &positions,
            &multipoles,
            cell,
            true,
        )
        .expect("AES Fock potential");
        let map_strain = crate::integrals::aes_fock_from_potential_strain_derivative(
            &view,
            &crystal,
            &potential.shells,
            &fock_potential,
            &foundations.dcn_qvszp,
            &foundations.dq_eeq,
        )
        .expect("map_deriv");
        let zero_charge_strain = vec![[[0.0f64; 3]; 3]; crystal.len()];
        let dy = crate::integrals::aes_atomic_multipole_strain_derivatives(
            &crystal,
            &potential.shells,
            &density,
            &multipoles,
            &aes_parameters.dipole_scales,
            &zero_charge_strain,
            &foundations.dcn_qvszp,
            &foundations.dq_eeq,
        )
        .expect("dy/de");

        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for component in 0..9 {
            let matrix = &map_strain[component];
            let mut trace = 0.0;
            for i in 0..matrix.nrows() {
                for j in 0..matrix.ncols() {
                    trace += density[(i, j)] * matrix[(i, j)];
                }
            }
            let block = &dy[component];
            let mut reference = 0.0;
            for atom in 0..crystal.len() {
                for axis in 0..3 {
                    reference +=
                        fock_potential.dipole_potential[atom][axis] * block.dipoles[atom][axis];
                }
                for row in 0..3 {
                    for col in 0..3 {
                        reference += fock_potential.quadrupole_potential[atom][row][col]
                            * block.quadrupoles[atom][row][col];
                    }
                }
            }
            scale = scale.max(reference.abs());
            worst = worst.max((trace - reference).abs());
        }
        eprintln!(
            "the periodic Jet seed map gate: |Tr(P·map_deriv(V)) − Σ_A V_A·dy_A/de| worst = {worst:.3e} \
             (contraction scale {scale:.3e})"
        );
        assert!(scale > 1.0e-7, "vacuous AES map contraction ({scale:.3e})");
        assert!(
            worst <= 1.0e-12 * scale.max(1.0),
            "the AES strain map derivative is not the moment strain response it must contract to \
             ({worst:.3e} against scale {scale:.3e})"
        );
    }

    /// The shared body of the **periodic Jet seed gate** at ONE physics configuration:
    /// build `F^(ε)`, pin its sector ledger, and compare it element by element
    /// against the Richardson central difference of the FROZEN-`P` production
    /// Fock at affine Voigt strains (`H0 + G(P₀)` at the strained geometry —
    /// nothing is converged along the path but the geometry integrals).
    ///
    /// Returns `(worst scaled deviation, total ratio-arbitrated elements)`;
    /// the per-element `jet::gates` ratio window is asserted inside
    /// [`richardson_matrix`], and the caller owns the deviation tolerance and
    /// the arbitration minimum (which can only be required in AGGREGATE with
    /// the AES sector active — see the caller).
    fn frozen_fock_strain_gate(
        options: &GeneratedScfOptions,
        step: f64,
        relative_floor: f64,
        expected_sectors: &[&str],
        label: &str,
    ) -> (f64, usize) {
        let calculator = calculator();
        let crystal = water_cell();
        let mut generated = calculator
            .generate_scf_state(&crystal, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let fock =
            strain_fock_derivatives_for_state(&calculator, &crystal, options, &generated, &density)
                .expect("F^(eps)");

        // The frozen-P Fock at a geometry, SCF-RESIDUAL-FREE: `h_core + G(P0)`
        // with `h_core = H0 + H_aniso` (the production `fock_geometry`
        // decomposition) and `G` the production nonlinear (SCC + ACP) Fock at
        // the supplied density (`hessian::cpscf::frozen_density_fock_at`
        // extracts `h_core` as `fock − G(P_conv)` instead, which carries the
        // last SCF cycle's P_in/P_out residual ~1e-9 — divided by 2h that is
        // the whole budget of this gate). Pinned at the base geometry:
        // `fock − h_core − G(P_conv)` must be at the SCF residual, so
        // `h_core + G` IS the Fock's decomposition. Dropping the anisotropy
        // half of `h_core` is not a small error — the pin measures 1.5e-3 on
        // this fixture, three orders above the 1e-6 the assert allows, which
        // is how the reference announces that it is of a different operator.
        let frozen_fock = |strained: &mut GeneratedScfState, p0: &Matrix| -> Matrix {
            let h0 = strained
                .electronic_state
                .h0_hamiltonian
                .clone()
                .expect("H0");
            let (_energy, g) = strained
                .scc_potential
                .nonlinear_energy_and_fock(p0)
                .expect("nonlinear Fock at P0");
            let mut fock = h0;
            if let Some(anisotropy) = strained.electronic_state.h0_anisotropy.as_ref() {
                fock.add_assign(anisotropy).expect("shape");
            }
            fock.add_assign(&g).expect("shape");
            fock
        };
        let decomposition_residual = {
            let rebuilt = frozen_fock(&mut generated, &density);
            let stored = generated.electronic_state.fock.clone().expect("Fock");
            rebuilt.sub(&stored).expect("shape").max_abs()
        };
        eprintln!(
            "the periodic Jet seed gate [{label}]: |fock − (H0 + G(P))| at the base geometry = {decomposition_residual:.3e}"
        );
        assert!(
            decomposition_residual <= 1.0e-6,
            "the converged Fock is not H0 + G(P) to the SCF residual ({decomposition_residual:.3e}); \
             the frozen-Fock reference would be of a different operator"
        );
        let base_oracle = frozen_density_fock_at(&mut generated, &density).expect("oracle");
        let oracle_residual = base_oracle
            .sub(&frozen_fock(&mut generated, &density))
            .expect("shape")
            .max_abs();
        eprintln!(
            "the periodic Jet seed gate [{label}]: |frozen_density_fock_at − (H0 + G(P))| = {oracle_residual:.3e}"
        );
        assert!(
            oracle_residual <= 1.0e-6,
            "the two frozen-Fock oracles disagree by {oracle_residual:.3e}"
        );
        eprintln!(
            "the periodic Jet seed [{label}] F^(eps) sectors: {:?}",
            fock.sectors()
        );
        assert_eq!(fock.provenance(), Provenance::Analytic);
        for expected in expected_sectors {
            assert!(
                fock.sectors().contains(expected),
                "F^(eps) sector ledger misses {expected}: {:?}",
                fock.sectors()
            );
        }
        let scale = fock.max_abs();
        assert!(scale > 1.0e-3, "vacuous F^(eps) ({scale:.3e})");

        let mut worst = 0.0_f64;
        let mut worst_where = String::new();
        let mut arbitrated_total = 0usize;
        for voigt in 0..6 {
            let analytic = fock.voigt(StrainBasis::Engineering, voigt).expect("voigt");
            let (reference, arbitrated, _) = richardson_matrix(
                |t| {
                    let probe =
                        strained_molecule(&crystal, &voigt_strain(voigt, t).expect("strain"))
                            .expect("strained");
                    let mut strained = calculator
                        .generate_scf_state(&probe, options.clone())
                        .expect("strained SCF");
                    frozen_fock(&mut strained, &density)
                },
                step,
                relative_floor * scale,
                &format!("F^(eps) [{label}] Voigt {voigt} frozen-Fock FD"),
            );
            arbitrated_total += arbitrated;
            for i in 0..analytic.nrows() {
                for j in 0..analytic.ncols() {
                    let dev = (analytic[(i, j)] - reference[(i, j)]).abs() / scale;
                    if dev > worst {
                        worst = dev;
                        worst_where = format!("Voigt {voigt} [{i},{j}]");
                    }
                }
            }
            let component_scale = reference.max_abs();
            assert!(
                component_scale > 1.0e-4 * scale,
                "Voigt {voigt}: vacuous reference ({component_scale:.3e})"
            );
        }
        eprintln!(
            "the periodic Jet seed gate [{label}]: F^(eps) vs frozen-Fock Richardson FD (h = {step:.1e}, floor \
             {relative_floor:.0e}·scale), worst scaled deviation {worst:.3e} at {worst_where} \
             (scale {scale:.3e}), {arbitrated_total} elements ratio-arbitrated"
        );
        (worst, arbitrated_total)
    }

    /// **The periodic Jet seed gate.** `F^(ε)` against the Richardson central difference
    /// of the frozen-`P` production Fock, run at THREE physics configurations
    /// — the matrix-level check that every covered sector's strain derivative
    /// is the production one, and the ledger pin.
    ///
    /// Three runs, because the reference's quality is not the same in them and
    /// because a sector added later must not be able to hide inside an older,
    /// looser number:
    ///
    /// - **AES off, anisotropy off** — the sectors covered before the periodic Jet seed,
    ///   still held to the `1e-6` scaled deviation they were gated at.
    ///   Measured 8.70e-7, with 46 elements ratio-arbitrated at a worst
    ///   `|ratio − 4|` of 0.036.
    /// - **AES on, anisotropy off** — the same reference, `5e-6`. The looser
    ///   tolerance is the REFERENCE's, not the analytic's: the `aes_mult`
    ///   column of the production Fock carries per-probe jumps of order `1e-7`
    ///   (the Ewald evaluator and the moment-block image set are rebuilt at
    ///   every strained geometry, and the dipole/quadrupole potentials are its
    ///   slowest-converging channels). Measured 2.75e-6, 46 elements
    ///   arbitrated, worst `|ratio − 4|` 0.128.
    /// - **DEFAULT physics (the periodic Jet seed: AES + H0 anisotropy)** — the same `5e-6`.
    ///   Measured 2.753e-6 against the 2.746e-6 of the run above: the
    ///   anisotropy sector adds 7e-9 of scaled deviation, i.e. NOTHING on the
    ///   scale of the reference's own floor, which is the whole-Fock statement
    ///   that its strain matrix is the production operator's. The sector's own
    ///   exact gate is
    ///   `h0_anisotropy_strain_matrix_contracts_to_the_production_virial`
    ///   (2.3e-15 relative against the production analytic-stress leg) —
    ///   this run is here to say the matrix is WIRED and of the right size,
    ///   not to measure it.
    ///
    /// Both at 2.4 % strains with a `1e-4·scale` arbitration floor, from the
    /// sweep in `diagnostic_frozen_fock_strain_step_sweep`: below `2.4e-2` the
    /// quotient noise `≈ jump/2h` swamps the `O(h²)` increments, and at the old
    /// `1e-5·scale` floor the worst `|ratio − 4|` is 1.378 — outside the
    /// `jet::gates` window, i.e. the REFERENCE is no longer a clean `O(h²)`
    /// quotient there. `diagnostic_aes_strain_fock_sector_isolation` shows the
    /// floor is the `aes_mult` map and nothing else: `charge.aes`, the SAME
    /// potential chain mapped through `S` instead of the moment blocks,
    /// converges there as a clean `O(h⁴)` Richardson quotient to `1.2e-9`. The
    /// AES pieces the FD cannot resolve are pinned instead by the two exact
    /// gates above (`1e-17` each).
    ///
    /// The arbitration minimum is required in AGGREGATE, not per component:
    /// the three shear columns of this cell have NO element whose `O(h²)`
    /// increment clears the floor (nor the ten-times-smaller one), so nothing
    /// in them can be ratio-arbitrated — with or without the AES sector.
    #[test]
    fn strain_fock_derivatives_match_the_frozen_fock_finite_difference() {
        let calculator = calculator();
        let crystal = water_cell();

        // NOTHING is refused under default physics any more. The AES sector
        // stopped being a refusal at the periodic Jet seed and the H0 anisotropy at the periodic Jet seed,
        // so this asserts the POSITIVE fact the two stages bought: with
        // `GeneratedScfOptions::default()` physics `F^(ε)` builds, and its
        // sector ledger names the anisotropy. (The remaining refusals are all
        // NON-default: open shell, external field, ALPB, non-unified
        // exchange — `the_strain_deliverables_validate_their_arguments_and_no_longer_defer`
        // and the `frozen_fock_strain_gate` sector assertions pin those.)
        let default_sectors =
            strain_fock_derivatives(&calculator, &crystal, &default_physics_options())
                .expect("F^(eps) must build under DEFAULT physics since the periodic Jet seed")
                .sectors()
                .to_vec();
        assert!(
            default_sectors.contains(&"h0_anisotropy"),
            "default physics must carry the h0_anisotropy sector: {default_sectors:?}"
        );

        // The DEFAULT-active sectors of this configuration (the first-order
        // offsite and third-order onsite terms are off by default).
        let covered: [&str; 10] = [
            "h0",
            "charge.first_onsite",
            "charge.second",
            "charge.third_twobody",
            "charge.fourth",
            "charge.repulsion",
            "charge.d4",
            "acp",
            "exchange.direct",
            "exchange.vsh",
        ];
        let mut without_aes = covered_options();
        without_aes.include_aes = false;
        let (worst, arbitrated) =
            frozen_fock_strain_gate(&without_aes, 2.4e-2, 1.0e-4, &covered, "AES off");
        assert!(
            arbitrated >= 30,
            "AES off: only {arbitrated} elements ratio-arbitrated"
        );
        assert!(
            worst <= 1.0e-6,
            "F^(eps) without AES deviates from the frozen-Fock FD by {worst:.3e}"
        );

        let mut with_aes: Vec<&str> = covered.to_vec();
        with_aes.push("aes_mult");
        with_aes.push("charge.aes");
        let (worst, arbitrated) = frozen_fock_strain_gate(
            &covered_options(),
            2.4e-2,
            1.0e-4,
            &with_aes,
            "AES on, anisotropy off",
        );
        assert!(
            arbitrated >= 30,
            "AES on: only {arbitrated} elements ratio-arbitrated"
        );
        assert!(
            worst <= 5.0e-6,
            "F^(eps) with the AES sector deviates from the frozen-Fock FD by {worst:.3e}"
        );

        // DEFAULT physics (the periodic Jet seed): the same reference with the H0 anisotropy
        // on. Its exact gate is the density contraction against the production
        // virial (`h0_anisotropy_strain_matrix_contracts_to_the_production_virial`,
        // 1e-11 relative); this run is the ledger + whole-Fock statement that
        // the sector is IN `F^(ε)` and of the right size, at the AES row's
        // tolerance because the FD reference's floor is still the `aes_mult`
        // map.
        let mut everything: Vec<&str> = with_aes.clone();
        everything.push("h0_anisotropy");
        let (worst, arbitrated) = frozen_fock_strain_gate(
            &default_physics_options(),
            2.4e-2,
            1.0e-4,
            &everything,
            "DEFAULT physics (AES + H0 anisotropy)",
        );
        assert!(
            arbitrated >= 30,
            "default physics: only {arbitrated} elements ratio-arbitrated"
        );
        assert!(
            worst <= 5.0e-6,
            "F^(eps) under default physics deviates from the frozen-Fock FD by {worst:.3e}"
        );
    }

    /// **The periodic Jet seed gate — exact, not a tolerance.** The nine matrices of
    /// `integrals::periodic_h0_anisotropy_strain_derivatives`, contracted with
    /// the converged density in each of the nine affine directions,
    /// must reproduce the PRODUCTION analytic-stress leg
    /// `periodic_h0_anisotropy_strain_stress` component by component.
    ///
    /// This is what says the sector's coverage in `F^(ε)` is COMPLETE rather
    /// than merely present: the two assemblies are independent (the virial
    /// contracts each moment block to a scalar `m_p` FIRST and then multiplies
    /// scalars; the matrix keeps the blocks and contracts LAST), so a dropped
    /// channel — the shift-vector leg, a coefficient response, the field
    /// strain, the position virial of the same-atom image pairs — shows here
    /// even though every symmetry gate downstream would still pass. The
    /// production virial is itself finite-difference gated against a six-probe
    /// operator rebuild in `calculator::periodic_stress`, so this closes the
    /// chain FD → virial → operator strain matrix → `F^(ε)`.
    ///
    /// A full affine comparison retains the frozen-density sector's angular
    /// work. The total stationary energy recovers rotational balance when
    /// the remaining sectors are added.
    #[test]
    fn h0_anisotropy_strain_matrix_contracts_to_the_production_virial() {
        let calculator = calculator();
        let crystal = water_cell();
        let options = default_physics_options();
        let cell = crystal.cell().expect("cell");
        let generated = calculator
            .generate_scf_state(&crystal, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        assert!(
            generated.electronic_state.h0_anisotropy.is_some(),
            "the fixture must actually carry an anisotropy operator"
        );
        let shells = &generated.scc_potential.shells;
        let foundations = strain_foundations(&calculator, &crystal, cell).expect("foundations");
        let view = calculator.parameters.gxtb();

        let tensor = crate::integrals::periodic_h0_anisotropy_strain_derivatives(
            &view,
            &crystal,
            shells,
            density.nrows(),
            &foundations.dcn_qvszp,
            &foundations.dq_eeq,
        )
        .expect("anisotropy strain matrices");
        assert_eq!(tensor.len(), 9);

        let mut contracted = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let mut acc = 0.0;
                for i in 0..density.nrows() {
                    for j in 0..density.ncols() {
                        acc += density[(i, j)] * tensor[3 * a + b][(i, j)];
                    }
                }
                contracted[a][b] = acc;
            }
        }
        let raw_antisymmetry = (0..3)
            .flat_map(|a| (0..3).map(move |b| (a, b)))
            .map(|(a, b)| (contracted[a][b] - contracted[b][a]).abs())
            .fold(0.0_f64, f64::max);

        let reference = crate::integrals::periodic_h0_anisotropy_strain_stress(
            &view,
            &crystal,
            shells,
            &density,
            &foundations.dcn_qvszp,
            &foundations.dq_eeq,
        )
        .expect("production virial");

        let scale = (0..3)
            .flat_map(|a| (0..3).map(move |b| (a, b)))
            .map(|(a, b)| reference[a][b].abs())
            .fold(0.0_f64, f64::max);
        assert!(
            scale > 1.0e-4,
            "vacuous H0-anisotropy strain virial ({scale:.3e})"
        );
        let tensor_scale = tensor.iter().map(Matrix::max_abs).fold(0.0_f64, f64::max);
        assert!(
            tensor_scale > 1.0e-4,
            "vacuous H0-anisotropy strain matrices ({tensor_scale:.3e})"
        );

        let mut worst = 0.0_f64;
        let mut worst_where = (0usize, 0usize);
        for a in 0..3 {
            for b in 0..3 {
                let deviation = (contracted[a][b] - reference[a][b]).abs();
                if deviation > worst {
                    worst = deviation;
                    worst_where = (a, b);
                }
            }
        }
        eprintln!(
            "the periodic Jet seed gate: tr(P ∂H_aniso/∂ε) vs periodic_h0_anisotropy_strain_stress — worst \
             |Δ| = {worst:.3e} at ({}, {}), virial scale {scale:.3e} (relative \
             {:.3e}), matrix scale {tensor_scale:.3e}, raw antisymmetry {raw_antisymmetry:.3e}",
            worst_where.0,
            worst_where.1,
            worst / scale
        );
        assert!(
            worst <= 1.0e-11 * scale,
            "the H0-anisotropy strain MATRIX does not contract to the production virial: worst \
             |Δ| = {worst:.3e} at {worst_where:?} against scale {scale:.3e}"
        );
    }

    /// **The periodic Jet seed C (first half) gate.** The six strain CPHF solves: `dP/dv_I`
    /// against the Richardson central difference of the CONVERGED density
    /// under affine Voigt strains (the total derivative — orbital response plus
    /// metric term — so RHS, kernel, solve and metric part are checked at
    /// once), and `dW/dv_I` against the same difference of the converged
    /// energy-weighted density. The report is asserted converged and the
    /// solver's non-convergence path is exercised with an iteration cap.
    #[test]
    fn strain_density_response_matches_the_converged_density_finite_difference() {
        let calculator = calculator();
        let crystal = water_cell();
        let options = covered_options();
        let response = strain_density_response(
            &calculator,
            &crystal,
            &options,
            StrainBasis::Engineering,
            &ResponseSolverConfig::default(),
        )
        .expect("strain response");
        assert!(response.converged(), "{:?}", response.warnings());
        assert_eq!(response.provenance, Provenance::Analytic);
        assert_eq!(response.density.len(), 6);
        assert_eq!(response.energy_weighted.len(), 6);

        let converged_at = |t: f64, voigt: usize| -> (Matrix, Matrix) {
            let probe = strained_molecule(&crystal, &voigt_strain(voigt, t).expect("strain"))
                .expect("strained");
            let generated = calculator
                .generate_scf_state(&probe, options.clone())
                .expect("strained SCF");
            let density = generated.electronic_state.density.clone().expect("density");
            let weighted = crate::hessian::energy_response::hessian_energy_weighted_density(
                &generated.electronic_state,
            )
            .expect("W")
            .expect("W");
            (density, weighted)
        };
        let p_scale = response
            .density
            .iter()
            .fold(0.0_f64, |w, m| w.max(m.max_abs()));
        let w_scale = response
            .energy_weighted
            .iter()
            .fold(0.0_f64, |w, m| w.max(m.max_abs()));
        assert!(
            p_scale > 1.0e-3 && w_scale > 1.0e-3,
            "vacuous response ({p_scale:.3e}, {w_scale:.3e})"
        );
        let mut worst_p = 0.0_f64;
        let mut worst_w = 0.0_f64;
        // Required in AGGREGATE, not per component: the shear columns of this
        // cell have no element whose O(h²) increment clears the floor (the
        // same property the periodic Jet seed gate documents).
        let mut arbitrated_p_total = 0usize;
        let mut arbitrated_w_total = 0usize;
        // The converged density carries SCF plateau noise (~1e-9 at this
        // tolerance), which a central difference divides by 2h: the step is
        // 1e-2 (a 1 % strain, still far inside the linear regime of these
        // Gaussian integrals) so the O(h²) increments stay two decades above
        // that noise, and the ratio floor (5e-6 of the derivative scale) is set
        // two decades above the noise-over-2h it would otherwise read.
        for voigt in [0usize, 1, 3, 5] {
            // 2.4 % strains and a `1e-4·scale` arbitration floor, for the same
            // reason as the periodic Jet seed gate (see its doc): with the AES sector in
            // the physics the reference carries per-probe jumps of order
            // `1e-7`, and below this step the quotient noise `≈ jump/2h`
            // swamps the `O(h²)` increments — at `1e-2` / `1e-5·scale` the
            // largest element of `dP/dv_0` reads a Richardson ratio of 3.21,
            // i.e. the REFERENCE is no longer a clean `O(h²)` quotient.
            let (fd_p, arbitrated_p, _) = richardson_matrix(
                |t| converged_at(t, voigt).0,
                2.4e-2,
                1.0e-4 * p_scale,
                &format!("dP/dv_{voigt} converged-density FD"),
            );
            arbitrated_p_total += arbitrated_p;
            // `W = C ε Cᵀ` is the more nonlinear of the two, so its reference
            // takes HALF the step: at 2.4e-2 the largest element reads a ratio
            // of 4.71, i.e. an `O(h⁴)` tail, where `dP` at the same step reads
            // 4.21. The two steps are the two sides of the same window.
            let (fd_w, arbitrated_w, _) = richardson_matrix(
                |t| converged_at(t, voigt).1,
                1.2e-2,
                1.0e-4 * w_scale,
                &format!("dW/dv_{voigt} converged-W FD"),
            );
            arbitrated_w_total += arbitrated_w;
            let dev_p = response.density[voigt].sub(&fd_p).expect("shape").max_abs() / p_scale;
            let dev_w = response.energy_weighted[voigt]
                .sub(&fd_w)
                .expect("shape")
                .max_abs()
                / w_scale;
            eprintln!(
                "the periodic Jet seed C gate: Voigt {voigt}: dP dev {dev_p:.3e}, dW dev {dev_w:.3e}"
            );
            worst_p = worst_p.max(dev_p);
            worst_w = worst_w.max(dev_w);
        }
        eprintln!(
            "the periodic Jet seed C gate: dP/dv vs converged-density Richardson FD worst {worst_p:.3e} (scale \
             {p_scale:.3e}); dW/dv worst {worst_w:.3e} (scale {w_scale:.3e})"
        );
        eprintln!(
            "the periodic Jet seed C gate: {arbitrated_p_total} dP and {arbitrated_w_total} dW elements \
             Richardson-arbitrated"
        );
        assert!(
            arbitrated_p_total >= 10,
            "dP/dv: only {arbitrated_p_total} elements arbitrated"
        );
        assert!(
            arbitrated_w_total >= 1,
            "dW/dv: only {arbitrated_w_total} elements arbitrated"
        );
        assert!(worst_p <= 2.0e-5, "dP/dv deviates by {worst_p:.3e}");
        // 3e-5 with the AES sector active (measured 2.05e-5, on Voigt 3); it
        // was 2e-5 when AES was off, where the converged-W reference had no
        // ~1e-7 per-probe jumps to divide by 2h. dP/dv keeps its 2e-5 (7.35e-6
        // measured) — W = C ε Cᵀ is the noisier of the two.
        assert!(worst_w <= 3.0e-5, "dW/dv deviates by {worst_w:.3e}");

        // design §2.2: an artificial one-iteration cap comes back as
        // converged = false with the strain names in the warnings, never as
        // an error or a silent result.
        let mut capped = ResponseSolverConfig::default();
        capped.max_iterations = 1;
        let capped_response = strain_density_response(
            &calculator,
            &crystal,
            &options,
            StrainBasis::Engineering,
            &capped,
        )
        .expect("returned, not an error");
        assert!(!capped_response.converged());
        assert!(matches!(
            capped_response.provenance,
            Provenance::Unconverged { .. }
        ));
        assert!(
            capped_response
                .warnings()
                .iter()
                .any(|line| line.contains("Strain(")),
            "{:?}",
            capped_response.warnings()
        );
    }
}
