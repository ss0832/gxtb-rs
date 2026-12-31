// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The SECOND-order orbital response `U^{(ab)}` on the unified response solver — second-order response
//! (design §4 (second-order response), theory §3).
//!
//! # The equation that is implemented
//!
//! With `V(λ) = (1 + U(λ))_{·o}` and
//! `G(λ) = Cᴴ[F(λ)C_o(λ) − S(λ)C_o(λ)ε_o(λ)] = 𝔉(λ)V(λ) − 𝔰(λ)V(λ)ε_o(λ) = 0`,
//! the `λ_aλ_b` coefficient on the VIRTUAL–OCCUPIED block is the FIXED-PROJECTOR
//! form of theory §3.3 (design §4, the only implemented form — the legacy
//! `U^{aᴴ}𝔉^b + … − T^{(ab)}_{ai}ε_i` variant carries `U_vv` and is not built
//! here at all):
//!
//! ```text
//!   (ε_a − ε_i) U^{(ab)}_ai + [Cᴴ K[δP(U^{(ab)}_vo)] C]_ai
//!     = −(𝔉^{(ab)}_known − 𝔰^{(ab)} ε_i)_ai
//!       − [𝔉^a U^b_{·o} + 𝔉^b U^a_{·o}]_ai
//!       + [𝔰^a U^b_{·o} ε_o + 𝔰^b U^a_{·o} ε_o]_ai
//!       + [𝔰^a ε^b_o + 𝔰^b ε^a_o]_ai
//!       + [U^a_{·o} ε^b_o + U^b_{·o} ε^a_o]_ai,
//!
//!   𝔉^{(ab)}_known = Cᴴ( F^{(ab)}_frozen + F^{(a)}_P[P^b] + F^{(b)}_P[P^a]
//!                        + g[P^a,P^b] + K[P^{(ab)}_known] )C,
//!   P^{(ab)}_known = C( U^{(ab)}_oo f + f U^{(ab)}_oo
//!                       + U^a f U^{bᴴ} + U^b f U^{aᴴ} )Cᴴ    (U^{(ab)}_vo := 0),
//!   ε^a_o          = [𝔉^a + U^{aᴴ}ε + εU^a]_oo               (theory §3.2).
//! ```
//!
//! The left-hand side is EXACTLY the unified response solver response operator
//! ([`crate::response::solver::operator_apply`]): the same `D + K̃`, the same
//! signed-occupation metric, the same PCG loop and the same convergence-report
//! policy — a second-order pair is one more right-hand side, not a second
//! solver. `ε^a_o` is evaluated AFTER the first-order solve with the FULL
//! `𝔉^a = Cᴴ(F^{(a)}_frozen + K[P^a])C` (design §4), and `U^{(ab)}_oo` is
//! the closed-form parallel-transport block
//! ([`ParallelTransport::second_order`], theory §3.1) — never a solved unknown.
//!
//! # MO layout
//!
//! Every MO object is a square `nmo × nmo` block. Rotations carry only their
//! OCCUPIED COLUMNS (`U_{·o}` = the closed-form `oo` block plus the solved
//! `vo` block; `ov`/`vv` are zero and never enter — see
//! [`crate::response::parallel_transport`]), and a first-order Lagrange
//! multiplier `ε^a_o` is embedded with only its `oo` block nonzero. With that
//! layout every term above is a plain square matrix product read at `(a, i)`;
//! e.g. `[U^a_{·o} ε^b_o]_ai = [U^a E^b]_ai` because `E^b` has support on the
//! occupied rows only.
//!
//! # What second-order response covers
//!
//! - **Electric-field pairs**, end to end:
//!   [`second_order_field_responses`] returns all six `(F_α, F_β)`, `α ≤ β`,
//!   plus the first-order [`FieldResponse`] they are built on. For a pair of
//!   uniform fields `F^{(ab)}_frozen`, `S^{(a)}`, `S^{(ab)}` and `F^{(a)}_P[·]`
//!   are IDENTICALLY ZERO — both field Fock channels (the Mulliken shell
//!   potential and the AES atomic-dipole channel) are linear in `F` and
//!   independent of `P` — which is asserted through the [`Perturbation`]
//!   surface, not assumed. The general formula is implemented anyway, so the
//!   metric terms are exercised the moment a perturbation with `S^{(a)} ≠ 0`
//!   is wired.
//! - **`β` becomes analytic**: `β_{γαβ} = −Tr(P^{(F_αF_β)} h^{F_γ})`
//!   ([`FieldSecondOrder::hyperpolarizability`]) with `h^{F_γ}` the production
//!   field coupling. The sign is derived in that method's docs and gated
//!   against the finite-field route
//!   ([`crate::response::static_hyperpolarizability`]).
//! - **Nuclear-coordinate pairs are wired; `(R, F)` is delivered, `(R, R)`
//!   still refused**: everything except the frozen objects is
//!   perturbation-agnostic ([`FirstOrderLeg`],
//!   [`SecondOrderRhs::fixed_projector`], [`second_order_pair_response`]);
//!   `F^{(ab)}_frozen`, `S^{(ab)}` and `F^{(a)}_P[X]` come from [`FrozenJet`]
//!   through [`frozen_pair_objects`]. A `JetFrozenAdapter` carrying a
//!   `MixedFieldGeometry` answers the `(R, F)` pair completely (the mixed
//!   table, `S^{(RF)} = None`, the frozen-kernel Jet's `F^{(R)}_P[P^F]`, the
//!   proven `F^{(F)}_P[P^R] = 0`) — the test
//!   `the_mixed_geometry_field_pair_matches_a_field_difference_of_the_geometry_response`
//!   gates `P^{(RF)}` against a Richardson field difference of `P^{(R)}`. An
//!   `(R, R)` pair still stops at `fock([R, R])` (the frozen Fock Hessian
//!   matrix, nuclear frozen-Fock derivatives), and the refusal is propagated verbatim. Nothing is
//!   stubbed with zeros.
//!
//! # Dynamic legs (theory §24.10, §27.2)
//!
//! A leg driven at `ω` is the Casida pair `X = Z + D`, `Y = Z − D`
//! ([`SignedFirstOrder`], keyed on the operator parity); a pair of such legs
//! is solved at the signed frequency `ω_a + ω_b` WITH its odd sector
//! ([`second_order_pair_response_at_frequency`] with a [`SignedPair`], stage
//! Signed dynamic-response legs), and a static–dynamic pair with a metric-carrying static leg by
//! [`second_order_pair_response_static_dynamic`] (Raman optical activity).
//!
//! On a collinear open shell (theory §24.11, open-shell dynamic response) a leg is the
//! per-spin pair of its stacked Casida solve
//! ([`signed_first_order_unrestricted`], [`time_even_unrestricted`]: the
//! partner inverse acts on BOTH spins at once), and a pair of such legs is
//! one coupled two-spin solve at `ω_a + ω_b` with a per-spin odd sector
//! (`second_order_pair_response_unrestricted_at_frequency` with a
//! [`SignedPairUnrestricted`]); the two channels meet only in the even solve
//! and in the kernel images of symmetric densities.
//!
//! # Deferrals (typed refusals)
//!
//! - Open shell, the STATIC field entry [`second_order_field_responses`]:
//!   its `FieldSecondOrder` is restricted; open-shell second-order response is refused there. The
//!   open-shell field pairs are reached through the per-spin pair routines
//!   (the quartic engine statically, the dynamic `γ` at any arguments).
//! - Periodic cells: the uniform field is a `d/dk` perturbation (the periodic electric-field response).

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{
    OccVirtResponsePropagator, cpscf_analytic_kernel_apply, refuse_smeared_reference,
};
use crate::hessian::cpscf_uhf::{UcphfSystem, ucphf_analytic_kernel_apply};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::kernel_jet::FrozenKernelJet;
use crate::response::parallel_transport::ParallelTransport;
use crate::response::perturbation::{
    AoBlocks, ElectricField, FrozenJet, OperatorParity, Perturbation, PerturbationId, Provenance,
};
use crate::response::polarizability::{
    FieldResponse, Polarizability, field_coupling_operators,
    static_polarizability_and_response_with_config,
};
use crate::response::solver::{self, Amplitude, Density, ResponseReport, ResponseSystem};
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::third_derivative::{
    SpinDensities, restricted_g_bilinear, unrestricted_g_bilinear,
};

// ---------------------------------------------------------------------------
// First-order leg
// ---------------------------------------------------------------------------

/// Everything the fixed-projector right-hand side needs from ONE first-order
/// perturbation — the completed rotation, the full first-order Fock, the metric
/// response, the Lagrange multiplier and the AO density response.
///
/// All MO blocks are square `nmo × nmo` in the layout of the module docs.
#[derive(Clone, Debug)]
pub struct FirstOrderLeg {
    /// Which perturbation this leg answers to.
    pub id: PerturbationId,
    /// `U^a` with only its occupied columns filled (`oo` = `−½𝔰^a_oo`,
    /// `vo` = the first-order solve).
    pub rotation: Matrix,
    /// `𝔉^a = Cᴴ(F^{(a)}_frozen + K[P^a])C` — the FULL first-order Fock, all
    /// blocks (theory §3.2 the post-solve multiplier).
    pub fock_mo: Matrix,
    /// `𝔰^a = CᴴS^{(a)}C`; exactly zero for a perturbation with no metric
    /// response.
    pub overlap_mo: Matrix,
    /// `ε^a_o = [𝔉^a + U^{aᴴ}ε + εU^a]_oo`, embedded in the full MO layout
    /// (only the `oo` block is nonzero).
    pub multiplier_mo: Matrix,
    /// `P^a` in the AO basis.
    pub density: Matrix,
}

impl FirstOrderLeg {
    /// Assemble a leg, computing the first-order Lagrange multiplier
    /// `ε^a_o = [𝔉^a + U^{aᴴ}ε + εU^a]_oo` (theory §3.2) from the FULL `𝔉^a`
    /// and the completed rotation — i.e. AFTER the first-order solve, because
    /// `𝔉^a` carries `K[P^a]` and therefore `U^a_vo`.
    ///
    /// # Errors
    /// Any block whose shape does not match the propagator's MO dimension.
    pub fn new(
        propagator: &OccVirtResponsePropagator,
        id: PerturbationId,
        rotation: Matrix,
        fock_mo: Matrix,
        overlap_mo: Matrix,
        density: Matrix,
    ) -> Result<Self> {
        let norb = propagator.num_orbitals();
        for (block, what) in [(&rotation, "U^a"), (&fock_mo, "𝔉^a"), (&overlap_mo, "𝔰^a")] {
            if block.nrows() != norb || block.ncols() != norb {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("FirstOrderLeg ({id}): {what}"),
                    expected: format!("{norb}x{norb}"),
                    actual: format!("{}x{}", block.nrows(), block.ncols()),
                });
            }
        }
        let multiplier_mo = first_order_multiplier(propagator, &fock_mo, &rotation);
        Ok(Self {
            id,
            rotation,
            fock_mo,
            overlap_mo,
            multiplier_mo,
            density,
        })
    }
}

/// `ε^a_o = [𝔉^a + U^{aᴴ}ε + εU^a]_oo` (theory §3.2), embedded in the full MO
/// layout. `ε` is diagonal, so `[U^{aᴴ}ε]_ij = U^a_ji ε_j` and
/// `[εU^a]_ij = ε_i U^a_ij` — only the `oo` block of the rotation enters.
fn first_order_multiplier(
    propagator: &OccVirtResponsePropagator,
    fock_mo: &Matrix,
    rotation: &Matrix,
) -> Matrix {
    let occupied = propagator.occupied_indices();
    let eps = &propagator.orbital_energies;
    let norb = propagator.num_orbitals();
    let mut out = Matrix::zeros(norb, norb);
    for &i in &occupied {
        for &j in &occupied {
            out[(i, j)] = fock_mo[(i, j)] + rotation[(j, i)] * eps[j] + eps[i] * rotation[(i, j)];
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The signed first-order response of a dynamic leg (theory §24.10)
// ---------------------------------------------------------------------------

/// ONE dynamic first-order leg at its SIGNED frequency, as the two halves of
/// its Casida pair (theory §24.10.1–§24.10.2).
///
/// `X` is the ket — the `e^{−iωt}` Fourier component of the occupied-column
/// rotation `U(t)` — and `Y` the bra, the `e^{−iωt}` component of `U(t)*`.
/// With `Z = (X + Y)/2` ([`Self::even`]) and `D = (X − Y)/2` ([`Self::odd`]),
/// `X = Z + D` and `Y = Z − D` whatever the parity of the perturbation. The
/// PARITY decides which half the paired equation solves and which one the
/// other Casida row returns from it:
///
/// * [`OperatorParity::Hermitian`] (time-even, a real symmetric `V` — the
///   electric field): `Z` solves `[(A+B) − ω²(A−B)⁻¹]Z = −V` and
///   `D = ω(A−B)⁻¹Z`, closed form under the crate's TD convention
///   `A − B = Δ`. Reversing the frequency keeps `Z` and flips `D`, so the bra
///   is the ket at the opposite frequency, `Y(ω) = +X(−ω)`.
/// * [`OperatorParity::AntiHermitian`] (time-odd, `V = iM` with the imaginary
///   unit factored out — a magnetic dipole): the roles of `(A+B)` and `(A−B)`
///   SWAP. `D` solves `[(A−B) − ω²(A+B)⁻¹]D = −M` and `Z = ω(A+B)⁻¹D`, a
///   STATIC coupled solve rather than a closed form; reversing the frequency
///   keeps `D` and flips `Z`, so `Y(ω) = −X(−ω)`.
///
/// In both cases the symmetric density a leg drives is `C(Zf + fZᵀ)Cᵀ` and
/// the antisymmetric one `C(Df − fDᵀ)Cᵀ`; the TD kernel sees only the first.
/// The `2n+1` / `2n+2` assemblies substitute [`Self::ket`] for every `U^x`
/// of theory §4/§6 and [`Self::bra`]ᵀ for every `U^{xᴴ}` (theory (24.16)).
#[derive(Clone, Debug)]
pub struct SignedFirstOrder {
    /// Time-even ([`OperatorParity::Hermitian`]) or time-odd.
    pub parity: OperatorParity,
    /// The SIGNED leg frequency `ω` (Eh).
    pub omega: f64,
    /// `Z = (X + Y)/2` in the square MO layout (`vo` block).
    pub even: Matrix,
    /// `D = (X − Y)/2` in the square MO layout (`vo` block).
    pub odd: Matrix,
}

impl SignedFirstOrder {
    /// Both halves from the one the paired equation SOLVED.
    ///
    /// `partner_inverse` applies the inverse of the OTHER Casida combination:
    /// `(A−B)⁻¹` for a time-even leg (whose solved half is `Z`), `(A+B)⁻¹`
    /// for a time-odd one (whose solved half is `D`). At `ω = 0` it is not
    /// called at all — the partner half is an exact zero, not a product with
    /// zero — which is what keeps the static objects bit-identical.
    ///
    /// # Errors
    /// A non-finite frequency, a failure of `partner_inverse`, or a partner
    /// half whose shape differs from the solved one.
    pub fn from_solved(
        parity: OperatorParity,
        omega: f64,
        solved: Matrix,
        partner_inverse: &mut dyn FnMut(&Matrix) -> Result<Matrix>,
    ) -> Result<Self> {
        if !omega.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "signed first-order response: the leg frequency {omega} is not a frequency"
            )));
        }
        let partner = if omega == 0.0 {
            Matrix::zeros(solved.nrows(), solved.ncols())
        } else {
            partner_inverse(&solved)?.scaled(omega)
        };
        if partner.nrows() != solved.nrows() || partner.ncols() != solved.ncols() {
            return Err(GxtbError::DimensionMismatch {
                context: "signed first-order response: the partner half".to_string(),
                expected: format!("{}x{}", solved.nrows(), solved.ncols()),
                actual: format!("{}x{}", partner.nrows(), partner.ncols()),
            });
        }
        Ok(match parity {
            OperatorParity::Hermitian => Self {
                parity,
                omega,
                even: solved,
                odd: partner,
            },
            OperatorParity::AntiHermitian => Self {
                parity,
                omega,
                even: partner,
                odd: solved,
            },
        })
    }

    /// A time-even leg (the electric field) from its solved `Z`:
    /// `D = ωΔ⁻¹Z` on the `vo` block (theory (24.14)), `Δ_vi = ε_v − ε_i`.
    ///
    /// # Errors
    /// A non-finite frequency, a shape mismatch, or a non-positive gap.
    pub fn time_even(
        propagator: &OccVirtResponsePropagator,
        even: &Matrix,
        omega: f64,
    ) -> Result<Self> {
        Self::from_solved(
            OperatorParity::Hermitian,
            omega,
            even.clone(),
            &mut |z: &Matrix| gap_inverse(propagator, z),
        )
    }

    /// `ω = 0`: the partner half is an exact zero.
    #[must_use]
    pub fn is_static(&self) -> bool {
        self.omega == 0.0
    }

    /// The ket `X = Z + D` — what every `U^x` of the assembly takes.
    ///
    /// # Errors
    /// A shape mismatch between the halves.
    pub fn ket(&self) -> Result<Matrix> {
        let mut out = self.even.clone();
        out.add_assign(&self.odd)?;
        Ok(out)
    }

    /// The bra `Y = Z − D` — whose transpose every `U^{xᴴ}` of the assembly
    /// takes.
    ///
    /// # Errors
    /// A shape mismatch between the halves.
    pub fn bra(&self) -> Result<Matrix> {
        let mut out = self.even.clone();
        out.add_scaled_assign(&self.odd, -1.0)?;
        Ok(out)
    }

    /// The same leg at `−ω`: `(Z, −D)` for a time-even leg, `(−Z, D)` for a
    /// time-odd one (theory §24.10.2). Its ket is then `±` this leg's bra.
    #[must_use]
    pub fn at_negated_frequency(&self) -> Self {
        match self.parity {
            OperatorParity::Hermitian => Self {
                parity: self.parity,
                omega: -self.omega,
                even: self.even.clone(),
                odd: self.odd.scaled(-1.0),
            },
            OperatorParity::AntiHermitian => Self {
                parity: self.parity,
                omega: -self.omega,
                even: self.even.scaled(-1.0),
                odd: self.odd.clone(),
            },
        }
    }
}

/// `Δ⁻¹M` on the `vo` block (`Δ_vi = ε_v − ε_i`), zero elsewhere — the
/// `(A−B)⁻¹` of the crate's TD convention.
///
/// # Errors
/// A shape mismatch, or a non-positive / non-finite orbital-energy gap (the
/// paired form is then not a congruence of `Ω − ω²`).
pub fn gap_inverse(propagator: &OccVirtResponsePropagator, m: &Matrix) -> Result<Matrix> {
    let norb = propagator.num_orbitals();
    if m.nrows() != norb || m.ncols() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "gap_inverse: the vo block".to_string(),
            expected: format!("{norb}x{norb}"),
            actual: format!("{}x{}", m.nrows(), m.ncols()),
        });
    }
    let eps = &propagator.orbital_energies;
    let mut out = Matrix::zeros(norb, norb);
    for &v in propagator.virtuals() {
        for &i in propagator.occupied() {
            let gap = eps[v] - eps[i];
            if !(gap > 0.0) || !gap.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "gap_inverse: the orbital-energy gap {i} -> {v} is {gap} Eh; (A-B) = Delta \
                     must be strictly positive for the odd half of a dynamic leg"
                )));
            }
            out[(v, i)] = m[(v, i)] / gap;
        }
    }
    Ok(out)
}

/// ONE dynamic first-order leg on a collinear OPEN shell, as the per-spin
/// halves of its STACKED Casida pair (theory §24.11.2): `[α, β]`, each a
/// [`SignedFirstOrder`] of its own channel.
///
/// The partner inverse acts on the SPIN PAIR, never spin by spin. For a
/// time-even leg it is `(A−B)⁻¹ = (Δ^α)⁻¹ ⊕ (Δ^β)⁻¹`, which is diagonal in
/// spin under the crate's TD convention, so a per-spin closed form would
/// do ([`time_even_unrestricted`] is exactly that); for a time-odd leg it is
/// the COUPLED static UCPHF inverse `(A+B)⁻¹`, whose `α` block depends on
/// the solved half of `β` — the kernel couples the channels through the
/// even half `Z` of both parities (theory (24.28)). Taking the pair is what
/// keeps the constructor right for both.
///
/// At `ω = 0` the partner is never called and both partner halves are exact
/// zeros (the static objects stay bit-identical).
///
/// # Errors
/// A non-finite frequency, a failure of `partner_inverse`, or a partner half
/// whose shape differs from its solved half.
pub fn signed_first_order_unrestricted(
    parity: OperatorParity,
    omega: f64,
    solved: [Matrix; 2],
    partner_inverse: &mut dyn FnMut(&[Matrix; 2]) -> Result<[Matrix; 2]>,
) -> Result<[SignedFirstOrder; 2]> {
    if !omega.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "signed first-order response (open shell): the leg frequency {omega} is not a \
             frequency"
        )));
    }
    let partner: [Matrix; 2] = if omega == 0.0 {
        [
            Matrix::zeros(solved[0].nrows(), solved[0].ncols()),
            Matrix::zeros(solved[1].nrows(), solved[1].ncols()),
        ]
    } else {
        let [alpha, beta] = partner_inverse(&solved)?;
        [alpha.scaled(omega), beta.scaled(omega)]
    };
    for (spin, (p, s)) in partner.iter().zip(solved.iter()).enumerate() {
        if p.nrows() != s.nrows() || p.ncols() != s.ncols() {
            return Err(GxtbError::DimensionMismatch {
                context: format!(
                    "signed first-order response (open shell): partner half of spin {spin}"
                ),
                expected: format!("{}x{}", s.nrows(), s.ncols()),
                actual: format!("{}x{}", p.nrows(), p.ncols()),
            });
        }
    }
    let [solved_alpha, solved_beta] = solved;
    let [partner_alpha, partner_beta] = partner;
    let halves = |solved: Matrix, partner: Matrix| match parity {
        OperatorParity::Hermitian => SignedFirstOrder {
            parity,
            omega,
            even: solved,
            odd: partner,
        },
        OperatorParity::AntiHermitian => SignedFirstOrder {
            parity,
            omega,
            even: partner,
            odd: solved,
        },
    };
    Ok([
        halves(solved_alpha, partner_alpha),
        halves(solved_beta, partner_beta),
    ])
}

/// A time-even open-shell leg (the electric field) from its solved `Z^σ`:
/// `D^σ = ω(Δ^σ)⁻¹Z^σ` on each channel's `vo` block (theory (24.28)),
/// through [`signed_first_order_unrestricted`] with the spin-diagonal
/// `(A−B)⁻¹`.
///
/// # Errors
/// A non-finite frequency, a shape mismatch, or a non-positive gap.
pub fn time_even_unrestricted(
    propagators: [&OccVirtResponsePropagator; 2],
    even: [&Matrix; 2],
    omega: f64,
) -> Result<[SignedFirstOrder; 2]> {
    signed_first_order_unrestricted(
        OperatorParity::Hermitian,
        omega,
        [even[0].clone(), even[1].clone()],
        &mut |z: &[Matrix; 2]| -> Result<[Matrix; 2]> {
            Ok([
                gap_inverse(propagators[0], &z[0])?,
                gap_inverse(propagators[1], &z[1])?,
            ])
        },
    )
}

// ---------------------------------------------------------------------------
// The right-hand side
// ---------------------------------------------------------------------------

/// The fixed-projector second-order right-hand side (theory §3.3, design §4
/// the fixed-virtual-projector right-hand side).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SecondOrderRhs;

impl SecondOrderRhs {
    /// Build the `(virtual, occupied)` right-hand side of the module's
    /// equation, term for term, in the legacy `nmo × nmo` layout the unified response solver
    /// imports with [`Amplitude::from_ov_matrices`]. Every other entry is zero.
    ///
    /// The build is NOT symmetrized in `a ↔ b`: each of the six bracket pairs
    /// is written out with its own leg order, which is what makes the
    /// `U^{(ab)}_vo = U^{(ba)}_vo` gate a real test.
    ///
    /// # Errors
    /// A shape mismatch between the legs, the frozen blocks and the propagator.
    pub fn fixed_projector(
        propagator: &OccVirtResponsePropagator,
        a: &FirstOrderLeg,
        b: &FirstOrderLeg,
        overlap_ab_mo: &Matrix,
        fock_ab_known_mo: &Matrix,
    ) -> Result<Matrix> {
        let norb = propagator.num_orbitals();
        for (block, what) in [
            (overlap_ab_mo, "𝔰^{(ab)}"),
            (fock_ab_known_mo, "𝔉^{(ab)}_known"),
            (&a.rotation, "U^a"),
            (&b.rotation, "U^b"),
        ] {
            if block.nrows() != norb || block.ncols() != norb {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("SecondOrderRhs::fixed_projector: {what}"),
                    expected: format!("{norb}x{norb}"),
                    actual: format!("{}x{}", block.nrows(), block.ncols()),
                });
            }
        }
        let eps = &propagator.orbital_energies;
        // The six brackets of theory §3.3, each as one square product.
        let fock_a_rot_b = a.fock_mo.mul(&b.rotation)?;
        let fock_b_rot_a = b.fock_mo.mul(&a.rotation)?;
        let metric_a_rot_b = a.overlap_mo.mul(&b.rotation)?;
        let metric_b_rot_a = b.overlap_mo.mul(&a.rotation)?;
        let metric_a_mult_b = a.overlap_mo.mul(&b.multiplier_mo)?;
        let metric_b_mult_a = b.overlap_mo.mul(&a.multiplier_mo)?;
        let rot_a_mult_b = a.rotation.mul(&b.multiplier_mo)?;
        let rot_b_mult_a = b.rotation.mul(&a.multiplier_mo)?;

        let mut rhs = Matrix::zeros(norb, norb);
        for &i in propagator.occupied() {
            let eps_i = eps[i];
            for &v in propagator.virtuals() {
                rhs[(v, i)] = -(fock_ab_known_mo[(v, i)] - overlap_ab_mo[(v, i)] * eps_i)
                    - (fock_a_rot_b[(v, i)] + fock_b_rot_a[(v, i)])
                    + (metric_a_rot_b[(v, i)] + metric_b_rot_a[(v, i)]) * eps_i
                    + (metric_a_mult_b[(v, i)] + metric_b_mult_a[(v, i)])
                    + (rot_a_mult_b[(v, i)] + rot_b_mult_a[(v, i)]);
            }
        }
        Ok(rhs)
    }
}

// ---------------------------------------------------------------------------
// Frozen pair objects
// ---------------------------------------------------------------------------

/// The FROZEN (density-fixed) second-order ingredients of one perturbation
/// pair, in the AO basis. `None` means IDENTICALLY ZERO — a derived property
/// of the model, never "not implemented" (a missing implementation is a typed
/// error from [`frozen_pair_objects`], not a `None`).
#[derive(Clone, Debug)]
pub struct FrozenPair {
    /// `F^{(ab)}_frozen`.
    pub fock: Option<Matrix>,
    /// `S^{(ab)}`.
    pub overlap: Option<Matrix>,
    /// `F^{(a)}_P[P^b]`.
    pub fock_p_a: Option<Matrix>,
    /// `F^{(b)}_P[P^a]`.
    pub fock_p_b: Option<Matrix>,
    /// Where they came from (production assembly refuses finite differences,
    /// design §0.4).
    pub provenance: Provenance,
}

impl FrozenPair {
    /// All four objects identically zero.
    fn zero() -> Self {
        Self {
            fock: None,
            overlap: None,
            fock_p_a: None,
            fock_p_b: None,
            provenance: Provenance::Analytic,
        }
    }
}

/// `F^{(ab)}_frozen`, `S^{(ab)}`, `F^{(a)}_P[P^b]` and `F^{(b)}_P[P^a]` for one
/// perturbation pair.
///
/// **Electric field × electric field**: all four are EXACTLY zero. g-xTB
/// couples a uniform field through the Mulliken shell potential and the AES
/// atomic-dipole channel; both are LINEAR in the field and INDEPENDENT of `P`,
/// so the second field derivative of the frozen Fock, the metric response and
/// the density partner all vanish identically. The `S` half is asserted here
/// through [`Perturbation::has_overlap_response`]; the `F^{(a)}_P` half is
/// pinned by the unit test `the_field_density_partner_is_identically_zero`,
/// which asks [`Perturbation::fock_density_partner`] on a converged state.
///
/// **Every other pair** needs the Jet objects `fock([a,b])`, `overlap([a,b])`
/// and `fock_p([a],[X])`, requested from `jet` and its answer propagated
/// verbatim. An `(R, F)` pair is answered completely by a `JetFrozenAdapter`
/// carrying a `MixedFieldGeometry` (the mixed table, the proven
/// `S^{(RF)} = None`, the frozen-kernel Jet's `F^{(R)}_P[P^F]` and the proven
/// `F^{(F)}_P[P^R] = 0`); an `(R, R)` pair reaches `fock_p([R],[X])` and
/// `overlap([R, R])` but still stops at `fock([R, R])` — the frozen Fock
/// Hessian matrix, a typed nuclear frozen-Fock derivatives refusal — and the perturbation abstraction analytic adapter refuses
/// every order-2 `fock`/`overlap` (second-order frozen Jet Fock). Passing `jet = None`
/// reports the requirement without a source.
///
/// # Errors
/// The `FrozenJet` refusal for a non-field pair, or a non-analytic
/// [`Provenance`] on any of the four objects.
pub fn frozen_pair_objects(
    jet: Option<&dyn FrozenJet>,
    a: PerturbationId,
    b: PerturbationId,
    density_a: &Matrix,
    density_b: &Matrix,
) -> Result<FrozenPair> {
    if let (
        PerturbationId::ElectricField { axis: axis_a },
        PerturbationId::ElectricField { axis: axis_b },
    ) = (a, b)
    {
        assert!(
            !ElectricField::new(axis_a).has_overlap_response()
                && !ElectricField::new(axis_b).has_overlap_response(),
            "the uniform electric field grew a metric response: S^(a) and S^(ab) are no longer \
             zero and the field arm of frozen_pair_objects is wrong (theory §3.3)"
        );
        return Ok(FrozenPair::zero());
    }
    let Some(jet) = jet else {
        return Err(GxtbError::InvalidInput(format!(
            "second-order pair ({a}, {b}): the frozen objects F^(ab), S^(ab) and F^(a)_P[X] come \
             from the Jet frozen-derivative engine (FrozenJet, second-order frozen Jet Fock, design §1/§5); no \
             FrozenJet was supplied and second-order response stubs nothing with zeros"
        )));
    };
    let fock = jet.fock(&[a, b])?;
    let overlap = jet.overlap(&[a, b])?;
    let fock_p_a = jet.fock_p(&[a], &[&AoBlocks::Molecular(density_b.clone())])?;
    let fock_p_b = jet.fock_p(&[b], &[&AoBlocks::Molecular(density_a.clone())])?;
    let context = format!("second-order pair ({a}, {b}) frozen objects");
    for provenance in [
        fock.provenance,
        overlap.provenance,
        fock_p_a.provenance,
        fock_p_b.provenance,
    ] {
        provenance.require_analytic(&context)?;
    }
    Ok(FrozenPair {
        fock: Some(fock.value.as_molecular()?.clone()),
        overlap: match overlap.value {
            Some(ref blocks) => Some(blocks.as_molecular()?.clone()),
            None => None,
        },
        fock_p_a: Some(fock_p_a.value.as_molecular()?.clone()),
        fock_p_b: Some(fock_p_b.value.as_molecular()?.clone()),
        provenance: Provenance::Analytic,
    })
}

// ---------------------------------------------------------------------------
// One pair
// ---------------------------------------------------------------------------

/// The second-order response of one perturbation pair.
#[derive(Clone, Debug)]
pub struct SecondOrderResponse {
    /// The solved virtual–occupied amplitudes `U^{(ab)}_vo`.
    pub u_vo: Amplitude<f64>,
    /// The closed-form occupied–occupied block `U^{(ab)}_oo = −½T^{(ab)}_oo`
    /// (`n_occ × n_occ`).
    pub u_oo: Matrix,
    /// The FULL second-order AO density
    /// `P^{(ab)} = C(U^{(ab)}f + fU^{(ab)ᴴ} + U^afU^{bᴴ} + U^bfU^{aᴴ})Cᴴ`.
    pub p_ab: Matrix,
    /// `g[P^a, P^b]` in the AO basis — the density-bilinear (third-derivative
    /// kernel) part of `𝔉^{(ab)}`, kept because it is the ONE piece of the
    /// second-order Fock that does not depend on `U^{(ab)}_vo` and is
    /// therefore identical before and after the solve.
    ///
    /// `crate::response::assembly_2np1::second_order_pair_objects` completes
    /// `𝔉^{(ab)}` from it (`+ K[P^{(ab)}] +` the frozen blocks, in that
    /// order) instead of calling `restricted_g_bilinear` a second time on the
    /// same two densities — a bit-for-bit reuse, since it is literally the
    /// matrix this solve already built (the response-solver hygiene work, the 2n+1 assembly follow-up).
    ///
    /// The completed `𝔉^{(ab)}_known` of the right-hand side is NOT carried:
    /// it differs from the assembly's `𝔉^{(ab)}` in the density the exchange/
    /// SCC kernel is applied to (`P^{(ab)}_known` with `U^{(ab)}_vo := 0`
    /// here, the FULL `P^{(ab)}` there), so reusing it would change numbers.
    pub fock_ab_bilinear_ao: Matrix,
    /// The convergence report of this pair's solve (design §2.2).
    pub report: ResponseReport,
}

/// Solve one second-order pair on the unified response solver.
///
/// `system` must be the [`ResponseSystem`] of `propagator` (the same one the
/// first-order solves used). `frozen` supplies `F^{(ab)}_frozen`, `S^{(ab)}`
/// and the two `F^{(a)}_P` partners; `g[P^a,P^b]` and `K[P^{(ab)}_known]` are
/// built here from the production kernels.
///
/// # Errors
/// A shape mismatch, a kernel failure, or a diverging/non-finite solve. An
/// unconverged-but-finite solve is RETURNED with `report.converged = false`
/// and the `WARNING [cpscf]` line naming the pair (design §2.2).
pub fn second_order_pair_response(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
    propagator: &OccVirtResponsePropagator,
    system: &ResponseSystem<f64>,
    leg_a: &FirstOrderLeg,
    leg_b: &FirstOrderLeg,
    frozen: &FrozenPair,
) -> Result<SecondOrderResponse> {
    Ok(second_order_pair_response_at_frequency(
        generated,
        options,
        solver_config,
        propagator,
        system,
        leg_a,
        leg_b,
        frozen,
        None,
    )?
    .even)
}

/// The frequency data of a pair whose legs OSCILLATE (theory §24.10.4): the
/// signed halves of both legs and the MO scaffolding of the paired shift
/// (`S·C`, `(S·C)ᵀ` and `scale` from
/// `dynamic_polarizability::frequency_shift_scale`).
#[derive(Clone, Copy, Debug)]
pub struct SignedPair<'a> {
    /// The signed first-order response of leg `a`; its [`SignedFirstOrder::even`]
    /// must be the rotation of the `FirstOrderLeg` it is passed beside.
    pub leg_a: &'a SignedFirstOrder,
    /// The same for leg `b`.
    pub leg_b: &'a SignedFirstOrder,
    /// `S·C`.
    pub sc: &'a Matrix,
    /// `(S·C)ᵀ`.
    pub sc_t: &'a Matrix,
    /// The `ω`-independent part of the MO shift.
    pub scale: &'a Matrix,
}

impl SignedPair<'_> {
    /// The signed pair frequency `ω_a + ω_b` — the frequency the second-order
    /// object oscillates at (theory §24.3).
    #[must_use]
    pub fn omega(&self) -> f64 {
        self.leg_a.omega + self.leg_b.omega
    }
}

/// A second-order pair at its SIGNED frequency `ω_a + ω_b` (theory §24.10.4):
/// the even half the paired equation solves and the odd half the difference
/// equation returns in closed form.
#[derive(Clone, Debug)]
pub struct SignedSecondOrder {
    /// The even (cos) half: `Z^{(ab)}_vo` solved from (24.21) — the paired
    /// operator at `(ω_a + ω_b)²` on the fixed-projector right-hand side of
    /// the EVEN legs, with `P^{(ab)}_known` carrying `−(D_a f D_bᵀ + D_b f D_aᵀ)`,
    /// PLUS the odd source line — the closed-form `Z^{(ab)}_oo = −½ sym T`,
    /// and `p_ab` the SYMMETRIC second-order density (the one the kernel
    /// sees).
    pub even: SecondOrderResponse,
    /// The odd (sin) half `D^{(ab)}` in the square MO layout: the closed-form
    /// `vo` block of (24.20) and the ANTISYMMETRIC `oo` block `−½ antisym T`
    /// of (24.22). Exactly zero for a pair of static legs.
    pub odd_rotation: Matrix,
    /// The signed pair frequency `ω_a + ω_b`.
    pub omega: f64,
}

impl SignedSecondOrder {
    /// The full ket rotation `U^{(ab)} = Z^{(ab)} + D^{(ab)}` (occupied
    /// columns), given the square even rotation (`oo` closed form + solved
    /// `vo`).
    ///
    /// # Errors
    /// A shape mismatch.
    pub fn ket(&self, even_rotation: &Matrix) -> Result<Matrix> {
        let mut out = even_rotation.clone();
        out.add_assign(&self.odd_rotation)?;
        Ok(out)
    }

    /// The bra rotation `Ū^{(ab)} = Z^{(ab)} − D^{(ab)}`.
    ///
    /// # Errors
    /// A shape mismatch.
    pub fn bra(&self, even_rotation: &Matrix) -> Result<Matrix> {
        let mut out = even_rotation.clone();
        out.add_scaled_assign(&self.odd_rotation, -1.0)?;
        Ok(out)
    }
}

/// [`second_order_pair_response`] at the pair's SIGNED frequency, with its
/// odd sector (theory §24.10.4, signed dynamic-response legs).
///
/// A second-order response oscillates at the SUM of its two legs, so its
/// operator carries `−(ω_a + ω_b)²Δ⁻¹` (theory §24.1). That shift is NOT
/// the whole difference from a static pair: the legs enter the pair through
/// their kets `X = Z + D` and bras `Y = Z − D`, so the right-hand side sees
/// `−(D_a f D_bᵀ + D_b f D_aᵀ)` in `P^{(ab)}_known` and in `T^{(ab)}_oo`, and
/// the half-difference of the ket and bra equations
///
/// ```text
///   Δ D^{(ab)} = (ω_a + ω_b) Z^{(ab)} + y,
///   y = −𝔉^a_vv D_b − 𝔉^b_vv D_a + D_a ε^b_o + D_b ε^a_o          (24.20)
/// ```
///
/// substituted into the half-sum puts the source line `(ω_a + ω_b)Δ⁻¹y` on
/// the right-hand side (24.21). Before signed dynamic-response legs the pair was solved without
/// the odd sector at all, which is the `O(ω²)` defect theory §24.9 records.
///
/// `signed = None` is the STATIC pair, bit-identical to the previous single
/// path; so is a `Some` whose two legs are both static (`ω = 0` SKIPS every
/// term instead of adding exact zeros). A pair at ZERO total frequency with
/// dynamic legs (the `(−ω, ω)` pairs of the optical Kerr effect) is NOT
/// static: its shift vanishes, its `DD` terms and its odd half `Δ⁻¹y` do not.
///
/// # Errors
/// As [`second_order_pair_response`], plus: a time-odd leg (the `(F, F)`
/// odd sector is derived for two TIME-EVEN legs; a time-odd leg makes the
/// pair itself time-odd and its solved half the `D` one),
/// a leg carrying a metric response, or a signed leg whose even half is not
/// the rotation of the `FirstOrderLeg` beside it.
#[allow(clippy::too_many_arguments)]
pub fn second_order_pair_response_at_frequency(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
    propagator: &OccVirtResponsePropagator,
    system: &ResponseSystem<f64>,
    leg_a: &FirstOrderLeg,
    leg_b: &FirstOrderLeg,
    frozen: &FrozenPair,
    signed: Option<SignedPair<'_>>,
) -> Result<SignedSecondOrder> {
    second_order_pair_response_time_odd(
        generated,
        options,
        solver_config,
        propagator,
        system,
        leg_a,
        leg_b,
        frozen,
        signed,
        None,
    )
}

/// [`second_order_pair_response_at_frequency`] with the time-odd exchange
/// (`response::time_odd_exchange`): the pair's odd sector uses
/// `(A−B) = Δ + K⁻`, and the antisymmetric first- and second-order Focks and
/// the charge dependence of the odd energy enter both halves of the
/// equation. A static pair, or `None`, is the real-symmetric route.
#[allow(clippy::too_many_arguments)]
pub(crate) fn second_order_pair_response_time_odd(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
    propagator: &OccVirtResponsePropagator,
    system: &ResponseSystem<f64>,
    leg_a: &FirstOrderLeg,
    leg_b: &FirstOrderLeg,
    frozen: &FrozenPair,
    signed: Option<SignedPair<'_>>,
    time_odd: Option<&crate::response::time_odd_exchange::OddPair<'_>>,
) -> Result<SignedSecondOrder> {
    let norb = propagator.num_orbitals();
    let Some(signed) = signed.filter(|s| !(s.leg_a.is_static() && s.leg_b.is_static())) else {
        let (even, _) = pair_response_inner(
            generated,
            options,
            solver_config,
            propagator,
            system,
            leg_a,
            leg_b,
            frozen,
            None,
            OddSector::Absent,
        )?;
        return Ok(SignedSecondOrder {
            even,
            odd_rotation: Matrix::zeros(norb, norb),
            omega: 0.0,
        });
    };
    for (leg, half, name) in [(leg_a, signed.leg_a, "a"), (leg_b, signed.leg_b, "b")] {
        if half.parity != OperatorParity::Hermitian {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "the second order of a TIME-ODD dynamic leg ({}, leg {name}). Theory 24.10.4 \
                     derives the odd sector of a pair of TIME-EVEN legs, where the pair is \
                     time-even too and its solved half is Z; a time-odd leg makes the pair \
                     time-odd, its solved half D and its partner half an (A+B)^-1 solve",
                    leg.id
                ),
                stage: "time-odd second-order dynamic response (theory section 24.10)"
                    .to_string(),
            });
        }
        let metric = leg.overlap_mo.max_abs();
        if metric != 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "signed second order: leg {name} ({}) carries a metric response (max |s| = \
                 {metric:.3e}); theory 24.10.4 is written for two field legs, whose metric is \
                 identically zero (a static leg with a metric is \
                 second_order_pair_response_static_dynamic's)",
                leg.id
            )));
        }
        for (m, what) in [(&half.even, "Z"), (&half.odd, "D")] {
            if m.nrows() != norb || m.ncols() != norb {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("signed second order: {what} of leg {name}"),
                    expected: format!("{norb}x{norb}"),
                    actual: format!("{}x{}", m.nrows(), m.ncols()),
                });
            }
        }
        for &v in propagator.virtuals() {
            for &i in propagator.occupied() {
                if half.even[(v, i)].to_bits() != leg.rotation[(v, i)].to_bits() {
                    return Err(GxtbError::InvalidInput(format!(
                        "signed second order: the even half of leg {name} ({}) is not the \
                         rotation of the FirstOrderLeg passed beside it (element ({v}, {i}): \
                         {:.6e} against {:.6e}); the two must be the same Z",
                        leg.id,
                        half.even[(v, i)],
                        leg.rotation[(v, i)]
                    )));
                }
            }
        }
    }
    let omega = signed.omega();
    let shift = if omega == 0.0 {
        None
    } else {
        Some((omega * omega, signed.sc, signed.sc_t, signed.scale))
    };
    let (even, odd) = pair_response_inner(
        generated,
        options,
        solver_config,
        propagator,
        system,
        leg_a,
        leg_b,
        frozen,
        shift,
        OddSector::DynamicDynamic {
            d_a: &signed.leg_a.odd,
            d_b: &signed.leg_b.odd,
            omega,
            time_odd,
        },
    )?;
    let odd_rotation = odd.ok_or_else(|| {
        GxtbError::InvalidInput(
            "signed second order: the odd sector was requested but not built".to_string(),
        )
    })?;
    Ok(SignedSecondOrder {
        even,
        odd_rotation,
        omega,
    })
}

/// The KET second-order Lagrange multiplier `ε^{(ab)}_o` of a pair at its
/// signed frequency (theory (24.23)), embedded in the square MO layout (`oo`
/// block only).
///
/// It is the `λ_aλ_b` Fourier component of `ε_o(t) = C_oᴴFC_o − iC_oᴴSĊ_o`
/// with every `U` a ket and every `Uᴴ` a bra:
///
/// ```text
///   ε^{(ab)} = [ 𝔉^{(ab)} + Ū^{(ab)ᵀ}ε + εU^{(ab)} + Y_aᵀ𝔉^b + 𝔉^bX_a + Y_bᵀ𝔉^a + 𝔉^aX_b
///                + Y_aᵀεX_b + Y_bᵀεX_a ]_oo
///              − (ω_a + ω_b) U^{(ab)}_oo − [ω_b Y_aᵀX_b + ω_a Y_bᵀX_a]_oo .
/// ```
///
/// Its SYMMETRIC part is even under reversing both frequencies and its
/// ANTISYMMETRIC part odd (`ε^{(ab)}(−ω) = ε^{(ab)}(ω)ᵀ`, theory §24.10.4 —
/// an identity of the gauge `U^{(ab)}_oo = −½T^{(ab)}_oo`, pinned by a unit
/// test). For two static legs it is the static Hermitian form of
/// `assembly_2np1::second_order_multiplier` BIT for bit: the terms are summed
/// in its order and the frequency terms are skipped at zero.
///
/// `even_rotation` is `Z^{(ab)}` (closed-form `oo` + solved `vo`),
/// `odd_rotation` is `D^{(ab)}` and `fock_ab_mo` the FULL `𝔉^{(ab)}` (built
/// from the symmetric `P^{(ab)}`).
///
/// # Errors
/// A shape mismatch.
#[allow(clippy::too_many_arguments)]
pub fn signed_second_order_multiplier(
    propagator: &OccVirtResponsePropagator,
    leg_a: &FirstOrderLeg,
    signed_a: &SignedFirstOrder,
    leg_b: &FirstOrderLeg,
    signed_b: &SignedFirstOrder,
    even_rotation: &Matrix,
    odd_rotation: &Matrix,
    fock_ab_mo: &Matrix,
) -> Result<Matrix> {
    let eps = &propagator.orbital_energies;
    let mut ket = even_rotation.clone();
    ket.add_assign(odd_rotation)?;
    let mut bra = even_rotation.clone();
    bra.add_scaled_assign(odd_rotation, -1.0)?;
    let (x_a, y_a) = (signed_a.ket()?, signed_a.bra()?);
    let (x_b, y_b) = (signed_b.ket()?, signed_b.bra()?);
    // Ū^{(ab)ᵀ}ε = (εŪ^{(ab)})ᵀ and εU^{(ab)}: ε sits on the ROW index.
    let mut e = scale_rows_by(&bra, eps).transpose();
    e.add_assign(&scale_rows_by(&ket, eps))?;
    e.add_assign(&y_a.transpose().mul(&leg_b.fock_mo)?)?;
    e.add_assign(&leg_b.fock_mo.mul(&x_a)?)?;
    e.add_assign(&y_b.transpose().mul(&leg_a.fock_mo)?)?;
    e.add_assign(&leg_a.fock_mo.mul(&x_b)?)?;
    e.add_assign(fock_ab_mo)?;
    e.add_assign(&y_a.transpose().mul(&scale_rows_by(&x_b, eps))?)?;
    e.add_assign(&y_b.transpose().mul(&scale_rows_by(&x_a, eps))?)?;
    // The time-derivative term −iC_oᴴSĊ_o at e^{−i(ω_a+ω_b)t}.
    let omega = signed_a.omega + signed_b.omega;
    if omega != 0.0 {
        e.add_scaled_assign(&ket, -omega)?;
    }
    if signed_b.omega != 0.0 {
        e.add_scaled_assign(&y_a.transpose().mul(&x_b)?, -signed_b.omega)?;
    }
    if signed_a.omega != 0.0 {
        e.add_scaled_assign(&y_b.transpose().mul(&x_a)?, -signed_a.omega)?;
    }
    let occupied = propagator.occupied_indices();
    let mut out = Matrix::zeros(e.nrows(), e.ncols());
    for &i in &occupied {
        for &j in &occupied {
            out[(i, j)] = e[(i, j)];
        }
    }
    Ok(out)
}

/// `diag(d) · M`.
fn scale_rows_by(m: &Matrix, d: &[f64]) -> Matrix {
    let mut out = m.clone();
    for r in 0..out.nrows() {
        for c in 0..out.ncols() {
            out[(r, c)] *= d[r];
        }
    }
    out
}

/// A static–dynamic pair WITH its odd (sin) sector (theory §27.2).
#[derive(Clone, Debug)]
pub struct StaticDynamicSecondOrder {
    /// The even (cos) second order: `Û_Z` solved from (27.8) — the shifted
    /// operator on the static right-hand side PLUS the odd source line —
    /// and the full second-order density `P^{(Ra)}`.
    pub even: SecondOrderResponse,
    /// `Û_D`, the odd second-order rotation in the full MO layout: the
    /// closed-form `vo` block of (27.7) and the ANTISYMMETRIC `oo` block of
    /// (27.9). Its symmetric `oo` part is gauge and is left zero.
    pub odd_rotation: Matrix,
}

/// The second-order response of a STATIC leg `a` (`U^a`, `𝔉^a`, `𝔰^a`,
/// `ε^a_o`) and a DYNAMIC leg `b` at `ω` (`Z_b`, `𝔉^b = Cᴴ(V_b + K[P^b])C`,
/// `𝔰^b = 0`) with its odd half `D_b = ωΔ⁻¹Z_b`, theory §27.2.
///
/// The even equation is (27.8): the paired operator `Δ + K − ω²Δ⁻¹` on the
/// left, and on the right §3.3's fixed-projector build PLUS the terms that
/// exist only because the dynamic leg satisfies the static first-order
/// equation up to `ωD_b`:
///
/// ```text
///   ω 𝔰^a_vv D_b + ωΔ⁻¹[ ω 𝔰^a_vv Z_b − 𝔉^a_vv D_b + (𝔰^a_vv D_b) ε_o + D_b ε^a_o ].
/// ```
///
/// The odd rotation is closed form once `Û_Z` is known, (27.7) and (27.9).
/// [`second_order_pair_response_at_frequency`] is the `(F(ω_a), F(ω_b))`
/// sibling (both legs dynamic, no metric; theory §24.10.4, signed dynamic-response legs):
/// with its leg `a` static it reduces to this function at `𝔰^a = 0`, which
/// is a gate of that module.
///
/// `shift` is `(ω, S·C, (S·C)ᵀ, scale)` — the FREQUENCY, not its square —
/// and `odd_dynamic` is `D_b` in the full MO layout (only its `vo` block is
/// read).
///
/// # Errors
/// A dynamic leg carrying a metric (`𝔰^b ≠ 0`, not a field leg); a shape
/// mismatch; everything the paired solve refuses.
#[allow(clippy::too_many_arguments)]
pub fn second_order_pair_response_static_dynamic(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
    propagator: &OccVirtResponsePropagator,
    system: &ResponseSystem<f64>,
    leg_static: &FirstOrderLeg,
    leg_dynamic: &FirstOrderLeg,
    frozen: &FrozenPair,
    shift: (f64, &Matrix, &Matrix, &Matrix),
    odd_dynamic: &Matrix,
) -> Result<StaticDynamicSecondOrder> {
    let (omega, sc, sc_t, scale) = shift;
    if !(omega.is_finite() && omega >= 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "static-dynamic second order: the frequency must be finite and non-negative, got \
             {omega}"
        )));
    }
    let norb = propagator.num_orbitals();
    if odd_dynamic.nrows() != norb || odd_dynamic.ncols() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "static-dynamic second order: the odd amplitude D_b".to_string(),
            expected: format!("{norb}x{norb}"),
            actual: format!("{}x{}", odd_dynamic.nrows(), odd_dynamic.ncols()),
        });
    }
    let metric = (0..norb)
        .flat_map(|r| (0..norb).map(move |c| (r, c)))
        .fold(0.0_f64, |m, (r, c)| {
            m.max(leg_dynamic.overlap_mo[(r, c)].abs())
        });
    if metric != 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "static-dynamic second order: the dynamic leg {} carries a metric response \
             (max |s^b| = {metric:.3e}); theory 27.2 is written for a field leg, whose metric \
             is identically zero",
            leg_dynamic.id
        )));
    }
    let (even, odd) = pair_response_inner(
        generated,
        options,
        solver_config,
        propagator,
        system,
        leg_static,
        leg_dynamic,
        frozen,
        Some((omega * omega, sc, sc_t, scale)),
        OddSector::StaticDynamic {
            d_b: odd_dynamic,
            omega,
        },
    )?;
    let odd_rotation = odd.ok_or_else(|| {
        GxtbError::InvalidInput(
            "static-dynamic second order: the odd sector was requested but not built".to_string(),
        )
    })?;
    Ok(StaticDynamicSecondOrder { even, odd_rotation })
}

/// The odd-source objects of a static–dynamic pair (theory §27.2), all on
/// the `(v, i)` block: `sz = 𝔰^a_vv Z_b`, `sd = 𝔰^a_vv D_b`,
/// `y = −𝔉^a_vv D_b + sd ε_o + D_b ε^a_o`, and the right-hand-side line
/// `ω sd + ωΔ⁻¹(ω sz + y)`.
struct OddSource {
    sz: Matrix,
    y: Matrix,
    rhs_extra: Matrix,
}

fn odd_source(
    propagator: &OccVirtResponsePropagator,
    leg_static: &FirstOrderLeg,
    leg_dynamic: &FirstOrderLeg,
    d_b: &Matrix,
    omega: f64,
) -> Result<OddSource> {
    let norb = propagator.num_orbitals();
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let eps = &propagator.orbital_energies;
    let mut sz = Matrix::zeros(norb, norb);
    let mut y = Matrix::zeros(norb, norb);
    let mut rhs_extra = Matrix::zeros(norb, norb);
    for &v in &virtuals {
        for &i in &occupied {
            let mut sz_vi = 0.0;
            let mut sd_vi = 0.0;
            let mut fd_vi = 0.0;
            for &w in &virtuals {
                sz_vi += leg_static.overlap_mo[(v, w)] * leg_dynamic.rotation[(w, i)];
                sd_vi += leg_static.overlap_mo[(v, w)] * d_b[(w, i)];
                fd_vi += leg_static.fock_mo[(v, w)] * d_b[(w, i)];
            }
            let mut de_vi = 0.0;
            for &j in &occupied {
                de_vi += d_b[(v, j)] * leg_static.multiplier_mo[(j, i)];
            }
            let gap = eps[v] - eps[i];
            if !(gap > 0.0) || !gap.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "static-dynamic second order: the orbital-energy gap {i} -> {v} is {gap} Eh; \
                     the odd sector divides by it"
                )));
            }
            let y_vi = -fd_vi + sd_vi * eps[i] + de_vi;
            sz[(v, i)] = sz_vi;
            y[(v, i)] = y_vi;
            rhs_extra[(v, i)] = omega * sd_vi + omega / gap * (omega * sz_vi + y_vi);
        }
    }
    Ok(OddSource { sz, y, rhs_extra })
}

/// (27.7) and (27.9): `Û_D` from the solved even amplitude.
fn odd_rotation(
    propagator: &OccVirtResponsePropagator,
    leg_static: &FirstOrderLeg,
    d_b: &Matrix,
    source: &OddSource,
    solved_even: &Matrix,
    omega: f64,
) -> Matrix {
    let norb = propagator.num_orbitals();
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let eps = &propagator.orbital_energies;
    let mut out = Matrix::zeros(norb, norb);
    for &v in &virtuals {
        for &i in &occupied {
            let gap = eps[v] - eps[i];
            out[(v, i)] =
                (omega * (source.sz[(v, i)] + solved_even[(v, i)]) + source.y[(v, i)]) / gap;
        }
    }
    for &i in &occupied {
        for &j in &occupied {
            let mut value = 0.0;
            for &v in &virtuals {
                let w_vi = leg_static.rotation[(v, i)] + leg_static.overlap_mo[(v, i)];
                let w_vj = leg_static.rotation[(v, j)] + leg_static.overlap_mo[(v, j)];
                value += w_vi * d_b[(v, j)] - w_vj * d_b[(v, i)];
            }
            out[(i, j)] = -0.5 * value;
        }
    }
    out
}

/// Which odd (sin) sector a pair solve carries.
#[derive(Clone, Copy)]
enum OddSector<'a> {
    /// A static pair: no odd sector.
    Absent,
    /// Theory §27.2: leg `a` static (with its metric), leg `b` dynamic with
    /// odd half `d_b` at `omega`.
    StaticDynamic { d_b: &'a Matrix, omega: f64 },
    /// Theory §24.10.4: both legs time-even and metric-free, odd halves
    /// `d_a`, `d_b`, pair frequency `omega = ω_a + ω_b` (possibly zero).
    DynamicDynamic {
        d_a: &'a Matrix,
        d_b: &'a Matrix,
        omega: f64,
        /// The time-odd exchange objects of the pair (restricted only).
        time_odd: Option<&'a crate::response::time_odd_exchange::OddPair<'a>>,
    },
}

/// `y` of (24.20) on the `(v, i)` block:
/// `y = −𝔉^a_vv D_b − 𝔉^b_vv D_a + D_a ε^b_o + D_b ε^a_o`.
fn dynamic_odd_source(
    propagator: &OccVirtResponsePropagator,
    leg_a: &FirstOrderLeg,
    leg_b: &FirstOrderLeg,
    d_a: &Matrix,
    d_b: &Matrix,
) -> Matrix {
    let norb = propagator.num_orbitals();
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let mut y = Matrix::zeros(norb, norb);
    for &v in &virtuals {
        for &i in &occupied {
            let mut value = 0.0;
            for &w in &virtuals {
                value -= leg_a.fock_mo[(v, w)] * d_b[(w, i)];
                value -= leg_b.fock_mo[(v, w)] * d_a[(w, i)];
            }
            for &j in &occupied {
                value += d_a[(v, j)] * leg_b.multiplier_mo[(j, i)];
                value += d_b[(v, j)] * leg_a.multiplier_mo[(j, i)];
            }
            y[(v, i)] = value;
        }
    }
    y
}

/// (24.20) and (24.22): `D^{(ab)}` from the solved even amplitude — the `vo`
/// block `Δ⁻¹[(ω_a + ω_b)Z^{(ab)} + y]` and the antisymmetric `oo` block
/// `−½(Z_aᵀD_b − D_bᵀZ_a + Z_bᵀD_a − D_aᵀZ_b)`.
#[allow(clippy::too_many_arguments)]
fn dynamic_odd_rotation(
    propagator: &OccVirtResponsePropagator,
    leg_a: &FirstOrderLeg,
    leg_b: &FirstOrderLeg,
    d_a: &Matrix,
    d_b: &Matrix,
    y: &Matrix,
    solved_even: &Matrix,
    omega: f64,
) -> Result<Matrix> {
    let norb = propagator.num_orbitals();
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let eps = &propagator.orbital_energies;
    let mut out = Matrix::zeros(norb, norb);
    for &v in &virtuals {
        for &i in &occupied {
            let gap = eps[v] - eps[i];
            if !(gap > 0.0) || !gap.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "signed second order: the orbital-energy gap {i} -> {v} is {gap} Eh; the \
                     odd sector divides by it"
                )));
            }
            out[(v, i)] = (omega * solved_even[(v, i)] + y[(v, i)]) / gap;
        }
    }
    let mut antisym = leg_a.rotation.transpose().mul(d_b)?;
    antisym.add_scaled_assign(&d_b.transpose().mul(&leg_a.rotation)?, -1.0)?;
    antisym.add_assign(&leg_b.rotation.transpose().mul(d_a)?)?;
    antisym.add_scaled_assign(&d_a.transpose().mul(&leg_b.rotation)?, -1.0)?;
    for &i in &occupied {
        for &j in &occupied {
            out[(i, j)] = -0.5 * antisym[(i, j)];
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn pair_response_inner(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
    propagator: &OccVirtResponsePropagator,
    system: &ResponseSystem<f64>,
    leg_a: &FirstOrderLeg,
    leg_b: &FirstOrderLeg,
    frozen: &FrozenPair,
    shift: Option<(f64, &Matrix, &Matrix, &Matrix)>,
    odd_sector: OddSector<'_>,
) -> Result<(SecondOrderResponse, Option<Matrix>)> {
    let norb = propagator.num_orbitals();
    let occupied = propagator.occupied_indices();
    let coefficients = propagator.orbital_coefficients.clone();
    let occupations = propagator.occupations.to_vec();
    let label = pair_label(leg_a.id, leg_b.id);

    // 𝔰^{(ab)} in the MO basis (zero when the pair moves no metric).
    let overlap_ab_mo = match frozen.overlap.as_ref() {
        Some(s_ab) => propagator.fock_to_mo(s_ab)?,
        None => Matrix::zeros(norb, norb),
    };

    // theory §3.1: the closed-form occupied block.
    let mut t_ab = ParallelTransport::second_order::<f64>(
        &overlap_ab_mo,
        &leg_a.rotation,
        &leg_b.rotation,
        &leg_a.overlap_mo,
        &leg_b.overlap_mo,
    )?;
    // Two dynamic legs (theory (24.22)): T = Y_aᵀX_b + Y_bᵀX_a, whose
    // SYMMETRIC half — the one Z^{(ab)}_oo takes — is the Z-leg T above minus
    // D_aᵀD_b + D_bᵀD_a; the D-cross terms are its antisymmetric half and go
    // to the odd rotation. And the symmetric P^{(ab)}_UU carries the same
    // minus: sym(X_a f Y_bᵀ + X_b f Y_aᵀ) = Z_a f Z_bᵀ + Z_b f Z_aᵀ − D_a f D_bᵀ − D_b f D_aᵀ.
    let odd_pair_density = match odd_sector {
        OddSector::DynamicDynamic { d_a, d_b, .. } => {
            t_ab.add_scaled_assign(&d_a.transpose().mul(d_b)?, -1.0)?;
            t_ab.add_scaled_assign(&d_b.transpose().mul(d_a)?, -1.0)?;
            Some(second_order_density(
                &coefficients,
                &occupations,
                &Matrix::zeros(norb, norb),
                d_a,
                d_b,
            )?)
        }
        OddSector::Absent | OddSector::StaticDynamic { .. } => None,
    };
    let u_oo = ParallelTransport::second_order_occupied::<f64>(&t_ab, &occupied);

    // P^{(ab)}_known: the second-order density with U^{(ab)}_vo := 0.
    let mut rotation_known = Matrix::zeros(norb, norb);
    for (r, &i) in occupied.iter().enumerate() {
        for (c, &j) in occupied.iter().enumerate() {
            rotation_known[(i, j)] = u_oo[(r, c)];
        }
    }
    let mut density_known = second_order_density(
        &coefficients,
        &occupations,
        &rotation_known,
        &leg_a.rotation,
        &leg_b.rotation,
    )?;
    if let Some(odd_density) = odd_pair_density.as_ref() {
        density_known.add_scaled_assign(odd_density, -1.0)?;
    }

    // 𝔉^{(ab)}_known = Cᴴ(F^{(ab)}_frozen + F^{(a)}_P[P^b] + F^{(b)}_P[P^a]
    //                     + g[P^a,P^b] + K[P^{(ab)}_known])C.
    let fock_ab_bilinear_ao = restricted_g_bilinear(
        &generated.electronic_state,
        &generated.scc_potential,
        options,
        &leg_a.density,
        &leg_b.density,
    )?;
    let mut fock_ab_known_ao = fock_ab_bilinear_ao.clone();
    let kernel_known = cpscf_analytic_kernel_apply(
        &generated.electronic_state,
        &mut generated.scc_potential,
        options,
        &density_known,
    )?;
    fock_ab_known_ao.add_assign(&kernel_known)?;
    for block in [
        frozen.fock.as_ref(),
        frozen.fock_p_a.as_ref(),
        frozen.fock_p_b.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        fock_ab_known_ao.add_assign(block)?;
    }
    let time_odd = match odd_sector {
        OddSector::DynamicDynamic { time_odd, .. } => time_odd,
        _ => None,
    };
    if let Some(pair) = time_odd {
        fock_ab_known_ao.add_assign(&pair.symmetric_fock_ao)?;
    }
    let fock_ab_known_mo = propagator.fock_to_mo(&fock_ab_known_ao)?;

    let mut rhs = SecondOrderRhs::fixed_projector(
        propagator,
        leg_a,
        leg_b,
        &overlap_ab_mo,
        &fock_ab_known_mo,
    )?;
    // The odd source line: (27.8) for a static–dynamic pair, (24.21) for two
    // dynamic legs. Absent for a static pair.
    let (static_dynamic, dynamic_dynamic) = match odd_sector {
        OddSector::Absent => (None, None),
        OddSector::StaticDynamic { d_b, omega } => {
            let source = odd_source(propagator, leg_a, leg_b, d_b, omega)?;
            rhs.add_assign(&source.rhs_extra)?;
            (Some((source, d_b, omega)), None)
        }
        OddSector::DynamicDynamic {
            d_a,
            d_b,
            omega,
            time_odd,
        } => {
            let mut y = dynamic_odd_source(propagator, leg_a, leg_b, d_a, d_b);
            match time_odd {
                None => {
                    // (ω_a + ω_b)Δ⁻¹y — skipped, not added as a zero, at a
                    // pair frequency of zero.
                    if omega != 0.0 {
                        rhs.add_assign(&gap_inverse(propagator, &y)?.scaled(omega))?;
                    }
                }
                Some(pair) => {
                    rhs.add_assign(&pair.even_source(propagator)?)?;
                    y.add_assign(&pair.odd_source(propagator)?)?;
                    if omega != 0.0 {
                        rhs.add_assign(&pair.odd.solve_channel(pair.channel, &y)?.scaled(omega))?;
                    }
                }
            }
            (None, Some((y, d_a, d_b, omega)))
        }
    };
    let amplitudes = Amplitude::from_ov_matrices(system, &[&rhs])?;

    let solution = {
        let state = &generated.electronic_state;
        let potential = &mut generated.scc_potential;
        let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            let dp_ao = dp.single()?;
            let mut image = cpscf_analytic_kernel_apply(state, potential, options, dp_ao)?;
            // The frequency term of the paired form, present only for a
            // second-order object that oscillates (theory §24.1). A static
            // pair SKIPS it, so nothing about the static route changes.
            if let Some((omega_squared, sc, sc_t, scale)) = shift {
                match time_odd {
                    Some(pair) => image.add_assign(
                        &pair.odd.frequency_shift_ao(omega_squared, &[dp_ao])?[0],
                    )?,
                    None => image.add_assign(
                        &crate::response::dynamic_polarizability::frequency_shift_ao(
                            sc,
                            sc_t,
                            scale,
                            omega_squared,
                            dp_ao,
                        )?,
                    )?,
                }
            }
            Ok(Density::restricted(image))
        };
        solver::solve(
            system,
            &mut solver_kernel,
            &amplitudes,
            &label,
            solver_config,
        )?
    };
    let mut report = ResponseReport::new();
    report.absorb(&solution);

    // The completed second-order rotation: closed-form oo + solved vo.
    let solved = solution.amplitudes.to_ov_matrices(system)?.remove(0);
    let mut rotation_full = rotation_known;
    for &v in propagator.virtuals() {
        for &i in &occupied {
            rotation_full[(v, i)] = solved[(v, i)];
        }
    }
    let mut p_ab = second_order_density(
        &coefficients,
        &occupations,
        &rotation_full,
        &leg_a.rotation,
        &leg_b.rotation,
    )?;
    if let Some(odd_density) = odd_pair_density.as_ref() {
        p_ab.add_scaled_assign(odd_density, -1.0)?;
    }
    let odd_rotation_full = match (static_dynamic, dynamic_dynamic) {
        (Some((source, d_b, omega)), _) => Some(odd_rotation(
            propagator, leg_a, d_b, &source, &solved, omega,
        )),
        (None, Some((y, d_a, d_b, omega))) => {
            let mut rotation = dynamic_odd_rotation(
                propagator, leg_a, leg_b, d_a, d_b, &y, &solved, omega,
            )?;
            if let Some(pair) = time_odd {
                // D_vo = (Δ + K⁻)⁻¹[(ω_a + ω_b)Z + y + y_A − a_known].
                let mut source = y.clone();
                for &v in propagator.virtuals() {
                    for &i in &occupied {
                        source[(v, i)] += omega * solved[(v, i)];
                    }
                }
                let d_vo = pair.odd.solve_channel(pair.channel, &source)?;
                for &v in propagator.virtuals() {
                    for &i in &occupied {
                        rotation[(v, i)] = d_vo[(v, i)];
                    }
                }
            }
            Some(rotation)
        }
        (None, None) => None,
    };

    Ok((
        SecondOrderResponse {
            u_vo: solution.amplitudes,
            u_oo,
            p_ab,
            fock_ab_bilinear_ao,
            report,
        },
        odd_rotation_full,
    ))
}

/// `P^{(ab)} = C( U^{(ab)}f + fU^{(ab)ᴴ} + U^a f U^{bᴴ} + U^b f U^{aᴴ} )Cᴴ`
/// (design §4) — the `λ_aλ_b` coefficient of `P(λ) = C(1+U(λ))f(1+U(λ))ᴴCᴴ`.
/// With `U^{(ab)}_vo := 0` in `u_second` this is `P^{(ab)}_known`.
fn second_order_density(
    coefficients: &Matrix,
    occupations: &[f64],
    u_second: &Matrix,
    u_a: &Matrix,
    u_b: &Matrix,
) -> Result<Matrix> {
    let occupied_second = scale_columns(u_second, occupations);
    let mut core = occupied_second.transpose();
    core.add_assign(&occupied_second)?;
    let occupied_a = scale_columns(u_a, occupations);
    let occupied_b = scale_columns(u_b, occupations);
    core.add_assign(&occupied_a.mul(&u_b.transpose())?)?;
    core.add_assign(&occupied_b.mul(&u_a.transpose())?)?;
    coefficients.mul(&core)?.mul(&coefficients.transpose())
}

/// `M f` for a diagonal `f`: scale column `c` by `f[c]`.
fn scale_columns(m: &Matrix, f: &[f64]) -> Matrix {
    let mut out = m.clone();
    for r in 0..out.nrows() {
        for c in 0..out.ncols() {
            out[(r, c)] *= f[c];
        }
    }
    out
}

/// The perturbation name a second-order warning carries.
fn pair_label(a: PerturbationId, b: PerturbationId) -> String {
    format!("second-order ({a}, {b})")
}

// ---------------------------------------------------------------------------
// The electric-field entry point
// ---------------------------------------------------------------------------

/// Controls for [`second_order_field_responses`].
#[derive(Clone, Debug, Default)]
pub struct SecondOrderFieldOptions {
    /// SCF controls (the state is generated with these).
    pub scf: GeneratedScfOptions,
    /// Response-solver controls, shared by the first- and second-order solves.
    pub solver: ResponseSolverConfig,
}

/// One `(F_α, F_β)` pair of [`FieldSecondOrder`].
#[derive(Clone, Debug)]
pub struct FieldPairResponse {
    /// `(α, β)` with `α ≤ β`.
    pub axes: (usize, usize),
    /// The pair's second-order response.
    pub response: SecondOrderResponse,
}

/// The complete second-order electric-field response of one molecule.
#[derive(Debug)]
pub struct FieldSecondOrder {
    /// The static polarizability from the first-order solves.
    pub polarizability: Polarizability,
    /// The first-order field response `U^{F}` / `dP/dF` the pairs build on.
    pub first_order: FieldResponse,
    /// `h^{F_γ} = ∂F/∂F_γ|_P`, the production field coupling per unit field.
    pub field_operators: [Matrix; 3],
    /// The six pairs in the order `(0,0), (0,1), (0,2), (1,1), (1,2), (2,2)`.
    pub pairs: Vec<FieldPairResponse>,
    /// Every solve (first AND second order) converged.
    pub converged: bool,
    /// Largest relative residual over every solve.
    pub max_cg_residual: f64,
    /// Every `WARNING [cpscf]` line, first-order lines first (design §2.2 — the
    /// first-order lines were already forwarded to the warning sink by the
    /// polarizability path, the second-order lines are forwarded here, so
    /// nothing is swallowed and nothing is emitted twice).
    pub warnings: Vec<String>,
}

impl FieldSecondOrder {
    /// `P^{(F_αF_β)}` for any index order.
    pub fn density(&self, alpha: usize, beta: usize) -> Option<&Matrix> {
        let key = if alpha <= beta {
            (alpha, beta)
        } else {
            (beta, alpha)
        };
        self.pairs
            .iter()
            .find(|pair| pair.axes == key)
            .map(|pair| &pair.response.p_ab)
    }

    /// The ANALYTIC static first hyperpolarizability
    ///
    /// ```text
    ///   β_{γαβ} = −∂³E/∂F_γ∂F_α∂F_β = −Tr( P^{(F_αF_β)} h^{F_γ} ).
    /// ```
    ///
    /// **Sign derivation.** g-xTB couples the field through
    /// `h^{F_γ} = ∂F/∂F_γ|_P = ∂²E/∂P∂F_γ` (the production
    /// `GeneratedSccPotential::field_coupling_fock`), and
    /// `E` is LINEAR in `F` at fixed `P` (`E_field = −F·μ`), so
    /// `∂²E/∂F_γ∂F_α|_P = 0` and, by Hellmann–Feynman on the converged state,
    ///
    /// ```text
    ///   ∂²E/∂F_γ∂F_α  = Tr( h^{F_γ} P^{(F_α)} ),
    ///   ∂³E/∂F_γ∂F_α∂F_β = Tr( h^{F_γ} P^{(F_αF_β)} )   (h is F- and P-independent).
    /// ```
    ///
    /// The crate's polarizability is `α_λκ = −Tr(P^{(F_κ)} h^{F_λ}) =
    /// −∂²E/∂F_λ∂F_κ` (`polarizability.rs`), and `β` carries the SAME sign
    /// convention `β = −∂³E/∂F³`
    /// ([`crate::response::static_hyperpolarizability`]), hence the leading
    /// MINUS above and `∂α_αβ/∂F_γ = β_{γαβ}`. The gate in this module
    /// compares the result with the finite-field `∂α/∂F` route.
    ///
    /// # Errors
    /// A missing pair (only if the result was hand-assembled).
    pub fn hyperpolarizability(&self) -> Result<[[[f64; 3]; 3]; 3]> {
        let mut beta = [[[0.0; 3]; 3]; 3];
        for gamma in 0..3 {
            for alpha in 0..3 {
                for other in 0..3 {
                    let density = self.density(alpha, other).ok_or_else(|| {
                        GxtbError::InvalidInput(format!(
                            "hyperpolarizability: the second-order field pair ({alpha}, {other}) \
                             is missing from the result"
                        ))
                    })?;
                    beta[gamma][alpha][other] =
                        -density.trace_product(&self.field_operators[gamma])?;
                }
            }
        }
        Ok(beta)
    }
}

/// Run an SCF and compute the full second-order electric-field response —
/// all six `(F_α, F_β)` pairs with `α ≤ β`, plus the first-order response they
/// are built on. Closed shell, molecular.
///
/// # Errors
/// The typed second-order response deferrals (open shell, periodic cells) and any SCF / response
/// failure. An unconverged-but-finite solve is RETURNED with
/// `converged = false` and warnings (design §2.2).
pub fn second_order_field_responses(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &SecondOrderFieldOptions,
) -> Result<FieldSecondOrder> {
    let mut scf = crate::nn::path::fitted(&options.scf, molecule)?;
    scf.include_derivative_buffers = false;
    let mut generated = calculator.generate_scf_state(molecule, scf.clone())?;
    second_order_field_responses_from_state(&mut generated, &scf, &options.solver)
}

/// The three first-order FIELD legs on `propagator`, from the parts a
/// first-order field solve produces: `𝐅^a = h^{F_a} + K[P^a]`, `U^a_{·o}`
/// with the closed-form oo block (`−½𝔰^a_oo = 0`, asserted through the
/// perturbation surface) and the solved vo block, `𝔰^a = 0`.
///
/// This is the ONE field-legs loop (the response-solver hygiene work): `second_order_field_responses`
/// builds its own legs with it, and
/// `crate::response::assembly_2np1::field_first_order_legs` is the thin
/// adapter that feeds it a finished [`FieldSecondOrder`]. The two used to be
/// transcriptions of each other, which is exactly the kind of duplication
/// that lets a convention fix land on one copy only.
///
/// `field_operators`, `dp_dfield` and `amplitudes` are indexed by Cartesian
/// axis and must all have at least three entries.
///
/// # Errors
/// A short input slice, a shape mismatch, or a kernel failure.
pub fn field_first_order_legs_from_parts(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    field_operators: &[Matrix],
    dp_dfield: &[Matrix],
    amplitudes: &[Matrix],
) -> Result<Vec<FirstOrderLeg>> {
    for (name, len) in [
        ("field coupling operators", field_operators.len()),
        ("dP/dF columns", dp_dfield.len()),
        ("first-order amplitudes", amplitudes.len()),
    ] {
        if len < 3 {
            return Err(GxtbError::DimensionMismatch {
                context: format!("field legs: {name}"),
                expected: "3 Cartesian axes".to_string(),
                actual: format!("{len} entries"),
            });
        }
    }
    let norb = propagator.num_orbitals();
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let mut legs = Vec::with_capacity(3);
    for axis in 0..3 {
        let id = PerturbationId::ElectricField { axis };
        // theory §3.3: 𝔰^a = 0 for the uniform field. Asserted through the
        // perturbation surface, not assumed.
        assert!(
            !ElectricField::new(axis).has_overlap_response(),
            "the uniform electric field grew a metric response S^(a); the field legs are \
             wrong (theory §3.3)"
        );
        let density = dp_dfield[axis].clone();
        let kernel = cpscf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            options,
            &density,
        )?;
        let mut fock_ao = field_operators[axis].clone();
        fock_ao.add_assign(&kernel)?;
        let fock_mo = propagator.fock_to_mo(&fock_ao)?;

        // U^a_{·o}: the closed-form oo block (−½𝔰^a_oo = 0 here) and the
        // solved vo block.
        let metric_oo = Matrix::zeros(occupied.len(), occupied.len());
        let rotation_oo = ParallelTransport::first_order::<f64>(&metric_oo);
        let mut rotation = Matrix::zeros(norb, norb);
        for (r, &i) in occupied.iter().enumerate() {
            for (c, &j) in occupied.iter().enumerate() {
                rotation[(i, j)] = rotation_oo[(r, c)];
            }
        }
        for &v in &virtuals {
            for &i in &occupied {
                rotation[(v, i)] = amplitudes[axis][(v, i)];
            }
        }
        legs.push(FirstOrderLeg::new(
            propagator,
            id,
            rotation,
            fock_mo,
            Matrix::zeros(norb, norb),
            density,
        )?);
    }
    Ok(legs)
}

/// [`second_order_field_responses`] on an already-converged state (`options`
/// must be the options the state was generated with).
///
/// # Errors
/// See [`second_order_field_responses`].
pub fn second_order_field_responses_from_state(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
) -> Result<FieldSecondOrder> {
    if generated.scc_potential.molecule.cell().is_some() {
        return Err(GxtbError::NotImplemented {
            // Same correction as `second_hyperpolarizability`: the position
            // operator is NOT ill-defined here any more — the periodic electric-field response built Omega(k)
            // — so the refusal may not name that as the blocker
            // (a review).
            feature: "the second-order field response under PBC. The FIRST-order periodic \
                      field response exists (KCoupling::BlochDk over the d/dk operator \
                      Omega(k) of the periodic electric-field response); what is missing at second order is the pair \
                      solve U^(FF) on the k stack and the field derivative of Omega itself \
                      (a d_k U^F Sternheimer)"
                .to_string(),
            stage: "the periodic electric-field response (design §6)".to_string(),
        });
    }
    if generated.electronic_state.alpha_density.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the open-shell second-order field response (it needs the UNRESTRICTED \
                      third-derivative kernel `unrestricted_g_matrix`; the closed-shell path is \
                      the only one second-order response implements)"
                .to_string(),
            stage: "open-shell second-order response (open-shell second-order CPSCF, design §5.2)"
                .to_string(),
        });
    }
    // design §2.2 / §15. Placed AFTER the periodic and open-shell refusals so
    // that a state which is both periodic and smeared still reports the
    // periodic blocker first, and BEFORE the polarizability call below so a
    // caller asking for beta is told about beta rather than about alpha.
    refuse_smeared_reference(
        &generated.electronic_state,
        "the second-order field response U^(FF) (and the analytic hyperpolarizability beta \
         assembled from it)",
    )?;

    let (polarizability, first_order) =
        static_polarizability_and_response_with_config(generated, options, solver_config)?;

    let (fock, overlap, electrons) = {
        let state = &generated.electronic_state;
        (
            state.fock.clone().ok_or_else(|| missing("Fock"))?,
            state.overlap.clone().ok_or_else(|| missing("overlap"))?,
            state
                .electron_count
                .ok_or_else(|| missing("electron count"))?,
        )
    };
    let propagator =
        OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)?;
    let system = ResponseSystem::molecular_restricted(&propagator)?;

    let density_total = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| missing("converged density"))?;
    let field_operators = field_coupling_operators(&mut generated.scc_potential, &density_total)?;
    let u_restricted = first_order
        .u_restricted
        .as_ref()
        .ok_or_else(|| missing("restricted first-order field amplitudes"))?;

    // --- the three first-order legs -----------------------------------------
    let legs = field_first_order_legs_from_parts(
        generated,
        options,
        &propagator,
        &field_operators,
        &first_order.dp_dfield,
        u_restricted,
    )?;

    // --- the six pairs -------------------------------------------------------
    let mut report = ResponseReport::new();
    let mut pairs = Vec::with_capacity(6);
    for alpha in 0..3 {
        for beta in alpha..3 {
            let frozen = frozen_pair_objects(
                None,
                legs[alpha].id,
                legs[beta].id,
                &legs[alpha].density,
                &legs[beta].density,
            )?;
            let response = second_order_pair_response(
                generated,
                options,
                solver_config,
                &propagator,
                &system,
                &legs[alpha],
                &legs[beta],
                &frozen,
            )?;
            for solution in &response.report.solves {
                report.solves.push(solution.clone());
            }
            report.converged &= response.report.converged;
            report.max_residual = report.max_residual.max(response.report.max_residual);
            report.iterations += response.report.iterations;
            report.warnings.extend(response.report.warnings.clone());
            pairs.push(FieldPairResponse {
                axes: (alpha, beta),
                response,
            });
        }
    }
    // The first-order lines were already emitted by the polarizability path;
    // emit only the second-order ones, then carry both.
    report.emit();
    let mut warnings = polarizability.warnings.clone();
    warnings.extend(report.warnings.iter().cloned());

    Ok(FieldSecondOrder {
        converged: polarizability.converged && report.converged,
        max_cg_residual: polarizability.max_cg_residual.max(report.max_residual),
        warnings,
        polarizability,
        first_order,
        field_operators,
        pairs,
    })
}

// ---------------------------------------------------------------------------
// Open-shell pairs (the open-shell frozen-kernel engine)
// ---------------------------------------------------------------------------

/// The FROZEN second-order ingredients of one pair on an OPEN-SHELL
/// reference, per spin `[α, β]` where the two spin Focks differ (the frozen
/// Fock through the exchange swap and the spin channel, the density partners
/// through the coupled kernel); `None` means IDENTICALLY ZERO.
#[derive(Clone, Debug)]
pub struct FrozenPairUnrestricted {
    /// `F^{(ab)}_frozen` per spin.
    pub fock: Option<[Matrix; 2]>,
    /// `S^{(ab)}` (spin-free).
    pub overlap: Option<Matrix>,
    /// `F^{(a)}_P[P^b_α, P^b_β]` per spin.
    pub fock_p_a: Option<[Matrix; 2]>,
    /// `F^{(b)}_P[P^a_α, P^a_β]` per spin.
    pub fock_p_b: Option<[Matrix; 2]>,
    /// Where they came from.
    pub provenance: Provenance,
}

/// The frozen pair objects of two NUCLEAR patterns on an open shell through
/// the open-shell frozen-kernel engine
/// ([`FrozenKernelJet::fock_p_directions_unrestricted`]): the pair object
/// seeded on `(a, b)` with the `b` densities on its density variable gives
/// `F^{(ab)}_frozen` (the `[1,1]` frozen slot, per spin), `S^{(ab)}` and
/// `F^{(a)}_P[P^b]` (the `[1,0]` slot); the pair seeded on `(b, a)` with the
/// `a` densities gives `F^{(b)}_P[P^a]`.
///
/// An open-shell Γ cell is carried since the periodic open-shell response: the engine's
/// per-spin entry reads the periodic kernel tables, gated in
/// `kernel_jet::periodic_gates` and, through the open-shell periodic quartic
/// constants, in `tests/analytic_open_shell_periodic.rs`.
///
/// # Errors
/// The engine's refusals (a closed shell, solvation, NN shifts, a finite
/// field on a cell).
pub fn frozen_pair_objects_unrestricted_nuclear(
    engine: &FrozenKernelJet<'_>,
    pattern_a: &[[f64; 3]],
    pattern_b: &[[f64; 3]],
    density_a: [&Matrix; 2],
    density_b: [&Matrix; 2],
) -> Result<FrozenPairUnrestricted> {
    let (a_alpha, a_beta) =
        engine.fock_p_directions_unrestricted(pattern_a, pattern_b, density_b[0], density_b[1])?;
    let (b_alpha, b_beta) =
        engine.fock_p_directions_unrestricted(pattern_b, pattern_a, density_a[0], density_a[1])?;
    let slot = |object: &crate::response::kernel_jet::FockPGeometry, alpha: [u8; 2]| {
        object.derivative(alpha).cloned().ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "open-shell frozen pair: the pair object has no {alpha:?} density-derivative slot"
            ))
        })
    };
    let fock = [
        a_alpha.frozen_fock([1, 1])?.clone(),
        a_beta.frozen_fock([1, 1])?.clone(),
    ];
    let overlap = a_alpha.overlap_ab.clone().ok_or_else(|| {
        GxtbError::InvalidInput(
            "open-shell frozen pair: the pair object carries no S^(ab)".to_string(),
        )
    })?;
    let fock_p_a = [slot(&a_alpha, [1, 0])?, slot(&a_beta, [1, 0])?];
    let fock_p_b = [slot(&b_alpha, [1, 0])?, slot(&b_beta, [1, 0])?];
    for object in [&a_alpha, &a_beta, &b_alpha, &b_beta] {
        object
            .provenance
            .require_analytic("open-shell frozen pair objects")?;
    }
    Ok(FrozenPairUnrestricted {
        fock: Some(fock),
        overlap: Some(overlap),
        fock_p_a: Some(fock_p_a),
        fock_p_b: Some(fock_p_b),
        provenance: Provenance::Analytic,
    })
}

/// The second-order response of one pair on an OPEN-SHELL reference.
#[derive(Clone, Debug)]
pub struct SecondOrderResponseUnrestricted {
    /// The solved `U^{(ab)}_vo` per spin (the unrestricted amplitude layout).
    pub u_vo: Amplitude<f64>,
    /// `U^{(ab)}_oo = −½T^{(ab)}_oo` per spin (`n_occ^σ × n_occ^σ`).
    pub u_oo: [Matrix; 2],
    /// The FULL second-order AO densities `P^{(ab)}_σ`.
    pub p_ab: [Matrix; 2],
    /// `g^σ[P^a, P^b]` — the density-bilinear part of `𝔉^{(ab)}_σ`, kept
    /// for the same bit-for-bit reuse as the closed-shell pair.
    pub fock_ab_bilinear_ao: [Matrix; 2],
    /// The convergence report of this pair's solve (design §2.2).
    pub report: ResponseReport,
}

/// Solve one second-order pair on an open-shell reference: the closed-shell
/// pair solve spin block by spin block — the closed-form `U^{(ab)}_oo` and
/// `P^{(ab)}_known` per spin, `g^σ[P^a, P^b]` from the unrestricted
/// third-derivative kernel, `K^σ[P^{(ab)}_known]` from the coupled UCPHF
/// kernel, the fixed-projector right-hand side per spin with that spin's
/// legs, one coupled solve on the unrestricted the unified response system, the completed
/// rotations and the full `P^{(ab)}_σ`.
///
/// `system` and `response_system` are the state's
/// (`assembly_2np1::unrestricted_system`, `ResponseSystem::molecular_unrestricted`),
/// the legs come from `nuclear_first_order_legs_unrestricted` or the per-spin
/// field legs, `frozen` from
/// [`frozen_pair_objects_unrestricted_nuclear`] (or the field zeros).
///
/// # Errors
/// A shape mismatch, a kernel failure, or a diverging / non-finite solve. An
/// unconverged-but-finite solve is RETURNED with `report.converged = false`
/// (design §2.2).
pub(crate) fn second_order_pair_response_unrestricted(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
    system: &UcphfSystem,
    response_system: &ResponseSystem<f64>,
    legs_a: [&FirstOrderLeg; 2],
    legs_b: [&FirstOrderLeg; 2],
    frozen: &FrozenPairUnrestricted,
) -> Result<SecondOrderResponseUnrestricted> {
    Ok(pair_response_unrestricted_inner(
        generated,
        options,
        solver_config,
        system,
        response_system,
        legs_a,
        legs_b,
        frozen,
        None,
        [OddSector::Absent; 2],
    )?
    .0)
}

/// The frequency data of an OPEN-SHELL pair whose legs oscillate (theory
/// §24.11.4): the per-spin signed halves of both legs (`[α, β]`, from
/// [`time_even_unrestricted`] or [`signed_first_order_unrestricted`]) and
/// each channel's MO scaffolding of the paired shift (`S·C^σ`, its
/// transpose, and `dynamic_polarizability::frequency_shift_scale` of the
/// channel's propagator).
#[derive(Clone, Copy, Debug)]
pub struct SignedPairUnrestricted<'a> {
    /// Leg `a`, per spin; each `even` must be the rotation of the
    /// `FirstOrderLeg` of that spin passed beside it.
    pub leg_a: [&'a SignedFirstOrder; 2],
    /// Leg `b`, per spin.
    pub leg_b: [&'a SignedFirstOrder; 2],
    /// `S·C^σ`.
    pub sc: [&'a Matrix; 2],
    /// `(S·C^σ)ᵀ`.
    pub sc_t: [&'a Matrix; 2],
    /// The `ω`-independent part of each channel's MO shift.
    pub scale: [&'a Matrix; 2],
}

impl SignedPairUnrestricted<'_> {
    /// The signed pair frequency `ω_a + ω_b` (both spins of one leg carry the
    /// leg's frequency; the open-shell pair solve at frequency asserts it).
    #[must_use]
    pub fn omega(&self) -> f64 {
        self.leg_a[0].omega + self.leg_b[0].omega
    }
}

/// An open-shell second-order pair at its SIGNED frequency (theory
/// §24.11.4): the even half the ONE coupled two-spin solve returns and the
/// per-spin odd half each channel's difference equation returns in closed
/// form.
#[derive(Clone, Debug)]
pub struct SignedSecondOrderUnrestricted {
    /// `Z^{(ab),σ}` solved from (24.30) — the coupled paired operator at
    /// `(ω_a + ω_b)²` on each channel's fixed-projector right-hand side of
    /// the even legs (with `P^{(ab),σ}_known` and `T^{(ab),σ}` carrying the
    /// channel's `−D^σD^σ`) plus that channel's odd source line; `p_ab` the
    /// SYMMETRIC second-order densities.
    pub even: SecondOrderResponseUnrestricted,
    /// `D^{(ab),σ}` per spin in the square MO layout: the closed-form `vo`
    /// block of (24.29) and the antisymmetric `oo` block of (24.31). Exactly
    /// zero for a pair of static legs.
    pub odd_rotation: [Matrix; 2],
    /// `ω_a + ω_b`.
    pub omega: f64,
}

/// [`second_order_pair_response_unrestricted`] at the pair's SIGNED
/// frequency, with its per-spin odd sector (theory §24.11.4, stage
/// Open-shell dynamic response) — the open-shell sibling of
/// [`second_order_pair_response_at_frequency`].
///
/// The two channels meet in the even solve only (the coupled UCPHF kernel
/// and the shared `(ω_a + ω_b)²` shift, each channel's shift on its own
/// `Δ^σ`); the odd sector
///
/// ```text
///   Δ^σ D^{(ab),σ} = (ω_a + ω_b) Z^{(ab),σ} + y^σ,
///   y^σ = −𝔉^{a,σ}_vv D^σ_b − 𝔉^{b,σ}_vv D^σ_a + D^σ_a ε^{b,σ}_o + D^σ_b ε^{a,σ}_o     (24.29)
/// ```
///
/// is algebraic in each channel, and its source line `(ω_a + ω_b)(Δ^σ)⁻¹y^σ`
/// sits on channel `σ`'s right-hand side only.
///
/// `signed = None` is the STATIC open-shell pair, bit-identical to
/// [`second_order_pair_response_unrestricted`]; so is a `Some` whose legs are
/// static in both spins. A pair at ZERO total frequency with dynamic legs is
/// NOT static (its `DD` terms and odd half survive).
///
/// # Errors
/// As [`second_order_pair_response_unrestricted`], plus: a time-odd leg (the
/// pair would be time-odd, its solved half `D^{(ab)}` and its partner an
/// `(A+B)⁻¹` of the coupled operator), the two spins of
/// one leg at different frequencies or parities, a leg carrying a metric
/// response, or a signed half whose even part is not the rotation of the
/// `FirstOrderLeg` of its spin.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn second_order_pair_response_unrestricted_at_frequency(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
    system: &UcphfSystem,
    response_system: &ResponseSystem<f64>,
    legs_a: [&FirstOrderLeg; 2],
    legs_b: [&FirstOrderLeg; 2],
    frozen: &FrozenPairUnrestricted,
    signed: Option<SignedPairUnrestricted<'_>>,
) -> Result<SignedSecondOrderUnrestricted> {
    second_order_pair_response_unrestricted_time_odd(
        generated,
        options,
        solver_config,
        system,
        response_system,
        legs_a,
        legs_b,
        frozen,
        signed,
        None,
    )
}

/// [`second_order_pair_response_unrestricted_at_frequency`] with the
/// per-spin time-odd exchange objects `[α, β]` (the symmetric cross Fock of
/// each is the spin-summed one, which both channels see).
#[allow(clippy::too_many_arguments)]
pub(crate) fn second_order_pair_response_unrestricted_time_odd(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
    system: &UcphfSystem,
    response_system: &ResponseSystem<f64>,
    legs_a: [&FirstOrderLeg; 2],
    legs_b: [&FirstOrderLeg; 2],
    frozen: &FrozenPairUnrestricted,
    signed: Option<SignedPairUnrestricted<'_>>,
    time_odd: Option<[&crate::response::time_odd_exchange::OddPair<'_>; 2]>,
) -> Result<SignedSecondOrderUnrestricted> {
    let propagators = [&system.alpha, &system.beta];
    let all_static = |s: &SignedPairUnrestricted<'_>| {
        s.leg_a
            .iter()
            .chain(s.leg_b.iter())
            .all(|half| half.is_static())
    };
    let Some(signed) = signed.filter(|s| !all_static(s)) else {
        let (even, _) = pair_response_unrestricted_inner(
            generated,
            options,
            solver_config,
            system,
            response_system,
            legs_a,
            legs_b,
            frozen,
            None,
            [OddSector::Absent; 2],
        )?;
        let zeros = [
            Matrix::zeros(system.alpha.num_orbitals(), system.alpha.num_orbitals()),
            Matrix::zeros(system.beta.num_orbitals(), system.beta.num_orbitals()),
        ];
        return Ok(SignedSecondOrderUnrestricted {
            even,
            odd_rotation: zeros,
            omega: 0.0,
        });
    };
    for (legs, halves, name) in [(legs_a, signed.leg_a, "a"), (legs_b, signed.leg_b, "b")] {
        if halves[0].omega.to_bits() != halves[1].omega.to_bits()
            || halves[0].parity != halves[1].parity
        {
            return Err(GxtbError::InvalidInput(format!(
                "signed second order (open shell): the two spins of leg {name} ({}) carry \
                 different frequencies or parities ({} / {:?} against {} / {:?}); a leg is ONE \
                 perturbation at ONE frequency in both channels",
                legs[0].id, halves[0].omega, halves[0].parity, halves[1].omega, halves[1].parity
            )));
        }
        for spin in 0..2 {
            let (leg, half, propagator) = (legs[spin], halves[spin], propagators[spin]);
            if half.parity != OperatorParity::Hermitian {
                return Err(GxtbError::NotImplemented {
                    feature: format!(
                        "the second order of a TIME-ODD dynamic leg on an open shell ({}, leg \
                         {name}). Theory 24.11.4 derives the per-spin odd sector of a pair of \
                         TIME-EVEN legs; a time-odd leg makes the pair time-odd, its solved half \
                         D and its partner half an (A+B)^-1 solve of the spin-COUPLED operator",
                        leg.id
                    ),
                    stage: "time-odd second-order dynamic response (theory section 24.11)"
                        .to_string(),
                });
            }
            let metric = leg.overlap_mo.max_abs();
            if metric != 0.0 {
                return Err(GxtbError::InvalidInput(format!(
                    "signed second order (open shell): leg {name} ({}, spin {spin}) carries a \
                     metric response (max |s| = {metric:.3e}); theory 24.11.4 is written for \
                     field legs, whose metric is identically zero",
                    leg.id
                )));
            }
            let norb = propagator.num_orbitals();
            for (m, what) in [(&half.even, "Z"), (&half.odd, "D")] {
                if m.nrows() != norb || m.ncols() != norb {
                    return Err(GxtbError::DimensionMismatch {
                        context: format!(
                            "signed second order (open shell): {what} of leg {name}, spin {spin}"
                        ),
                        expected: format!("{norb}x{norb}"),
                        actual: format!("{}x{}", m.nrows(), m.ncols()),
                    });
                }
            }
            for &v in propagator.virtuals() {
                for &i in propagator.occupied() {
                    if half.even[(v, i)].to_bits() != leg.rotation[(v, i)].to_bits() {
                        return Err(GxtbError::InvalidInput(format!(
                            "signed second order (open shell): the even half of leg {name} ({}, \
                             spin {spin}) is not the rotation of the FirstOrderLeg passed beside \
                             it (element ({v}, {i}): {:.6e} against {:.6e})",
                            leg.id,
                            half.even[(v, i)],
                            leg.rotation[(v, i)]
                        )));
                    }
                }
            }
        }
    }
    let omega = signed.omega();
    let shift = if omega == 0.0 {
        None
    } else {
        Some((omega * omega, signed.sc, signed.sc_t, signed.scale))
    };
    let (even, odd) = pair_response_unrestricted_inner(
        generated,
        options,
        solver_config,
        system,
        response_system,
        legs_a,
        legs_b,
        frozen,
        shift,
        std::array::from_fn(|spin| OddSector::DynamicDynamic {
            d_a: &signed.leg_a[spin].odd,
            d_b: &signed.leg_b[spin].odd,
            omega,
            time_odd: time_odd.map(|pairs| pairs[spin]),
        }),
    )?;
    let odd_rotation = odd.ok_or_else(|| {
        GxtbError::InvalidInput(
            "signed second order (open shell): the odd sector was requested but not built"
                .to_string(),
        )
    })?;
    Ok(SignedSecondOrderUnrestricted {
        even,
        odd_rotation,
        omega,
    })
}

/// The coupled open-shell form of the static nuclear and dynamic electric
/// response. Each channel uses the metric terms of (27.7)–(27.9) in its
/// own orbital basis, while the even equation couples both densities.
#[allow(clippy::too_many_arguments)]
pub(crate) fn second_order_pair_response_unrestricted_static_dynamic(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
    paired: &crate::response::dynamic_polarizability::UnrestrictedPaired,
    static_legs: [&FirstOrderLeg; 2],
    dynamic_legs: [&FirstOrderLeg; 2],
    frozen: &FrozenPairUnrestricted,
    omega: f64,
    dynamic_odd: [&Matrix; 2],
) -> Result<SignedSecondOrderUnrestricted> {
    if !omega.is_finite() || omega < 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "unrestricted static-dynamic second order: expected a non-negative finite frequency, +             got {omega}"
        )));
    }
    for (spin, prop) in [&paired.system.alpha, &paired.system.beta].into_iter().enumerate() {
        let norb = prop.num_orbitals();
        let odd = dynamic_odd[spin];
        if odd.nrows() != norb || odd.ncols() != norb {
            return Err(GxtbError::DimensionMismatch {
                context: format!("unrestricted static-dynamic odd rotation, spin {spin}"),
                expected: format!("{norb}x{norb}"),
                actual: format!("{}x{}", odd.nrows(), odd.ncols()),
            });
        }
        let metric = dynamic_legs[spin].overlap_mo.max_abs();
        if metric != 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "unrestricted static-dynamic second order: dynamic leg {} in spin channel +                 {spin} carries a metric response ({metric:.3e})",
                dynamic_legs[spin].id
            )));
        }
    }
    let shift = Some((
        omega * omega,
        [&paired.sc[0], &paired.sc[1]],
        [&paired.sc_t[0], &paired.sc_t[1]],
        [&paired.scale[0], &paired.scale[1]],
    ));
    let (even, odd_rotation) = pair_response_unrestricted_inner(
        generated,
        options,
        solver_config,
        &paired.system,
        &paired.response_system,
        static_legs,
        dynamic_legs,
        frozen,
        shift,
        dynamic_odd.map(|d_b| OddSector::StaticDynamic { d_b, omega }),
    )?;
    Ok(SignedSecondOrderUnrestricted {
        even,
        odd_rotation: odd_rotation.ok_or_else(|| missing("two static-dynamic odd rotations"))?,
        omega,
    })
}

/// The per-spin paired shift `(ω², S·C^σ, (S·C^σ)ᵀ, scale^σ)` of an
/// open-shell pair.
type SpinShift<'a> = (f64, [&'a Matrix; 2], [&'a Matrix; 2], [&'a Matrix; 2]);

enum SpinOddSource<'a> {
    Absent,
    StaticDynamic { source: OddSource, d_b: &'a Matrix, omega: f64 },
    DynamicDynamic { y: Matrix, d_a: &'a Matrix, d_b: &'a Matrix, omega: f64 },
}

/// The open-shell pair solve with an optional frequency shift and an
/// optional per-spin odd sector (theory §24.11.4). With both `None` it is the
/// static open-shell pair, operation for operation.
#[allow(clippy::too_many_arguments)]
fn pair_response_unrestricted_inner(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
    system: &UcphfSystem,
    response_system: &ResponseSystem<f64>,
    legs_a: [&FirstOrderLeg; 2],
    legs_b: [&FirstOrderLeg; 2],
    frozen: &FrozenPairUnrestricted,
    shift: Option<SpinShift<'_>>,
    odd: [OddSector<'_>; 2],
) -> Result<(SecondOrderResponseUnrestricted, Option<[Matrix; 2]>)> {
    let label = format!("{} (unrestricted)", pair_label(legs_a[0].id, legs_b[0].id));
    let (p_alpha, p_beta) = {
        let state = &generated.electronic_state;
        (
            state
                .alpha_density
                .clone()
                .ok_or_else(|| missing("converged α density"))?,
            state
                .beta_density
                .clone()
                .ok_or_else(|| missing("converged β density"))?,
        )
    };
    let propagators = [&system.alpha, &system.beta];
    let mut overlap_ab_mo: Vec<Matrix> = Vec::with_capacity(2);
    let mut u_oo: Vec<Matrix> = Vec::with_capacity(2);
    let mut rotation_known: Vec<Matrix> = Vec::with_capacity(2);
    let mut density_known: Vec<Matrix> = Vec::with_capacity(2);
    let mut odd_pair_density: Vec<Option<Matrix>> = Vec::with_capacity(2);
    for spin in 0..2 {
        let propagator = propagators[spin];
        let norb = propagator.num_orbitals();
        let occupied = propagator.occupied_indices();
        let s_ab = match frozen.overlap.as_ref() {
            Some(s) => propagator.fock_to_mo(s)?,
            None => Matrix::zeros(norb, norb),
        };
        let mut t_ab = ParallelTransport::second_order::<f64>(
            &s_ab,
            &legs_a[spin].rotation,
            &legs_b[spin].rotation,
            &legs_a[spin].overlap_mo,
            &legs_b[spin].overlap_mo,
        )?;
        // Two dynamic legs (theory (24.31) per spin): the symmetric half of
        // T^σ = Y_aᵀX_b + Y_bᵀX_a is the Z-leg T minus D_aᵀD_b + D_bᵀD_a of
        // THIS channel, and P^{(ab),σ}_UU carries this channel's −DD.
        let odd_density = if let OddSector::DynamicDynamic { d_a, d_b, .. } = odd[spin] {
                t_ab.add_scaled_assign(&d_a.transpose().mul(d_b)?, -1.0)?;
                t_ab.add_scaled_assign(&d_b.transpose().mul(d_a)?, -1.0)?;
                Some(second_order_density(
                    &propagator.orbital_coefficients,
                    &propagator.occupations,
                    &Matrix::zeros(norb, norb),
                    d_a,
                    d_b,
                )?)
        } else {
            None
        };
        let oo = ParallelTransport::second_order_occupied::<f64>(&t_ab, &occupied);
        let mut known = Matrix::zeros(norb, norb);
        for (r, &i) in occupied.iter().enumerate() {
            for (c, &j) in occupied.iter().enumerate() {
                known[(i, j)] = oo[(r, c)];
            }
        }
        let mut density = second_order_density(
            &propagator.orbital_coefficients,
            &propagator.occupations,
            &known,
            &legs_a[spin].rotation,
            &legs_b[spin].rotation,
        )?;
        if let Some(odd_density) = odd_density.as_ref() {
            density.add_scaled_assign(odd_density, -1.0)?;
        }
        overlap_ab_mo.push(s_ab);
        u_oo.push(oo);
        rotation_known.push(known);
        density_known.push(density);
        odd_pair_density.push(odd_density);
    }

    // 𝔉^{(ab)}_known per spin = Cᴴ(F^{(ab)}_frozen + F^{(a)}_P[P^b] + F^{(b)}_P[P^a]
    //                              + g[P^a,P^b] + K[P^{(ab)}_known])C.
    let (g_alpha, g_beta) = unrestricted_g_bilinear(
        &generated.electronic_state,
        &generated.scc_potential,
        options,
        SpinDensities {
            alpha: &p_alpha,
            beta: &p_beta,
        },
        SpinDensities {
            alpha: &legs_a[0].density,
            beta: &legs_a[1].density,
        },
        SpinDensities {
            alpha: &legs_b[0].density,
            beta: &legs_b[1].density,
        },
    )?;
    let (k_alpha, k_beta) = ucphf_analytic_kernel_apply(
        &generated.electronic_state,
        &mut generated.scc_potential,
        options,
        &p_alpha,
        &p_beta,
        &density_known[0],
        &density_known[1],
    )?;
    let bilinear = [g_alpha, g_beta];
    let kernels = [k_alpha, k_beta];
    let mut rhs: Vec<Matrix> = Vec::with_capacity(2);
    let mut odd_sources = Vec::with_capacity(2);
    for spin in 0..2 {
        let mut fock_known_ao = bilinear[spin].clone();
        fock_known_ao.add_assign(&kernels[spin])?;
        for block in [
            frozen.fock.as_ref().map(|pair| &pair[spin]),
            frozen.fock_p_a.as_ref().map(|pair| &pair[spin]),
            frozen.fock_p_b.as_ref().map(|pair| &pair[spin]),
        ]
        .into_iter()
        .flatten()
        {
            fock_known_ao.add_assign(block)?;
        }
        if let OddSector::DynamicDynamic {
            time_odd: Some(pair),
            ..
        } = odd[spin]
        {
            fock_known_ao.add_assign(&pair.symmetric_fock_ao)?;
        }
        let fock_known_mo = propagators[spin].fock_to_mo(&fock_known_ao)?;
        let mut spin_rhs = SecondOrderRhs::fixed_projector(
            propagators[spin],
            legs_a[spin],
            legs_b[spin],
            &overlap_ab_mo[spin],
            &fock_known_mo,
        )?;
        let source = match odd[spin] {
            OddSector::Absent => SpinOddSource::Absent,
            OddSector::StaticDynamic { d_b, omega } => {
                let source = odd_source(propagators[spin], legs_a[spin], legs_b[spin], d_b, omega)?;
                spin_rhs.add_assign(&source.rhs_extra)?;
                SpinOddSource::StaticDynamic { source, d_b, omega }
            }
            OddSector::DynamicDynamic {
                d_a,
                d_b,
                omega,
                time_odd,
            } => {
                let mut y =
                    dynamic_odd_source(propagators[spin], legs_a[spin], legs_b[spin], d_a, d_b);
                match time_odd {
                    None => {
                        if omega != 0.0 {
                            spin_rhs
                                .add_assign(&gap_inverse(propagators[spin], &y)?.scaled(omega))?;
                        }
                    }
                    Some(pair) => {
                        spin_rhs.add_assign(&pair.even_source(propagators[spin])?)?;
                        y.add_assign(&pair.odd_source(propagators[spin])?)?;
                        if omega != 0.0 {
                            spin_rhs.add_assign(
                                &pair.odd.solve_channel(pair.channel, &y)?.scaled(omega),
                            )?;
                        }
                    }
                }
                SpinOddSource::DynamicDynamic { y, d_a, d_b, omega }
            }
        };
        odd_sources.push(source);
        rhs.push(spin_rhs);
    }
    let amplitudes = Amplitude::from_ov_matrices(response_system, &[&rhs[0], &rhs[1]])?;
    let odd_operator = match odd[0] {
        OddSector::DynamicDynamic {
            time_odd: Some(pair),
            ..
        } => Some(pair.odd),
        _ => None,
    };
    let solution = {
        let state = &generated.electronic_state;
        let potential = &mut generated.scc_potential;
        let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            let (da, db) = dp.pair()?;
            let (mut ka, mut kb) =
                ucphf_analytic_kernel_apply(state, potential, options, &p_alpha, &p_beta, da, db)?;
            // The time-odd paired shift: −ω²(Δ^σ + K⁻_σ)⁻¹ per channel.
            if let (Some((omega_squared, ..)), Some(odd)) = (shift, odd_operator) {
                let shift = odd.frequency_shift_ao(omega_squared, &[da, db])?;
                ka.add_assign(&shift[0])?;
                kb.add_assign(&shift[1])?;
                return Ok(Density::unrestricted(ka, kb));
            }
            // The paired shift of an oscillating pair, each channel on its
            // own Δ^σ (theory (24.30)); a static pair SKIPS it.
            if let Some((omega_squared, sc, sc_t, scale)) = shift {
                ka.add_assign(
                    &crate::response::dynamic_polarizability::frequency_shift_ao(
                        sc[0],
                        sc_t[0],
                        scale[0],
                        omega_squared,
                        da,
                    )?,
                )?;
                kb.add_assign(
                    &crate::response::dynamic_polarizability::frequency_shift_ao(
                        sc[1],
                        sc_t[1],
                        scale[1],
                        omega_squared,
                        db,
                    )?,
                )?;
            }
            Ok(Density::unrestricted(ka, kb))
        };
        solver::solve(
            response_system,
            &mut solver_kernel,
            &amplitudes,
            &label,
            solver_config,
        )?
    };
    let mut report = ResponseReport::new();
    report.absorb(&solution);
    let solved = solution.amplitudes.to_ov_matrices(response_system)?;
    let mut p_ab: Vec<Matrix> = Vec::with_capacity(2);
    for spin in 0..2 {
        let propagator = propagators[spin];
        let mut rotation_full = rotation_known[spin].clone();
        for &v in propagator.virtuals() {
            for &i in propagator.occupied() {
                rotation_full[(v, i)] = solved[spin][(v, i)];
            }
        }
        let mut density = second_order_density(
            &propagator.orbital_coefficients,
            &propagator.occupations,
            &rotation_full,
            &legs_a[spin].rotation,
            &legs_b[spin].rotation,
        )?;
        if let Some(odd_density) = odd_pair_density[spin].as_ref() {
            density.add_scaled_assign(odd_density, -1.0)?;
        }
        p_ab.push(density);
    }
    let odd_rotation = if odd.iter().any(|sector| !matches!(sector, OddSector::Absent)) {
        let mut out = Vec::with_capacity(2);
        for (spin, source) in odd_sources.into_iter().enumerate() {
            let rotation = match source {
                SpinOddSource::Absent => {
                    let norb = propagators[spin].num_orbitals();
                    Matrix::zeros(norb, norb)
                }
                SpinOddSource::StaticDynamic { source, d_b, omega } => odd_rotation(
                    propagators[spin],
                    legs_a[spin],
                    d_b,
                    &source,
                    &solved[spin],
                    omega,
                ),
                SpinOddSource::DynamicDynamic { y, d_a, d_b, omega } => {
                    let mut rotation = dynamic_odd_rotation(
                        propagators[spin],
                        legs_a[spin],
                        legs_b[spin],
                        d_a,
                        d_b,
                        &y,
                        &solved[spin],
                        omega,
                    )?;
                    if let OddSector::DynamicDynamic {
                        time_odd: Some(pair),
                        ..
                    } = odd[spin]
                    {
                        let propagator = propagators[spin];
                        let mut source = y.clone();
                        for &v in propagator.virtuals() {
                            for &i in propagator.occupied() {
                                source[(v, i)] += omega * solved[spin][(v, i)];
                            }
                        }
                        let d_vo = pair.odd.solve_channel(pair.channel, &source)?;
                        for &v in propagator.virtuals() {
                            for &i in propagator.occupied() {
                                rotation[(v, i)] = d_vo[(v, i)];
                            }
                        }
                    }
                    rotation
                }
            };
            out.push(rotation);
        }
        let [alpha, beta]: [Matrix; 2] = out
            .try_into()
            .map_err(|_| missing("two spin odd rotations"))?;
        Some([alpha, beta])
    } else {
        None
    };
    let [p_ab_alpha, p_ab_beta]: [Matrix; 2] = p_ab.try_into().expect("two spins");
    let [u_oo_alpha, u_oo_beta]: [Matrix; 2] = u_oo.try_into().expect("two spins");
    Ok((
        SecondOrderResponseUnrestricted {
            u_vo: solution.amplitudes,
            u_oo: [u_oo_alpha, u_oo_beta],
            p_ab: [p_ab_alpha, p_ab_beta],
            fock_ab_bilinear_ao: bilinear,
            report,
        },
        odd_rotation,
    ))
}

/// The open-shell NUCLEAR second-order pairs of a molecule (the open-shell frozen-kernel engine) or of a
/// Γ cell (the periodic open-shell response, the engine's periodic per-spin entry): one
/// unrestricted SCF (derivative buffers on), the `3N` per-spin first-order
/// legs on the coupled UCPHF, and one coupled pair solve per requested
/// `(a, b)` Cartesian coordinate pair — the frozen pair objects from the
/// open-shell frozen-kernel engine. The library entry of the open-shell
/// pair; its consumers (the open-shell Raman HF form, the open-shell 2n+2)
/// take the pieces one by one.
///
/// # Errors
/// A closed-shell state (the unrestricted legs need both spin densities),
/// an engine refusal, a coordinate outside `0..3N`, and the
/// solver failures; an unconverged-but-finite solve is RETURNED with
/// `report.converged = false` (design §2.2).
pub fn second_order_nuclear_pairs_unrestricted(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    pairs: &[(usize, usize)],
    solver_config: &ResponseSolverConfig,
) -> Result<Vec<SecondOrderResponseUnrestricted>> {
    use crate::response::assembly_2np1::{
        nuclear_first_order_legs_unrestricted, unrestricted_system,
    };
    let nat = molecule.len();
    let ndof = 3 * nat;
    for &(a, b) in pairs {
        if a >= ndof || b >= ndof {
            return Err(GxtbError::InvalidInput(format!(
                "open-shell nuclear pair ({a}, {b}): a coordinate is outside 0..{ndof}"
            )));
        }
    }
    let mut options = crate::nn::path::fitted(scf_options, molecule)?;
    options.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    let system = unrestricted_system(&generated)?;
    let response_system = ResponseSystem::molecular_unrestricted(&system)?;
    let (legs, _status) = nuclear_first_order_legs_unrestricted(
        calculator,
        molecule,
        &options,
        &mut generated,
        &system,
        &response_system,
        solver_config,
    )?;
    let (p_alpha, p_beta) = {
        let state = &generated.electronic_state;
        (
            state
                .alpha_density
                .clone()
                .ok_or_else(|| missing("converged α density"))?,
            state
                .beta_density
                .clone()
                .ok_or_else(|| missing("converged β density"))?,
        )
    };
    let mut total = p_alpha;
    total.add_assign(&p_beta)?;
    let unit = |dof: usize| -> Vec<[f64; 3]> {
        let mut pattern = vec![[0.0; 3]; nat];
        pattern[dof / 3][dof % 3] = 1.0;
        pattern
    };
    // The frozen objects of every pair first (the engine borrows the state,
    // the solves need it mutably).
    let frozen: Vec<FrozenPairUnrestricted> = {
        let engine = FrozenKernelJet::new(calculator, molecule, &options, &generated, &total);
        pairs
            .iter()
            .map(|&(a, b)| {
                frozen_pair_objects_unrestricted_nuclear(
                    &engine,
                    &unit(a),
                    &unit(b),
                    [&legs[0][a].density, &legs[1][a].density],
                    [&legs[0][b].density, &legs[1][b].density],
                )
            })
            .collect::<Result<_>>()?
    };
    let mut out = Vec::with_capacity(pairs.len());
    for (&(a, b), frozen) in pairs.iter().zip(frozen.iter()) {
        out.push(second_order_pair_response_unrestricted(
            &mut generated,
            &options,
            solver_config,
            &system,
            &response_system,
            [&legs[0][a], &legs[1][a]],
            [&legs[0][b], &legs[1][b]],
            frozen,
        )?);
    }
    Ok(out)
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "the second-order field response requires the {what} on the converged state"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::warning_sink;
    use crate::jet::richardson_arbitrated;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::field_difference_hyperpolarizability;
    use crate::response::perturbation::{AnalyticFirstOrderAdapter, ResponseContext};
    use crate::response::polarizability::static_polarizability_and_response;
    use crate::response::solver::WARNING_PREFIX;

    /// A distorted NH₂ radical (doublet): no symmetry, an open shell.
    fn distorted_nh2() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 7,
                    position: [0.021, -0.013, -0.071],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.842, 0.117, 0.352],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.612, 1.734, -0.208],
                },
            ],
            0,
            2,
        )
        .expect("NH2")
    }

    /// The open-shell frozen-kernel engine: the open-shell nuclear pair. `P^{(ab)}_σ` of the coupled pair
    /// solve against the Richardson-arbitrated central difference of the
    /// unrestricted first-order legs' `P^a_σ` along `b` (three steps, ratio
    /// in [3.5, 4.5]), per spin; and the `(b, a)` pair is the same object
    /// (measured on the unsymmetrized solves).
    #[test]
    fn open_shell_nuclear_pair_matches_the_richardson_difference_of_the_uhf_legs() {
        use crate::response::assembly_2np1::{
            nuclear_first_order_legs_unrestricted, unrestricted_system,
        };
        use crate::response::kernel_jet::FrozenKernelJet;
        let calculator = calculator();
        let molecule = distorted_nh2();
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-12);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-10);
        options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-10);
        let config = ResponseSolverConfig::default();
        let nat = molecule.len();
        let (a, b) = (1usize, 5usize);
        let unit = |dof: usize| -> Vec<[f64; 3]> {
            let mut pattern = vec![[0.0; 3]; nat];
            pattern[dof / 3][dof % 3] = 1.0;
            pattern
        };
        // The unrestricted legs of a geometry (a fresh UHF state each).
        let legs_at = |mol: &Molecule| {
            let mut generated = calculator
                .generate_scf_state(mol, options.clone())
                .expect("UHF SCF");
            let system = unrestricted_system(&generated).expect("UCPHF system");
            let response_system =
                ResponseSystem::molecular_unrestricted(&system).expect("response system");
            let (legs, status) = nuclear_first_order_legs_unrestricted(
                &calculator,
                mol,
                &options,
                &mut generated,
                &system,
                &response_system,
                &config,
            )
            .expect("unrestricted legs");
            assert!(status.converged, "the UHF legs must converge");
            (legs, generated, system, response_system)
        };
        let (legs, mut generated, system, response_system) = legs_at(&molecule);
        let p_alpha = generated.electronic_state.alpha_density.clone().expect("α");
        let p_beta = generated.electronic_state.beta_density.clone().expect("β");
        let mut total = p_alpha.clone();
        total.add_assign(&p_beta).expect("shape");
        let nao = total.nrows();
        // Both frozen pair objects first: the engine borrows the state, the
        // pair solves below need it mutably.
        let (frozen, frozen_ba) = {
            let engine = FrozenKernelJet::new(&calculator, &molecule, &options, &generated, &total);
            (
                frozen_pair_objects_unrestricted_nuclear(
                    &engine,
                    &unit(a),
                    &unit(b),
                    [&legs[0][a].density, &legs[1][a].density],
                    [&legs[0][b].density, &legs[1][b].density],
                )
                .expect("open-shell frozen pair"),
                frozen_pair_objects_unrestricted_nuclear(
                    &engine,
                    &unit(b),
                    &unit(a),
                    [&legs[0][b].density, &legs[1][b].density],
                    [&legs[0][a].density, &legs[1][a].density],
                )
                .expect("open-shell frozen pair (b, a)"),
            )
        };
        let pair = second_order_pair_response_unrestricted(
            &mut generated,
            &options,
            &config,
            &system,
            &response_system,
            [&legs[0][a], &legs[1][a]],
            [&legs[0][b], &legs[1][b]],
            &frozen,
        )
        .expect("open-shell pair solve");
        assert!(pair.report.converged, "{:?}", pair.report.warnings);
        // The (b, a) order: the same object, measured.
        let pair_ba = second_order_pair_response_unrestricted(
            &mut generated,
            &options,
            &config,
            &system,
            &response_system,
            [&legs[0][b], &legs[1][b]],
            [&legs[0][a], &legs[1][a]],
            &frozen_ba,
        )
        .expect("open-shell pair solve (b, a)");
        let max_diff = |m: &Matrix, r: &Matrix| -> f64 {
            let mut worst = 0.0_f64;
            for i in 0..nao {
                for j in 0..nao {
                    worst = worst.max((m[(i, j)] - r[(i, j)]).abs());
                }
            }
            worst
        };
        let scale = pair.p_ab[0].max_abs().max(pair.p_ab[1].max_abs());
        let asym = max_diff(&pair.p_ab[0], &pair_ba.p_ab[0])
            .max(max_diff(&pair.p_ab[1], &pair_ba.p_ab[1]));
        // Richardson: the legs' P^a_σ at ±h, ±h/2, ±h/4 along b.
        let displaced = |h: f64| -> Molecule {
            let mut atoms = molecule.atoms().to_vec();
            atoms[b / 3].position[b % 3] += h;
            Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("displaced NH2")
        };
        let central = |h: f64| -> [Matrix; 2] {
            let (plus, ..) = legs_at(&displaced(h));
            let (minus, ..) = legs_at(&displaced(-h));
            [0, 1].map(|spin| {
                let mut d = plus[spin][a].density.clone();
                d.add_scaled_assign(&minus[spin][a].density, -1.0)
                    .expect("shape");
                d.scaled(1.0 / (2.0 * h))
            })
        };
        let h = 2.0e-3;
        let d1 = central(h);
        let d2 = central(h / 2.0);
        let d4 = central(h / 4.0);
        let mut worst = 0.0_f64;
        let mut worst_ratio = 0.0_f64;
        for spin in 0..2 {
            let step_a = max_diff(&d1[spin], &d2[spin]);
            let step_b = max_diff(&d2[spin], &d4[spin]);
            let ratio = step_a / step_b.max(f64::MIN_POSITIVE);
            worst_ratio = worst_ratio.max((ratio - 4.0).abs());
            assert!(
                (3.5..=4.5).contains(&ratio),
                "spin {spin}: the difference does not converge as h² (ratio {ratio:.3})"
            );
            let mut richardson = d4[spin].scaled(4.0 / 3.0);
            richardson
                .add_scaled_assign(&d2[spin], -1.0 / 3.0)
                .expect("shape");
            worst = worst.max(max_diff(&pair.p_ab[spin], &richardson));
        }
        eprintln!(
            "SECOND_ORDER open-shell nuclear pair ({a},{b}): P^(ab) vs the Richardson difference of \
             the UHF legs {worst:.3e} on scale {scale:.3e} (worst |ratio − 4| {worst_ratio:.3}); \
             (a,b) vs (b,a) asymmetry {asym:.3e}"
        );
        assert!(scale > 1.0e-3, "vacuous P^(ab)");
        assert!(worst <= 1.0e-6 * scale);
        assert!(asym <= 1.0e-9 * scale);
    }

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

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
        .expect("water molecule")
    }

    /// A DISTORTED water (bohr): no symmetry plane, no equal bond lengths —
    /// every `β` component is nonzero, so the permutation gates are not
    /// satisfied by symmetry alone.
    fn distorted_water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.031, -0.017, -0.121],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.214, 1.611, 1.052],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.148, -1.372, 1.219],
                },
            ],
            0,
        )
        .expect("distorted water")
    }

    /// Tight SCF: the second-order gates difference nearly-equal first-order
    /// responses, so the SCF's own convergence noise must sit far below the
    /// physical signal (the `hyperpolarizability.rs` recipe).
    fn tight_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-12);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-10);
        options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-10);
        options
    }

    fn max_abs_difference(a: &Matrix, b: &Matrix) -> f64 {
        let mut worst = 0.0_f64;
        for r in 0..a.nrows() {
            for c in 0..a.ncols() {
                worst = worst.max((a[(r, c)] - b[(r, c)]).abs());
            }
        }
        worst
    }

    fn second_order_at_zero_field(
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> FieldSecondOrder {
        let mut generated = calculator()
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        second_order_field_responses_from_state(
            &mut generated,
            options,
            &ResponseSolverConfig::default(),
        )
        .expect("second-order field response")
    }

    /// `dP/dF_α` at a shifted base field — the finite-field reference of gate
    /// (a). The first-order solve runs in the SAME parallel-transport gauge
    /// (`𝔰^F ≡ 0`, so `U^F_oo = 0` at every field).
    fn first_order_densities_at(
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        field: [f64; 3],
    ) -> Vec<Matrix> {
        let mut shifted = options.clone();
        shifted.electric_field = Some(field);
        let mut generated = calculator()
            .generate_scf_state(molecule, shifted.clone())
            .expect("finite-field SCF");
        let (_, response) =
            static_polarizability_and_response(&mut generated, &shifted).expect("field response");
        response.dp_dfield
    }

    // -- gate (a) ------------------------------------------------------------

    /// design §4 gate: ELEMENT-WISE `P^{(F_αF_β)}` against the central finite
    /// difference of the analytic `P^{(F_α)}` over `F_β`, Richardson
    /// extrapolated from `h ∈ {2e-3, 1e-3, 5e-4}` and arbitrated with
    /// [`richardson_arbitrated`] on a fixed random contraction (the ratio
    /// window `[3.5, 4.5]` is the kink / round-off detector of design §1.6(d)).
    /// The frozen Fock Hessian Jet gate: a NUCLEAR second-order pair `(R_a, R_b)` — the frozen Fock
    /// Hessian matrix `F^{(ab)}_frozen` from the frozen-kernel Jet's `s⁰`
    /// slot through `JetFrozenAdapter::fock([R, R])` (the object the nuclear frozen-Fock derivatives
    /// refusal withheld) — against the Richardson difference of the
    /// first-order density `dP/dR_a` re-solved at `R ± h e_b` (gauge-free:
    /// the AO density), plus the pair symmetry `P^{(ab)} = P^{(ba)}` of two
    /// INDEPENDENT solves (nothing symmetrized).
    #[test]
    fn second_order_nuclear_pair_density_matches_the_richardson_difference_of_dp_dr() {
        use crate::response::assembly_2np1::nuclear_first_order_legs;
        use crate::response::perturbation::JetFrozenAdapter;
        let calculator = calculator();
        let molecule = distorted_water();
        let mut options = tight_options();
        options.include_derivative_buffers = true;
        let config = ResponseSolverConfig::default();
        let (a, b) = (1usize, 5usize);
        // The converged state, its propagator and every first-order nuclear
        // leg (dP/dR included) at a geometry.
        let legs_at = |mol: &Molecule| -> (
            GeneratedScfState,
            Vec<FirstOrderLeg>,
            OccVirtResponsePropagator,
        ) {
            let mut generated = calculator
                .generate_scf_state(mol, options.clone())
                .expect("SCF");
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
            let system = ResponseSystem::molecular_restricted(&propagator).expect("system");
            let (legs, status) = nuclear_first_order_legs(
                &calculator,
                mol,
                &options,
                &mut generated,
                &propagator,
                &system,
                &config,
            )
            .expect("first-order legs");
            assert!(status.converged, "the first-order legs did not converge");
            (generated, legs, propagator)
        };
        let (mut generated, legs, propagator) = legs_at(&molecule);
        let density = generated.electronic_state.density.clone().expect("density");
        let system = ResponseSystem::molecular_restricted(&propagator).expect("system");
        let (frozen_ab, frozen_ba) = {
            let context = ResponseContext {
                calculator: &calculator,
                molecule: &molecule,
                options: &options,
                state: &generated,
                density: &density,
            };
            let adapter = JetFrozenAdapter::new(&context);
            (
                frozen_pair_objects(
                    Some(&adapter),
                    legs[a].id,
                    legs[b].id,
                    &legs[a].density,
                    &legs[b].density,
                )
                .expect("frozen (a, b)"),
                frozen_pair_objects(
                    Some(&adapter),
                    legs[b].id,
                    legs[a].id,
                    &legs[b].density,
                    &legs[a].density,
                )
                .expect("frozen (b, a)"),
            )
        };
        assert!(frozen_ab.fock.is_some(), "F^(ab)_frozen was not supplied");
        assert!(frozen_ab.overlap.is_some(), "S^(ab) was not supplied");
        let response_ab = second_order_pair_response(
            &mut generated,
            &options,
            &config,
            &propagator,
            &system,
            &legs[a],
            &legs[b],
            &frozen_ab,
        )
        .expect("(a, b)");
        let response_ba = second_order_pair_response(
            &mut generated,
            &options,
            &config,
            &propagator,
            &system,
            &legs[b],
            &legs[a],
            &frozen_ba,
        )
        .expect("(b, a)");
        assert!(response_ab.report.converged && response_ba.report.converged);
        let p_ab = &response_ab.p_ab;
        let scale = p_ab.max_abs();
        let symmetry = max_abs_difference(p_ab, &response_ba.p_ab);
        // The Richardson difference of dP/dR_a along R_b.
        let dp_a_at = |step: f64| -> Matrix {
            let mut atoms = molecule.atoms().to_vec();
            atoms[b / 3].position[b % 3] += step;
            let moved = Molecule::new(atoms, 0).expect("displaced water");
            let (_, moved_legs, _) = legs_at(&moved);
            moved_legs[a].density.clone()
        };
        let h = 1.0e-3;
        let central = |hh: f64| -> Matrix {
            let mut d = dp_a_at(hh);
            d.add_scaled_assign(&dp_a_at(-hh), -1.0).expect("shape");
            d.scaled(1.0 / (2.0 * hh))
        };
        let d_h = central(h);
        let d_h2 = central(0.5 * h);
        let mut richardson = d_h2.scaled(4.0);
        richardson.add_scaled_assign(&d_h, -1.0).expect("shape");
        let richardson = richardson.scaled(1.0 / 3.0);
        let worst = max_abs_difference(p_ab, &richardson);
        let err_h = max_abs_difference(p_ab, &d_h);
        let err_h2 = max_abs_difference(p_ab, &d_h2);
        eprintln!(
            "SECOND-ORDER nuclear pair ({a},{b}): |P^(ab)| {scale:.3e}, vs Richardson FD \
             {worst:.3e} (FD error at h / h/2 = {err_h:.3e} / {err_h2:.3e}, ratio {:.3}), \
             |P^(ab) − P^(ba)| {symmetry:.3e}",
            err_h / err_h2.max(1.0e-300)
        );
        assert!(scale > 1.0e-3, "vacuous: |P^(ab)| = {scale:.3e}");
        assert!(
            worst <= 1.0e-6 * scale,
            "P^(ab) vs Richardson FD: {worst:.3e} > 1e-6 × {scale:.3e}"
        );
        assert!(
            symmetry <= 1.0e-9 * scale,
            "P^(ab) − P^(ba): {symmetry:.3e} > 1e-9 × {scale:.3e}"
        );
    }

    #[test]
    fn second_order_field_density_matches_the_finite_field_difference() {
        for (label, molecule) in [("water", water()), ("distorted water", distorted_water())] {
            let options = tight_options();
            let analytic = second_order_at_zero_field(&molecule, &options);
            assert!(analytic.converged, "{label}: first/second-order solves");
            let scale = analytic
                .first_order
                .dp_dfield
                .iter()
                .map(|p| p.max_abs())
                .fold(0.0_f64, f64::max);
            assert!(scale > 1.0e-3, "{label}: ‖P^(F)‖ = {scale:.3e} (vacuous)");
            let tolerance = 1.0e-6 * scale;

            let h = 2.0e-3;
            let steps = [h, -h, 0.5 * h, -0.5 * h, 0.25 * h, -0.25 * h];
            // A fixed random symmetric probe for the scalar arbitration.
            let nao = analytic.first_order.dp_dfield[0].nrows();
            let probe = {
                let mut state = 0x5eed_1234_u64;
                let mut next = move || {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state as f64 / u64::MAX as f64) - 0.5
                };
                let mut m = Matrix::zeros(nao, nao);
                for r in 0..nao {
                    for c in 0..nao {
                        m[(r, c)] = next();
                    }
                }
                m.symmetrize();
                m
            };

            for beta in 0..3 {
                // Six finite-field states per perturbed axis; each yields all
                // three P^(F_α), so the sweep costs 6 SCFs per β.
                let samples: Vec<(f64, Vec<Matrix>)> = steps
                    .iter()
                    .map(|&t| {
                        let mut field = [0.0; 3];
                        field[beta] = t;
                        (t, first_order_densities_at(&molecule, &options, field))
                    })
                    .collect();
                let sample = |t: f64| -> &Vec<Matrix> {
                    &samples
                        .iter()
                        .find(|(step, _)| *step == t)
                        .unwrap_or_else(|| panic!("no finite-field sample at t = {t:e}"))
                        .1
                };

                for alpha in 0..=beta {
                    // Element-wise Richardson matrix (4·D_{h/2} − D_h)/3.
                    let central = |step: f64| -> Matrix {
                        let mut d = sample(step)[alpha].clone();
                        d.add_scaled_assign(&sample(-step)[alpha], -1.0)
                            .expect("central difference");
                        d.scaled(1.0 / (2.0 * step))
                    };
                    let d_h = central(h);
                    let d_h2 = central(0.5 * h);
                    let mut richardson = d_h2.scaled(4.0);
                    richardson
                        .add_scaled_assign(&d_h, -1.0)
                        .expect("richardson");
                    let richardson = richardson.scaled(1.0 / 3.0);

                    let reference = analytic
                        .density(alpha, beta)
                        .unwrap_or_else(|| panic!("pair ({alpha}, {beta})"));
                    let worst = max_abs_difference(reference, &richardson);

                    // Scalar arbitration on the probe contraction.
                    let estimate = richardson_arbitrated(
                        |t| {
                            sample(t)[alpha]
                                .trace_product(&probe)
                                .expect("probe contraction")
                        },
                        h,
                    )
                    .unwrap_or_else(|error| panic!("{label} pair ({alpha}, {beta}): {error}"));
                    let probe_analytic =
                        reference.trace_product(&probe).expect("probe contraction");
                    let probe_error = (probe_analytic - estimate.richardson).abs();

                    eprintln!(
                        "second-order response gate(a) {label} P^(F{alpha}F{beta}): max|analytic − richardson| = \
                         {worst:.3e} (tol {tolerance:.3e}, ‖P^(F)‖ = {scale:.3e}); probe ratio = \
                         {:.4}, |probe error| = {probe_error:.3e}",
                        estimate.ratio
                    );
                    assert!(
                        reference.max_abs() > 1.0e-6,
                        "{label} ({alpha},{beta}): P^(ab) ~ 0 (vacuous)"
                    );
                    assert!(
                        worst <= tolerance,
                        "{label} ({alpha},{beta}): element-wise error {worst:.3e} > {tolerance:.3e}"
                    );
                }
            }
        }
    }

    // -- gate (b) ------------------------------------------------------------

    /// `U^{(ab)}_vo == U^{(ba)}_vo`: the right-hand side is built
    /// NON-symmetrically (per-leg terms, `g[P^a,P^b]` versus `g[P^b,P^a]`,
    /// `T^{(ab)}` versus `T^{(ba)}`), so the two orders run different
    /// arithmetic and the agreement is a real check.
    #[test]
    fn the_pair_response_is_symmetric_in_its_two_perturbations() {
        let options = tight_options();
        let molecule = distorted_water();
        let mut generated = calculator()
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let config = ResponseSolverConfig::default();
        let forward = second_order_field_responses_from_state(&mut generated, &options, &config)
            .expect("forward pairs");

        // Rebuild the legs and solve the MIRRORED order for the three
        // off-diagonal pairs.
        let (fock, overlap, electrons) = {
            let state = &generated.electronic_state;
            (
                state.fock.clone().expect("Fock"),
                state.overlap.clone().expect("overlap"),
                state.electron_count.expect("electrons"),
            )
        };
        let propagator =
            OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)
                .expect("propagator");
        let system = ResponseSystem::molecular_restricted(&propagator).expect("system");
        let legs = field_legs(&mut generated, &options, &propagator, &forward);

        let mut worst_overall = 0.0_f64;
        for (alpha, beta) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let frozen = frozen_pair_objects(
                None,
                legs[beta].id,
                legs[alpha].id,
                &legs[beta].density,
                &legs[alpha].density,
            )
            .expect("frozen pair");
            let mirrored = second_order_pair_response(
                &mut generated,
                &options,
                &config,
                &propagator,
                &system,
                &legs[beta],
                &legs[alpha],
                &frozen,
            )
            .expect("mirrored pair");
            let forward_u = forward
                .pairs
                .iter()
                .find(|p| p.axes == (alpha, beta))
                .expect("forward pair")
                .response
                .u_vo
                .to_ov_matrices(&system)
                .expect("forward amplitudes")
                .remove(0);
            let mirrored_u = mirrored
                .u_vo
                .to_ov_matrices(&system)
                .expect("mirrored amplitudes")
                .remove(0);
            let worst = max_abs_difference(&forward_u, &mirrored_u);
            eprintln!(
                "second-order response gate(b) U^(F{alpha}F{beta})_vo vs U^(F{beta}F{alpha})_vo: {worst:.3e} \
                 (‖U‖∞ = {:.3e})",
                forward_u.max_abs()
            );
            assert!(forward_u.max_abs() > 1.0e-6, "vacuous amplitudes");
            worst_overall = worst_overall.max(worst);
        }
        assert!(
            worst_overall <= 1.0e-9,
            "U^{{(ab)}}_vo != U^{{(ba)}}_vo: {worst_overall:.3e}"
        );
    }

    /// Rebuild the three first-order field legs from a finished
    /// [`FieldSecondOrder`] (the test-side mirror of the private loop in
    /// `second_order_field_responses_from_state`).
    fn field_legs(
        generated: &mut GeneratedScfState,
        options: &GeneratedScfOptions,
        propagator: &OccVirtResponsePropagator,
        finished: &FieldSecondOrder,
    ) -> Vec<FirstOrderLeg> {
        let norb = propagator.num_orbitals();
        let occupied = propagator.occupied_indices();
        let virtuals = propagator.virtual_indices();
        let amplitudes = finished
            .first_order
            .u_restricted
            .as_ref()
            .expect("restricted amplitudes");
        let mut legs = Vec::with_capacity(3);
        for axis in 0..3 {
            let density = finished.first_order.dp_dfield[axis].clone();
            let kernel = cpscf_analytic_kernel_apply(
                &generated.electronic_state,
                &mut generated.scc_potential,
                options,
                &density,
            )
            .expect("kernel");
            let mut fock_ao = finished.field_operators[axis].clone();
            fock_ao.add_assign(&kernel).expect("F^(a)");
            let fock_mo = propagator.fock_to_mo(&fock_ao).expect("MO Fock");
            let mut rotation = Matrix::zeros(norb, norb);
            for &v in &virtuals {
                for &i in &occupied {
                    rotation[(v, i)] = amplitudes[axis][(v, i)];
                }
            }
            legs.push(
                FirstOrderLeg::new(
                    propagator,
                    PerturbationId::ElectricField { axis },
                    rotation,
                    fock_mo,
                    Matrix::zeros(norb, norb),
                    density,
                )
                .expect("leg"),
            );
        }
        legs
    }

    // -- gate (c) ------------------------------------------------------------

    /// `β` from the analytic `P^{(F_αF_β)}` against the finite-field `∂α/∂F`
    /// route, plus Kleinman symmetry of the analytic tensor (which nothing in
    /// the construction imposes: the pair index sits on the density and the
    /// observable index on the operator).
    ///
    /// The reference is [`field_difference_hyperpolarizability`] and NOT
    /// `static_hyperpolarizability`: since analytic production β the latter ROUTES, and
    /// on this closed-shell zero-field fixture it would return the analytic
    /// `2n+1` tensor — turning this gate into a comparison of two analytic
    /// routes and silently retiring the only finite-difference check on the
    /// Second-order response second-order density.
    #[test]
    fn analytic_beta_matches_the_finite_field_alpha_derivative() {
        for (label, molecule) in [("water", water()), ("distorted water", distorted_water())] {
            let options = tight_options();
            let analytic = second_order_at_zero_field(&molecule, &options);
            let beta = analytic.hyperpolarizability().expect("β");
            let reference = field_difference_hyperpolarizability(
                &calculator(),
                &molecule,
                &options,
                crate::response::DEFAULT_FIELD_STEP,
            )
            .expect("FD-α β");

            let scale = (0..3)
                .flat_map(|g| (0..3).flat_map(move |a| (0..3).map(move |b| (g, a, b))))
                .map(|(g, a, b)| beta[g][a][b].abs())
                .fold(0.0_f64, f64::max);
            assert!(scale > 1.0e-2, "{label}: |β|max = {scale:.3e} (vacuous)");

            let mut worst_fd = 0.0_f64;
            let mut worst_kleinman = 0.0_f64;
            for g in 0..3 {
                for a in 0..3 {
                    for b in 0..3 {
                        worst_fd = worst_fd.max((beta[g][a][b] - reference.tensor[g][a][b]).abs());
                        for &other in &[
                            beta[g][b][a],
                            beta[a][g][b],
                            beta[a][b][g],
                            beta[b][g][a],
                            beta[b][a][g],
                        ] {
                            worst_kleinman = worst_kleinman.max((beta[g][a][b] - other).abs());
                        }
                    }
                }
            }
            eprintln!(
                "second-order response gate(c) {label}: |β|max = {scale:.4e}, max|β_analytic − β_FD| = \
                 {worst_fd:.3e} (rel {:.3e}), Kleinman = {:.3e} (rel {:.3e})",
                worst_fd / scale,
                worst_kleinman,
                worst_kleinman / scale
            );
            eprintln!(
                "  β_zzz analytic {:.6} vs FD {:.6}; β_zxx analytic {:.6} vs FD {:.6}",
                beta[2][2][2], reference.tensor[2][2][2], beta[2][0][0], reference.tensor[2][0][0]
            );
            assert!(
                worst_fd / scale <= 1.0e-4,
                "{label}: β vs FD-α relative error {:.3e}",
                worst_fd / scale
            );
            assert!(
                worst_kleinman / scale <= 1.0e-6,
                "{label}: Kleinman asymmetry {:.3e}",
                worst_kleinman / scale
            );
        }
    }

    // -- gate (f) ------------------------------------------------------------

    /// design §2.2 convergence-report policy on a SECOND-order solve: capping
    /// the iterations at one returns the pair with `converged = false` and a
    /// `WARNING [cpscf]` line that NAMES the pair, in the result and in the
    /// warning sink.
    #[test]
    fn an_artificially_capped_pair_solve_is_returned_with_a_named_warning() {
        let options = tight_options();
        let molecule = water();
        let mut generated = calculator()
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let mut capped = ResponseSolverConfig::default();
        capped.max_iterations = 1;
        let (result, sink) = warning_sink::capture(|| {
            second_order_field_responses_from_state(&mut generated, &options, &capped)
        });
        let result = result.expect("returned, not an error");
        assert!(!result.converged, "a one-iteration solve cannot converge");
        let pair_lines: Vec<&String> = result
            .warnings
            .iter()
            .filter(|line| line.contains("second-order ("))
            .collect();
        assert!(
            !pair_lines.is_empty(),
            "no second-order warning line: {:?}",
            result.warnings
        );
        for line in &pair_lines {
            assert!(line.starts_with(WARNING_PREFIX), "{line}");
            assert!(line.contains("after 1 iteration"), "{line}");
        }
        // Every pair label is well formed and at least one names a concrete
        // (F_α, F_β) pair.
        assert!(
            pair_lines
                .iter()
                .any(|line| line.contains("second-order (F(x), F(x))")),
            "no line names the (x, x) pair: {pair_lines:?}"
        );
        // The sink saw exactly the second-order lines (the first-order ones
        // were emitted inside the polarizability call, which the capture also
        // wraps, so the sink is the concatenation).
        for line in &pair_lines {
            assert!(sink.contains(line), "sink is missing {line}");
        }
        eprintln!(
            "second-order response gate(f) second-order non-convergence line: {}",
            pair_lines[0]
        );

        // The default configuration is clean on the same molecule.
        let clean = second_order_field_responses_from_state(
            &mut generated,
            &options,
            &ResponseSolverConfig::default(),
        )
        .expect("clean second-order response");
        assert!(clean.converged && clean.warnings.is_empty());
        assert_eq!(clean.pairs.len(), 6);
    }

    // -- the frozen-object wiring --------------------------------------------

    /// A nuclear-coordinate pair is WIRED but refused: `frozen_pair_objects`
    /// asks the `FrozenJet` for `F^{(ab)}` and propagates its typed
    /// "second-order frozen Jet Fock" refusal — no zeros are stubbed in.
    #[test]
    fn a_nuclear_pair_propagates_the_frozen_jet_refusal() {
        let options = tight_options();
        let molecule = water();
        let calculator = calculator();
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        let context = ResponseContext {
            calculator: &calculator,
            molecule: &molecule,
            options: &options,
            state: &generated,
            density: &density,
        };
        let jet = AnalyticFirstOrderAdapter::new(&context);
        let a = PerturbationId::NuclearDisplacement {
            atom: 0,
            axis: 0,
            q: [0.0; 3],
        };
        let b = PerturbationId::NuclearDisplacement {
            atom: 1,
            axis: 2,
            q: [0.0; 3],
        };
        let error = frozen_pair_objects(Some(&jet), a, b, &density, &density)
            .expect_err("the Jet has no order-2 channel yet");
        let message = error.to_string();
        eprintln!("second-order response nuclear-pair refusal: {message}");
        assert!(
            message.contains("second-order frozen Jet Fock"),
            "{message}"
        );

        // Without a Jet the requirement is reported, still not stubbed.
        let error =
            frozen_pair_objects(None, a, b, &density, &density).expect_err("no frozen source");
        let message = error.to_string();
        assert!(message.contains("FrozenJet"), "{message}");
        assert!(
            message.contains("second-order frozen Jet Fock"),
            "{message}"
        );

        // The field pair, by contrast, is exactly zero — and its density
        // partner is zero too (the other half of the field assertion).
        let field = PerturbationId::ElectricField { axis: 1 };
        let frozen = frozen_pair_objects(None, field, field, &density, &density)
            .expect("field pair is closed form");
        assert!(frozen.fock.is_none() && frozen.overlap.is_none());
        assert!(frozen.fock_p_a.is_none() && frozen.fock_p_b.is_none());
    }

    /// An open-shell reference is a TYPED refusal naming the missing
    /// unrestricted third-derivative kernel, not a silently restricted answer.
    #[test]
    fn an_open_shell_reference_is_refused() {
        let molecule = Molecule::with_charge_and_multiplicity(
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
        .expect("CH3 radical");
        let options = tight_options();
        let mut generated = calculator()
            .generate_scf_state(&molecule, options.clone())
            .expect("UHF SCF");
        let error = second_order_field_responses_from_state(
            &mut generated,
            &options,
            &ResponseSolverConfig::default(),
        )
        .expect_err("open shell is a second-order response deferral");
        let message = error.to_string();
        eprintln!("second-order response open-shell refusal: {message}");
        assert!(
            message.contains("open-shell second-order response"),
            "{message}"
        );
        assert!(message.contains("unrestricted_g_matrix"), "{message}");
    }

    /// The `F^{(a)}_P[X] = 0` half of the field assertion, asked of the
    /// production [`Perturbation`] surface on a converged state.
    #[test]
    fn the_field_density_partner_is_identically_zero() {
        let options = tight_options();
        let molecule = water();
        let calculator = calculator();
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        let context = ResponseContext {
            calculator: &calculator,
            molecule: &molecule,
            options: &options,
            state: &generated,
            density: &density,
        };
        for axis in 0..3 {
            let field = ElectricField::new(axis);
            assert!(!field.has_overlap_response(), "axis {axis}: S^(a) != 0");
            let operator = field.first_order(&context).expect("first order");
            assert!(operator.overlap.is_none(), "axis {axis}: S^(a) present");
            let partner = field
                .fock_density_partner(&context, &AoBlocks::Molecular(density.clone()))
                .expect("density partner");
            assert!(partner.is_none(), "axis {axis}: F^(a)_P[X] != 0");
        }
    }

    // -- the RHS itself -------------------------------------------------------

    /// With every ingredient zeroed except one bracket, the fixed-projector
    /// right-hand side reproduces that bracket exactly — a direct read of
    /// theory §3.3 term by term, independent of any SCF.
    #[test]
    fn the_fixed_projector_reproduces_each_bracket() {
        let options = tight_options();
        let molecule = water();
        let generated = calculator()
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let (fock, overlap, electrons) = {
            let state = &generated.electronic_state;
            (
                state.fock.clone().expect("Fock"),
                state.overlap.clone().expect("overlap"),
                state.electron_count.expect("electrons"),
            )
        };
        let propagator =
            OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)
                .expect("propagator");
        let norb = propagator.num_orbitals();
        let occupied = propagator.occupied_indices();
        let virtuals = propagator.virtual_indices();
        let zero = Matrix::zeros(norb, norb);

        let mut counter = 0x1357_u64;
        let mut next = move || {
            counter ^= counter << 13;
            counter ^= counter >> 7;
            counter ^= counter << 17;
            (counter as f64 / u64::MAX as f64) - 0.5
        };
        let mut random = |scale: f64| {
            let mut m = Matrix::zeros(norb, norb);
            for r in 0..norb {
                for c in 0..norb {
                    m[(r, c)] = scale * next();
                }
            }
            m
        };
        let rotation_a = random(0.2);
        let rotation_b = random(0.3);
        let fock_a = random(0.25);
        let metric_a = random(0.15);

        // Only the −𝔉^aU^b term survives.
        let leg_a = FirstOrderLeg {
            id: PerturbationId::ElectricField { axis: 0 },
            rotation: rotation_a.clone(),
            fock_mo: fock_a.clone(),
            overlap_mo: zero.clone(),
            multiplier_mo: zero.clone(),
            density: Matrix::zeros(1, 1),
        };
        let leg_b = FirstOrderLeg {
            id: PerturbationId::ElectricField { axis: 1 },
            rotation: rotation_b.clone(),
            fock_mo: zero.clone(),
            overlap_mo: zero.clone(),
            multiplier_mo: zero.clone(),
            density: Matrix::zeros(1, 1),
        };
        let rhs = SecondOrderRhs::fixed_projector(&propagator, &leg_a, &leg_b, &zero, &zero)
            .expect("rhs");
        let expected = fock_a.mul(&rotation_b).expect("𝔉^aU^b").scaled(-1.0);
        for &v in &virtuals {
            for &i in &occupied {
                assert!((rhs[(v, i)] - expected[(v, i)]).abs() <= 1.0e-15);
            }
        }

        // Only the +𝔰^aU^bε_o term survives.
        let leg_a = FirstOrderLeg {
            overlap_mo: metric_a.clone(),
            fock_mo: zero.clone(),
            ..leg_a
        };
        let rhs = SecondOrderRhs::fixed_projector(&propagator, &leg_a, &leg_b, &zero, &zero)
            .expect("rhs");
        let product = metric_a.mul(&rotation_b).expect("𝔰^aU^b");
        for &v in &virtuals {
            for &i in &occupied {
                let want = product[(v, i)] * propagator.orbital_energies[i];
                assert!((rhs[(v, i)] - want).abs() <= 1.0e-15);
            }
        }

        // Only the +𝔰^{(ab)}ε_i term survives.
        let leg_a = FirstOrderLeg {
            overlap_mo: zero.clone(),
            rotation: zero.clone(),
            ..leg_a
        };
        let leg_b = FirstOrderLeg {
            rotation: zero.clone(),
            ..leg_b
        };
        let metric_ab = random(0.4);
        let rhs = SecondOrderRhs::fixed_projector(&propagator, &leg_a, &leg_b, &metric_ab, &zero)
            .expect("rhs");
        for &v in &virtuals {
            for &i in &occupied {
                let want = metric_ab[(v, i)] * propagator.orbital_energies[i];
                assert!((rhs[(v, i)] - want).abs() <= 1.0e-15);
            }
        }

        // The occupied-row / virtual-column entries are never written.
        assert_eq!(rhs[(occupied[0], occupied[0])], 0.0);
        assert_eq!(rhs[(virtuals[0], virtuals[0])], 0.0);
        // The state is still usable (no accidental mutation above).
        assert!(generated.electronic_state.density.is_some());
    }

    // -- the (R, F) pair through the frozen-pair wiring ----------------------

    /// The first-order NUCLEAR leg `U^{R_c}` of one coordinate — the analytic
    /// Hessian's CPHF geometry step through the unified response solver with the leg
    /// objects (`𝔉^R`, `𝔰^R`, `U^R_oo = −½𝔰^R_oo`, `ε^R_o`) completed
    /// (the same construction `raman.rs`'s the interchange gate uses for all `3N`).
    struct NuclearLegSetup<'a> {
        calculator: &'a GxtbCalculator,
        molecule: &'a Molecule,
        options: &'a GeneratedScfOptions,
        config: &'a ResponseSolverConfig,
    }

    fn nuclear_first_order_leg(
        setup: &NuclearLegSetup<'_>,
        generated: &mut GeneratedScfState,
        propagator: &OccVirtResponsePropagator,
        system: &ResponseSystem<f64>,
        coordinate: usize,
    ) -> FirstOrderLeg {
        use crate::hessian::cpscf::cphf_geometry_rhs;
        let (calculator, molecule, options, config) = (
            setup.calculator,
            setup.molecule,
            setup.options,
            setup.config,
        );
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        let fock_geometry = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_for(
            calculator,
            molecule,
            options,
            generated,
            &density,
            &[coordinate],
        )
        .expect("F_R column")
        .remove(0);
        let overlap_derivative = generated
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .expect("dS/dR")[coordinate]
            .clone();
        let occupied = propagator.occupied_indices();
        let virtuals = propagator.virtual_indices();
        let norb = propagator.num_orbitals();
        let state = &generated.electronic_state;
        let potential = &mut generated.scc_potential;
        let mut kernel = |dp: &Matrix| cpscf_analytic_kernel_apply(state, potential, options, dp);
        let rhs = cphf_geometry_rhs(propagator, &mut kernel, &fock_geometry, &overlap_derivative)
            .expect("CPHF geometry RHS")
            .scaled(-1.0);
        let solution = {
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                Ok(Density::restricted(kernel(dp.single()?)?))
            };
            solver::solve(
                system,
                &mut solver_kernel,
                &Amplitude::from_ov_matrices(system, &[&rhs]).expect("RHS import"),
                &format!("U^R(coordinate {coordinate})"),
                config,
            )
            .expect("U^R solve")
        };
        assert!(solution.converged, "U^R did not converge");
        let u = solution
            .amplitudes
            .to_ov_matrices(system)
            .expect("U^R")
            .remove(0);
        let mut density_r = propagator.amplitudes_to_ao_density(&u).expect("dP(U^R)");
        density_r
            .add_assign(
                &propagator
                    .metric_density_response(&overlap_derivative)
                    .expect("metric density term"),
            )
            .expect("accumulate");
        let mut fock_ao = fock_geometry.clone();
        fock_ao
            .add_assign(&kernel(&density_r).expect("K[P^R]"))
            .expect("accumulate");
        let fock_mo = propagator.fock_to_mo(&fock_ao).expect("𝔉^R");
        let overlap_mo = propagator.fock_to_mo(&overlap_derivative).expect("𝔰^R");
        let mut metric_oo = Matrix::zeros(occupied.len(), occupied.len());
        for (r, &i) in occupied.iter().enumerate() {
            for (c, &j) in occupied.iter().enumerate() {
                metric_oo[(r, c)] = overlap_mo[(i, j)];
            }
        }
        let rotation_oo = ParallelTransport::first_order::<f64>(&metric_oo);
        let mut rotation = Matrix::zeros(norb, norb);
        for (r, &i) in occupied.iter().enumerate() {
            for (c, &j) in occupied.iter().enumerate() {
                rotation[(i, j)] = rotation_oo[(r, c)];
            }
        }
        for &v in &virtuals {
            for &i in &occupied {
                rotation[(v, i)] = u[(v, i)];
            }
        }
        FirstOrderLeg::new(
            propagator,
            PerturbationId::NuclearDisplacement {
                atom: coordinate / 3,
                axis: coordinate % 3,
                q: [0.0; 3],
            },
            rotation,
            fock_mo,
            overlap_mo,
            density_r,
        )
        .expect("nuclear leg")
    }

    /// Deliverable 4 (design §4, the `(R, ·)` pairs): the MIXED `(R, F)`
    /// second-order response `U^{(R_c F_z)}` through [`frozen_pair_objects`]
    /// and [`second_order_pair_response`] — the Raman interchange pair that was
    /// unreachable while `fock_p([R],[X])` refused. Its frozen set is
    /// `F^{(RF)}` (the mixed table), `S^{(RF)} = None` (proven),
    /// `F^{(R)}_P[P^F]` (the frozen-kernel Jet) and `F^{(F)}_P[P^R] = 0`
    /// (proven). Gates (design §4): `P^{(RF)}` element by element against a
    /// Richardson-arbitrated field central difference of `P^{(R)}` (states
    /// re-converged at `±h`, the geometry response re-solved there), ratio in
    /// `[3.5, 4.5]`, `≤ 1e-6·‖P^{(R)}‖`; and `U^{(RF)}_vo == U^{(FR)}_vo`
    /// from the two slot orders, assembled separately and asserted.
    #[test]
    fn the_mixed_geometry_field_pair_matches_a_field_difference_of_the_geometry_response() {
        use crate::response::assembly_2np1::{field_first_order_legs, restricted_system};
        use crate::response::geometry_density::density_geometry_derivatives_for_with_report;
        use crate::response::perturbation::{JetFrozenAdapter, MixedFieldGeometry};
        let molecule = distorted_water();
        let mut options = tight_options();
        options.include_derivative_buffers = true;
        let calculator = calculator();
        let mut config = ResponseSolverConfig::default();
        config.tolerance = 1.0e-12;
        let coordinate = 4;
        let axis = 2;

        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let finished = second_order_field_responses_from_state(&mut generated, &options, &config)
            .expect("field second order");
        let (propagator, system) = restricted_system(&generated).expect("system");
        let field_legs =
            field_first_order_legs(&mut generated, &options, &propagator, &finished).expect("legs");
        let setup = NuclearLegSetup {
            calculator: &calculator,
            molecule: &molecule,
            options: &options,
            config: &config,
        };
        let nuclear_leg =
            nuclear_first_order_leg(&setup, &mut generated, &propagator, &system, coordinate);
        // The leg's density is the SAME object `geometry_density` returns
        // (the FD reference below is built from that route).
        let (p_r_route, _) = density_geometry_derivatives_for_with_report(
            &calculator,
            &molecule,
            &options,
            &mut generated,
            &[coordinate],
            &config,
        )
        .expect("dP/dR");
        let leg_vs_route = max_abs_difference(&nuclear_leg.density, &p_r_route[0]);
        assert!(
            leg_vs_route <= 1.0e-9 * nuclear_leg.density.max_abs(),
            "the nuclear leg's density is not geometry_density's: {leg_vs_route:.3e}"
        );

        let mixed = MixedFieldGeometry::build(&calculator, &molecule, &options, &mut generated)
            .expect("F^(FR) table");
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        let r = PerturbationId::NuclearDisplacement {
            atom: coordinate / 3,
            axis: coordinate % 3,
            q: [0.0; 3],
        };
        let f = PerturbationId::ElectricField { axis };
        let (frozen_rf, frozen_fr) = {
            let context = ResponseContext {
                calculator: &calculator,
                molecule: &molecule,
                options: &options,
                state: &generated,
                density: &density,
            };
            let jet = JetFrozenAdapter::new(&context).with_mixed_field_geometry(&mixed);
            (
                frozen_pair_objects(
                    Some(&jet),
                    r,
                    f,
                    &nuclear_leg.density,
                    &field_legs[axis].density,
                )
                .expect("(R, F) frozen objects"),
                frozen_pair_objects(
                    Some(&jet),
                    f,
                    r,
                    &field_legs[axis].density,
                    &nuclear_leg.density,
                )
                .expect("(F, R) frozen objects"),
            )
        };
        // The frozen set, checked: the mixed table, no metric response, a
        // non-zero kernel partner on the R slot, an exact zero on the F slot.
        assert_eq!(
            max_abs_difference(
                frozen_rf.fock.as_ref().expect("F^(RF)"),
                mixed.column(axis, coordinate).expect("column")
            ),
            0.0
        );
        assert!(frozen_rf.overlap.is_none(), "S^(RF) must be a proven None");
        assert!(frozen_rf.fock_p_a.as_ref().expect("F^(R)_P[P^F]").max_abs() > 1.0e-6);
        assert_eq!(
            frozen_rf.fock_p_b.as_ref().expect("F^(F)_P[P^R]").max_abs(),
            0.0
        );

        let response_rf = second_order_pair_response(
            &mut generated,
            &options,
            &config,
            &propagator,
            &system,
            &nuclear_leg,
            &field_legs[axis],
            &frozen_rf,
        )
        .expect("U^(RF)");
        let response_fr = second_order_pair_response(
            &mut generated,
            &options,
            &config,
            &propagator,
            &system,
            &field_legs[axis],
            &nuclear_leg,
            &frozen_fr,
        )
        .expect("U^(FR)");
        assert!(response_rf.report.converged && response_fr.report.converged);

        // (ab) vs (ba): the vo amplitudes and the densities, never symmetrized.
        let u_rf = response_rf
            .u_vo
            .to_ov_matrices(&system)
            .expect("U^(RF)_vo")
            .remove(0);
        let u_fr = response_fr
            .u_vo
            .to_ov_matrices(&system)
            .expect("U^(FR)_vo")
            .remove(0);
        let u_scale = u_rf.max_abs();
        let u_asym = max_abs_difference(&u_rf, &u_fr);
        let p_asym = max_abs_difference(&response_rf.p_ab, &response_fr.p_ab);
        eprintln!(
            "U^(RF): |U^(RF)_vo − U^(FR)_vo| = {u_asym:.3e} (scale {u_scale:.3e}); \
             |P^(RF) − P^(FR)| = {p_asym:.3e}"
        );
        assert!(u_scale > 1.0e-4, "vacuous pair response");
        assert!(
            u_asym <= 1.0e-9 * u_scale,
            "U^(RF)_vo ≠ U^(FR)_vo: {u_asym:.3e}"
        );
        assert!(
            p_asym <= 1.0e-9 * response_rf.p_ab.max_abs(),
            "P^(RF) ≠ P^(FR): {p_asym:.3e}"
        );

        // The field central difference of P^(R): states re-converged at ±h
        // along `axis`, the geometry response re-solved there.
        let p_r_at = |field: f64| -> Matrix {
            let mut at_field = options.clone();
            let mut vector = [0.0; 3];
            vector[axis] = field;
            at_field.electric_field = Some(vector);
            let mut state = calculator
                .generate_scf_state(&molecule, at_field.clone())
                .expect("SCF at finite field");
            density_geometry_derivatives_for_with_report(
                &calculator,
                &molecule,
                &at_field,
                &mut state,
                &[coordinate],
                &config,
            )
            .expect("dP/dR at finite field")
            .0
            .remove(0)
        };
        let central = |h: f64| -> Matrix {
            let mut out = p_r_at(h);
            out.add_scaled_assign(&p_r_at(-h), -1.0).expect("shape");
            out.scaled(1.0 / (2.0 * h))
        };
        let h = 4.0e-3;
        let d_h = central(h);
        let d_h2 = central(0.5 * h);
        let d_h4 = central(0.25 * h);
        let mut diff_1 = d_h.clone();
        diff_1.add_scaled_assign(&d_h2, -1.0).expect("shape");
        let mut diff_2 = d_h2.clone();
        diff_2.add_scaled_assign(&d_h4, -1.0).expect("shape");
        let ratio = diff_1.max_abs() / diff_2.max_abs();
        let mut richardson = d_h2.scaled(4.0 / 3.0);
        richardson
            .add_scaled_assign(&d_h, -1.0 / 3.0)
            .expect("shape");
        let error = max_abs_difference(&richardson, &response_rf.p_ab);
        let scale_first = nuclear_leg.density.max_abs();
        let scale_second = response_rf.p_ab.max_abs();
        eprintln!(
            "U^(RF): P^(RF) vs Richardson field difference of P^(R): |Δ| = {error:.3e} \
             (‖P^(R)‖ = {scale_first:.3e}, ‖P^(RF)‖ = {scale_second:.3e}, rel to P^(RF) \
             {:.3e}); ratio {ratio:.4}; |D_h − D_h/2| = {:.3e}, |D_h/2 − D_h/4| = {:.3e}",
            error / scale_second,
            diff_1.max_abs(),
            diff_2.max_abs()
        );
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the step-halving ratio {ratio:.4} is outside [3.5, 4.5]"
        );
        assert!(
            error <= 1.0e-6 * scale_first,
            "P^(RF) vs the field difference of P^(R): {error:.3e} > 1e-6 × {scale_first:.3e}"
        );
    }

    /// Dense `A x = b` by Gaussian elimination with partial pivoting — a
    /// test oracle for the small Casida systems below, nothing more.
    fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
        let n = b.len();
        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&r, &s| a[r][col].abs().total_cmp(&a[s][col].abs()))
                .expect("a pivot row");
            a.swap(col, pivot);
            b.swap(col, pivot);
            assert!(a[col][col].abs() > 1.0e-12, "singular test system");
            for row in (col + 1)..n {
                let factor = a[row][col] / a[col][col];
                for k in col..n {
                    a[row][k] -= factor * a[col][k];
                }
                b[row] -= factor * b[col];
            }
        }
        let mut x = vec![0.0; n];
        for row in (0..n).rev() {
            let mut value = b[row];
            for k in (row + 1)..n {
                value -= a[row][k] * x[k];
            }
            x[row] = value / a[row][row];
        }
        x
    }

    fn column(values: &[f64]) -> Matrix {
        Matrix::from_vec(values.len(), 1, values.to_vec()).expect("column")
    }

    /// The full `2m x 2m` Casida system `[[A − ω, B], [B, A + ω]] [X; Y] =
    /// −[V; s V]` with `A = (S⁺ + S⁻)/2`, `B = (S⁺ − S⁻)/2` (so `S⁺ = A + B`,
    /// `S⁻ = A − B`) and `s = +1` for a time-even, `−1` for a time-odd
    /// perturbation (the imaginary unit of `V = iM` factored out).
    fn casida(
        plus: &[Vec<f64>],
        minus: &[Vec<f64>],
        v: &[f64],
        omega: f64,
        sign: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let m = v.len();
        let mut big = vec![vec![0.0; 2 * m]; 2 * m];
        for r in 0..m {
            for c in 0..m {
                let a = 0.5 * (plus[r][c] + minus[r][c]);
                let b = 0.5 * (plus[r][c] - minus[r][c]);
                big[r][c] = a;
                big[r][m + c] = b;
                big[m + r][c] = b;
                big[m + r][m + c] = a;
            }
            big[r][r] -= omega;
            big[m + r][m + r] += omega;
        }
        let mut rhs = vec![0.0; 2 * m];
        for r in 0..m {
            rhs[r] = -v[r];
            rhs[m + r] = -sign * v[r];
        }
        let x = solve_dense(big, rhs);
        (x[..m].to_vec(), x[m..].to_vec())
    }

    /// Signed dynamic-response legs (theory §24.10.2): the signed leg IS the Casida pair, for BOTH
    /// parities, and reversing the frequency acts on it as the parity says.
    ///
    /// A dense oracle with GENERIC `A ± B` (not the crate's `A − B = Δ`), so
    /// the roles the parity assigns are tested rather than an accident of a
    /// diagonal: a time-even leg solves `[S⁺ − ω²(S⁻)⁻¹]Z = −V` and gets
    /// `D = ω(S⁻)⁻¹Z`; a time-odd leg solves `[S⁻ − ω²(S⁺)⁻¹]D = −V` and gets
    /// `Z = ω(S⁺)⁻¹D`. Both must give `X = Z + D`, `Y = Z − D` of the full
    /// `2m x 2m` solve, and `Y(ω) = ±X(−ω)` with the parity's sign.
    #[test]
    fn the_signed_leg_is_the_casida_pair_for_both_parities() {
        let m = 4;
        // Two SPD matrices with every element non-zero.
        let build = |diag: [f64; 4], scale: f64, phase: f64| -> Vec<Vec<f64>> {
            let mut out = vec![vec![0.0; m]; m];
            for r in 0..m {
                for c in 0..m {
                    let x = ((r * m + c) as f64 + phase).sin();
                    let y = ((c * m + r) as f64 + phase).sin();
                    out[r][c] = scale * (x + y);
                }
                out[r][r] += diag[r];
            }
            out
        };
        let plus = build([0.9, 1.2, 1.6, 2.1], 0.04, 0.3);
        let minus = build([0.7, 1.0, 1.3, 1.9], 0.03, 1.1);
        let v = [0.31, -0.12, 0.27, 0.08];
        let omega = 0.23;
        let mut worst = 0.0_f64;
        for (parity, sign) in [
            (OperatorParity::Hermitian, 1.0),
            (OperatorParity::AntiHermitian, -1.0),
        ] {
            // The operator the parity says to invert, and its partner.
            let (solved_op, partner_op) = match parity {
                OperatorParity::Hermitian => (&plus, &minus),
                OperatorParity::AntiHermitian => (&minus, &plus),
            };
            // [solved_op − ω² partner_op⁻¹] u = −V, densely: build the
            // matrix column by column from partner_op⁻¹ e_c.
            let mut paired = vec![vec![0.0; m]; m];
            for c in 0..m {
                let mut e = vec![0.0; m];
                e[c] = 1.0;
                let inv = solve_dense(partner_op.clone(), e);
                for r in 0..m {
                    paired[r][c] = solved_op[r][c] - omega * omega * inv[r];
                }
            }
            let solved = solve_dense(paired, v.iter().map(|x| -x).collect());
            let mut partner_inverse = |x: &Matrix| -> Result<Matrix> {
                Ok(column(&solve_dense(partner_op.clone(), x.data().to_vec())))
            };
            let leg =
                SignedFirstOrder::from_solved(parity, omega, column(&solved), &mut partner_inverse)
                    .expect("signed leg");
            let (x_ref, y_ref) = casida(&plus, &minus, &v, omega, sign);
            let (x_neg, _) = casida(&plus, &minus, &v, -omega, sign);
            let ket = leg.ket().expect("ket");
            let bra = leg.bra().expect("bra");
            let reversed = leg.at_negated_frequency().ket().expect("ket at -w");
            for r in 0..m {
                worst = worst
                    .max((ket.data()[r] - x_ref[r]).abs())
                    .max((bra.data()[r] - y_ref[r]).abs())
                    .max((reversed.data()[r] - x_neg[r]).abs())
                    .max((bra.data()[r] - sign * x_neg[r]).abs());
            }
            println!(
                "{parity:?}: X {:?}, Y {:?}; X(-w) {:?}",
                ket.data(),
                bra.data(),
                reversed.data()
            );
            // The halves the parity says are even / odd in w.
            let (even_part, odd_part) = (&leg.even, &leg.odd);
            assert!(
                even_part.max_abs() > 1.0e-3 && odd_part.max_abs() > 1.0e-3,
                "{parity:?}: a half is numerically zero, the identity would be vacuous"
            );
        }
        println!("signed leg vs the dense Casida solve: worst element gap {worst:.3e}");
        assert!(
            worst < 1.0e-13,
            "the signed leg is not the Casida pair (worst {worst:.3e})"
        );
        // ω = 0: the partner half is an EXACT zero and the partner inverse is
        // never called.
        let mut never = |_: &Matrix| -> Result<Matrix> {
            panic!("the partner inverse must not be called at w = 0")
        };
        let static_leg =
            SignedFirstOrder::from_solved(OperatorParity::Hermitian, 0.0, column(&v), &mut never)
                .expect("static leg");
        assert!(static_leg.is_static());
        assert!(static_leg.odd.data().iter().all(|x| x.to_bits() == 0));
    }

    /// A deterministic filler for the algebraic identities below.
    struct Filler(u64);

    impl Filler {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        }

        fn block(&mut self, n: usize, rows: &[usize], cols: &[usize]) -> Matrix {
            let mut out = Matrix::zeros(n, n);
            for &r in rows {
                for &c in cols {
                    out[(r, c)] = self.next();
                }
            }
            out
        }

        fn symmetric(&mut self, n: usize) -> Matrix {
            let mut out = Matrix::zeros(n, n);
            for r in 0..n {
                for c in r..n {
                    let value = self.next();
                    out[(r, c)] = value;
                    out[(c, r)] = value;
                }
            }
            out
        }
    }

    /// Signed dynamic-response legs (theory (24.23)): the KET second-order multiplier obeys time
    /// reversal, `ε^{(ab)}(−ω_a, −ω_b) = ε^{(ab)}(ω_a, ω_b)ᵀ` — an identity of
    /// the gauge `U^{(ab)}_oo = −½T^{(ab)}_oo`, `T = Y_aᵀX_b + Y_bᵀX_a` — so
    /// its symmetric half is even and its antisymmetric half odd; and with
    /// both legs static it is the static Hermitian form BIT for bit.
    #[test]
    fn the_ket_multiplier_obeys_time_reversal_and_reduces_to_the_static_form() {
        use crate::response::assembly_2np1::{restricted_system, second_order_multiplier};
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let generated = calculator()
            .generate_scf_state(&water(), options)
            .expect("SCF");
        let (propagator, _) = restricted_system(&generated).expect("system");
        let n = propagator.num_orbitals();
        let occupied = propagator.occupied_indices();
        let virtuals = propagator.virtual_indices();
        let mut fill = Filler(0x5eed_0024_0010);
        let leg = |rotation: Matrix, fock_mo: Matrix| FirstOrderLeg {
            id: PerturbationId::ElectricField { axis: 0 },
            rotation,
            fock_mo,
            overlap_mo: Matrix::zeros(n, n),
            multiplier_mo: Matrix::zeros(n, n),
            density: Matrix::zeros(n, n),
        };
        let z_a = fill.block(n, &virtuals, &occupied);
        let z_b = fill.block(n, &virtuals, &occupied);
        let d_a = fill.block(n, &virtuals, &occupied);
        let d_b = fill.block(n, &virtuals, &occupied);
        let leg_a = leg(z_a.clone(), fill.symmetric(n));
        let leg_b = leg(z_b.clone(), fill.symmetric(n));
        let fock_ab = fill.symmetric(n);
        let z_ab_vo = fill.block(n, &virtuals, &occupied);
        let d_ab_vo = fill.block(n, &virtuals, &occupied);
        let (w_a, w_b) = (0.031_f64, -0.017_f64);
        let signed = |z: &Matrix, d: &Matrix, omega: f64| SignedFirstOrder {
            parity: OperatorParity::Hermitian,
            omega,
            even: z.clone(),
            odd: d.clone(),
        };
        // The pair's rotations in the gauge of (24.22): Z_oo = −½ sym T,
        // D_oo = −½ antisym T, with T from the legs at the given signs.
        let rotations = |sign: f64| -> (Matrix, Matrix) {
            let sa = signed(&z_a, &d_a.scaled(sign), 0.0);
            let sb = signed(&z_b, &d_b.scaled(sign), 0.0);
            let (x_a, y_a) = (sa.ket().expect("ket"), sa.bra().expect("bra"));
            let (x_b, y_b) = (sb.ket().expect("ket"), sb.bra().expect("bra"));
            let mut t = y_a.transpose().mul(&x_b).expect("T");
            t.add_assign(&y_b.transpose().mul(&x_a).expect("T"))
                .expect("T");
            let mut even = z_ab_vo.clone();
            let mut odd = d_ab_vo.scaled(sign);
            for &i in &occupied {
                for &j in &occupied {
                    even[(i, j)] = -0.25 * (t[(i, j)] + t[(j, i)]);
                    odd[(i, j)] = -0.25 * (t[(i, j)] - t[(j, i)]);
                }
            }
            (even, odd)
        };
        let (even_plus, odd_plus) = rotations(1.0);
        let (even_minus, odd_minus) = rotations(-1.0);
        let plus = signed_second_order_multiplier(
            &propagator,
            &leg_a,
            &signed(&z_a, &d_a, w_a),
            &leg_b,
            &signed(&z_b, &d_b, w_b),
            &even_plus,
            &odd_plus,
            &fock_ab,
        )
        .expect("ket multiplier at +w");
        let minus = signed_second_order_multiplier(
            &propagator,
            &leg_a,
            &signed(&z_a, &d_a.scaled(-1.0), -w_a),
            &leg_b,
            &signed(&z_b, &d_b.scaled(-1.0), -w_b),
            &even_minus,
            &odd_minus,
            &fock_ab,
        )
        .expect("ket multiplier at -w");
        let mut worst = 0.0_f64;
        let mut antisym = 0.0_f64;
        for &i in &occupied {
            for &j in &occupied {
                worst = worst.max((plus[(i, j)] - minus[(j, i)]).abs());
                antisym = antisym.max((plus[(i, j)] - plus[(j, i)]).abs());
            }
        }
        println!(
            "ket multiplier: |e(w) - e(-w)^T| = {worst:.3e} on scale {:.3e}; antisymmetric \
             half {antisym:.3e}",
            plus.max_abs()
        );
        assert!(
            antisym > 1.0e-3 * plus.max_abs(),
            "the multiplier has no antisymmetric half here, so the identity is vacuous"
        );
        assert!(
            worst <= 1.0e-14 * plus.max_abs().max(1.0),
            "time reversal of the ket multiplier fails: {worst:.3e}"
        );
        // Static legs: the static Hermitian form, bit for bit.
        let static_legs = (
            signed(&z_a, &Matrix::zeros(n, n), 0.0),
            signed(&z_b, &Matrix::zeros(n, n), 0.0),
        );
        let mut t_static = z_a.transpose().mul(&z_b).expect("T");
        t_static
            .add_assign(&z_b.transpose().mul(&z_a).expect("T"))
            .expect("T");
        let mut even_static = z_ab_vo.clone();
        for &i in &occupied {
            for &j in &occupied {
                even_static[(i, j)] = -0.5 * t_static[(i, j)];
            }
        }
        let mine = signed_second_order_multiplier(
            &propagator,
            &leg_a,
            &static_legs.0,
            &leg_b,
            &static_legs.1,
            &even_static,
            &Matrix::zeros(n, n),
            &fock_ab,
        )
        .expect("static ket multiplier");
        let reference =
            second_order_multiplier(&propagator, &leg_a, &leg_b, &even_static, &fock_ab)
                .expect("static multiplier");
        let differing = mine
            .data()
            .iter()
            .zip(reference.data())
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "with static legs the ket multiplier must be the static Hermitian form bit for bit"
        );
    }
}
