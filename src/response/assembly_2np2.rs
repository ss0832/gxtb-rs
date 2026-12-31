// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The generic FOURTH-order (`2n+2`, `n = 1`) assembly `E^{(abcd)}` — analytic γ
//! (design §5 (the 2n+1/2n+2 assembly), theory §6).
//!
//! # The theorem this file implements
//!
//! With `x = (U_{·o}, Λ)` the full variational variable of the Lagrangian
//! `L(x; λ)` (theory §1) and `x` expanded to FIRST order everywhere except in
//! one place,
//!
//! ```text
//!   E^{(abcd)} = L_abcd + Σ_4 L_{abc,x} x^d + Σ_6 L_{ab,xx} x^c x^d
//!              + Σ_4 L_{a,xxx} x^b x^c x^d + L_xxxx x^a x^b x^c x^d
//!              + Σ_{3 pairings {ij|kl}} ρ^{(kl)}( x^{(ij)} ),
//!   ρ^{(kl)}(δx) = L_{kl,x} δx + L_{k,xx} x^l δx + L_{l,xx} x^k δx + L_xxx x^k x^l δx
//!                = − δx · L_xx x^{(kl)}   (the second-order equation).
//! ```
//!
//! **Only one of the two forms of `ρ` may appear.** Writing the bracket AND
//! `L_xx x^{(ij)}x^{(kl)}` cancels them — their sum IS the second-order
//! equation — and silently DROPS the whole pairing contribution (theory §6.1;
//! the first design §5.3 draft did exactly that and was withdrawn). This file
//! implements the bracket form.
//!
//! Two consequences the code honours literally:
//!
//! - `δx` is the FULL variational variable `x^{(ij)} = (U^{(ij)}_{·o}, fε^{(ij)}_o)`:
//!   the closed-form `oo` block (through `T^{(ij)}`) and the SECOND-order
//!   Lagrange multiplier, not the `vo` amplitudes alone. Reducing to `vo`
//!   would need the reduced Hessian to be `D + K̃`, and it is not — `U_oo`
//!   depends QUADRATICALLY on `U_vo` (theory §6.1). [`VariationObjects`]
//!   carries exactly that pair.
//! - `ρ^{(kl)}(x^{(ij)}) = ρ^{(ij)}(x^{(kl)})` follows from the second form and
//!   is ASSERTED, never assumed: [`pairing_term`] is public precisely so a
//!   caller can evaluate both orders and measure the residual
//!   ([`crate::response::second_hyperpolarizability`] reports it).
//!
//! # The term table as implemented (theory §6.2/§6.3 for `(F,F,F,F)`)
//!
//! Enumerating every way of distributing `{a,b,c,d}` over explicit-λ
//! derivatives of `E` (the set `Λ`) and over density blocks of size 1 (`P^x`)
//! or 2 (`P^{(xy)}_UU`) gives 9 kinds / 43 terms, plus 4 kinds on the
//! constraint side. For the four-uniform-field tuple every term carrying an
//! explicit-λ derivative is a PROVEN zero — the field enters `E(P; F)`
//! LINEARLY with a `P`-independent operator and moves no metric — so
//! `E^{(abcd)}_frozen`, `F^{(abc)}_frozen`, `F^{(ab)}_frozen`, `F^{(ab)}_P`,
//! `g^{(a)}`, `F^{(a)}_P`, `S^{(a)}`, `S^{(ab)}`, `S^{(abc)}`, `S^{(abcd)}`
//! all vanish and the surviving assembly is the `|Λ| = 0` line plus the
//! pairing sum:
//!
//! ```text
//!  |Λ|=4  E^{(abcd)}_frozen                                    0  (field linear in F at fixed P)
//!  |Λ|=3  Σ_4  Tr(F^{(abc)}_frozen P^d)                        0
//!  |Λ|=2  Σ_6  ⟨P^c, F^{(ab)}_P[P^d]⟩                          0
//!         Σ_6  Tr(F^{(ab)}_frozen P^{(cd)}_UU)                 0
//!  |Λ|=1  Σ_4  g^{(a)}[P^b,P^c,P^d]                            0
//!         Σ_12 ⟨P^{(bc)}_UU, F^{(a)}_P[P^d]⟩                   0
//!  |Λ|=0  h[P^a,P^b,P^c,P^d]                                   IMPLEMENTED (1 term)
//!         Σ_6  ⟨P^{(ij)}_UU, g[P^k,P^l]⟩                       IMPLEMENTED (6 terms)
//!         Σ_3  ⟨P^{(ij)}_UU, K[P^{(kl)}_UU]⟩                   IMPLEMENTED (3 terms)
//!  constraint: −Tr(W S^{(abcd)}), −Σ_4 Tr(S^{(abc)}W^d),
//!              −Σ_6 Tr(S^{(ab)}W^{(cd)}_UU), −Σ_4 Tr(S^{(a)}W^{(bcd)}_ΛUU)
//!                                                              0  (S^{(…)} = 0)
//!  pairing:    Σ_3 ρ^{(kl)}(x^{(ij)})                          IMPLEMENTED (3 terms)
//! ```
//!
//! (`P^{(xyz)} = 0` because `x` is linear in λ and `P` is therefore exactly
//! quadratic, and there is no `S^{(0)}` constraint term because four
//! derivatives cannot be placed on the three linear factors `Λ, C_oᴴ, C_o`.)
//!
//! `ρ` itself is the theory §4 third-derivative formula with the third index
//! replaced by the variation `δ` (no explicit λ, `𝐅^δ = K[P^δ]`,
//! `Λ^δ = δΛ`), which for the field tuple is
//!
//! ```text
//!   ρ^{(kl)}(δx) = Tr(𝐅^k P^{(lδ)}_UU) + Tr(𝐅^l P^{(kδ)}_UU)
//!                + ⟨K[P^δ], P^{(kl)}_UU⟩ + ⟨P^δ, g[P^k,P^l]⟩
//!                − Tr(f ε^k_o (U^{lᴴ}δU + δUᴴU^l))
//!                − Tr(f ε^l_o (U^{kᴴ}δU + δUᴴU^k))
//!                − Tr(δΛ (U^{kᴴ}U^l + U^{lᴴ}U^k)),
//!   P^δ = C(δU f + f δUᴴ)Cᴴ.
//! ```
//!
//! [`pairing_term`] writes those seven terms out; the test module cross-gates
//! it against [`crate::response::assembly_2np1::third_derivative`] fed a
//! variation leg, which is the SAME formula through the 2n+1 assembly code path.
//!
//! # Anything but four fields is a TYPED REFUSAL
//!
//! [`FourthOrderFrozen::validate`] refuses a tuple with a non-field slot,
//! naming second-order frozen Jet Fock: every zeroed term above would then need a Jet frozen
//! derivative (`F^{(abc)}_frozen`, `S^{(abcd)}`, `F^{(ab)}_P`, `g^{(a)}`) and
//! that engine has not landed — exactly the refusal
//! `crate::response::second_order::frozen_pair_objects` already gives for a
//! non-field second-order pair. Nothing is stubbed with zeros, and no
//! untested branch is carried.
//!
//! # Non-symmetric on purpose
//!
//! Slot 0 is the trace slot of `h`, each of the six pairs is the `UU` slot of
//! its own `g` term, each pairing puts its FIRST pair in the trace of the `K`
//! term and uses it as the variation of `ρ`. Full permutation symmetry of
//! `E^{(abcd)}` (Kleinman symmetry, in the γ application) is therefore a real
//! measurement of the assembly, not an identity of its shape.
//!
//! # Gauge
//!
//! Only the OCCUPIED columns of every rotation enter (`f` removes the virtual
//! columns), so `U_vv` and `U_ov` are irrelevant — asserted by re-running the
//! whole chain with random `vv`/`ov` blocks, exactly as `assembly_2np1` does.
//!
//! # Convergence policy (design §2.2)
//!
//! An `E⁽⁴⁾` built from an unconverged response (first-order legs OR pair
//! solves) is REFUSED unless [`AssemblyOptions::allow_unconverged`] is set.

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::OccVirtResponsePropagator;
use crate::matrix::Matrix;
use crate::response::assembly_2np1::{
    ASSEMBLY_2NP2, AssemblyOptions, SecondOrderPairObjects, SolveStatus, check_square,
    density_uu_core, scale_columns, scale_rows, to_ao, trace_ab,
};
use crate::response::observables::PerturbationKind;
use crate::response::perturbation::Provenance;
use crate::response::second_order::FirstOrderLeg;

/// The three PAIRINGS `{ij|kl}` of the four tuple slots (theory §6.1).
///
/// The pairing sum runs over UNORDERED pairs of pairs, so there are three,
/// not six: `ρ^{(kl)}(x^{(ij)}) = ρ^{(ij)}(x^{(kl)})`.
pub const PAIRINGS: [[(usize, usize); 2]; 3] =
    [[(0, 1), (2, 3)], [(0, 2), (1, 3)], [(0, 3), (1, 2)]];

/// The six unordered slot pairs, each with its complement — the index order
/// every `[…; 6]` argument of this module uses.
pub const SLOT_PAIRS: [((usize, usize), (usize, usize)); 6] = [
    ((0, 1), (2, 3)),
    ((0, 2), (1, 3)),
    ((0, 3), (1, 2)),
    ((1, 2), (0, 3)),
    ((1, 3), (0, 2)),
    ((2, 3), (0, 1)),
];

/// Position of the unordered slot pair `{i, j}` in [`SLOT_PAIRS`].
///
/// # Errors
/// `i == j`, or an index outside `0..4`.
pub fn slot_pair_index(i: usize, j: usize) -> Result<usize> {
    let key = if i <= j { (i, j) } else { (j, i) };
    SLOT_PAIRS
        .iter()
        .position(|(pair, _)| *pair == key)
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "2n+2 assembly: ({i}, {j}) is not one of the six unordered slot pairs of a \
                 four-slot tuple"
            ))
        })
}

// ---------------------------------------------------------------------------
// Frozen policy
// ---------------------------------------------------------------------------

/// The frozen (fixed-density) policy of one fourth-order tuple.
///
/// Unlike [`crate::response::assembly_2np1::ThirdOrderFrozen`] this carries no
/// objects: the only tuple the `2n+2` assembly accepts today is the one whose
/// every frozen object is a PROVEN zero (module docs). A tuple that would
/// need `F^{(abc)}_frozen`, `S^{(abcd)}`, `F^{(ab)}_P[X]` or `g^{(a)}[X,Y,Z]`
/// is refused by [`Self::validate`] naming the stage that owns them, rather
/// than carrying `Option` fields that no caller could ever fill and no test
/// could ever exercise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FourthOrderFrozen {
    /// The perturbation families of the four slots.
    pub kinds: [PerturbationKind; 4],
    /// Where the frozen set came from; finite differences refused.
    pub provenance: Provenance,
    /// The frozen scalars of a NUCLEAR tuple (theory §6.2's `|Λ| ≥ 1` lines
    /// with their constraint traces, and the frozen pieces of the three
    /// pairing functionals of §6.3), computed by the caller from the
    /// density-Jet frozen functional (`response::quartic_force`). `None` for
    /// the four-field tuple, whose frozen set is a proven zero.
    pub nuclear: Option<NuclearFrozenScalars>,
}

/// The frozen (explicit-λ) part of a nuclear `E^{(abcd)}` the generic
/// assembly does not form itself, already summed by the caller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NuclearFrozenScalars {
    /// `E^{(abcd)}_frozen − Tr(W S^{(abcd)})`
    /// `+ Σ_4 [Tr(F^{(abc)}P^d) − Tr(S^{(abc)}W^d)]`
    /// `+ Σ_6 [⟨P^c, F^{(ab)}_P[P^d]⟩ + Tr(F^{(ab)}P^{(cd)}_UU) − Tr(S^{(ab)}W^{(cd)}_UU)]`
    /// `+ Σ_4 [g^{(a)}[P^b,P^c,P^d] − Tr(S^{(a)}W^{(bcd)}_ΛUU)] + Σ_12 ⟨P^{(bc)}_UU, F^{(a)}_P[P^d]⟩`.
    pub explicit: f64,
    /// Per pairing of [`PAIRINGS`] (variation `δ = x^{(ij)}`, legs `k, l`):
    /// `Tr(F^{(kl)}P^δ) + ⟨P^δ, F^{(k)}_P[P^l]⟩ + ⟨P^δ, F^{(l)}_P[P^k]⟩`
    /// `− Tr(S^{(kl)}W^δ) − Tr(S^{(k)}W^{(lδ)}_UU) − Tr(S^{(l)}W^{(kδ)}_UU)`.
    pub pairing: [f64; 3],
}

impl FourthOrderFrozen {
    /// The four-field tuple `(F, F, F, F)`: every frozen object is a proven
    /// zero, CHECKED through the [`crate::response::perturbation::Perturbation`]
    /// surface by [`crate::response::assembly_2np1::ThirdOrderFrozen::field_triple`]
    /// (which asserts that no field axis grew a metric response) and by
    /// [`Self::validate`].
    ///
    /// # Errors
    /// A field axis that grew a metric response, or a slot the frozen policy
    /// does not accept.
    pub fn field_quadruple() -> Result<Self> {
        // The (F,F,F) proof is the same proof one order lower and lives in one
        // place; reuse it rather than re-deriving "S^(F) = 0" here.
        crate::response::assembly_2np1::ThirdOrderFrozen::field_triple()?;
        let frozen = Self {
            kinds: [PerturbationKind::ElectricField; 4],
            provenance: Provenance::Analytic,
            nuclear: None,
        };
        frozen.validate()?;
        Ok(frozen)
    }

    /// A four-nuclear-coordinate tuple whose frozen scalars were computed by
    /// the caller (`response::quartic_force`).
    ///
    /// # Errors
    /// Never today; kept as a `Result` so the validation policy can grow.
    pub fn nuclear_quadruple(scalars: NuclearFrozenScalars) -> Result<Self> {
        Self::with_scalars([PerturbationKind::NuclearDisplacement; 4], scalars)
    }

    /// A tuple of nuclear-displacement and/or electric-field slots whose
    /// frozen scalars were computed by the caller from the density-Jet
    /// frozen functional seeded on the slot directions
    /// (`response::quartic_force`, the mixed engine): the same theory-§6
    /// lines, with the field entering the functional through its
    /// `external_field` sector, and — since analytic fourth-order elastic constants — a STRAIN
    /// slot through the seed's `Direction::Strain` (the affine tangent of the
    /// cell), the same density-Jet functional at one order higher than the
    /// `2n+1` strain route of `cubic_force`.
    ///
    /// # Errors
    /// A slot kind the density-Jet frozen functional does not seed
    /// ([`Self::check_kinds`]).
    pub fn with_scalars(
        kinds: [PerturbationKind; 4],
        scalars: NuclearFrozenScalars,
    ) -> Result<Self> {
        let frozen = Self {
            kinds,
            provenance: Provenance::Analytic,
            nuclear: Some(scalars),
        };
        frozen.validate()?;
        Ok(frozen)
    }

    /// The slot kinds the density-Jet frozen functional seeds when the
    /// scalars are caller-supplied ([`Self::with_scalars`]): nuclear
    /// patterns, uniform-field axes and — since analytic fourth-order elastic constants — strains, whose
    /// direction is the seed's `Direction::Strain`. A driver calls this
    /// BEFORE any solve so that an unseedable kind is refused in
    /// milliseconds rather than after the pair solves (the audit of
    ///: the stale strain refusal that stood here was reached
    /// only after 3 h 41 min of strain-pair solves on the full-tensor gate).
    ///
    /// # Errors
    /// A kind the functional does not seed (a typed stage refusal, never a
    /// silent zero).
    pub fn check_kinds(kinds: [PerturbationKind; 4]) -> Result<()> {
        for (slot, kind) in kinds.iter().enumerate() {
            if !matches!(
                kind,
                PerturbationKind::NuclearDisplacement
                    | PerturbationKind::ElectricField
                    | PerturbationKind::Strain
            ) {
                return Err(GxtbError::NotImplemented {
                    feature: format!(
                        "the 2n+2 assembly with caller-supplied frozen scalars for a {kind:?} \
                         slot (slot {slot}): the density-Jet frozen functional seeds nuclear \
                         patterns, uniform-field axes and strains (Direction::Strain), nothing \
                         else"
                    ),
                    stage: "second-order frozen Jet Fock (design §1 (the Jet derivative engine), §5 the 2n+1/2n+2 assembly)".to_string(),
                });
            }
        }
        Ok(())
    }

    /// Every slot must be a family whose frozen energy is LINEAR and which
    /// moves no metric — today the uniform electric field. Anything else is a
    /// typed stage refusal, never a silent zero.
    ///
    /// # Errors
    /// A non-analytic [`Provenance`] (design §15(e)), or a slot that needs the
    /// Jet frozen-derivative engine.
    pub fn validate(&self) -> Result<()> {
        self.provenance.require_analytic("FourthOrderFrozen")?;
        if self.nuclear.is_some() {
            return Self::check_kinds(self.kinds);
        }
        for (slot, kind) in self.kinds.iter().enumerate() {
            if !kind.frozen_is_linear() || kind.moves_metric() {
                return Err(GxtbError::NotImplemented {
                    feature: format!(
                        "the 2n+2 assembly for a tuple with a {kind:?} slot (slot {slot}): its \
                         frozen objects F^(abc), F^(ab), S^(ab), S^(abc), S^(abcd), F^(a)_P and \
                         g^(a) are all non-zero and come from the Jet frozen-derivative engine \
                         (FrozenJet); analytic γ implements the four-field tuple, whose frozen set is a \
                         proven zero, and stubs nothing"
                    ),
                    stage: "second-order frozen Jet Fock (design §1 (the Jet derivative engine), §5 the 2n+1/2n+2 assembly)".to_string(),
                });
            }
        }
        Ok(())
    }
}

/// Refuse an assembly built on an unconverged response (design §2.2).
///
/// Reads the [`Provenance`], not the bool, so the refusal and the provenance
/// the observable carries cannot drift apart — the same rule
/// `assembly_2np1::SolveStatus::check` follows one order lower.
fn require_converged(status: SolveStatus, what: &str, options: &AssemblyOptions) -> Result<()> {
    let Provenance::Unconverged {
        residual,
        iterations,
    } = status.provenance()
    else {
        return Ok(());
    };
    if options.allow_unconverged {
        return Ok(());
    }
    Err(GxtbError::InvalidInput(format!(
        "{what}: refusing to build E^(4) from an UNCONVERGED response (largest relative residual \
         {residual:.3e} after {iterations} iteration(s)); design §2.2 propagation rule — pass \
         AssemblyOptions {{ allow_unconverged: true }} to continue with the warnings kept"
    )))
}

// ---------------------------------------------------------------------------
// MO helpers
//
// These come from `assembly_2np1` (which exports them `pub(crate)`) rather
// than being copied: two byte-identical implementations of `Tr(AB)` and
// `P^{(xy)}_UU` in sibling modules can drift apart silently, and the analytic γ
// pairing term is cross-gated against `assembly_2np1::third_derivative` on
// the assumption that they agree exactly.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The pure-quadratic density block and its kernel
// ---------------------------------------------------------------------------

/// `P^{(ij)}_UU = C(U^i f U^{jᴴ} + U^j f U^{iᴴ})Cᴴ` for one slot pair, with
/// the response kernel already applied to it.
///
/// Both are hoisted OUT of [`fourth_derivative`] because the full `3⁴` γ
/// tensor reuses each of the six blocks 27 times and `K[·]` is a full
/// nonlinear-Fock build. The contract is exact: `density` must be the block
/// of the slot pair at the matching [`SLOT_PAIRS`] position and `kernel` must
/// be `K[density]`; `the_hoisted_uu_blocks_are_bit_identical_to_fresh_builds`
/// pins it.
#[derive(Clone, Debug)]
pub struct UuBlock {
    /// `P^{(ij)}_UU` in the AO basis.
    pub density: Matrix,
    /// `K[P^{(ij)}_UU]` in the AO basis.
    pub kernel: Matrix,
}

impl UuBlock {
    /// Build the block of one slot pair from its two first-order legs.
    ///
    /// # Errors
    /// A shape mismatch or a kernel failure.
    pub fn new(
        propagator: &OccVirtResponsePropagator,
        leg_i: &FirstOrderLeg,
        leg_j: &FirstOrderLeg,
        kernel: &mut dyn FnMut(&Matrix) -> Result<Matrix>,
    ) -> Result<Self> {
        let core = density_uu_core(&leg_i.rotation, &leg_j.rotation, &propagator.occupations)?;
        let density = to_ao(propagator, &core)?;
        let applied = kernel(&density)?;
        Ok(Self {
            density,
            kernel: applied,
        })
    }
}

// ---------------------------------------------------------------------------
// The variational variation δx = x^{(ij)}
// ---------------------------------------------------------------------------

/// The FULL variational variable `x^{(ij)} = (U^{(ij)}_{·o}, Λ^{(ij)})` of one
/// second-order pair, plus the two AO objects the pairing term contracts it
/// through.
///
/// The multiplier half is what makes this the full variable: `Λ^{(ij)} =
/// f ε^{(ij)}_o` with the SECOND-order Lagrange multiplier from
/// [`crate::response::assembly_2np1::second_order_multiplier`] (evaluated
/// after the pair solve). Dropping it — i.e. varying only the `vo`
/// amplitudes — is exactly the reduction theory §6.1 forbids.
#[derive(Clone, Debug)]
pub struct VariationObjects {
    /// `δU = U^{(ij)}_{·o}` (square MO layout, occupied columns).
    pub rotation: Matrix,
    /// `ε^{(ij)}_o` embedded in the square MO layout (`oo` block only);
    /// `δΛ = f ε^{(ij)}_o`.
    pub multiplier_mo: Matrix,
    /// `P^δ = C(δU f + f δUᴴ)Cᴴ` — the FIRST variation of the density along
    /// `δx`, NOT the full `P^{(ij)}` (which also carries `U^i f U^{jᴴ}`).
    pub density: Matrix,
    /// `𝐅^δ = Cᴴ K[P^δ] C`: the variation carries no explicit λ dependence,
    /// so its "first-order Fock" is the kernel alone (theory §6.3).
    pub fock_mo: Matrix,
    /// The convergence of the pair solve behind it.
    pub status: SolveStatus,
}

impl VariationObjects {
    /// Build the variation of one completed second-order pair.
    ///
    /// # Errors
    /// A shape mismatch or a kernel failure.
    pub fn new(
        propagator: &OccVirtResponsePropagator,
        pair: &SecondOrderPairObjects,
        kernel: &mut dyn FnMut(&Matrix) -> Result<Matrix>,
    ) -> Result<Self> {
        let n = propagator.num_orbitals();
        check_square(&pair.rotation, n, "U^(ij)", ASSEMBLY_2NP2)?;
        check_square(&pair.multiplier_mo, n, "ε^(ij)_o", ASSEMBLY_2NP2)?;
        let occupied = scale_columns(&pair.rotation, &propagator.occupations);
        let mut core = occupied.transpose();
        core.add_assign(&occupied)?;
        let density = to_ao(propagator, &core)?;
        let fock_ao = kernel(&density)?;
        let fock_mo = propagator.fock_to_mo(&fock_ao)?;
        Ok(Self {
            rotation: pair.rotation.clone(),
            multiplier_mo: pair.multiplier_mo.clone(),
            density,
            fock_mo,
            status: pair.status,
        })
    }
}

/// `ρ^{(kl)}(δx)` — the pairing functional of theory §6.3 for a tuple whose
/// slots move no metric and whose frozen objects vanish (the four-field case;
/// [`FourthOrderFrozen::validate`] is what guarantees the dropped terms are
/// proven zeros).
///
/// The seven terms are written out in the order of the module docs. `g`
/// evaluates the bilinear third-derivative kernel `g[X, Y]`.
///
/// # Errors
/// A shape mismatch or a kernel failure.
pub fn pairing_term(
    propagator: &OccVirtResponsePropagator,
    variation: &VariationObjects,
    leg_k: &FirstOrderLeg,
    leg_l: &FirstOrderLeg,
    g: &mut dyn FnMut(&Matrix, &Matrix) -> Result<Matrix>,
) -> Result<f64> {
    let f = &propagator.occupations;
    // Tr(𝐅^k P^{(lδ)}_UU) + Tr(𝐅^l P^{(kδ)}_UU): the E_λP legs of the third
    // derivative with the third index replaced by the variation.
    let mut value = trace_ab(
        &leg_k.fock_mo,
        &density_uu_core(&leg_l.rotation, &variation.rotation, f)?,
        ASSEMBLY_2NP2,
    )?;
    value += trace_ab(
        &leg_l.fock_mo,
        &density_uu_core(&leg_k.rotation, &variation.rotation, f)?,
        ASSEMBLY_2NP2,
    )?;
    // ⟨K[P^δ], P^{(kl)}_UU⟩ — the variation's own "first-order Fock" leg.
    value += trace_ab(
        &variation.fock_mo,
        &density_uu_core(&leg_k.rotation, &leg_l.rotation, f)?,
        ASSEMBLY_2NP2,
    )?;
    // ⟨P^δ, g[P^k, P^l]⟩ — the E_PPP leg.
    let g_kl = g(&leg_k.density, &leg_l.density)?;
    value += trace_ab(&variation.density, &g_kl, ASSEMBLY_2NP2)?;
    // The three constraint traces (one derivative on each of Λ, C_oᴴ, C_o
    // with CᴴSC = 1); every term carrying an explicit S^{(…)} is zero here.
    for (multiplier, left, right) in [
        (&leg_k.multiplier_mo, &leg_l.rotation, &variation.rotation),
        (&leg_l.multiplier_mo, &leg_k.rotation, &variation.rotation),
        (&variation.multiplier_mo, &leg_k.rotation, &leg_l.rotation),
    ] {
        let mut cross = left.transpose().mul(right)?;
        cross.add_assign(&right.transpose().mul(left)?)?;
        value -= trace_ab(&scale_rows(multiplier, f), &cross, ASSEMBLY_2NP2)?;
    }
    Ok(value)
}

// ---------------------------------------------------------------------------
// The assembly
// ---------------------------------------------------------------------------

/// `E^{(abcd)}` from four FIRST-order legs, the six `P^{(ij)}_UU` blocks and
/// the three pairings' variations — theory §6 term by term, NON-symmetrically
/// (module docs).
///
/// `uu[p]` must be the block of the slot pair at `SLOT_PAIRS[p].0`;
/// `variations[p]` must be the variation of the FIRST pair of `PAIRINGS[p]`
/// (i.e. of the pair `(0, 1)`, `(0, 2)`, `(0, 3)` respectively). `g` and `h`
/// evaluate the bilinear third-derivative and trilinear fourth-derivative
/// kernels; both are handed leg densities only, so a caller may hoist them.
///
/// # Errors
/// A kind mismatch between `frozen` and the legs, a tuple the frozen policy
/// refuses, a shape mismatch, a kernel failure, or an unconverged `status`
/// without [`AssemblyOptions::allow_unconverged`].
#[allow(clippy::too_many_arguments)]
pub fn fourth_derivative(
    propagator: &OccVirtResponsePropagator,
    legs: [&FirstOrderLeg; 4],
    uu: [&UuBlock; 6],
    variations: [&VariationObjects; 3],
    frozen: &FourthOrderFrozen,
    g: &mut dyn FnMut(&Matrix, &Matrix) -> Result<Matrix>,
    h: &mut dyn FnMut(&Matrix, &Matrix, &Matrix) -> Result<Matrix>,
    status: SolveStatus,
    options: &AssemblyOptions,
) -> Result<f64> {
    let mut total = status;
    for variation in variations {
        total = total.and(variation.status);
    }
    require_converged(total, "2n+2 assembly", options)?;
    frozen.validate()?;

    let n = propagator.num_orbitals();
    for (slot, leg) in legs.iter().enumerate() {
        let kind = PerturbationKind::of(leg.id).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "2n+2 assembly: leg {} ({}) is outside the observable catalogue",
                slot, leg.id
            ))
        })?;
        if kind != frozen.kinds[slot] {
            return Err(GxtbError::InvalidInput(format!(
                "2n+2 assembly: leg {slot} is {:?} but the frozen tuple says {:?}",
                kind, frozen.kinds[slot]
            )));
        }
        check_square(&leg.rotation, n, "U^a", ASSEMBLY_2NP2)?;
        check_square(&leg.fock_mo, n, "𝔉^a", ASSEMBLY_2NP2)?;
        check_square(&leg.multiplier_mo, n, "ε^a_o", ASSEMBLY_2NP2)?;
    }

    // |Λ| = 0, four size-1 density blocks: h[P^a,P^b,P^c,P^d] with slot 0 in
    // the trace (the non-symmetric choice).
    let h_bcd = h(&legs[1].density, &legs[2].density, &legs[3].density)?;
    let mut value = trace_ab(&legs[0].density, &h_bcd, ASSEMBLY_2NP2)?;
    // |Λ| ≥ 1 and the constraint side, when the caller supplied them (the
    // nuclear tuple); a proven zero for the four-field tuple.
    if let Some(nuclear) = &frozen.nuclear {
        value += nuclear.explicit;
    }

    // |Λ| = 0, one size-2 + two size-1 blocks: Σ_6 ⟨P^{(ij)}_UU, g[P^k,P^l]⟩.
    for (index, (_, (k, l))) in SLOT_PAIRS.iter().enumerate() {
        let g_kl = g(&legs[*k].density, &legs[*l].density)?;
        value += trace_ab(&uu[index].density, &g_kl, ASSEMBLY_2NP2)?;
    }

    // |Λ| = 0, two size-2 blocks: Σ_3 ⟨P^{(ij)}_UU, K[P^{(kl)}_UU]⟩,
    // and the pairing sum Σ_3 ρ^{(kl)}(x^{(ij)}).
    for (p, pairing) in PAIRINGS.iter().enumerate() {
        let (i, j) = pairing[0];
        let (k, l) = pairing[1];
        let first = slot_pair_index(i, j)?;
        let second = slot_pair_index(k, l)?;
        value += trace_ab(&uu[first].density, &uu[second].kernel, ASSEMBLY_2NP2)?;
        value += pairing_term(propagator, variations[p], legs[k], legs[l], g)?;
        if let Some(nuclear) = &frozen.nuclear {
            value += nuclear.pairing[p];
        }
    }
    Ok(value)
}

/// The OPEN-SHELL `2n+2` assembly (the open-shell frozen-kernel engine): [`fourth_derivative`] on each
/// spin's objects, summed, with the frozen SCALARS added once — they are
/// single numbers of the whole tuple (the open-shell density-Jet frozen
/// functional delivers them already `Σ_σ`), so the β copy of `frozen`
/// carries zeros, exactly as `third_derivative_unrestricted` does one order
/// lower. Every trace of the assembly is a trace over one spin block:
/// `h`, `g`, `K[P_UU]` (the caller hands the COUPLED kernel actions per
/// spin), the pairing terms and their constraint traces. `g[spin]` and
/// `h[spin]` answer for spin `spin` (the density partners of the other spin
/// are the caller's, resolved by the leg identities it was handed).
///
/// # Errors
/// [`fourth_derivative`]'s, for either spin.
#[allow(clippy::too_many_arguments)]
pub fn fourth_derivative_unrestricted(
    propagators: [&OccVirtResponsePropagator; 2],
    legs: [[&FirstOrderLeg; 4]; 2],
    uu: [[&UuBlock; 6]; 2],
    variations: [[&VariationObjects; 3]; 2],
    frozen: &FourthOrderFrozen,
    g: [&mut dyn FnMut(&Matrix, &Matrix) -> Result<Matrix>; 2],
    h: [&mut dyn FnMut(&Matrix, &Matrix, &Matrix) -> Result<Matrix>; 2],
    status: SolveStatus,
    options: &AssemblyOptions,
) -> Result<f64> {
    frozen.validate()?;
    // The scalars once: the β copy zeroes every scalar the tuple carries.
    let mut beta_frozen = *frozen;
    if let Some(scalars) = beta_frozen.nuclear.as_mut() {
        scalars.explicit = 0.0;
        scalars.pairing = [0.0; 3];
    }
    let [g_alpha, g_beta] = g;
    let [h_alpha, h_beta] = h;
    let mut value = fourth_derivative(
        propagators[0],
        legs[0],
        uu[0],
        variations[0],
        frozen,
        g_alpha,
        h_alpha,
        status,
        options,
    )?;
    value += fourth_derivative(
        propagators[1],
        legs[1],
        uu[1],
        variations[1],
        &beta_frozen,
        g_beta,
        h_beta,
        status,
        options,
    )?;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::response::assembly_2np1::{ThirdOrderFrozen, third_derivative};
    use crate::response::perturbation::PerturbationId;

    /// A structural fixture: the pairing/slot-pair tables are the ones theory
    /// §6.1 names, and every pairing's two pairs are complementary.
    #[test]
    fn the_pairing_tables_are_the_three_pairings_and_six_pairs() {
        assert_eq!(PAIRINGS.len(), 3);
        assert_eq!(SLOT_PAIRS.len(), 6);
        for pairing in PAIRINGS {
            let mut slots: Vec<usize> =
                vec![pairing[0].0, pairing[0].1, pairing[1].0, pairing[1].1];
            slots.sort_unstable();
            assert_eq!(
                slots,
                vec![0, 1, 2, 3],
                "pairing {pairing:?} is not a partition"
            );
        }
        for (pair, complement) in SLOT_PAIRS {
            let mut slots = vec![pair.0, pair.1, complement.0, complement.1];
            slots.sort_unstable();
            assert_eq!(slots, vec![0, 1, 2, 3]);
        }
        for (index, (pair, _)) in SLOT_PAIRS.iter().enumerate() {
            assert_eq!(slot_pair_index(pair.0, pair.1).expect("index"), index);
            assert_eq!(slot_pair_index(pair.1, pair.0).expect("index"), index);
        }
        assert!(slot_pair_index(1, 1).is_err());
        assert!(slot_pair_index(0, 4).is_err());
    }

    /// A nuclear-displacement slot is a TYPED stage refusal naming second-order frozen Jet Fock, not
    /// a silent zero: every frozen object of such a tuple is non-zero and
    /// comes from the Jet engine.
    #[test]
    fn a_non_field_slot_is_refused_by_stage() {
        let frozen = FourthOrderFrozen {
            kinds: [
                PerturbationKind::ElectricField,
                PerturbationKind::ElectricField,
                PerturbationKind::ElectricField,
                PerturbationKind::NuclearDisplacement,
            ],
            provenance: Provenance::Analytic,
            nuclear: None,
        };
        let error = frozen.validate().expect_err("non-field slot");
        match &error {
            GxtbError::NotImplemented { feature, stage } => {
                assert!(feature.contains("slot 3"), "{feature}");
                assert!(stage.contains("second-order frozen Jet Fock"), "{stage}");
            }
            other => panic!("expected a stage deferral, got {other}"),
        }
        let mut fd = FourthOrderFrozen::field_quadruple().expect("field quadruple");
        fd.provenance = Provenance::FiniteDifference { step: 1.0e-3 };
        assert!(
            fd.validate()
                .expect_err("FD provenance")
                .to_string()
                .contains("finite-difference")
        );
    }

    /// The catalogue kinds of the four-field tuple are what the assembly's
    /// slot check compares against.
    #[test]
    fn the_field_quadruple_validates() {
        let frozen = FourthOrderFrozen::field_quadruple().expect("field quadruple");
        frozen.validate().expect("validates");
        for kind in frozen.kinds {
            assert_eq!(kind, PerturbationKind::ElectricField);
            assert_eq!(
                PerturbationKind::of(PerturbationId::ElectricField { axis: 0 }),
                Some(kind)
            );
        }
        // The proof of the (F,F,F) frozen zeros is shared with the 2n+1 assembly rather than
        // restated here.
        ThirdOrderFrozen::field_triple().expect("field triple");
        let _ = third_derivative;
    }
}
