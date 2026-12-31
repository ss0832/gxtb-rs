// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The generic third-order (`2n+1`, `n = 1`) assembly `E^{(abc)}` — the 2n+1 assembly
//! (design §5 (the 2n+1/2n+2 assembly), §5.1; theory §1, §1.1, §4).
//!
//! Two forms of the same number are implemented, each written NON-symmetrically
//! and term by term as the theory states them; their agreement is the
//! interchange identity of design §15(c), asserted by the tests, never imposed.
//!
//! # The symmetric `2n+1` form ([`third_derivative`], theory §4)
//!
//! Three FIRST-order legs `x^a, x^b, x^c` (no second-order response), with
//! `Σ_{(a|bc)}` the three ways of singling out one index and `Σ_{(ab|c)}`
//! the three ways of singling out one pair:
//!
//! ```text
//!   E-part  =  E^{(abc)}_frozen
//!            + Σ_{(ab|c)} Tr(F^{(ab)}_frozen P^c)                 [E_λλP]
//!            + Σ_{(a|bc)} Tr(P^b F^{(a)}_P[P^c])                  [E_λPP, kernel geometry]
//!            + Σ_{(a|bc)} Tr(𝐅^a P^{(bc)}_UU)                     [E_λP + E_PP on P_UU, FULL 𝐅^a]
//!            + ⟨P^a, g[P^b, P^c]⟩                                 [E_PPP]
//!   C-part  = − Tr(W S^{(abc)})
//!            − Σ_{(ab|c)} Tr(S^{(ab)} W^c),    W^c = C(U^c fε + fε U^{cᴴ} + f ε^c_o)Cᴴ
//!            − Σ_{(a|bc)} Tr(S^{(a)} W^{(bc)}_UU),
//!              W^{(bc)}_UU = C(U^b fε U^{cᴴ} + U^c fε U^{bᴴ} + U^b f ε^c_o + f ε^c_o U^{bᴴ}
//!                              + U^c f ε^b_o + f ε^b_o U^{cᴴ})Cᴴ
//!            − Σ_{(a|bc)} Tr(f ε^a_o (U^{bᴴ}U^c + U^{cᴴ}U^b))
//!   P^{(bc)}_UU = C(U^b f U^{cᴴ} + U^c f U^{bᴴ})Cᴴ,   W = C_o f ε_o C_oᴴ.
//! ```
//!
//! Only the OCCUPIED columns of every rotation enter (`f` removes the virtual
//! columns; the oo-restricted `U^{bᴴ}U^c` uses `U_oo` and `U_vo`), so the vv
//! gauge is irrelevant — the tests re-run the assembly with random `vv`/`ov`
//! blocks and assert invariance (theory §4, design §5.1).
//!
//! # The Hellmann–Feynman form ([`third_derivative_hf`], theory §1.1)
//!
//! For a pair `(a, b)` with its second-order response `x^{(ab)}` and a third
//! index `c` that is NEVER solved,
//!
//! ```text
//!   E^{(abc)} = L_abc + L_acx x^b + L_bcx x^a + L_cxx x^a x^b + L_cx x^{(ab)}
//!             = E^{(abc)}_frozen
//!             + Tr(F^{(ac)}_frozen P^b) − Tr(S^{(ac)} W^b)
//!             + Tr(F^{(bc)}_frozen P^a) − Tr(S^{(bc)} W^a)
//!             + Tr(P^a F^{(c)}_P[P^b])
//!             + Tr(F^{(c)}_frozen P^{(ab)}) − Tr(S^{(c)} W^{(ab)}),
//! ```
//!
//! where the last line carries the FULL second-order `P^{(ab)}` and
//! `W^{(ab)}`: the `L_cxx x^a x^b` term contributes the kernel-geometry
//! scalar and the `_UU` pieces `Tr(F^{(c)} P^{(ab)}_UU) − Tr(S^{(c)} W^{(ab)}_UU)`,
//! which are absorbed into the full objects together with the linear
//! `x^{(ab)}` pieces of `L_cx x^{(ab)}` (theory §1.1 "with the FULL second-order
//! `P^{(ab)}, W^{(ab)}` (including `U^{(ab)}_vo`)").
//!
//! # The second-order multiplier `ε^{(ab)}_o` ([`second_order_multiplier`])
//!
//! `W^{(ab)}` needs the second-order Lagrange multiplier. Contracting the
//! projected equation `G(λ) = 𝔉(λ)V(λ) − 𝔰(λ)V(λ)ε_o(λ) = 0` (theory §3.3,
//! `V = (1+U)_{·o}`) from the left with `V(λ)ᴴ` and using the normalisation
//! `V(λ)ᴴ𝔰(λ)V(λ) = 1` gives `ε_o(λ) = V(λ)ᴴ 𝔉(λ) V(λ)`, whose `λ_aλ_b`
//! coefficient is
//!
//! ```text
//!   ε^{(ab)}_o = [ U^{(ab)ᴴ}ε + εU^{(ab)} + U^{aᴴ}𝔉^b + 𝔉^bU^a + U^{bᴴ}𝔉^a + 𝔉^aU^b
//!                + 𝔉^{(ab)} + U^{aᴴ}εU^b + U^{bᴴ}εU^a ]_oo,
//!   𝔉^{(ab)} = Cᴴ( F^{(ab)}_frozen + F^{(a)}_P[P^b] + F^{(b)}_P[P^a] + g[P^a,P^b] + K[P^{(ab)}] )C
//! ```
//!
//! with the FULL second-order Fock (it carries `K[δP(U^{(ab)}_vo)]`, so it is
//! evaluated AFTER the pair solve, design §4). Reading the oo ROWS of
//! `G^{(ab)} = 0` directly gives the equivalent form
//!
//! ```text
//!   ε^{(ab)}_o = 𝔉^{(ab)}_oo + [𝔉^aU^b + 𝔉^bU^a]_oo + ε_oU^{(ab)}_oo − U^{(ab)}_ooε_o
//!              − 𝔰^{(ab)}_ooε_o − [𝔰^aU^b + 𝔰^bU^a]_ooε_o − 𝔰^a_ooε^b_o − 𝔰^b_ooε^a_o
//!              − U^a_ooε^b_o − U^b_ooε^a_o,
//! ```
//!
//! the two agreeing by the first-order equations on the vo rows (i.e. to the
//! CG tolerance) and the normalisation `[U^{(ab)} + U^{(ab)ᴴ}]_oo = −T^{(ab)}_oo`.
//! The tests gate the Hermitian form against the row form AND against the
//! gauge-invariant closed form `W = ½ P F P` (closed shell, uniform `f = 2`:
//! `W = C_o f ε_o C_oᴴ = 2C_oC_oᴴ F C_oC_oᴴ = ½PFP`), differentiated twice.
//!
//! # Frozen inputs
//!
//! [`ThirdOrderFrozen`] carries every fixed-density object of the tuple; a
//! `None` is admitted ONLY where the perturbation kinds prove it zero
//! ([`ThirdOrderFrozen::validate`]): the uniform field enters the frozen
//! energy linearly with a density-independent operator, so its second and
//! third frozen derivatives, its metric derivatives and its density partner
//! vanish. Everything else must be supplied — by the Jet engine (the Jet matrix builder) or, for
//! the Raman `(R, F, F)` tuple, by [`crate::response::raman`].
//!
//! # Convergence policy (design §2.2)
//!
//! An E⁽³⁾ built from an unconverged response is REFUSED unless
//! [`AssemblyOptions::allow_unconverged`] is set, in which case the caller
//! keeps the solver warnings (nothing is swallowed).

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{
    OccVirtResponsePropagator, PreparedCpscfKernel, cpscf_analytic_kernel_apply,
};
use crate::hessian::cpscf_uhf::{UcphfSystem, ucphf_analytic_kernel_apply};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::observables::PerturbationKind;
use crate::response::parallel_transport::ParallelTransport;
use crate::response::perturbation::{
    ElectricField, FrozenJet, Perturbation, PerturbationId, Provenance,
};
use crate::response::second_order::{
    FieldSecondOrder, FirstOrderLeg, FrozenPair, SecondOrderResponse,
    field_first_order_legs_from_parts,
};
use crate::response::solver::{ResponseReport, ResponseSystem};
use crate::response::solver_config::ResponseSolverConfig;

// ---------------------------------------------------------------------------
// Policy
// ---------------------------------------------------------------------------

/// Controls of the assembly (design §2.2 propagation rule).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AssemblyOptions {
    /// Continue with an unconverged response (the warnings stay with the
    /// caller). Default `false`: the assembly refuses.
    pub allow_unconverged: bool,
}

/// The convergence state of the responses an assembly consumes.
///
/// Its [`SolveStatus::provenance`] is the SINGLE source of truth for the
/// refusal below and for the `provenance` field of every observable built on
/// top (design §2.2 propagation rule, §15(h)): nothing else decides
/// "converged ⇒ analytic".
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveStatus {
    /// Every solve behind the legs (and the pair, for the HF form) converged.
    pub converged: bool,
    /// The largest relative residual over those solves.
    pub max_residual: f64,
    /// Operator applications spent on them. `0` where the producing path
    /// reports convergence without an iteration count.
    pub iterations: usize,
}

impl SolveStatus {
    /// A clean status (every solve converged).
    pub const fn clean() -> Self {
        Self {
            converged: true,
            max_residual: 0.0,
            iterations: 0,
        }
    }

    /// The status of one report.
    pub fn from_report(report: &ResponseReport) -> Self {
        Self {
            converged: report.converged,
            max_residual: report.max_residual,
            iterations: report.iterations,
        }
    }

    /// The conjunction of two statuses.
    ///
    /// `#[must_use]`: the whole point of the combination is to be handed to
    /// the assembly's convergence check or to [`Self::provenance`]. Written
    /// as a bare statement
    /// (`legs_status.and(pair.status);`) it silently drops the pair's
    /// convergence and the assembly would run its check on the legs alone.
    #[must_use]
    pub fn and(self, other: Self) -> Self {
        Self {
            converged: self.converged && other.converged,
            max_residual: self.max_residual.max(other.max_residual),
            iterations: self.iterations + other.iterations,
        }
    }

    /// [`Provenance::Analytic`] when every solve converged,
    /// [`Provenance::Unconverged`] carrying the worst residual and the
    /// iteration count otherwise.
    pub fn provenance(&self) -> Provenance {
        Provenance::from_convergence(self.converged, self.max_residual, self.iterations)
    }

    pub(crate) fn check(&self, what: &str, options: &AssemblyOptions) -> Result<()> {
        // Read the PROVENANCE, not the bool: the assembly and the observable
        // that carries the result must agree by construction.
        let Provenance::Unconverged {
            residual,
            iterations,
        } = self.provenance()
        else {
            return Ok(());
        };
        if options.allow_unconverged {
            return Ok(());
        }
        Err(GxtbError::InvalidInput(format!(
            "{what}: refusing to build E^(3) from an UNCONVERGED response (largest relative \
             residual {residual:.3e} after {iterations} iteration(s)); design §2.2 propagation \
             rule — pass AssemblyOptions {{ allow_unconverged: true }} to continue with the \
             warnings kept"
        )))
    }
}

// ---------------------------------------------------------------------------
// Frozen inputs
// ---------------------------------------------------------------------------

/// The fixed-density (frozen) objects of one third-order tuple `(a, b, c)`
/// in the AO basis. Slot `i` of a pair array holds the object of the pair
/// COMPLEMENTARY to slot `i`: `f_ab[0] = F^{(bc)}`, `f_ab[1] = F^{(ac)}`,
/// `f_ab[2] = F^{(ab)}`; likewise `s_ab`. `fp[i] = ⟨P^j, F^{(i)}_P[P^k]⟩` is
/// the kernel-geometry scalar of slot `i` against the other two densities
/// (`{j, k}` the complement of `i`).
///
/// `None` means IDENTICALLY ZERO and is accepted only where the kinds prove
/// it ([`Self::validate`]); a missing object is a typed error, never a
/// default.
#[derive(Clone, Debug)]
pub struct ThirdOrderFrozen {
    /// The perturbation families of the three slots.
    pub kinds: [PerturbationKind; 3],
    /// `E^{(abc)}_frozen`.
    pub e_abc: Option<f64>,
    /// `F^{(jk)}_frozen` for the pair complementary to slot `i`.
    pub f_ab: [Option<Matrix>; 3],
    /// `S^{(jk)}` for the pair complementary to slot `i`.
    pub s_ab: [Option<Matrix>; 3],
    /// `S^{(abc)}`.
    pub s_abc: Option<Matrix>,
    /// `⟨P^j, F^{(i)}_P[P^k]⟩` — the density-differentiated frozen Fock of
    /// slot `i` contracted with the other two first-order densities.
    pub fp: [Option<f64>; 3],
    /// `Tr(F^{(jk)}_frozen P^i)` PRE-CONTRACTED — the form the density-Jet
    /// frozen functional (`response::strain_frozen`, the generic frozen-energy engine) delivers, which
    /// never forms the AO matrix `F^{(jk)}_frozen`. An alternative to
    /// `f_ab[i]`: one of the two must be present unless the pair is a proven
    /// zero.
    pub f_ab_trace: [Option<f64>; 3],
    /// `Tr(W S^{(abc)})` pre-contracted (the `overlap.pulay` sector's third
    /// coefficient, negated), an alternative to `s_abc`.
    pub w_s_abc: Option<f64>,
    /// Where the objects came from (production assembly refuses finite
    /// differences, design §0.4/§15(e)).
    pub provenance: Provenance,
}

impl ThirdOrderFrozen {
    /// The three-field tuple `(F, F, F)`: every frozen object is a proven
    /// zero (the field is linear at fixed `P` with a `P`-independent
    /// operator and moves no metric) — CHECKED through the [`Perturbation`]
    /// surface, not assumed.
    ///
    /// The check is a typed refusal rather than an `assert!`: this is a
    /// `pub fn` on the production β path
    /// ([`crate::response::analytic_hyperpolarizability`]), and the whole
    /// point of a proven zero is that the proof is verified where it is
    /// used — a panic would be the one outcome a caller cannot handle.
    ///
    /// # Errors
    /// A field axis that grew a metric response (the `(F,F,F)` frozen
    /// objects would no longer be zero), or a slot the frozen policy does
    /// not accept as a proven zero ([`Self::validate`]).
    pub fn field_triple() -> Result<Self> {
        for axis in 0..3 {
            if ElectricField::new(axis).has_overlap_response() {
                return Err(GxtbError::InvalidInput(format!(
                    "ThirdOrderFrozen::field_triple: the uniform electric field along axis \
                     {axis} grew a metric response S^(a); the (F,F,F) frozen objects are no \
                     longer proven zeros (theory §4) and the tuple must be supplied \
                     explicitly"
                )));
            }
        }
        let frozen = Self {
            kinds: [PerturbationKind::ElectricField; 3],
            e_abc: None,
            f_ab: [None, None, None],
            s_ab: [None, None, None],
            s_abc: None,
            fp: [None, None, None],
            f_ab_trace: [None, None, None],
            w_s_abc: None,
            provenance: Provenance::Analytic,
        };
        frozen.validate()?;
        Ok(frozen)
    }

    /// The complement `{j, k}` of slot `i` in `(0, 1, 2)`, ordered.
    pub const fn complement(i: usize) -> (usize, usize) {
        match i {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        }
    }

    /// The kernel-geometry traces `fp[i] = ⟨P^j, F^{(i)}_P[P^k]⟩` of a tuple
    /// from a [`FrozenJet`] — the density partner of slot `i` contracted with
    /// the two other first-order densities, `(j, k) = complement(i)` — i.e.
    /// design §5's "matrix form `K^{(R_a)}[X]` = Jet `fock_p([R_a],[X])`" route
    /// to the `E_λPP` term, the sibling of the scalar
    /// `kernel_geometry::coupling_geometry_bilinear` route Raman uses.
    ///
    /// A field slot has no density partner (proven zero) and is reported as
    /// `None`, exactly what [`ThirdOrderFrozenRef::validate`] admits; every
    /// other slot's value is taken from the Jet and must be
    /// [`Provenance::Analytic`]. `densities[i]` is read only as the
    /// complement of a NON-field slot, so a field-only tuple reads none of
    /// them and a `(R, F, F)` tuple reads the two field densities.
    ///
    /// The trace is `⟨P^j, F^{(i)}_P[P^k]⟩` in that order (`j` on the left,
    /// `k` inside the partner); the frozen-kernel gates assert the two
    /// orderings agree, and this function does not symmetrize.
    ///
    /// # Errors
    /// The Jet's refusal for a slot it cannot deliver, a non-analytic
    /// provenance, or a non-molecular block.
    pub fn kernel_traces_from_jet(
        jet: &dyn FrozenJet,
        ids: [PerturbationId; 3],
        densities: [&Matrix; 3],
    ) -> Result<[Option<f64>; 3]> {
        let mut fp = [None; 3];
        for (i, slot) in fp.iter_mut().enumerate() {
            if matches!(ids[i], PerturbationId::ElectricField { .. }) {
                continue;
            }
            let (j, k) = Self::complement(i);
            let partner = jet.fock_p(
                &[ids[i]],
                &[&crate::response::perturbation::AoBlocks::Molecular(
                    densities[k].clone(),
                )],
            )?;
            partner
                .provenance
                .require_analytic(&format!("ThirdOrderFrozen fp[{i}] ({})", ids[i]))?;
            *slot = Some(densities[j].trace_product(partner.value.as_molecular()?)?);
        }
        Ok(fp)
    }

    /// Every `None` must be a PROVEN zero for the kinds of the tuple:
    /// - `F^{(jk)}_frozen = 0` iff BOTH `j, k` are fields;
    /// - `S^{(jk)} = 0` iff at least one of `j, k` moves no metric;
    /// - `S^{(abc)} = 0` iff at least one slot moves no metric;
    /// - `fp[i] = 0` iff slot `i` has no density partner (a field);
    /// - `E^{(abc)}_frozen = 0` iff at least two slots are fields.
    ///
    /// Finite-difference provenance is refused (design §15(e)).
    ///
    /// The rule set itself lives on [`ThirdOrderFrozenRef::validate`] so the
    /// owned and borrowed tuples cannot drift apart; this is the delegating
    /// entry point, and its refusal text is unchanged.
    pub fn validate(&self) -> Result<()> {
        self.as_view().validate()
    }

    /// This tuple as a BORROWED view — the matrices referenced, not copied.
    ///
    /// The conversion is free (three `Option::as_ref` per array); it exists so
    /// a caller holding an owned tuple can reach the borrowed assembly without
    /// duplicating the entry point.
    pub fn as_view(&self) -> ThirdOrderFrozenRef<'_> {
        ThirdOrderFrozenRef {
            kinds: self.kinds,
            e_abc: self.e_abc,
            f_ab: [
                self.f_ab[0].as_ref(),
                self.f_ab[1].as_ref(),
                self.f_ab[2].as_ref(),
            ],
            s_ab: [
                self.s_ab[0].as_ref(),
                self.s_ab[1].as_ref(),
                self.s_ab[2].as_ref(),
            ],
            s_abc: self.s_abc.as_ref(),
            fp: self.fp,
            f_ab_trace: self.f_ab_trace,
            w_s_abc: self.w_s_abc,
            provenance: self.provenance,
        }
    }
}

/// A BORROWED [`ThirdOrderFrozen`]: the same tuple with the AO matrices
/// REFERENCED instead of owned.
///
/// design §12 (response caching and streaming (iv)). The assembly only ever READS the frozen matrices — every
/// one of them enters as `Tr(A · B)` against a density or an energy-weighted
/// density — so owning them is pure copying. The analytic Raman path is where
/// that showed up: it rebuilds one tuple per `(coordinate, α, β)`, so the
/// owned form paid `3N × 9 × 2` full `nao²` clones (plus `3N × 2` for the
/// Hellmann–Feynman index), i.e. `60·N·nao²` doubles of memcpy — 1.30 GB at
/// 30 atoms / nao 300 — for matrices the caller already held.
///
/// The view removes the copies and NOTHING else: the borrowed assembly
/// evaluates the same terms in the same order as the owned one, so the sum is
/// bit-identical rather than merely equal.
#[derive(Clone, Copy, Debug)]
pub struct ThirdOrderFrozenRef<'a> {
    /// See [`ThirdOrderFrozen::kinds`].
    pub kinds: [PerturbationKind; 3],
    /// See [`ThirdOrderFrozen::e_abc`].
    pub e_abc: Option<f64>,
    /// See [`ThirdOrderFrozen::f_ab`].
    pub f_ab: [Option<&'a Matrix>; 3],
    /// See [`ThirdOrderFrozen::s_ab`].
    pub s_ab: [Option<&'a Matrix>; 3],
    /// See [`ThirdOrderFrozen::s_abc`].
    pub s_abc: Option<&'a Matrix>,
    /// See [`ThirdOrderFrozen::fp`].
    pub fp: [Option<f64>; 3],
    /// See [`ThirdOrderFrozen::f_ab_trace`].
    pub f_ab_trace: [Option<f64>; 3],
    /// See [`ThirdOrderFrozen::w_s_abc`].
    pub w_s_abc: Option<f64>,
    /// See [`ThirdOrderFrozen::provenance`].
    pub provenance: Provenance,
}

impl ThirdOrderFrozenRef<'_> {
    /// Every `None` must be a PROVEN zero for the kinds of the tuple:
    /// - `F^{(jk)}_frozen = 0` iff BOTH `j, k` are fields;
    /// - `S^{(jk)} = 0` iff at least one of `j, k` moves no metric;
    /// - `S^{(abc)} = 0` iff at least one slot moves no metric;
    /// - `fp[i] = 0` iff slot `i` has no density partner (a field);
    /// - `E^{(abc)}_frozen = 0` iff at least two slots are fields.
    ///
    /// Finite-difference provenance is refused (design §15(e)).
    ///
    /// # Errors
    /// A `None` the kinds do not prove is zero, or a non-analytic provenance.
    pub fn validate(&self) -> Result<()> {
        self.provenance.require_analytic("ThirdOrderFrozen")?;
        let refuse = |what: String| {
            Err(GxtbError::InvalidInput(format!(
                "ThirdOrderFrozen {:?}: {what} is not a proven zero for this tuple and must \
                 be supplied (None is admitted only where the perturbation kinds prove it)",
                self.kinds
            )))
        };
        let is_field = |i: usize| self.kinds[i].frozen_is_linear();
        let moves_metric = |i: usize| self.kinds[i].moves_metric();
        for i in 0..3 {
            let (j, k) = ThirdOrderFrozen::complement(i);
            if self.f_ab[i].is_none()
                && self.f_ab_trace[i].is_none()
                && !(is_field(j) && is_field(k))
            {
                return refuse(format!("F^({j}{k})_frozen"));
            }
            if self.s_ab[i].is_none() && moves_metric(j) && moves_metric(k) {
                return refuse(format!("S^({j}{k})"));
            }
            if self.fp[i].is_none() && !is_field(i) {
                return refuse(format!("<P^{j}, F^({i})_P[P^{k}]>"));
            }
        }
        if self.s_abc.is_none() && self.w_s_abc.is_none() && (0..3).all(moves_metric) {
            return refuse("S^(abc)".to_string());
        }
        let fields = (0..3).filter(|&i| is_field(i)).count();
        if self.e_abc.is_none() && fields < 2 {
            return refuse("E^(abc)_frozen".to_string());
        }
        Ok(())
    }
}

/// The frozen FIRST-order objects of the Hellmann–Feynman index (AO basis).
#[derive(Clone, Debug)]
pub struct FrozenFirstOrder {
    /// The family of the index.
    pub kind: PerturbationKind,
    /// `F^{(c)}_frozen`; `None` is never a proven zero and is refused.
    pub fock: Option<Matrix>,
    /// `S^{(c)}`; `None` iff the kind moves no metric.
    pub overlap: Option<Matrix>,
    /// Provenance (finite differences refused).
    pub provenance: Provenance,
}

impl FrozenFirstOrder {
    /// This index as a BORROWED view — the matrices referenced, not copied.
    pub fn as_view(&self) -> FrozenFirstOrderRef<'_> {
        FrozenFirstOrderRef {
            kind: self.kind,
            fock: self.fock.as_ref(),
            overlap: self.overlap.as_ref(),
            provenance: self.provenance,
        }
    }
}

/// A BORROWED [`FrozenFirstOrder`] — the Hellmann–Feynman sibling of
/// [`ThirdOrderFrozenRef`], and for the same reason: the assembly only reads
/// `F^{(c)}_frozen` and `S^{(c)}`, and the Raman loop rebuilds the index once
/// per coordinate.
#[derive(Clone, Copy, Debug)]
pub struct FrozenFirstOrderRef<'a> {
    /// See [`FrozenFirstOrder::kind`].
    pub kind: PerturbationKind,
    /// See [`FrozenFirstOrder::fock`].
    pub fock: Option<&'a Matrix>,
    /// See [`FrozenFirstOrder::overlap`].
    pub overlap: Option<&'a Matrix>,
    /// See [`FrozenFirstOrder::provenance`].
    pub provenance: Provenance,
}

impl FrozenFirstOrderRef<'_> {
    fn validate(&self) -> Result<()> {
        self.provenance.require_analytic("FrozenFirstOrder")?;
        if self.fock.is_none() {
            return Err(GxtbError::InvalidInput(format!(
                "FrozenFirstOrder {:?}: F^(c)_frozen is never a proven zero and must be supplied",
                self.kind
            )));
        }
        if self.overlap.is_none() && self.kind.moves_metric() {
            return Err(GxtbError::InvalidInput(format!(
                "FrozenFirstOrder {:?}: S^(c) is not a proven zero for a metric-moving \
                 perturbation and must be supplied",
                self.kind
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// MO-layout helpers (square nmo × nmo, rotations with occupied columns)
// ---------------------------------------------------------------------------

/// `Tr(A B) = Σ_ij A_ij B_ji` for square matrices of equal shape (no
/// symmetry assumed).
/// Assembly names for the `caller` argument of the shared shape helpers.
///
/// The helpers live here but are called from BOTH assemblies (2n+2 imports
/// them), so a hard-coded "2n+1 assembly:" prefix sent a reader of a 2n+2
/// shape failure to the wrong file.
pub(crate) const ASSEMBLY_2NP1: &str = "2n+1 assembly";
/// See [`ASSEMBLY_2NP1`].
pub(crate) const ASSEMBLY_2NP2: &str = "2n+2 assembly";

pub(crate) fn trace_ab(a: &Matrix, b: &Matrix, caller: &str) -> Result<f64> {
    let n = a.nrows();
    if a.ncols() != n || b.nrows() != n || b.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: format!("{caller}: Tr(AB)"),
            expected: format!("{n}x{n} and {n}x{n}"),
            actual: format!(
                "{}x{} and {}x{}",
                a.nrows(),
                a.ncols(),
                b.nrows(),
                b.ncols()
            ),
        });
    }
    let mut acc = 0.0;
    for i in 0..n {
        for j in 0..n {
            acc += a[(i, j)] * b[(j, i)];
        }
    }
    Ok(acc)
}

/// `M · diag(d)`.
pub(crate) fn scale_columns(m: &Matrix, d: &[f64]) -> Matrix {
    let mut out = m.clone();
    for r in 0..out.nrows() {
        for c in 0..out.ncols() {
            out[(r, c)] *= d[c];
        }
    }
    out
}

/// `diag(d) · M`.
pub(crate) fn scale_rows(m: &Matrix, d: &[f64]) -> Matrix {
    let mut out = m.clone();
    for r in 0..out.nrows() {
        for c in 0..out.ncols() {
            out[(r, c)] *= d[r];
        }
    }
    out
}

/// Zero everything outside the occupied–occupied block.
fn restrict_oo(m: &Matrix, occupied: &[usize]) -> Matrix {
    let mut out = Matrix::zeros(m.nrows(), m.ncols());
    for &i in occupied {
        for &j in occupied {
            out[(i, j)] = m[(i, j)];
        }
    }
    out
}

/// The diagonal `f ∘ ε` (nonzero on the occupied block).
fn f_eps(propagator: &OccVirtResponsePropagator) -> Vec<f64> {
    propagator
        .occupations
        .iter()
        .zip(propagator.orbital_energies.iter())
        .map(|(f, e)| f * e)
        .collect()
}

/// `C M Cᵀ`.
pub(crate) fn to_ao(propagator: &OccVirtResponsePropagator, core: &Matrix) -> Result<Matrix> {
    let c = &propagator.orbital_coefficients;
    c.mul(core)?.mul(&c.transpose())
}

pub(crate) fn check_square(m: &Matrix, n: usize, what: &str, caller: &str) -> Result<()> {
    if m.nrows() != n || m.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: format!("{caller}: {what}"),
            expected: format!("{n}x{n}"),
            actual: format!("{}x{}", m.nrows(), m.ncols()),
        });
    }
    Ok(())
}

/// `P^{(bc)}_UU` core `U^b f U^{cᵀ} + U^c f U^{bᵀ}` (MO).
pub(crate) fn density_uu_core(u_b: &Matrix, u_c: &Matrix, f: &[f64]) -> Result<Matrix> {
    let mut core = scale_columns(u_b, f).mul(&u_c.transpose())?;
    core.add_assign(&scale_columns(u_c, f).mul(&u_b.transpose())?)?;
    Ok(core)
}

/// `W^c` core `U^c fε + fε U^{cᵀ} + f ε^c_o` (MO).
pub(crate) fn energy_weighted_first_core(
    propagator: &OccVirtResponsePropagator,
    rotation: &Matrix,
    multiplier: &Matrix,
) -> Result<Matrix> {
    let fe = f_eps(propagator);
    let u_fe = scale_columns(rotation, &fe);
    let mut core = u_fe.transpose();
    core.add_assign(&u_fe)?;
    core.add_assign(&scale_rows(multiplier, &propagator.occupations))?;
    Ok(core)
}

/// `W^{(bc)}_UU` core (theory §4), MO:
/// `U^b fε U^{cᵀ} + U^c fε U^{bᵀ} + U^b f ε^c_o + f ε^c_o U^{bᵀ} + U^c f ε^b_o + f ε^b_o U^{cᵀ}`.
pub(crate) fn energy_weighted_uu_core(
    propagator: &OccVirtResponsePropagator,
    u_b: &Matrix,
    e_b: &Matrix,
    u_c: &Matrix,
    e_c: &Matrix,
) -> Result<Matrix> {
    let f = &propagator.occupations;
    let fe = f_eps(propagator);
    let mut core = scale_columns(u_b, &fe).mul(&u_c.transpose())?;
    core.add_assign(&scale_columns(u_c, &fe).mul(&u_b.transpose())?)?;
    core.add_assign(&scale_columns(u_b, f).mul(e_c)?)?;
    core.add_assign(&scale_rows(e_c, f).mul(&u_b.transpose())?)?;
    core.add_assign(&scale_columns(u_c, f).mul(e_b)?)?;
    core.add_assign(&scale_rows(e_b, f).mul(&u_c.transpose())?)?;
    Ok(core)
}

/// `W = C_o f ε_o C_oᵀ` in the AO basis (the base energy-weighted density).
pub fn base_energy_weighted_density(propagator: &OccVirtResponsePropagator) -> Result<Matrix> {
    let n = propagator.num_orbitals();
    let fe = f_eps(propagator);
    let mut core = Matrix::zeros(n, n);
    for (i, value) in fe.iter().enumerate() {
        core[(i, i)] = *value;
    }
    to_ao(propagator, &core)
}

/// `W^a = C(U^a fε + fε U^{aᴴ} + f ε^a_o)Cᴴ` in the AO basis (theory §4).
pub fn first_order_energy_weighted_density(
    propagator: &OccVirtResponsePropagator,
    leg: &FirstOrderLeg,
) -> Result<Matrix> {
    let core = energy_weighted_first_core(propagator, &leg.rotation, &leg.multiplier_mo)?;
    to_ao(propagator, &core)
}

// ---------------------------------------------------------------------------
// The symmetric 2n+1 form
// ---------------------------------------------------------------------------

/// `E^{(abc)}` from three FIRST-order legs — theory §4 term by term, in the
/// NON-symmetric form of the module docs (slot 0 is the contraction slot of
/// `⟨P^a, g[P^b, P^c]⟩`; every `Σ` is written out per slot). `g` evaluates
/// the bilinear third-derivative kernel `g[X, Y]`
/// (`third_derivative::restricted_g_bilinear` on the production state).
///
/// # Errors
/// A kind mismatch between `frozen` and the legs, a frozen object that is
/// neither supplied nor a proven zero, a shape mismatch, or an unconverged
/// `status` without [`AssemblyOptions::allow_unconverged`].
pub fn third_derivative(
    propagator: &OccVirtResponsePropagator,
    legs: [&FirstOrderLeg; 3],
    frozen: &ThirdOrderFrozen,
    g: &mut dyn FnMut(&Matrix, &Matrix) -> Result<Matrix>,
    status: SolveStatus,
    options: &AssemblyOptions,
) -> Result<f64> {
    third_derivative_view(propagator, legs, frozen.as_view(), g, status, options)
}

pub(crate) fn third_derivative_view(
    propagator: &OccVirtResponsePropagator,
    legs: [&FirstOrderLeg; 3],
    frozen: ThirdOrderFrozenRef<'_>,
    g: &mut dyn FnMut(&Matrix, &Matrix) -> Result<Matrix>,
    status: SolveStatus,
    options: &AssemblyOptions,
) -> Result<f64> {
    status.check("2n+1 symmetric assembly", options)?;
    frozen.validate()?;
    let n = propagator.num_orbitals();
    for (slot, leg) in legs.iter().enumerate() {
        let kind = PerturbationKind::of(leg.id).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "2n+1 assembly: leg {} ({}) is outside the observable catalogue",
                slot, leg.id
            ))
        })?;
        if kind != frozen.kinds[slot] {
            return Err(GxtbError::InvalidInput(format!(
                "2n+1 assembly: leg {slot} is {:?} but the frozen tuple says {:?}",
                kind, frozen.kinds[slot]
            )));
        }
        check_square(&leg.rotation, n, "U^a", ASSEMBLY_2NP1)?;
        check_square(&leg.fock_mo, n, "𝔉^a", ASSEMBLY_2NP1)?;
        check_square(&leg.overlap_mo, n, "𝔰^a", ASSEMBLY_2NP1)?;
        check_square(&leg.multiplier_mo, n, "ε^a_o", ASSEMBLY_2NP1)?;
    }
    let f = &propagator.occupations;

    // --- E-part -------------------------------------------------------------
    let mut value = frozen.e_abc.unwrap_or(0.0);
    for i in 0..3 {
        let (j, k) = ThirdOrderFrozen::complement(i);
        // Σ_{(jk|i)} Tr(F^{(jk)}_frozen P^i) — the AO matrix contracted here,
        // or the trace delivered pre-contracted by the density-Jet functional.
        if let Some(f_jk) = frozen.f_ab[i].as_ref() {
            value += trace_ab(f_jk, &legs[i].density, ASSEMBLY_2NP1)?;
        } else if let Some(trace) = frozen.f_ab_trace[i] {
            value += trace;
        }
        // Σ_{(i|jk)} ⟨P^j, F^{(i)}_P[P^k]⟩.
        if let Some(fp) = frozen.fp[i] {
            value += fp;
        }
        // Σ_{(i|jk)} Tr(𝐅^i P^{(jk)}_UU) with the FULL 𝐅^i (frozen + K[P^i]).
        let p_uu = density_uu_core(&legs[j].rotation, &legs[k].rotation, f)?;
        value += trace_ab(&legs[i].fock_mo, &p_uu, ASSEMBLY_2NP1)?;
    }
    // ⟨P^a, g[P^b, P^c]⟩ — slot 0 contracted, slots 1 and 2 in the kernel.
    let g_bc = g(&legs[1].density, &legs[2].density)?;
    value += trace_ab(&legs[0].density, &g_bc, ASSEMBLY_2NP1)?;

    // --- Constraint part ------------------------------------------------------
    if let Some(s_abc) = frozen.s_abc.as_ref() {
        let w = base_energy_weighted_density(propagator)?;
        value -= trace_ab(&w, s_abc, ASSEMBLY_2NP1)?;
    } else if let Some(w_s_abc) = frozen.w_s_abc {
        value -= w_s_abc;
    }
    for i in 0..3 {
        let (j, k) = ThirdOrderFrozen::complement(i);
        // − Σ_{(jk|i)} Tr(S^{(jk)} W^i)  (MO: Tr(𝔰^{(jk)} W^i_core)).
        if let Some(s_jk) = frozen.s_ab[i].as_ref() {
            let s_mo = propagator.fock_to_mo(s_jk)?;
            let w_core =
                energy_weighted_first_core(propagator, &legs[i].rotation, &legs[i].multiplier_mo)?;
            value -= trace_ab(&s_mo, &w_core, ASSEMBLY_2NP1)?;
        }
        // − Σ_{(i|jk)} Tr(S^{(i)} W^{(jk)}_UU)  (MO: Tr(𝔰^i · core)).
        let w_uu = energy_weighted_uu_core(
            propagator,
            &legs[j].rotation,
            &legs[j].multiplier_mo,
            &legs[k].rotation,
            &legs[k].multiplier_mo,
        )?;
        value -= trace_ab(&legs[i].overlap_mo, &w_uu, ASSEMBLY_2NP1)?;
        // − Σ_{(i|jk)} Tr(f ε^i_o (U^{jᴴ}U^k + U^{kᴴ}U^j)).
        let mut cross = legs[j].rotation.transpose().mul(&legs[k].rotation)?;
        cross.add_assign(&legs[k].rotation.transpose().mul(&legs[j].rotation)?)?;
        value -= trace_ab(
            &scale_rows(&legs[i].multiplier_mo, f),
            &cross,
            ASSEMBLY_2NP1,
        )?;
    }
    Ok(value)
}

/// `E^{(abc)}` for an UNRESTRICTED reference — the SAME symmetric `2n+1` form
/// as [`third_derivative`], on the direct sum of the two spin channels.
///
/// # Why this is the restricted assembly summed over spins
///
/// Write the unrestricted stationarity problem in the orbital variable
/// `C = C^α ⊕ C^β` with metric `𝕊 = S ⊕ S` and occupations `f = f^α ⊕ f^β`
/// (`f^σ = 1` on the occupied spin orbitals). Every object theory §4 names is
/// then BLOCK DIAGONAL — `U^a = U^{a,α} ⊕ U^{a,β}`, `𝔉^a`, `𝔰^a`, `ε^a_o`,
/// `W`, `P^{(bc)}_UU` — because the constraint `CᴴSC = 1` does not mix the
/// spins and the perturbation (the uniform field) couples to each spin Fock
/// with the SAME `P`-independent operator. Every trace in the §4 term list is
/// therefore additive over `σ`. The ONE place the spins mix is the energy
/// functional itself, and it enters through exactly one term:
///
/// ```text
///   ⟨P^a, g[P^b, P^c]⟩  ⟶  Σ_σ Tr( P^{a,σ} · g_σ[P^b, P^c] ),
///   g_σ[X, Y] = Σ_{τ,υ} ∂²F_σ/∂P_τ∂P_υ [X^τ, Y^υ]
/// ```
///
/// (`F_σ = ∂E/∂P^σ`, so the third `P`-derivative of `E` contracted with three
/// spin-resolved directions is `Σ_σ ⟨X^σ, ∂²F_σ/∂P²[Y, Z]⟩`). That kernel is
/// `response::third_derivative::unrestricted_g_bilinear` (crate-internal, so
/// it is named rather than linked); `kernel` carries its two spin blocks,
/// already built for the `(b, c)` slot pair.
///
/// The SCALAR frozen objects — `E^{(abc)}_frozen`, `⟨P^j, F^{(i)}_P[P^k]⟩`,
/// the pre-contracted `Tr(F^{(jk)} P^i)` and `Tr(W S^{(abc)})` — are single
/// numbers of the WHOLE tuple, not per-spin traces: the open-shell
/// density-Jet frozen functional (`response::strain_frozen`, the open-shell frozen-kernel engine) sums
/// its per-spin density directions inside, so a scalar it delivers is
/// already `Σ_σ`. They therefore enter ONCE: the α copy of the tuple carries
/// them and the β copy carries zeros in their place (a `None` there would
/// not validate as a proven zero for a nuclear slot). The matrix objects
/// (`F^{(jk)}`, `S^{(jk)}`, `S^{(abc)}`) are spin-free operators contracted
/// with per-spin densities and energy-weighted densities, so they stay on
/// both copies. The `(F, F, F)` tuple `β` uses has all six as proven zeros;
/// the nuclear tuple of the open-shell cubic force constants
/// (`response::cubic_force`) is the first with scalars.
///
/// # Errors
/// A kind mismatch, a shape mismatch, or an unconverged `status` without
/// [`AssemblyOptions::allow_unconverged`].
pub fn third_derivative_unrestricted(
    propagators: [&OccVirtResponsePropagator; 2],
    legs: [[&FirstOrderLeg; 3]; 2],
    frozen: &ThirdOrderFrozen,
    kernel: [&Matrix; 2],
    status: SolveStatus,
    options: &AssemblyOptions,
) -> Result<f64> {
    third_derivative_unrestricted_view(
        propagators, legs, frozen.as_view(), kernel, status, options,
    )
}

pub(crate) fn third_derivative_unrestricted_view(
    propagators: [&OccVirtResponsePropagator; 2],
    legs: [[&FirstOrderLeg; 3]; 2],
    frozen: ThirdOrderFrozenRef<'_>,
    kernel: [&Matrix; 2],
    status: SolveStatus,
    options: &AssemblyOptions,
) -> Result<f64> {
    frozen.validate()?;
    // The tuple's spin-summed scalars enter once.
    let mut beta_frozen = frozen;
    if beta_frozen.e_abc.is_some() {
        beta_frozen.e_abc = Some(0.0);
    }
    if beta_frozen.w_s_abc.is_some() {
        beta_frozen.w_s_abc = Some(0.0);
    }
    for slot in 0..3 {
        if beta_frozen.fp[slot].is_some() {
            beta_frozen.fp[slot] = Some(0.0);
        }
        if beta_frozen.f_ab_trace[slot].is_some() {
            beta_frozen.f_ab_trace[slot] = Some(0.0);
        }
    }
    let per_spin = [frozen, beta_frozen];
    let mut value = 0.0;
    for spin in 0..2 {
        let block = kernel[spin];
        let spin_legs = legs[spin];
        // A typed refusal, not a `debug_assert!`: this is a production path,
        // and in a RELEASE build a `debug_assert` lets a re-slotted assembly
        // silently contract the wrong hoisted kernel block. The analytic γ
        // sibling (the hoisted `g`/`h` of `second_hyperpolarizability`)
        // already answers the same question with an `Err`.
        let mut g = |x: &Matrix, y: &Matrix| -> Result<Matrix> {
            if !std::ptr::eq(x, &spin_legs[1].density) || !std::ptr::eq(y, &spin_legs[2].density) {
                return Err(GxtbError::InvalidInput(
                    "the unrestricted 2n+1 assembly asked g_σ[·,·] for densities other \
                     than the legs of slots 1 and 2; the hoisted spin kernel blocks handed in do \
                     not answer that question"
                        .to_string(),
                ));
            }
            Ok(block.clone())
        };
        value += third_derivative_view(
            propagators[spin],
            spin_legs,
            per_spin[spin],
            &mut g,
            status,
            options,
        )?;
    }
    Ok(value)
}

/// The `3N` first-order NUCLEAR legs PER SPIN of a converged OPEN-SHELL
/// state — the analytic UHF Hessian's coupled UCPHF geometry step through
/// the unified response solver (the `relaxed_total` open-shell route: the per-spin
/// analytic `F_R^σ`, the known metric densities, one coupled kernel apply for
/// the right-hand side, the identity-preconditioned solve), with the leg
/// objects completed per spin: `𝔉^{R,σ} = C_σᴴ(F_R^σ + K_σ[P^{R,α}, P^{R,β}])C_σ`
/// on the FULL coupled first-order spin densities, `𝔰^{R,σ} = C_σᴴ S^{(R)} C_σ`,
/// `U^{R,σ}_oo = −½𝔰^{R,σ}_oo`, `ε^{R,σ}_o`. Returns `[alpha_legs, beta_legs]`
/// and the folded convergence (design §2.2).
///
/// # Errors
/// A state without the derivative buffers or a spin density; a solver
/// error; a kernel failure.
pub(crate) fn nuclear_first_order_legs_unrestricted(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    system: &crate::hessian::cpscf_uhf::UcphfSystem,
    response_system: &ResponseSystem<f64>,
    config: &ResponseSolverConfig,
) -> Result<([Vec<FirstOrderLeg>; 2], SolveStatus)> {
    use crate::hessian::cpscf_uhf::PreparedUcphfKernel;
    use crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives;
    use crate::response::solver::{self, Amplitude, Density};
    use rayon::prelude::*;
    let ndof = 3 * molecule.len();
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!(
            "the unrestricted nuclear first-order legs need {what}"
        ))
    };
    let (p_alpha, p_beta) = {
        let state = &generated.electronic_state;
        (
            state
                .alpha_density
                .clone()
                .ok_or_else(|| missing("the converged α density"))?,
            state
                .beta_density
                .clone()
                .ok_or_else(|| missing("the converged β density"))?,
        )
    };
    // Independent per coordinate (the open-shell Hessian's own map): in
    // parallel, collected in coordinate order.
    let spin_fock_derivatives: Vec<(Matrix, Matrix)> = {
        let generated: &GeneratedScfState = generated;
        if options.nn_path().is_some() {
            // One engine for every column.
            let mut total = p_alpha.clone();
            total.add_assign(&p_beta)?;
            let coordinates: Vec<usize> = (0..ndof).collect();
            crate::nn::path::spin_fock_columns(
                calculator, molecule, options, generated, &total, &coordinates,
            )?
        } else {
            (0..ndof)
                .into_par_iter()
                .map(|coordinate| {
                    analytic_spin_fock_geometry_derivatives(
                        calculator, molecule, options, generated, &p_alpha, &p_beta, coordinate,
                    )
                })
                .collect::<Result<_>>()?
        }
    };
    let state = &generated.electronic_state;
    // design §12 (response caching and streaming (iv)): BORROWED from the state (it was cloned).
    let overlap_derivatives: &[Matrix] = state
        .overlap_derivatives
        .as_deref()
        .ok_or_else(|| missing("the overlap derivatives (derivative buffers)"))?;
    if overlap_derivatives.len() != ndof {
        return Err(missing("a full 3N set of dS/dR columns"));
    }
    // The coupled kernel, prepared ONCE (`PreparedUcphfKernel`: the pair
    // `ucphf_analytic_kernel_apply` returns, bit for bit, read through shared
    // references).
    let prepared = PreparedUcphfKernel::new(
        state,
        &mut generated.scc_potential,
        options,
        &p_alpha,
        &p_beta,
    )?;
    // One coordinate's two spin legs — the body of the former serial loop.
    type SpinLegs = ([FirstOrderLeg; 2], solver::ResponseSolution<f64>);
    let spin_legs = |coordinate: usize| -> Result<SpinLegs> {
        let kernel = |dpa: &Matrix, dpb: &Matrix| prepared.apply(dpa, dpb);
        let (f_r_alpha, f_r_beta) = &spin_fock_derivatives[coordinate];
        let s_a = &overlap_derivatives[coordinate];
        let p_s_alpha = system.alpha.metric_density_response(s_a)?;
        let p_s_beta = system.beta.metric_density_response(s_a)?;
        let (k_alpha, k_beta) = kernel(&p_s_alpha, &p_s_beta)?;
        let mut fock_known_alpha = f_r_alpha.clone();
        fock_known_alpha.add_assign(&k_alpha)?;
        let mut fock_known_beta = f_r_beta.clone();
        fock_known_beta.add_assign(&k_beta)?;
        let rhs = system.geometry_rhs_from_fock_known(&fock_known_alpha, &fock_known_beta, s_a)?;
        let neg_rhs = rhs.scaled(-1.0);
        let solution = {
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                let (da, db) = dp.pair()?;
                let (ka, kb) = kernel(da, db)?;
                Ok(Density::unrestricted(ka, kb))
            };
            solver::solve(
                response_system,
                &mut solver_kernel,
                &Amplitude::from_ov_matrices(response_system, &[&neg_rhs.alpha, &neg_rhs.beta])?,
                &format!("U^R(coordinate {coordinate}), unrestricted"),
                config,
            )?
        };
        let [u_alpha, u_beta]: [Matrix; 2] = solution
            .amplitudes
            .to_ov_matrices(response_system)?
            .try_into()
            .map_err(|_| missing("two spin amplitude blocks"))?;
        // P^{R,σ} = dP_σ(U^{R,σ}) + P^{S,σ}_R (f = 1 per spin), and the FULL
        // first-order spin Focks F_R^σ + K_σ[P^{R,α}, P^{R,β}] (coupled).
        let mut density_alpha = system.alpha.amplitudes_to_ao_density(&u_alpha)?;
        density_alpha.add_assign(&p_s_alpha)?;
        let mut density_beta = system.beta.amplitudes_to_ao_density(&u_beta)?;
        density_beta.add_assign(&p_s_beta)?;
        let (kf_alpha, kf_beta) = kernel(&density_alpha, &density_beta)?;
        let id = PerturbationId::NuclearDisplacement {
            atom: coordinate / 3,
            axis: coordinate % 3,
            q: [0.0; 3],
        };
        let mut completed = Vec::with_capacity(2);
        for (propagator, f_r, kf, u, density) in [
            (&system.alpha, f_r_alpha, kf_alpha, &u_alpha, density_alpha),
            (&system.beta, f_r_beta, kf_beta, &u_beta, density_beta),
        ] {
            let norb = propagator.num_orbitals();
            let occupied = propagator.occupied_indices();
            let virtuals = propagator.virtual_indices();
            let mut fock_ao = f_r.clone();
            fock_ao.add_assign(&kf)?;
            let fock_mo = propagator.fock_to_mo(&fock_ao)?;
            let overlap_mo = propagator.fock_to_mo(s_a)?;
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
            completed.push(FirstOrderLeg::new(
                propagator, id, rotation, fock_mo, overlap_mo, density,
            )?);
        }
        let [alpha_leg, beta_leg]: [FirstOrderLeg; 2] = completed
            .try_into()
            .map_err(|_| missing("two completed spin legs"))?;
        Ok(([alpha_leg, beta_leg], solution))
    };
    // Independent solves, in parallel a bounded number at a time, folded in
    // coordinate order (the restricted legs' rule, `nuclear_first_order_legs`).
    let mut report = ResponseReport::new();
    let mut alpha_legs = Vec::with_capacity(ndof);
    let mut beta_legs = Vec::with_capacity(ndof);
    let coordinates: Vec<usize> = (0..ndof).collect();
    let concurrency = crate::hessian::relaxed_total::response_column_concurrency(
        system.alpha.num_orbitals(),
        LEG_WORK_MATRICES_UNRESTRICTED,
    );
    for chunk in coordinates.chunks(concurrency) {
        let solved: Vec<Result<SpinLegs>> = chunk
            .par_iter()
            .map(|&coordinate| spin_legs(coordinate))
            .collect();
        for solved in solved {
            let ([alpha_leg, beta_leg], solution) = solved?;
            report.absorb(&solution);
            alpha_legs.push(alpha_leg);
            beta_legs.push(beta_leg);
        }
    }
    Ok(([alpha_legs, beta_legs], SolveStatus::from_report(&report)))
}

/// The per-spin FIRST-order field response parts one UCPHF field solve
/// produces, each slice indexed by Cartesian axis.
pub(crate) struct UnrestrictedFieldParts<'a> {
    /// `h^{F_κ} = ∂F_σ/∂F_κ|_P` — spin-FREE (the uniform field couples to
    /// both spin Focks through the same operator).
    pub field_operators: &'a [Matrix],
    /// `dP^α/dF_κ` (AO).
    pub dp_alpha: &'a [Matrix],
    /// `dP^β/dF_κ` (AO).
    pub dp_beta: &'a [Matrix],
    /// `U^{F_κ,α}` occ×virt amplitudes.
    pub u_alpha: &'a [Matrix],
    /// `U^{F_κ,β}` occ×virt amplitudes.
    pub u_beta: &'a [Matrix],
}

/// The three first-order FIELD legs PER SPIN on the two UCPHF propagators —
/// the open-shell sibling of
/// [`crate::response::second_order::field_first_order_legs_from_parts`].
///
/// Returns `[alpha_legs, beta_legs]`, each of length 3. The only per-spin
/// object that is not a straight copy is the full first-order Fock
/// `𝔉^{a,σ} = C_σᴴ(h^{F_a} + K_σ[dP^{a,α}, dP^{a,β}])C_σ`, whose kernel is the
/// COUPLED analytic UCPHF kernel
/// ([`crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply`]) — the field
/// leg of one spin genuinely depends on the other spin's density response.
///
/// # Errors
/// A short input slice, a missing converged spin density, a metric response on
/// the uniform field (theory §3.3 would no longer hold), or a kernel failure.
pub(crate) fn field_first_order_legs_unrestricted(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    system: &UcphfSystem,
    parts: &UnrestrictedFieldParts<'_>,
) -> Result<[Vec<FirstOrderLeg>; 2]> {
    for (name, len) in [
        ("field coupling operators", parts.field_operators.len()),
        ("dP^α/dF columns", parts.dp_alpha.len()),
        ("dP^β/dF columns", parts.dp_beta.len()),
        ("first-order α amplitudes", parts.u_alpha.len()),
        ("first-order β amplitudes", parts.u_beta.len()),
    ] {
        if len < 3 {
            return Err(GxtbError::DimensionMismatch {
                context: format!("unrestricted field legs: {name}"),
                expected: "3 Cartesian axes".to_string(),
                actual: format!("{len} entries"),
            });
        }
    }
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!(
            "unrestricted field legs require the {what} on the converged state"
        ))
    };
    let base_alpha = generated
        .electronic_state
        .alpha_density
        .clone()
        .ok_or_else(|| missing("α density"))?;
    let base_beta = generated
        .electronic_state
        .beta_density
        .clone()
        .ok_or_else(|| missing("β density"))?;

    let mut alpha_legs = Vec::with_capacity(3);
    let mut beta_legs = Vec::with_capacity(3);
    for axis in 0..3 {
        let id = PerturbationId::ElectricField { axis };
        // theory §3.3: 𝔰^a = 0 for the uniform field. A typed refusal, not an
        // `assert!`: this is a production path.
        if ElectricField::new(axis).has_overlap_response() {
            return Err(GxtbError::InvalidInput(format!(
                "unrestricted field legs: the uniform electric field along axis {axis} grew a \
                 metric response S^(a); 𝔰^a = 0 is no longer a proven zero (theory §3.3)"
            )));
        }
        let (kernel_alpha, kernel_beta) = ucphf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            options,
            &base_alpha,
            &base_beta,
            &parts.dp_alpha[axis],
            &parts.dp_beta[axis],
        )?;
        for (propagator, kernel, amplitudes, density, legs) in [
            (
                &system.alpha,
                kernel_alpha,
                &parts.u_alpha[axis],
                &parts.dp_alpha[axis],
                &mut alpha_legs,
            ),
            (
                &system.beta,
                kernel_beta,
                &parts.u_beta[axis],
                &parts.dp_beta[axis],
                &mut beta_legs,
            ),
        ] {
            let norb = propagator.num_orbitals();
            let occupied = propagator.occupied_indices();
            let virtuals = propagator.virtual_indices();
            let mut fock_ao = parts.field_operators[axis].clone();
            fock_ao.add_assign(&kernel)?;
            let fock_mo = propagator.fock_to_mo(&fock_ao)?;

            // U^{a,σ}_{·o}: the closed-form oo block (−½𝔰^a_oo = 0 here) and
            // the solved vo block.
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
                    rotation[(v, i)] = amplitudes[(v, i)];
                }
            }
            legs.push(FirstOrderLeg::new(
                propagator,
                id,
                rotation,
                fock_mo,
                Matrix::zeros(norb, norb),
                density.clone(),
            )?);
        }
    }
    Ok([alpha_legs, beta_legs])
}

// ---------------------------------------------------------------------------
// The Hellmann–Feynman form
// ---------------------------------------------------------------------------

/// The completed second-order objects of one pair `(a, b)` the HF form
/// consumes (built by [`second_order_pair_objects`]).
#[derive(Clone, Debug)]
pub struct SecondOrderPairObjects {
    /// `U^{(ab)}` with its occupied columns filled (`oo` closed form, `vo`
    /// solved), square MO layout.
    pub rotation: Matrix,
    /// The FULL `P^{(ab)}` (AO).
    pub density: Matrix,
    /// The FULL second-order AO Fock `F^{(ab)}` (module docs).
    pub fock_ao: Matrix,
    /// `S^{(ab)}` (AO); `None` iff the pair moves no metric.
    pub overlap_ao: Option<Matrix>,
    /// `ε^{(ab)}_o` embedded in the square MO layout (oo block only).
    pub multiplier_mo: Matrix,
    /// The convergence of the pair solve.
    pub status: SolveStatus,
}

/// `ε^{(ab)}_o` in the Hermitian form of the module docs (embedded in the
/// square MO layout, oo block only). `rotation_ab` is `U^{(ab)}_{·o}`,
/// `fock_ab_mo` the FULL `𝔉^{(ab)}`.
pub fn second_order_multiplier(
    propagator: &OccVirtResponsePropagator,
    leg_a: &FirstOrderLeg,
    leg_b: &FirstOrderLeg,
    rotation_ab: &Matrix,
    fock_ab_mo: &Matrix,
) -> Result<Matrix> {
    let eps = &propagator.orbital_energies;
    let occupied = propagator.occupied_indices();
    // U^{(ab)ᴴ}ε = (εU^{(ab)})ᴴ: the ε sits on the ROW index of U (the
    // element is U_ji ε_j), i.e. the transpose of `scale_rows`, NOT of
    // `scale_columns` (which would give εU^{(ab)ᴴ}).
    let eps_rotation_ab = scale_rows(rotation_ab, eps);
    let mut e = eps_rotation_ab.transpose();
    e.add_assign(&eps_rotation_ab)?;
    e.add_assign(&leg_a.rotation.transpose().mul(&leg_b.fock_mo)?)?;
    e.add_assign(&leg_b.fock_mo.mul(&leg_a.rotation)?)?;
    e.add_assign(&leg_b.rotation.transpose().mul(&leg_a.fock_mo)?)?;
    e.add_assign(&leg_a.fock_mo.mul(&leg_b.rotation)?)?;
    e.add_assign(fock_ab_mo)?;
    e.add_assign(
        &leg_a
            .rotation
            .transpose()
            .mul(&scale_rows(&leg_b.rotation, eps))?,
    )?;
    e.add_assign(
        &leg_b
            .rotation
            .transpose()
            .mul(&scale_rows(&leg_a.rotation, eps))?,
    )?;
    Ok(restrict_oo(&e, &occupied))
}

/// `ε^{(ab)}_o` read from the oo ROWS of `G^{(ab)} = 0` (module docs, the
/// second form). Exposed for the gate; the production path uses
/// [`second_order_multiplier`].
pub fn second_order_multiplier_from_rows(
    propagator: &OccVirtResponsePropagator,
    leg_a: &FirstOrderLeg,
    leg_b: &FirstOrderLeg,
    rotation_ab: &Matrix,
    fock_ab_mo: &Matrix,
    overlap_ab_mo: &Matrix,
) -> Result<Matrix> {
    let eps = &propagator.orbital_energies;
    let occupied = propagator.occupied_indices();
    let mut e = fock_ab_mo.clone();
    e.add_assign(&leg_a.fock_mo.mul(&leg_b.rotation)?)?;
    e.add_assign(&leg_b.fock_mo.mul(&leg_a.rotation)?)?;
    e.add_assign(&scale_rows(rotation_ab, eps))?;
    e.add_scaled_assign(&scale_columns(rotation_ab, eps), -1.0)?;
    e.add_scaled_assign(&scale_columns(overlap_ab_mo, eps), -1.0)?;
    e.add_scaled_assign(
        &scale_columns(&leg_a.overlap_mo.mul(&leg_b.rotation)?, eps),
        -1.0,
    )?;
    e.add_scaled_assign(
        &scale_columns(&leg_b.overlap_mo.mul(&leg_a.rotation)?, eps),
        -1.0,
    )?;
    e.add_scaled_assign(&leg_a.overlap_mo.mul(&leg_b.multiplier_mo)?, -1.0)?;
    e.add_scaled_assign(&leg_b.overlap_mo.mul(&leg_a.multiplier_mo)?, -1.0)?;
    e.add_scaled_assign(&leg_a.rotation.mul(&leg_b.multiplier_mo)?, -1.0)?;
    e.add_scaled_assign(&leg_b.rotation.mul(&leg_a.multiplier_mo)?, -1.0)?;
    Ok(restrict_oo(&e, &occupied))
}

/// The FULL `W^{(ab)}` (AO):
/// `C(U^{(ab)} fε + fε U^{(ab)ᴴ} + f ε^{(ab)}_o)Cᴴ + W^{(ab)}_UU`.
pub fn second_order_energy_weighted_density(
    propagator: &OccVirtResponsePropagator,
    leg_a: &FirstOrderLeg,
    leg_b: &FirstOrderLeg,
    rotation_ab: &Matrix,
    multiplier_ab: &Matrix,
) -> Result<Matrix> {
    let mut core = energy_weighted_first_core(propagator, rotation_ab, multiplier_ab)?;
    core.add_assign(&energy_weighted_uu_core(
        propagator,
        &leg_a.rotation,
        &leg_a.multiplier_mo,
        &leg_b.rotation,
        &leg_b.multiplier_mo,
    )?)?;
    to_ao(propagator, &core)
}

/// Complete one pair for the HF form from a second-order response [`SecondOrderResponse`]:
/// the square `U^{(ab)}`, the full `F^{(ab)}` (frozen pieces + `g[P^a,P^b]`
/// + `K[P^{(ab)}]`) and the multiplier `ε^{(ab)}_o`.
///
/// `g[P^a, P^b]` is taken from
/// [`SecondOrderResponse::fock_ab_bilinear_ao`], which the pair solve
/// already built from the same two densities — the only piece of `F^{(ab)}`
/// that does not change across the solve. `K[P^{(ab)}]` is genuinely
/// recomputed: the solve applied the kernel to `P^{(ab)}_known`, this needs
/// it on the full `P^{(ab)}`.
///
/// # Errors
/// Shape mismatches or a kernel failure.
#[allow(clippy::too_many_arguments)]
pub fn second_order_pair_objects(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    system: &ResponseSystem<f64>,
    leg_a: &FirstOrderLeg,
    leg_b: &FirstOrderLeg,
    frozen: &FrozenPair,
    response: &SecondOrderResponse,
) -> Result<SecondOrderPairObjects> {
    let n = propagator.num_orbitals();
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let mut rotation = Matrix::zeros(n, n);
    for (r, &i) in occupied.iter().enumerate() {
        for (c, &j) in occupied.iter().enumerate() {
            rotation[(i, j)] = response.u_oo[(r, c)];
        }
    }
    let solved = response.u_vo.to_ov_matrices(system)?.remove(0);
    for &v in &virtuals {
        for &i in &occupied {
            rotation[(v, i)] = solved[(v, i)];
        }
    }

    // `g[P^a, P^b]` was already built for this pair's right-hand side and is
    // independent of the solve, so it is REUSED rather than recomputed
    // (the response-solver hygiene work). Only `K[P^{(ab)}]` genuinely differs here: the solver applied
    // the kernel to `P^{(ab)}_known`, the assembly needs it on the FULL
    // `P^{(ab)}`. Term order is unchanged, so the sum is bit-identical.
    let mut fock_ao = response.fock_ab_bilinear_ao.clone();
    fock_ao.add_assign(&cpscf_analytic_kernel_apply(
        &generated.electronic_state,
        &mut generated.scc_potential,
        options,
        &response.p_ab,
    )?)?;
    for block in [
        frozen.fock.as_ref(),
        frozen.fock_p_a.as_ref(),
        frozen.fock_p_b.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        fock_ao.add_assign(block)?;
    }
    let fock_mo = propagator.fock_to_mo(&fock_ao)?;
    let multiplier_mo = second_order_multiplier(propagator, leg_a, leg_b, &rotation, &fock_mo)?;
    Ok(SecondOrderPairObjects {
        rotation,
        density: response.p_ab.clone(),
        fock_ao,
        overlap_ao: frozen.overlap.clone(),
        multiplier_mo,
        status: SolveStatus::from_report(&response.report),
    })
}

/// `E^{(abc)}` in the Hellmann–Feynman form of the module docs: the pair
/// `(a, b)` = (`leg_a`, `leg_b`, `pair`), the HF index `c` = `hf` (never
/// solved). `frozen` is the tuple `(a, b, c)` in that slot order (so
/// `frozen.f_ab[0] = F^{(bc)}`, `frozen.f_ab[1] = F^{(ac)}`,
/// `frozen.fp[2] = ⟨P^a, F^{(c)}_P[P^b]⟩`); the pair's own frozen objects
/// enter only through `pair` (the solve and `𝔉^{(ab)}`).
///
/// # Errors
/// Kind mismatches, a frozen object neither supplied nor proven zero, a
/// shape mismatch, or an unconverged leg/pair without
/// [`AssemblyOptions::allow_unconverged`].
pub fn third_derivative_hf(
    propagator: &OccVirtResponsePropagator,
    leg_a: &FirstOrderLeg,
    leg_b: &FirstOrderLeg,
    pair: &SecondOrderPairObjects,
    hf: &FrozenFirstOrder,
    frozen: &ThirdOrderFrozen,
    legs_status: SolveStatus,
    options: &AssemblyOptions,
) -> Result<f64> {
    third_derivative_hf_view(
        propagator,
        leg_a,
        leg_b,
        pair,
        hf.as_view(),
        frozen.as_view(),
        legs_status,
        options,
    )
}

/// [`third_derivative_hf`] on BORROWED frozen objects
/// ([`ThirdOrderFrozenRef`], [`FrozenFirstOrderRef`]).
///
/// This is the implementation; the owned entry point is a one-line delegation
/// through [`ThirdOrderFrozen::as_view`], so there is exactly one copy of the
/// term list and the two forms are bit-identical by construction rather than
/// by agreement.
///
/// Callers that assemble the SAME matrices many times want this form: the
/// analytic Raman tensor rebuilds the tuple `3N × 9` times and the HF index
/// `3N` times, which under the owned signature was `60·N·nao²` doubles of
/// pure memcpy (design §12 (response caching and streaming (iv))).
///
/// # Errors
/// See [`third_derivative_hf`].
pub fn third_derivative_hf_view(
    propagator: &OccVirtResponsePropagator,
    leg_a: &FirstOrderLeg,
    leg_b: &FirstOrderLeg,
    pair: &SecondOrderPairObjects,
    hf: FrozenFirstOrderRef<'_>,
    frozen: ThirdOrderFrozenRef<'_>,
    legs_status: SolveStatus,
    options: &AssemblyOptions,
) -> Result<f64> {
    legs_status
        .and(pair.status)
        .check("2n+1 Hellmann–Feynman assembly", options)?;
    frozen.validate()?;
    if frozen.f_ab_trace.iter().any(Option::is_some) || frozen.w_s_abc.is_some() {
        return Err(GxtbError::InvalidInput(
            "the 2n+1 Hellmann-Feynman form reads the AO matrices F^(jk)_frozen and S^(abc); a \
             tuple carrying the pre-contracted traces belongs to the symmetric form"
                .to_string(),
        ));
    }
    hf.validate()?;
    for (slot, id) in [(0usize, leg_a.id), (1, leg_b.id)] {
        let kind = PerturbationKind::of(id).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "2n+1 HF assembly: leg {slot} ({id}) is outside the observable catalogue"
            ))
        })?;
        if kind != frozen.kinds[slot] {
            return Err(GxtbError::InvalidInput(format!(
                "2n+1 HF assembly: leg {slot} is {kind:?} but the frozen tuple says {:?}",
                frozen.kinds[slot]
            )));
        }
    }
    if hf.kind != frozen.kinds[2] {
        return Err(GxtbError::InvalidInput(format!(
            "2n+1 HF assembly: the HF index is {:?} but the frozen tuple says {:?}",
            hf.kind, frozen.kinds[2]
        )));
    }
    let n = propagator.num_orbitals();
    check_square(&pair.rotation, n, "U^(ab)", ASSEMBLY_2NP1)?;
    check_square(&pair.multiplier_mo, n, "ε^(ab)_o", ASSEMBLY_2NP1)?;

    // L_abc.
    let mut value = frozen.e_abc.unwrap_or(0.0);
    // L_acx x^b = Tr(F^{(ac)} P^b) − Tr(S^{(ac)} W^b)   (slot 1's complement is (ac)).
    if let Some(f_ac) = frozen.f_ab[1] {
        value += trace_ab(f_ac, &leg_b.density, ASSEMBLY_2NP1)?;
    }
    if let Some(s_ac) = frozen.s_ab[1] {
        value -= trace_ab(
            s_ac,
            &first_order_energy_weighted_density(propagator, leg_b)?,
            ASSEMBLY_2NP1,
        )?;
    }
    // L_bcx x^a = Tr(F^{(bc)} P^a) − Tr(S^{(bc)} W^a)   (slot 0's complement is (bc)).
    if let Some(f_bc) = frozen.f_ab[0] {
        value += trace_ab(f_bc, &leg_a.density, ASSEMBLY_2NP1)?;
    }
    if let Some(s_bc) = frozen.s_ab[0] {
        value -= trace_ab(
            s_bc,
            &first_order_energy_weighted_density(propagator, leg_a)?,
            ASSEMBLY_2NP1,
        )?;
    }
    // L_cxx x^a x^b, kernel-geometry scalar ⟨P^a, F^{(c)}_P[P^b]⟩.
    if let Some(fp) = frozen.fp[2] {
        value += fp;
    }
    // L_cx x^{(ab)} with the FULL P^{(ab)} and W^{(ab)}.
    let fock_c = hf.fock.ok_or_else(|| {
        GxtbError::InvalidInput(
            "2n+1 Hellmann-Feynman assembly: F^(c)_frozen is absent after \
             FrozenFirstOrder::validate accepted the index"
                .to_string(),
        )
    })?;
    value += trace_ab(fock_c, &pair.density, ASSEMBLY_2NP1)?;
    if let Some(s_c) = hf.overlap {
        let w_ab = second_order_energy_weighted_density(
            propagator,
            leg_a,
            leg_b,
            &pair.rotation,
            &pair.multiplier_mo,
        )?;
        value -= trace_ab(s_c, &w_ab, ASSEMBLY_2NP1)?;
    }
    Ok(value)
}

// ---------------------------------------------------------------------------
// Field legs (the second-order response loop, exposed)
// ---------------------------------------------------------------------------

/// Rebuild the three first-order FIELD legs of a finished
/// [`FieldSecondOrder`] on `propagator`.
///
/// The loop itself lives in
/// [`crate::response::second_order::field_first_order_legs_from_parts`] —
/// the same code second-order response builds its own legs with, so a convention fix cannot
/// land on one copy only (the response-solver hygiene work). This function is the adapter that unpacks
/// the finished object.
///
/// # Errors
/// A missing restricted amplitude set (open shell), or a kernel failure.
pub fn field_first_order_legs(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    propagator: &OccVirtResponsePropagator,
    finished: &FieldSecondOrder,
) -> Result<Vec<FirstOrderLeg>> {
    let amplitudes = finished.first_order.u_restricted.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "field legs: the restricted first-order amplitudes are missing (open shell?)"
                .to_string(),
        )
    })?;
    field_first_order_legs_from_parts(
        generated,
        options,
        propagator,
        &finished.field_operators,
        &finished.first_order.dp_dfield,
        amplitudes,
    )
}

/// The `3N` first-order NUCLEAR legs `U^R` of a converged closed-shell state
/// — the analytic Hessian's own CPHF geometry step through the unified response solver,
/// with the leg objects (`𝔉^R`, `𝔰^R`, `U^R_oo = −½𝔰^R_oo`, `ε^R_o`)
/// completed on top. Every solve's convergence is folded into the returned
/// [`SolveStatus`] (design §2.2).
///
/// Consumers: the analytic cubic force constants
/// (`response::cubic_force`, three legs per triple) and the Raman
/// interchange gate. The production Raman route never builds these — leaving
/// `U^R` unsolved is the content of its Hellmann–Feynman index choice.
///
/// # Errors
/// A state without the derivative buffers / the converged density; a
/// refused solver configuration; a solver error.
pub fn nuclear_first_order_legs(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    propagator: &OccVirtResponsePropagator,
    system: &ResponseSystem<f64>,
    config: &ResponseSolverConfig,
) -> Result<(Vec<FirstOrderLeg>, SolveStatus)> {
    use crate::hessian::cpscf::cphf_geometry_rhs;
    use crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_for;
    use crate::response::solver::{self, Amplitude, Density};
    let ndof = 3 * molecule.len();
    let missing =
        |what: &str| GxtbError::InvalidInput(format!("the nuclear first-order legs need {what}"));
    let density = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| missing("the converged density"))?;
    let coordinates: Vec<usize> = (0..ndof).collect();
    let fock_geometry = analytic_fock_geometry_derivatives_for(
        calculator,
        molecule,
        options,
        generated,
        &density,
        &coordinates,
    )?;
    let state = &generated.electronic_state;
    // design §12 (response caching and streaming (iv)): BORROWED from the state (it was cloned: a second
    // `3N · nao²` copy of the largest object on this path).
    let overlap_derivatives: &[Matrix] = state
        .overlap_derivatives
        .as_deref()
        .ok_or_else(|| missing("the overlap derivatives (derivative buffers)"))?;
    if overlap_derivatives.len() != ndof || fock_geometry.len() != ndof {
        return Err(missing("a full 3N set of F_R and dS/dR columns"));
    }
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let norb = propagator.num_orbitals();
    // The analytic kernel, prepared ONCE (the AES cache and the exchange
    // sector's state-constant terms): every application is the matrix
    // `cpscf_analytic_kernel_apply` returns, bit for bit, read through shared
    // references so the coordinates can run at once.
    let prepared = PreparedCpscfKernel::new(state, &mut generated.scc_potential, options)?;
    // One coordinate's leg — the body of the former serial loop, which read
    // nothing another coordinate writes.
    let leg = |coordinate: usize| -> Result<(FirstOrderLeg, solver::ResponseSolution<f64>)> {
        let mut kernel = |dp: &Matrix| prepared.apply(dp);
        let rhs = cphf_geometry_rhs(
            propagator,
            &mut kernel,
            &fock_geometry[coordinate],
            &overlap_derivatives[coordinate],
        )?
        .scaled(-1.0);
        let solution = {
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                Ok(Density::restricted(kernel(dp.single()?)?))
            };
            solver::solve(
                system,
                &mut solver_kernel,
                &Amplitude::from_ov_matrices(system, &[&rhs])?,
                &format!("U^R(coordinate {coordinate})"),
                config,
            )?
        };
        let u = solution.amplitudes.to_ov_matrices(system)?.remove(0);
        // P^R = dP(U^R) + P^S_R, the same reconstruction the analytic
        // Hessian's density response uses.
        let mut density_r = propagator.amplitudes_to_ao_density(&u)?;
        density_r
            .add_assign(&propagator.metric_density_response(&overlap_derivatives[coordinate])?)?;
        let mut fock_ao = fock_geometry[coordinate].clone();
        fock_ao.add_assign(&kernel(&density_r)?)?;
        let fock_mo = propagator.fock_to_mo(&fock_ao)?;
        let overlap_mo = propagator.fock_to_mo(&overlap_derivatives[coordinate])?;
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
        let leg = FirstOrderLeg::new(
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
        )?;
        Ok((leg, solution))
    };
    // The `3N` legs are independent solves over read-only inputs: they run in
    // parallel, a bounded number at a time, and are folded strictly in
    // coordinate order, so the report, the leg list and the first error are
    // those of the serial loop and every leg is computed by the same code on
    // the same inputs (the analytic Hessian's CPHF columns, design §12 PERF).
    let mut report = ResponseReport::new();
    let mut legs = Vec::with_capacity(ndof);
    let coordinates: Vec<usize> = (0..ndof).collect();
    let concurrency = crate::hessian::relaxed_total::response_column_concurrency(
        propagator.num_orbitals(),
        LEG_WORK_MATRICES,
    );
    for chunk in coordinates.chunks(concurrency) {
        use rayon::prelude::*;
        let solved: Vec<Result<(FirstOrderLeg, solver::ResponseSolution<f64>)>> = chunk
            .par_iter()
            .map(|&coordinate| leg(coordinate))
            .collect();
        for solved in solved {
            let (leg, solution) = solved?;
            report.absorb(&solution);
            legs.push(leg);
        }
    }
    Ok((legs, SolveStatus::from_report(&report)))
}

/// An upper estimate of the dense `nao × nao` matrices one first-order
/// nuclear leg holds while it is solved and completed (the Hessian's CPHF
/// column set plus the leg's own `𝔉^R`, `𝔰^R`, `U^R` and `P^R`), for
/// [`crate::hessian::relaxed_total::response_column_concurrency`].
const LEG_WORK_MATRICES: usize = 20;

/// The per-spin sibling of [`LEG_WORK_MATRICES`]: every object twice.
const LEG_WORK_MATRICES_UNRESTRICTED: usize = 40;

/// The restricted propagator and response system of a converged state (the
/// Second-order response construction, shared by the assemblies).
///
/// # Errors
/// A state without a Fock, overlap or electron count.
pub fn restricted_system(
    generated: &GeneratedScfState,
) -> Result<(OccVirtResponsePropagator, ResponseSystem<f64>)> {
    let state = &generated.electronic_state;
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!(
            "the 2n+1 assembly requires the {what} on the converged state"
        ))
    };
    crate::hessian::cpscf::refuse_smeared_reference(state, "the 2n+1 / 2n+2 assembly")?;
    let fock = state.fock.as_ref().ok_or_else(|| missing("Fock"))?;
    let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let electrons = state
        .electron_count
        .ok_or_else(|| missing("electron count"))?;
    let propagator =
        OccVirtResponsePropagator::from_converged_restricted(fock, overlap, electrons)?;
    let system = ResponseSystem::molecular_restricted(&propagator)?;
    Ok((propagator, system))
}

/// The two per-spin propagators of a converged UNRESTRICTED state (`f = 1`
/// occupations), the open-shell sibling of [`restricted_system`].
///
/// # Errors
/// A state without the per-spin Focks, the overlap or the per-spin electron
/// counts (i.e. a restricted state).
pub(crate) fn unrestricted_system(generated: &GeneratedScfState) -> Result<UcphfSystem> {
    let state = &generated.electronic_state;
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!(
            "the unrestricted 2n+1 assembly requires the {what} on the converged state"
        ))
    };
    crate::hessian::cpscf::refuse_smeared_reference(state, "the unrestricted 2n+1 assembly")?;
    let alpha_fock = state.alpha_fock.as_ref().ok_or_else(|| missing("α Fock"))?;
    let beta_fock = state.beta_fock.as_ref().ok_or_else(|| missing("β Fock"))?;
    let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let alpha_electrons = state
        .alpha_electron_count
        .ok_or_else(|| missing("α electron count"))?;
    let beta_electrons = state
        .beta_electron_count
        .ok_or_else(|| missing("β electron count"))?;
    UcphfSystem::from_converged(
        alpha_fock,
        beta_fock,
        overlap,
        alpha_electrons,
        beta_electrons,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::second_order::{
        frozen_pair_objects, second_order_field_responses_from_state,
    };
    use crate::response::solver_config::ResponseSolverConfig;
    use crate::response::third_derivative::restricted_g_bilinear;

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

    /// Distorted water (bohr): no symmetry, every β component nonzero.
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

    /// Hydrogen sulfide (bohr), bent: a heavier atom pair with d-type
    /// shells on sulfur.
    fn hydrogen_sulfide() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 16,
                    position: [0.02, 0.0, -0.19],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.83, 1.62],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.05, -1.80, 1.66],
                },
            ],
            0,
        )
        .expect("H2S")
    }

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

    fn random_matrix(n: usize, seed: u64, scale: f64) -> Matrix {
        let mut state = seed.max(1);
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as f64 / u64::MAX as f64) - 0.5
        };
        let mut m = Matrix::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                m[(r, c)] = scale * next();
            }
        }
        m
    }

    /// Everything the three β routes need on one converged state.
    struct FieldSetup {
        generated: GeneratedScfState,
        options: GeneratedScfOptions,
        propagator: OccVirtResponsePropagator,
        system: ResponseSystem<f64>,
        finished: FieldSecondOrder,
        legs: Vec<FirstOrderLeg>,
    }

    fn field_setup(molecule: &Molecule, config: &ResponseSolverConfig) -> FieldSetup {
        let options = tight_options();
        let mut generated = calculator()
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        let finished = second_order_field_responses_from_state(&mut generated, &options, config)
            .expect("second-order field response");
        let (propagator, system) = restricted_system(&generated).expect("system");
        let legs =
            field_first_order_legs(&mut generated, &options, &propagator, &finished).expect("legs");
        FieldSetup {
            generated,
            options,
            propagator,
            system,
            finished,
            legs,
        }
    }

    fn g_kernel<'a>(
        generated: &'a GeneratedScfState,
        options: &'a GeneratedScfOptions,
    ) -> impl FnMut(&Matrix, &Matrix) -> Result<Matrix> + 'a {
        move |x: &Matrix, y: &Matrix| {
            restricted_g_bilinear(
                &generated.electronic_state,
                &generated.scc_potential,
                options,
                x,
                y,
            )
        }
    }

    /// The symmetric 2n+1 β tensor from three legs.
    fn beta_symmetric(setup: &FieldSetup, legs: &[FirstOrderLeg]) -> [[[f64; 3]; 3]; 3] {
        let frozen = ThirdOrderFrozen::field_triple().expect("field triple");
        let mut g = g_kernel(&setup.generated, &setup.options);
        let mut beta = [[[0.0; 3]; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let e3 = third_derivative(
                        &setup.propagator,
                        [&legs[a], &legs[b], &legs[c]],
                        &frozen,
                        &mut g,
                        SolveStatus::clean(),
                        &AssemblyOptions::default(),
                    )
                    .expect("symmetric E^(3)");
                    beta[a][b][c] = -e3;
                }
            }
        }
        beta
    }

    /// The pair objects of every `(α ≤ β)` field pair.
    fn pair_objects(setup: &mut FieldSetup) -> Vec<((usize, usize), SecondOrderPairObjects)> {
        let mut out = Vec::with_capacity(6);
        for pair in &setup.finished.pairs {
            let (alpha, beta) = pair.axes;
            let frozen = frozen_pair_objects(
                None,
                setup.legs[alpha].id,
                setup.legs[beta].id,
                &setup.legs[alpha].density,
                &setup.legs[beta].density,
            )
            .expect("field pair frozen objects");
            let objects = second_order_pair_objects(
                &mut setup.generated,
                &setup.options,
                &setup.propagator,
                &setup.system,
                &setup.legs[alpha],
                &setup.legs[beta],
                &frozen,
                &pair.response,
            )
            .expect("pair objects");
            out.push(((alpha, beta), objects));
        }
        out
    }

    fn find_pair(
        pairs: &[((usize, usize), SecondOrderPairObjects)],
        a: usize,
        b: usize,
    ) -> &SecondOrderPairObjects {
        let key = if a <= b { (a, b) } else { (b, a) };
        &pairs
            .iter()
            .find(|(axes, _)| *axes == key)
            .expect("pair present")
            .1
    }

    /// β in the HF form: `β_{abc} = −E^{(abc)}` with `c` the HF index and
    /// `(a, b)` the solved pair.
    fn beta_hf(
        setup: &FieldSetup,
        pairs: &[((usize, usize), SecondOrderPairObjects)],
    ) -> [[[f64; 3]; 3]; 3] {
        let frozen = ThirdOrderFrozen::field_triple().expect("field triple");
        let mut beta = [[[0.0; 3]; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let hf = FrozenFirstOrder {
                        kind: PerturbationKind::ElectricField,
                        fock: Some(setup.finished.field_operators[c].clone()),
                        overlap: None,
                        provenance: Provenance::Analytic,
                    };
                    let e3 = third_derivative_hf(
                        &setup.propagator,
                        &setup.legs[a],
                        &setup.legs[b],
                        find_pair(pairs, a, b),
                        &hf,
                        &frozen,
                        SolveStatus::clean(),
                        &AssemblyOptions::default(),
                    )
                    .expect("HF E^(3)");
                    beta[a][b][c] = -e3;
                }
            }
        }
        beta
    }

    fn tensor_max(t: &[[[f64; 3]; 3]; 3]) -> f64 {
        let mut worst = 0.0_f64;
        for plane in t {
            for row in plane {
                for v in row {
                    worst = worst.max(v.abs());
                }
            }
        }
        worst
    }

    fn tensor_diff(a: &[[[f64; 3]; 3]; 3], b: &[[[f64; 3]; 3]; 3]) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    worst = worst.max((a[i][j][k] - b[i][j][k]).abs());
                }
            }
        }
        worst
    }

    // -- gate (a): β three ways ------------------------------------------------

    /// design §15(c) interchange identity AND the theory §4 term-list pin: the
    /// Second-order response non-stationary `−Tr(P^{(FF)}h^F)`, the symmetric 2n+1 form on
    /// three `U^F`, and the HF form with `U^{(FF)}` agree pairwise to 1e-9
    /// relative on water, distorted water and H2S.
    #[test]
    fn beta_three_ways_agree() {
        for (label, molecule) in [
            ("water", water()),
            ("distorted water", distorted_water()),
            ("H2S", hydrogen_sulfide()),
        ] {
            let mut setup = field_setup(&molecule, &ResponseSolverConfig::default());
            assert!(setup.finished.converged, "{label}: solves");
            let c4 = setup
                .finished
                .hyperpolarizability()
                .expect("second-order response β");
            let symmetric = beta_symmetric(&setup, &setup.legs);
            let pairs = pair_objects(&mut setup);
            let hf = beta_hf(&setup, &pairs);

            let scale = tensor_max(&c4);
            assert!(scale > 1.0e-2, "{label}: |β|max = {scale:.3e} (vacuous)");
            let d_c4_sym = tensor_diff(&c4, &symmetric) / scale;
            let d_c4_hf = tensor_diff(&c4, &hf) / scale;
            let d_sym_hf = tensor_diff(&symmetric, &hf) / scale;
            eprintln!(
                "the 2n+1 assembly gate(a) {label}: |β|max = {scale:.6e}\n  \
                 Second-order response vs symmetric 2n+1: {d_c4_sym:.3e}\n  \
                 Second-order response vs HF-index (U^(FF)): {d_c4_hf:.3e}\n  \
                 symmetric vs HF-index:   {d_sym_hf:.3e}"
            );
            for (g, a, b) in [(2usize, 2usize, 2usize), (2, 0, 0), (2, 1, 1), (0, 1, 2)] {
                eprintln!(
                    "  β[{g}][{a}][{b}]: Second-order response {:+.9e}  sym {:+.9e}  HF {:+.9e}",
                    c4[g][a][b], symmetric[g][a][b], hf[g][a][b]
                );
            }
            assert!(
                d_c4_sym <= 1.0e-9,
                "{label}: Second-order response vs symmetric {d_c4_sym:.3e}"
            );
            assert!(
                d_c4_hf <= 1.0e-9,
                "{label}: Second-order response vs HF {d_c4_hf:.3e}"
            );
            assert!(
                d_sym_hf <= 1.0e-9,
                "{label}: symmetric vs HF {d_sym_hf:.3e}"
            );
        }
    }

    /// [`second_order_pair_objects`] REUSES the `g[P^a, P^b]` block the pair
    /// solve already built instead of calling `restricted_g_bilinear` on the
    /// same two densities a second time (the response-solver hygiene work, the 2n+1 assembly follow-up). The reuse is
    /// only legitimate if the carried block is the fresh one BIT FOR BIT —
    /// this is what pins "the numbers are unchanged" for the deduplication,
    /// which the ≤1e-9 β gates above could not see.
    #[test]
    fn the_carried_g_bilinear_is_bit_identical_to_a_fresh_build() {
        let setup = field_setup(&water(), &ResponseSolverConfig::default());
        for pair in &setup.finished.pairs {
            let (alpha, beta) = pair.axes;
            let fresh = restricted_g_bilinear(
                &setup.generated.electronic_state,
                &setup.generated.scc_potential,
                &setup.options,
                &setup.legs[alpha].density,
                &setup.legs[beta].density,
            )
            .expect("g[P^a, P^b]");
            let carried = &pair.response.fock_ab_bilinear_ao;
            assert_eq!(
                (fresh.nrows(), fresh.ncols()),
                (carried.nrows(), carried.ncols()),
                "pair ({alpha}, {beta}) shape"
            );
            for r in 0..fresh.nrows() {
                for c in 0..fresh.ncols() {
                    assert_eq!(
                        fresh[(r, c)].to_bits(),
                        carried[(r, c)].to_bits(),
                        "pair ({alpha}, {beta}) element ({r}, {c}): {:e} vs {:e}",
                        fresh[(r, c)],
                        carried[(r, c)]
                    );
                }
            }
        }
    }

    // -- gate (b): U_vv := 0 invariance ---------------------------------------

    /// theory §4: only the occupied columns of every rotation enter. Filling
    /// random `vv` AND `ov` blocks into the legs leaves the symmetric
    /// assembly unchanged to 1e-12.
    #[test]
    fn the_symmetric_assembly_ignores_the_virtual_columns() {
        let setup = field_setup(&distorted_water(), &ResponseSolverConfig::default());
        let reference = beta_symmetric(&setup, &setup.legs);
        let n = setup.propagator.num_orbitals();
        let occupied = setup.propagator.occupied_indices();
        let virtuals = setup.propagator.virtual_indices();
        let mut gauged = setup.legs.clone();
        for (axis, leg) in gauged.iter_mut().enumerate() {
            let noise = random_matrix(n, 0x600d + axis as u64, 0.5);
            for &p in &virtuals {
                for &q in &virtuals {
                    leg.rotation[(p, q)] = noise[(p, q)];
                }
                for &i in &occupied {
                    leg.rotation[(i, p)] = noise[(i, p)];
                }
            }
        }
        let gauged_beta = beta_symmetric(&setup, &gauged);
        let scale = tensor_max(&reference);
        let worst = tensor_diff(&reference, &gauged_beta) / scale;
        eprintln!(
            "the 2n+1 assembly gate(b) U_vv/U_ov gauge invariance: {worst:.3e} (|β|max = {scale:.3e})"
        );
        assert!(scale > 1.0e-2, "vacuous");
        assert!(worst <= 1.0e-12, "gauge dependence {worst:.3e}");
    }

    // -- gate (c): permutation symmetry ---------------------------------------

    /// The symmetric assembly is written non-symmetrically (slot 0 is the
    /// `g` contraction slot, every `Σ` is per slot); full permutation
    /// symmetry of `E^{(abc)}` is asserted, never imposed.
    #[test]
    fn the_symmetric_assembly_is_permutation_symmetric() {
        let setup = field_setup(&distorted_water(), &ResponseSolverConfig::default());
        let beta = beta_symmetric(&setup, &setup.legs);
        let scale = tensor_max(&beta);
        let mut worst = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for other in [
                        beta[a][c][b],
                        beta[b][a][c],
                        beta[b][c][a],
                        beta[c][a][b],
                        beta[c][b][a],
                    ] {
                        worst = worst.max((beta[a][b][c] - other).abs());
                    }
                }
            }
        }
        eprintln!(
            "the 2n+1 assembly gate(c) permutation asymmetry: {:.3e} (|β|max = {scale:.3e})",
            worst / scale
        );
        assert!(scale > 1.0e-2, "vacuous");
        assert!(worst / scale <= 1.0e-9, "asymmetry {:.3e}", worst / scale);
    }

    // -- the multiplier and W gates ------------------------------------------

    /// `½[PFP]` differentiated once and twice (AO, closed shell) — the
    /// gauge-invariant closed form the built `W^a`, `W^{(ab)}` must equal.
    fn half_pfp_first(p: &Matrix, f: &Matrix, p_a: &Matrix, f_a: &Matrix) -> Matrix {
        let mut w = p_a.mul(f).expect("PF").mul(p).expect("PFP");
        w.add_assign(&p.mul(f_a).expect("PF").mul(p).expect("PFP"))
            .expect("acc");
        w.add_assign(&p.mul(f).expect("PF").mul(p_a).expect("PFP"))
            .expect("acc");
        w.scaled(0.5)
    }

    #[allow(clippy::too_many_arguments)]
    fn half_pfp_second(
        p: &Matrix,
        f: &Matrix,
        p_a: &Matrix,
        f_a: &Matrix,
        p_b: &Matrix,
        f_b: &Matrix,
        p_ab: &Matrix,
        f_ab: &Matrix,
    ) -> Matrix {
        let m = |x: &Matrix, y: &Matrix, z: &Matrix| x.mul(y).expect("m").mul(z).expect("m");
        let mut w = m(p_ab, f, p);
        for term in [
            m(p, f_ab, p),
            m(p, f, p_ab),
            m(p_a, f_b, p),
            m(p_b, f_a, p),
            m(p_a, f, p_b),
            m(p_b, f, p_a),
            m(p, f_a, p_b),
            m(p, f_b, p_a),
        ] {
            w.add_assign(&term).expect("acc");
        }
        w.scaled(0.5)
    }

    /// `W^a = ½[PFP]^a` and `W^{(ab)} = ½[PFP]^{(ab)}` (both ≤ 1e-12 relative)
    /// with `ε^{(ab)}_o` in the Hermitian form; the oo-row form agrees to
    /// the CG-tolerance bound; `ε^{(ab)}_o` is Hermitian (asserted).
    #[test]
    fn second_order_multiplier_and_energy_weighted_density_match_half_pfp() {
        let mut setup = field_setup(&distorted_water(), &ResponseSolverConfig::default());
        let pairs = pair_objects(&mut setup);
        // The reference density is the one the response formalism is built
        // on, `P = C f Cᵀ` from the propagator that diagonalises the final
        // Fock (the last SCF iterate differs from it at the SCF density
        // tolerance, ~1e-10, which would mask a 1e-12 gate).
        let f = setup.generated.electronic_state.fock.clone().expect("Fock");
        let p = {
            let n = setup.propagator.num_orbitals();
            let mut core = Matrix::zeros(n, n);
            for (i, occupation) in setup.propagator.occupations.iter().enumerate() {
                core[(i, i)] = *occupation;
            }
            to_ao(&setup.propagator, &core).expect("C f Cᵀ")
        };

        // AO first-order Focks 𝐅^a = h^{F_a} + K[P^a] (recomputed here, not
        // read from the legs, so the check is independent of the MO objects).
        let mut fock_ao = Vec::with_capacity(3);
        for axis in 0..3 {
            let mut fa = setup.finished.field_operators[axis].clone();
            fa.add_assign(
                &cpscf_analytic_kernel_apply(
                    &setup.generated.electronic_state,
                    &mut setup.generated.scc_potential,
                    &setup.options,
                    &setup.legs[axis].density,
                )
                .expect("kernel"),
            )
            .expect("acc");
            fock_ao.push(fa);
        }

        // First order.
        let mut worst_first = 0.0_f64;
        for axis in 0..3 {
            let w_a = first_order_energy_weighted_density(&setup.propagator, &setup.legs[axis])
                .expect("W^a");
            let reference = half_pfp_first(&p, &f, &setup.legs[axis].density, &fock_ao[axis]);
            let scale = reference.max_abs();
            assert!(scale > 1.0e-3, "W^a vacuous");
            worst_first = worst_first.max(max_abs_difference(&w_a, &reference) / scale);
        }
        eprintln!("the 2n+1 assembly W^a vs ½[PFP]^a: {worst_first:.3e}");
        assert!(worst_first <= 1.0e-12, "W^a mismatch {worst_first:.3e}");

        // Second order.
        let mut worst_second = 0.0_f64;
        let mut worst_rows = 0.0_f64;
        let mut worst_hermitian = 0.0_f64;
        let n = setup.propagator.num_orbitals();
        for ((a, b), pair) in &pairs {
            let w_ab = second_order_energy_weighted_density(
                &setup.propagator,
                &setup.legs[*a],
                &setup.legs[*b],
                &pair.rotation,
                &pair.multiplier_mo,
            )
            .expect("W^(ab)");
            let reference = half_pfp_second(
                &p,
                &f,
                &setup.legs[*a].density,
                &fock_ao[*a],
                &setup.legs[*b].density,
                &fock_ao[*b],
                &pair.density,
                &pair.fock_ao,
            );
            let scale = reference.max_abs();
            assert!(scale > 1.0e-3, "W^(ab) vacuous");
            worst_second = worst_second.max(max_abs_difference(&w_ab, &reference) / scale);

            let fock_ab_mo = setup.propagator.fock_to_mo(&pair.fock_ao).expect("MO");
            let rows = second_order_multiplier_from_rows(
                &setup.propagator,
                &setup.legs[*a],
                &setup.legs[*b],
                &pair.rotation,
                &fock_ab_mo,
                &Matrix::zeros(n, n),
            )
            .expect("row form");
            let e_scale = pair.multiplier_mo.max_abs();
            assert!(e_scale > 1.0e-3, "ε^(ab) vacuous");
            worst_rows = worst_rows.max(max_abs_difference(&rows, &pair.multiplier_mo) / e_scale);
            worst_hermitian = worst_hermitian.max(
                max_abs_difference(&pair.multiplier_mo, &pair.multiplier_mo.transpose()) / e_scale,
            );
        }
        eprintln!(
            "the 2n+1 assembly W^(ab) vs ½[PFP]^(ab): {worst_second:.3e}; ε^(ab) Hermitian vs oo-row form: \
             {worst_rows:.3e}; ε^(ab) Hermiticity: {worst_hermitian:.3e}"
        );
        assert!(
            worst_second <= 1.0e-12,
            "W^(ab) mismatch {worst_second:.3e}"
        );
        // The row form uses the vo equations, i.e. the CG residual (1e-10).
        assert!(worst_rows <= 1.0e-8, "ε^(ab) row form {worst_rows:.3e}");
        assert!(
            worst_hermitian <= 1.0e-12,
            "ε^(ab) not Hermitian {worst_hermitian:.3e}"
        );
    }

    // -- gate (g): convergence policy -----------------------------------------

    /// An unconverged response is refused by both forms unless
    /// `allow_unconverged` is set, in which case the same number is built
    /// (and the caller keeps the warnings).
    #[test]
    fn an_unconverged_response_is_refused_unless_allowed() {
        let mut capped = ResponseSolverConfig::default();
        capped.max_iterations = 1;
        let mut setup = field_setup(&water(), &capped);
        assert!(!setup.finished.converged);
        let status = SolveStatus {
            converged: false,
            max_residual: setup.finished.max_cg_residual,
            iterations: setup.finished.pairs.len(),
        };
        // The refusal reads the PROVENANCE; the two cannot drift apart.
        assert!(matches!(
            status.provenance(),
            Provenance::Unconverged { .. }
        ));
        assert_eq!(SolveStatus::clean().provenance(), Provenance::Analytic);
        let frozen = ThirdOrderFrozen::field_triple().expect("field triple");
        let mut g = g_kernel(&setup.generated, &setup.options);
        let refused = third_derivative(
            &setup.propagator,
            [&setup.legs[0], &setup.legs[1], &setup.legs[2]],
            &frozen,
            &mut g,
            status,
            &AssemblyOptions::default(),
        )
        .expect_err("refused");
        let message = refused.to_string();
        eprintln!("the 2n+1 assembly gate(g) refusal: {message}");
        assert!(message.contains("UNCONVERGED"), "{message}");
        assert!(message.contains("allow_unconverged"), "{message}");
        let allowed = third_derivative(
            &setup.propagator,
            [&setup.legs[0], &setup.legs[1], &setup.legs[2]],
            &frozen,
            &mut g,
            status,
            &AssemblyOptions {
                allow_unconverged: true,
            },
        )
        .expect("allowed");
        assert!(allowed.is_finite());
        drop(g);

        let pairs = pair_objects(&mut setup);
        assert!(pairs.iter().any(|(_, pair)| !pair.status.converged));
        let hf = FrozenFirstOrder {
            kind: PerturbationKind::ElectricField,
            fock: Some(setup.finished.field_operators[0].clone()),
            overlap: None,
            provenance: Provenance::Analytic,
        };
        let (axes, pair) = pairs
            .iter()
            .find(|(_, pair)| !pair.status.converged)
            .expect("an unconverged pair");
        let refused = third_derivative_hf(
            &setup.propagator,
            &setup.legs[axes.0],
            &setup.legs[axes.1],
            pair,
            &hf,
            &frozen,
            SolveStatus::clean(),
            &AssemblyOptions::default(),
        )
        .expect_err("refused through the pair status");
        assert!(refused.to_string().contains("UNCONVERGED"));
        third_derivative_hf(
            &setup.propagator,
            &setup.legs[axes.0],
            &setup.legs[axes.1],
            pair,
            &hf,
            &frozen,
            SolveStatus::clean(),
            &AssemblyOptions {
                allow_unconverged: true,
            },
        )
        .expect("allowed");
    }

    // -- the frozen-object policy ---------------------------------------------

    /// A `None` that the kinds do not prove zero is a typed refusal, never a
    /// silent default; finite-difference provenance is refused too.
    #[test]
    fn unproven_zeros_are_refused() {
        let raman = ThirdOrderFrozen {
            kinds: [
                PerturbationKind::ElectricField,
                PerturbationKind::ElectricField,
                PerturbationKind::NuclearDisplacement,
            ],
            e_abc: None,
            f_ab: [None, None, None],
            s_ab: [None, None, None],
            s_abc: None,
            fp: [None, None, None],
            f_ab_trace: [None, None, None],
            w_s_abc: None,
            provenance: Provenance::Analytic,
        };
        let error = raman.validate().expect_err("F^(RF) is not a proven zero");
        let message = error.to_string();
        eprintln!("the 2n+1 assembly frozen refusal: {message}");
        assert!(message.contains("F^(12)_frozen"), "{message}");

        let mut fd = ThirdOrderFrozen::field_triple().expect("field triple");
        fd.provenance = Provenance::FiniteDifference { step: 1.0e-3 };
        let error = fd.validate().expect_err("FD provenance");
        assert!(error.to_string().contains("finite-difference"));

        let e_missing = ThirdOrderFrozen {
            kinds: [
                PerturbationKind::NuclearDisplacement,
                PerturbationKind::NuclearDisplacement,
                PerturbationKind::ElectricField,
            ],
            e_abc: None,
            f_ab: [
                Some(Matrix::zeros(1, 1)),
                Some(Matrix::zeros(1, 1)),
                Some(Matrix::zeros(1, 1)),
            ],
            s_ab: [None, None, Some(Matrix::zeros(1, 1))],
            s_abc: None,
            fp: [Some(0.0), Some(0.0), None],
            f_ab_trace: [None, None, None],
            w_s_abc: None,
            provenance: Provenance::Analytic,
        };
        let error = e_missing.validate().expect_err("E^(RRF) is not zero");
        assert!(error.to_string().contains("E^(abc)_frozen"));
    }

    // -- the UNRESTRICTED assembly (the 2n+1/2n+2 assembly) -------------------------------

    /// **The 2n+1/2n+2 assembly GATE (iv).** THE RESTRICTED LIMIT OF THE OPEN-SHELL β ASSEMBLY.
    ///
    /// Fed a CLOSED-SHELL converged state split as `P^α = P^β = P/2` with
    /// `F^α = F^β = F` and `n^σ = n/2`, the whole open-shell path —
    /// [`unrestricted_system`], [`field_first_order_legs_unrestricted`],
    /// `third_derivative::unrestricted_g_bilinear` and
    /// [`third_derivative_unrestricted`] — must reproduce the production
    /// closed-shell tensor to `1e-12` relative.
    ///
    /// The RESPONSE is fed in rather than re-solved (`U^{a,σ} = U^a`,
    /// `dP^{a,σ} = dP^a/2`), which is the exact UCPHF solution at that state:
    /// the per-spin propagators carry the same `C, ε` (the same generalized
    /// eigenproblem) with `f = 1` instead of `2`, so `dP^α(U) + dP^β(U)` is
    /// the restricted `dP(U)`, the coupled kernel collapses onto the
    /// restricted one (`W_spin` sees `dP^α − dP^β = 0`) and the two linear
    /// systems are the same system. Feeding it directly makes this a test of
    /// the ALGEBRA at machine precision rather than of two CG paths, which is
    /// what the `1e-12` bar is about.
    #[test]
    fn the_unrestricted_beta_assembly_reduces_to_the_closed_shell_one() {
        for (label, molecule) in [("water", water()), ("H2S", hydrogen_sulfide())] {
            let options = tight_options();
            let mut generated = calculator()
                .generate_scf_state(&molecule, options.clone())
                .expect("SCF");
            let (_, first_order) =
                crate::response::polarizability::static_polarizability_and_response(
                    &mut generated,
                    &options,
                )
                .expect("field response");
            let amplitudes = first_order
                .u_restricted
                .clone()
                .expect("restricted amplitudes");
            let density = generated
                .electronic_state
                .density
                .clone()
                .expect("converged density");
            let half = density.scaled(0.5);
            let fock = generated
                .electronic_state
                .fock
                .clone()
                .expect("converged Fock");
            let overlap = generated.electronic_state.overlap.clone().expect("overlap");
            let electrons = generated
                .electronic_state
                .electron_count
                .expect("electron count");

            // --- the production closed-shell tensor ---------------------------
            let (propagator, _) = restricted_system(&generated).expect("restricted system");
            let field_operators = crate::response::polarizability::field_coupling_operators(
                &mut generated.scc_potential,
                &density,
            )
            .expect("field operators");
            let legs = field_first_order_legs_from_parts(
                &mut generated,
                &options,
                &propagator,
                &field_operators,
                &first_order.dp_dfield,
                &amplitudes,
            )
            .expect("restricted legs");
            let frozen = ThirdOrderFrozen::field_triple().expect("field triple");
            let mut restricted = [[[0.0f64; 3]; 3]; 3];
            for b in 0..3 {
                for c in 0..3 {
                    let g_bc = restricted_g_bilinear(
                        &generated.electronic_state,
                        &generated.scc_potential,
                        &options,
                        &legs[b].density,
                        &legs[c].density,
                    )
                    .expect("g[P^b, P^c]");
                    let mut g = |_: &Matrix, _: &Matrix| Ok(g_bc.clone());
                    for a in 0..3 {
                        restricted[a][b][c] = -third_derivative(
                            &propagator,
                            [&legs[a], &legs[b], &legs[c]],
                            &frozen,
                            &mut g,
                            SolveStatus::clean(),
                            &AssemblyOptions::default(),
                        )
                        .expect("restricted E^(3)");
                    }
                }
            }

            // --- the SAME state through the open-shell path -------------------
            let system =
                UcphfSystem::from_converged(&fock, &fock, &overlap, electrons / 2, electrons / 2)
                    .expect("spin-split UCPHF system");
            let dp_half: Vec<Matrix> = first_order
                .dp_dfield
                .iter()
                .map(|dp| dp.scaled(0.5))
                .collect();
            // The spin-split state has to be visible to the kernel too: the
            // per-spin exchange swap reads `P^α`, `P^β` from the arguments,
            // and the leg builder reads them from the STATE.
            generated.electronic_state.alpha_density = Some(half.clone());
            generated.electronic_state.beta_density = Some(half.clone());
            let spin_legs = field_first_order_legs_unrestricted(
                &mut generated,
                &options,
                &system,
                &UnrestrictedFieldParts {
                    field_operators: &field_operators,
                    dp_alpha: &dp_half,
                    dp_beta: &dp_half,
                    u_alpha: &amplitudes,
                    u_beta: &amplitudes,
                },
            )
            .expect("unrestricted legs");
            let base = crate::response::third_derivative::SpinDensities {
                alpha: &half,
                beta: &half,
            };
            let mut unrestricted = [[[0.0f64; 3]; 3]; 3];
            for b in 0..3 {
                for c in 0..3 {
                    let (g_alpha, g_beta) =
                        crate::response::third_derivative::unrestricted_g_bilinear(
                            &generated.electronic_state,
                            &generated.scc_potential,
                            &options,
                            base,
                            crate::response::third_derivative::SpinDensities {
                                alpha: &spin_legs[0][b].density,
                                beta: &spin_legs[1][b].density,
                            },
                            crate::response::third_derivative::SpinDensities {
                                alpha: &spin_legs[0][c].density,
                                beta: &spin_legs[1][c].density,
                            },
                        )
                        .expect("g_σ[P^b, P^c]");
                    for a in 0..3 {
                        unrestricted[a][b][c] = -third_derivative_unrestricted(
                            [&system.alpha, &system.beta],
                            [
                                [&spin_legs[0][a], &spin_legs[0][b], &spin_legs[0][c]],
                                [&spin_legs[1][a], &spin_legs[1][b], &spin_legs[1][c]],
                            ],
                            &frozen,
                            [&g_alpha, &g_beta],
                            SolveStatus::clean(),
                            &AssemblyOptions::default(),
                        )
                        .expect("unrestricted E^(3)");
                    }
                }
            }

            let scale = tensor_max(&restricted);
            let worst = tensor_diff(&restricted, &unrestricted);
            eprintln!(
                "the 2n+1/2n+2 assembly gate (iv) {label}: |β|max = {scale:.6e}, restricted β_zzz {:+.12e}, \
                 open-shell-path β_zzz {:+.12e}, max|Δ| = {worst:.3e} (rel {:.3e})",
                restricted[2][2][2],
                unrestricted[2][2][2],
                worst / scale
            );
            assert!(scale > 1.0e-2, "{label}: |β|max = {scale:.3e} (vacuous)");
            assert!(
                worst / scale <= 1.0e-12,
                "{label}: the open-shell β path fed P^α = P^β = P/2 does not reproduce the \
                 closed-shell tensor: {:.3e} relative",
                worst / scale
            );
        }
    }

    /// A SCALAR frozen object is a typed refusal in the unrestricted assembly
    /// — it would be DOUBLED by the per-spin sum. Written as a negative
    /// control so the `(F,F,F)`-only scope is enforced, not merely documented.
    #[test]
    fn the_unrestricted_assembly_adds_a_scalar_frozen_object_once() {
        let setup = field_setup(&water(), &ResponseSolverConfig::default());
        let zero = Matrix::zeros(
            setup.propagator.num_orbitals(),
            setup.propagator.num_orbitals(),
        );
        let assemble = |frozen: &ThirdOrderFrozen| -> f64 {
            third_derivative_unrestricted(
                [&setup.propagator, &setup.propagator],
                [
                    [&setup.legs[0], &setup.legs[1], &setup.legs[2]],
                    [&setup.legs[0], &setup.legs[1], &setup.legs[2]],
                ],
                frozen,
                [&zero, &zero],
                SolveStatus::clean(),
                &AssemblyOptions::default(),
            )
            .expect("unrestricted assembly")
        };
        let plain = ThirdOrderFrozen::field_triple().expect("field triple");
        let without = assemble(&plain);
        let mut with = plain.clone();
        with.e_abc = Some(0.375);
        with.fp = [Some(0.125), Some(-0.25), Some(0.5)];
        let scalars = 0.375 + 0.125 - 0.25 + 0.5;
        let value = assemble(&with);
        eprintln!(
            "the 2n+1/2n+2 assembly unrestricted scalar frozen objects: {value:+.12e} vs {without:+.12e} + \
             {scalars:+.3}"
        );
        assert!(
            (value - (without + scalars)).abs() <= 1.0e-12 * (without.abs() + scalars.abs()),
            "the scalar frozen objects must enter the unrestricted assembly exactly once"
        );
    }

    // -- the Jet route into the frozen tuple ----------------------------------

    /// The Raman tuple `(R_c, F_α, F_β)`'s kernel-geometry trace
    /// `fp[0] = ⟨P^{F_α}, F^{(R_c)}_P[P^{F_β}]⟩`, filled from the
    /// [`FrozenJet`] through [`ThirdOrderFrozen::kernel_traces_from_jet`],
    /// against the production tuple's value `½·B_R(P^{F_α}, P^{F_β})`
    /// (`kernel_geometry::coupling_geometry_bilinear`, what `raman.rs` puts
    /// in that slot) — on the PHYSICAL first-order field densities, for every
    /// coordinate and every field pair; the field slots come back `None`
    /// (proven zeros) and the tuple validates.
    #[test]
    fn the_jet_route_fills_the_raman_tuple_like_the_production_route() {
        use crate::response::kernel_geometry::coupling_geometry_bilinear;
        use crate::response::perturbation::{AnalyticFirstOrderAdapter, ResponseContext};
        let molecule = distorted_water();
        let mut options = tight_options();
        options.include_derivative_buffers = true;
        let calculator = calculator();
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let config = ResponseSolverConfig::default();
        let finished = second_order_field_responses_from_state(&mut generated, &options, &config)
            .expect("second-order field response");
        let (propagator, _system) = restricted_system(&generated).expect("system");
        let legs =
            field_first_order_legs(&mut generated, &options, &propagator, &finished).expect("legs");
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
        let ndof = 3 * molecule.len();
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for alpha in 0..3 {
            for beta in alpha..3 {
                let bilinear = coupling_geometry_bilinear(
                    &calculator,
                    &molecule,
                    &options,
                    &generated,
                    &legs[alpha].density,
                    &legs[beta].density,
                )
                .expect("B_R");
                for coordinate in 0..ndof {
                    let ids = [
                        PerturbationId::NuclearDisplacement {
                            atom: coordinate / 3,
                            axis: coordinate % 3,
                            q: [0.0; 3],
                        },
                        PerturbationId::ElectricField { axis: alpha },
                        PerturbationId::ElectricField { axis: beta },
                    ];
                    // The nuclear slot's own density is never read for this
                    // tuple (it is the Hellmann–Feynman index); the zero
                    // stands in for the leg that is deliberately not solved.
                    let unused = Matrix::zeros(density.nrows(), density.ncols());
                    let fp = ThirdOrderFrozen::kernel_traces_from_jet(
                        &jet,
                        ids,
                        [&unused, &legs[alpha].density, &legs[beta].density],
                    )
                    .expect("fp through the Jet");
                    assert!(
                        fp[1].is_none() && fp[2].is_none(),
                        "field slots are proven zeros"
                    );
                    let value = fp[0].expect("the nuclear slot is delivered");
                    let reference = 0.5 * bilinear[coordinate];
                    worst = worst.max((value - reference).abs());
                    scale = scale.max(reference.abs());
                    let frozen = ThirdOrderFrozen {
                        kinds: [
                            PerturbationKind::NuclearDisplacement,
                            PerturbationKind::ElectricField,
                            PerturbationKind::ElectricField,
                        ],
                        e_abc: None,
                        f_ab: [
                            None,
                            Some(Matrix::zeros(density.nrows(), density.ncols())),
                            Some(Matrix::zeros(density.nrows(), density.ncols())),
                        ],
                        s_ab: [None, None, None],
                        s_abc: None,
                        fp,
                        f_ab_trace: [None, None, None],
                        w_s_abc: None,
                        provenance: Provenance::Analytic,
                    };
                    frozen.validate().expect("the Jet-filled tuple validates");
                }
            }
        }
        eprintln!(
            "the 2n+1/2n+2 assembly Jet fp vs production fp (Raman tuple, {ndof} coordinates × 6 pairs): worst \
             |Δ| = {worst:.3e}, scale {scale:.3e}"
        );
        assert!(scale > 1.0e-3, "vacuous: scale {scale:.3e}");
        assert!(
            worst <= 1.0e-10 * scale,
            "Jet vs production fp: {worst:.3e}"
        );
    }
}
