// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Arbitrary-order CPSCF in Taylor mode — arbitrary-order response (design §4b, theory §7).
//!
//! # The construction
//!
//! Instead of hand-writing `U⁽¹⁾` and `U⁽²⁾` separately, the orbital
//! rotation is a truncated Taylor series in the perturbation parameters
//! `λ = (λ_1 … λ_D)`,
//!
//! ```text
//!   U(λ) = Σ_{1≤|α|≤n} λ^α U_α,          C_o(λ) = C (1 + U(λ))_{·o}   (the fixed-virtual-
//!   V(λ) = (1 + U(λ))_{·o},               projector form of design §4)
//!   P(λ) = C V(λ) f V(λ)ᴴ Cᴴ,             F(λ) = F_frozen(λ) + F_scc[P(λ)],
//!   𝔉(λ) = Cᴴ F(λ) C,   𝔰(λ) = Cᴴ S(λ) C,   G(λ) = 𝔉(λ)V(λ) − 𝔰(λ)V(λ)ε_o(λ) = 0,
//! ```
//!
//! and every coefficient is TAYLOR-normalized (`CONV-TAYLOR`: `λ^α`
//! coefficients, products are plain truncated convolutions with no binomial
//! factors). The `α!` conversion to mixed partials (`CONV-DERIV`) is done
//! exactly once, at the [`TaylorResponse`] read-out.
//!
//! # The order-α equation (theory §7)
//!
//! The `λ^α` coefficient of `G(λ)` on the virtual–occupied block, with the
//! unknown `U_{α,vo}` separated onto the left, is
//!
//! ```text
//!   (ε_a − ε_i) U_{α,ai} + [Cᴴ K[δP(U_{α,vo})] C]_ai
//!     = −{ [Cᴴ(F_frozen,α + K[P_α^known] + N_α)C]_ai − 𝔰_{α,ai} ε_i
//!          + Σ_{β+γ=α, β,γ≠0} (𝔉_β V_γ)_ai
//!          − Σ_{β+γ+δ=α, (β,γ,δ) ∉ {(0,0,α),(0,α,0),(α,0,0)}} (𝔰_β V_γ ε_δ)_ai },
//! ```
//!
//! where `P_α^known` is `P_α` with `U_{α,vo} := 0` (it still carries the
//! closed-form `U_{α,oo}`), `N_α` is the Fock remainder of
//! [`crate::response::taylor_fock`] (it depends on lower orders only), `𝔉_β`
//! for `|β| ≥ 1` is the FULL Fock coefficient of the lower order (kernel on
//! the complete `P_β`, evaluated after its solve — design §4), `V_0 =
//! I_{·o}`, `𝔰_0 = 1`, `ε_0 = diag(ε)`. The left-hand side is EXACTLY the unified response solver
//! response operator ([`crate::response::solver::operator_apply`]) — one
//! [`crate::response::solver::solve`] per multi-index in graded order, the
//! same operator, the same Jacobi preconditioner, the same convergence
//! policy. At `n = 2` the right-hand side is term for term
//! [`crate::response::second_order::SecondOrderRhs::fixed_projector`] (the
//! unit test `order_two_rhs_is_the_fixed_projector_rhs` pins it on synthetic
//! metric-moving legs), and the recursion is isomorphic to
//! [`crate::jet::linear::JetLinearSolve`].
//!
//! `U_{α,oo}` is closed form from the `λ^α` coefficient of
//! `[(1+U)ᴴ 𝔰(λ) (1+U)]_oo = 1` ([`ParallelTransport::order_n`]):
//! `U_{α,oo} = −½ T_{α,oo}`, `T_α = Σ_{β+γ+δ=α, β≠α, δ≠α} V_βᴴ 𝔰_γ V_δ`.
//! `ε_α` is read off the occupied ROWS of `G_α = 0` AFTER the solve (it
//! carries `K[δP(U_{α,vo})]` through `𝔉_α`, and does not enter the `ai`
//! equation because `(I_{·o} ε_α)_ai = 0`, design §4).
//!
//! # The energy
//!
//! With a frozen Fock that does not depend on the density (the perturbations
//! admitted here, see below),
//!
//! ```text
//!   E[P(λ); λ] = E[P₀; λ] + Σ_{β≠0} λ^β Tr(F_frozen,β δP(λ)) + E₀[P(λ)] − E₀[P₀],
//!   E_α = E_frozen,α + Σ_{β+γ=α, β,γ≠0} Tr(F_frozen,β P_γ) + E₀,α[P(λ)],
//! ```
//!
//! with `E₀,α` from [`crate::response::taylor_fock::TaylorFunctional::energy`].
//! Stationarity (design §4b (iv)): `U_{α,vo}` enters `E_α` only through
//! `Tr(F₀ δP(U_{α,vo})) = 2 Σ_ai f_i [CᴴF₀C]_ai U_ai`, which vanishes on a
//! converged reference; the value is REPORTED per order
//! ([`TaylorOrder::stationarity_defect`]) rather than assumed. The `oo` block
//! DOES contribute, `2 Σ_i f_i ε_i U_{α,ii} = −Σ_i f_i ε_i [T_α]_ii`
//! ([`TaylorOrder::normalization_energy`], the design notes the vo-only stationarity).
//! Post-SCF CPCM-X composes the fixed-cavity restoring free energy with
//! the resulting conductor Mulliken charges through fourth electric order.
//!
//! # Scope and refusals (design §15(h2))
//!
//! Molecular / Γ, closed shell, REAL perturbations whose SCC part carries no
//! explicit `λ` dependence — the uniform electric field, whose frozen Fock is
//! the density-independent `h^{F}` and whose metric is constant (both
//! asserted through the [`crate::response::perturbation::Perturbation`]
//! surface, not assumed). Everything else is a typed refusal naming the stage
//! that owns it: a cell for a FIELD direction (`JetC (design §1.1) /
//! Periodic arbitrary-order response`; a q = 0 NUCLEAR pattern on a closed-shell Γ cell is carried
//! since the periodic frozen-kernel Jet, the periodic frozen-kernel Jet being its source), an open shell
//! (per-spin Jet densities), a perturbation with a density partner (`R`, `ε`,
//! `Δp` — the SCC kernels then depend on `λ` themselves and the recursion
//! needs the mixed `(λ, P)` Jet, i.e. `FrozenJet::fock_p` at every order,
//! design §2.1), fractional occupations (the solver's own refusal). Nothing is
//! stubbed with a zero. The recursion itself is written against
//! [`TaylorFrozen`] — frozen Fock, metric and energy coefficients per
//! multi-index — so a metric-moving perturbation plugs in once its Jet exists
//! (the metric terms are exercised today by the synthetic gate).
//!
//! # Convergence reporting (design §2.2)
//!
//! Every solve is absorbed into a [`ResponseReport`]; an order built on an
//! unconverged lower order (any `β ≤ α` componentwise) carries
//! [`Provenance::Unconverged`], and [`TaylorResponse::energy_derivative`]
//! refuses it unless [`AssemblyOptions::allow_unconverged`] is set — with the
//! `WARNING [cpscf]` lines kept on the result.
//!
//! # Cost
//!
//! `binom(D+n, n) − 1` solves; a Jet-valued matrix is `nao² × binom(D+n, n)`
//! doubles, bounded by [`crate::response::taylor_fock::MAX_COEFFICIENTS`].
//! [`TaylorResponse::wall_time`] and [`TaylorResponse::solve_count`] report
//! what was spent.

use std::time::{Duration, Instant};

#[path = "taylor_nuclear_open_shell.rs"]
mod nuclear_open_shell;
pub(crate) use nuclear_open_shell::spin_nuclear_taylor;
#[path = "taylor_electric_open_shell.rs"]
mod electric_open_shell;
pub(crate) use electric_open_shell::spin_electric_densities;

use crate::calculator::{ElectronicState, GxtbCalculator};
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, cpscf_analytic_kernel_apply};
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::assembly_2np1::AssemblyOptions;
use crate::response::parallel_transport::ParallelTransport;
use crate::response::perturbation::{ElectricField, Perturbation, PerturbationId, Provenance};
use crate::response::solver::{
    self, Amplitude, Density, ResponseReport, ResponseSystem, SolveSummary,
};
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::taylor_fock::{MultiIndexTable, TaylorFunctional};
use crate::response::taylor_nuclear::NuclearTaylorSource;

// ---------------------------------------------------------------------------
// Frozen coefficients
// ---------------------------------------------------------------------------

/// The frozen (density-fixed) Taylor coefficients of the perturbation
/// directions, one entry per multi-index of the table: `F_frozen,α` and
/// `S_α` in the AO basis (`None` = identically zero) and `E_frozen,α` (the
/// coefficient of `E[P₀; λ] − E[P₀; 0]`).
#[derive(Clone, Debug)]
pub struct TaylorFrozen {
    ids: Vec<PerturbationId>,
    fock: Vec<Option<Matrix>>,
    overlap: Vec<Option<Matrix>>,
    energy: Vec<f64>,
    provenance: Provenance,
}

impl TaylorFrozen {
    /// The uniform-field directions `axes` (one Jet variable each): the
    /// production coupling `h^{F_k}` at `e_k`, zero at every higher order (the
    /// coupling is linear in `F` and independent of `P` — asserted through the
    /// [`Perturbation`] surface), no metric response, and
    /// `E_frozen,e_k = −Σ_A q_A R_{A,k} − Σ_A μ_{A,k}` at the converged
    /// charges and AES atomic dipoles (the production field energy at fixed
    /// density).
    ///
    /// # Errors
    /// An axis outside `0..3`, a field that grew a metric response or a
    /// density partner (the `(F,F)` frozen zeros would no longer be proven), a
    /// missing converged density.
    pub fn electric_fields(
        state: &ElectronicState,
        potential: &mut GeneratedSccPotential,
        axes: &[usize],
        table: &MultiIndexTable,
    ) -> Result<Self> {
        if axes.len() != table.directions() {
            return Err(GxtbError::DimensionMismatch {
                context: "TaylorFrozen::electric_fields".to_string(),
                expected: format!("{} axes (the table's D)", table.directions()),
                actual: format!("{} axes", axes.len()),
            });
        }
        let density = state
            .density
            .as_ref()
            .ok_or_else(|| missing("converged density"))?;
        let variables = potential.scc_variables_from_density(density)?;
        let positions: Vec<[f64; 3]> = potential
            .molecule
            .atoms()
            .iter()
            .map(|atom| atom.position)
            .collect();
        let n = table.len();
        let mut fock = vec![None; n];
        let overlap = vec![None; n];
        let mut energy = vec![0.0; n];
        let mut ids = Vec::with_capacity(axes.len());
        for (k, &axis) in axes.iter().enumerate() {
            if axis >= 3 {
                return Err(GxtbError::InvalidInput(format!(
                    "TaylorFrozen::electric_fields: axis {axis} is not a Cartesian axis"
                )));
            }
            let field = ElectricField::new(axis);
            if field.has_overlap_response() {
                return Err(GxtbError::InvalidInput(format!(
                    "TaylorFrozen::electric_fields: the uniform field along axis {axis} grew a \
                     metric response; the field frozen coefficients are no longer proven zeros \
                     beyond first order (theory §3.3)"
                )));
            }
            let mut direction = [0.0; 3];
            direction[axis] = 1.0;
            let coupling = potential.field_coupling_fock(direction)?;
            let unit = table
                .unit(k)
                .ok_or_else(|| missing("a unit multi-index of the table"))?;
            fock[unit] = Some(coupling);
            let mut e = 0.0;
            for (atom, charge) in variables.atomic_charges.iter().enumerate() {
                e -= charge * positions[atom][axis];
            }
            // The production field energy subtracts F·μ_A only when the AES
            // channel is active (the same condition `charge_stage` tests).
            if potential.aes_enabled && potential.aes_multipole_parameters.is_some() {
                for dipole in &variables.dipoles {
                    e -= dipole[axis];
                }
            }
            energy[unit] = e;
            ids.push(PerturbationId::ElectricField { axis });
        }
        Ok(Self {
            ids,
            fock,
            overlap,
            energy,
            provenance: Provenance::Analytic,
        })
    }

    /// Frozen coefficients supplied explicitly (the synthetic metric gate and
    /// any future Jet-backed provider). `fock`, `overlap` and `energy` must
    /// have the table's length; index 0 is ignored.
    ///
    /// # Errors
    /// A length mismatch, or a non-analytic provenance (design §15(e)).
    pub fn from_coefficients(
        ids: Vec<PerturbationId>,
        fock: Vec<Option<Matrix>>,
        overlap: Vec<Option<Matrix>>,
        energy: Vec<f64>,
        provenance: Provenance,
        table: &MultiIndexTable,
    ) -> Result<Self> {
        for (name, len) in [
            ("fock", fock.len()),
            ("overlap", overlap.len()),
            ("energy", energy.len()),
        ] {
            if len != table.len() {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("TaylorFrozen::from_coefficients: {name}"),
                    expected: format!("{} entries", table.len()),
                    actual: format!("{len} entries"),
                });
            }
        }
        if ids.len() != table.directions() {
            return Err(GxtbError::DimensionMismatch {
                context: "TaylorFrozen::from_coefficients: ids".to_string(),
                expected: format!("{} directions", table.directions()),
                actual: format!("{}", ids.len()),
            });
        }
        provenance.require_analytic("TaylorFrozen")?;
        Ok(Self {
            ids,
            fock,
            overlap,
            energy,
            provenance,
        })
    }

    /// The perturbation of each Jet variable.
    pub fn ids(&self) -> &[PerturbationId] {
        &self.ids
    }

    /// `F_frozen,α` (AO), `None` = zero.
    pub fn fock(&self, i: usize) -> Option<&Matrix> {
        self.fock.get(i).and_then(Option::as_ref)
    }

    /// `S_α` (AO), `None` = zero.
    pub fn overlap(&self, i: usize) -> Option<&Matrix> {
        self.overlap.get(i).and_then(Option::as_ref)
    }

    /// `E_frozen,α`.
    pub fn energy(&self, i: usize) -> f64 {
        self.energy.get(i).copied().unwrap_or(0.0)
    }

    /// Provenance of the frozen set.
    pub fn provenance(&self) -> Provenance {
        self.provenance
    }
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

/// Controls of [`taylor_response`].
#[derive(Clone, Debug, Default)]
pub struct TaylorResponseOptions {
    /// Response-solver controls shared by every order.
    pub solver: ResponseSolverConfig,
    /// The convergence policy of the energy read-out (design §2.2).
    pub assembly: AssemblyOptions,
}

/// One multi-index of the solution, in TAYLOR normalization. Every MO block
/// is square `nmo × nmo`; the rotation carries its occupied columns only
/// (`oo` closed form, `vo` solved), the multiplier its `oo` block only.
#[derive(Clone, Debug)]
pub struct TaylorOrder {
    /// The multi-index `α`.
    pub alpha: Vec<u8>,
    /// `U_α` (`α = 0`: the identity on the occupied columns).
    pub rotation: Matrix,
    /// `P_α` (AO); `P₀` at `α = 0`.
    pub density: Matrix,
    /// `F_α = F_frozen,α + K[P_α] + N_α` (AO); the converged Fock at `α = 0`.
    pub fock_ao: Matrix,
    /// `𝔉_α = Cᴴ F_α C`.
    pub fock_mo: Matrix,
    /// `𝔰_α = Cᴴ S_α C`.
    pub overlap_mo: Matrix,
    /// `ε_α` embedded in the square layout (`oo` block only).
    pub multiplier_mo: Matrix,
    /// `E_α` (Taylor coefficient of `E(λ) − E(0)`; zero at `α = 0`).
    pub energy: f64,
    /// `Tr(F₀ δP(U_{α,vo}))` — the contribution of the SOLVED block to `E_α`,
    /// zero on a converged reference (design §4b (iv)).
    pub stationarity_defect: f64,
    /// `Tr(F₀ δP(U_{α,oo})) = −Σ_i f_i ε_i [T_α]_ii` — the normalization's
    /// contribution to `E_α` (the design notes the vo-only stationarity); non-zero from order 2 on for a
    /// field, from order 1 for a metric-moving perturbation.
    pub normalization_energy: f64,
    /// The solve behind this order (`None` at `α = 0`).
    pub solve: Option<SolveSummary>,
    /// [`Provenance::Analytic`] iff every solve with `β ≤ α` converged.
    pub provenance: Provenance,
}

/// The arbitrary-order response of one converged state.
#[derive(Clone, Debug)]
pub struct TaylorResponse {
    /// The perturbation of each Jet variable.
    pub directions: Vec<PerturbationId>,
    /// The multi-index table (graded order = solve order).
    pub table: MultiIndexTable,
    /// One entry per multi-index, aligned with `table` (index 0 = the base).
    pub orders: Vec<TaylorOrder>,
    /// Every solve, in order (design §2.2).
    pub report: ResponseReport,
    /// Every solve converged.
    pub converged: bool,
    /// Every `WARNING [cpscf]` line, verbatim.
    pub warnings: Vec<String>,
    /// `binom(D+n, n) − 1`.
    pub solve_count: usize,
    /// Wall time of the whole recursion (frozen build, solves, energies).
    pub wall_time: Duration,
}

impl TaylorResponse {
    /// List position of `alpha`.
    pub fn index_of(&self, alpha: &[u8]) -> Option<usize> {
        self.table.index_of(alpha)
    }

    /// The order at `alpha`.
    ///
    /// # Errors
    /// `alpha` outside the truncation.
    pub fn order(&self, alpha: &[u8]) -> Result<&TaylorOrder> {
        let i = self.index_of(alpha).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "TaylorResponse: multi-index {alpha:?} is outside the truncation (D = {}, order \
                 {})",
                self.table.directions(),
                self.table.order()
            ))
        })?;
        Ok(&self.orders[i])
    }

    /// `∂^α E = α!·E_α` (CONV-DERIV), refusing an unconverged order unless
    /// [`AssemblyOptions::allow_unconverged`] (design §2.2).
    ///
    /// # Errors
    /// `alpha` outside the truncation, or an unconverged solve behind it
    /// without `allow_unconverged`.
    pub fn energy_derivative(&self, alpha: &[u8], options: &AssemblyOptions) -> Result<f64> {
        let i = self.index_of(alpha).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "TaylorResponse::energy_derivative: multi-index {alpha:?} is outside the \
                 truncation"
            ))
        })?;
        if let Provenance::Unconverged {
            residual,
            iterations,
        } = self.orders[i].provenance
            && !options.allow_unconverged
        {
            return Err(GxtbError::InvalidInput(format!(
                "arbitrary-order response energy derivative {alpha:?}: refusing to read an energy built from an \
                 UNCONVERGED response (largest relative residual {residual:.3e} after \
                 {iterations} iteration(s)); design §2.2 propagation rule — pass AssemblyOptions \
                 {{ allow_unconverged: true }} to continue with the warnings kept"
            )));
        }
        Ok(self.table.factorial(i) * self.orders[i].energy)
    }

    /// `∂^α U = α!·U_α` (square MO layout, occupied columns).
    /// The order's index, REFUSING an order built on an unconverged solve.
    ///
    /// `energy_derivative` carries an `allow_unconverged` escape because the
    /// 2n+1 assemblies need it; the raw-object accessors below have none
    /// (an audit): a rotation or density read past an
    /// unconverged order silently seeds every quantity built from it. The
    /// `orders` field stays `pub` for diagnostics — reading it is a visible
    /// choice, these accessors are not.
    fn converged_order(&self, alpha: &[u8]) -> Result<usize> {
        let i = self.index_of(alpha).ok_or_else(|| outside(alpha))?;
        if let Provenance::Unconverged {
            residual,
            iterations,
        } = self.orders[i].provenance
        {
            return Err(GxtbError::InvalidInput(format!(
                "arbitrary-order response order {alpha:?}: refusing to read an object built from an UNCONVERGED \
                 response (largest relative residual {residual:.3e} after {iterations} \
                 iteration(s)); design §2.2 propagation rule — `orders[..]` is the diagnostic \
                 escape"
            )));
        }
        Ok(i)
    }

    pub fn rotation_derivative(&self, alpha: &[u8]) -> Result<Matrix> {
        let i = self.converged_order(alpha)?;
        Ok(self.orders[i].rotation.scaled(self.table.factorial(i)))
    }

    /// `∂^α P = α!·P_α` (AO).
    pub fn density_derivative(&self, alpha: &[u8]) -> Result<Matrix> {
        let i = self.converged_order(alpha)?;
        Ok(self.orders[i].density.scaled(self.table.factorial(i)))
    }

    /// `∂^α F = α!·F_α` (AO).
    pub fn fock_derivative(&self, alpha: &[u8]) -> Result<Matrix> {
        let i = self.converged_order(alpha)?;
        Ok(self.orders[i].fock_ao.scaled(self.table.factorial(i)))
    }

    /// `∂^α ε_o = α!·ε_α` (square MO layout, `oo` block).
    pub fn multiplier_derivative(&self, alpha: &[u8]) -> Result<Matrix> {
        let i = self.converged_order(alpha)?;
        Ok(self.orders[i].multiplier_mo.scaled(self.table.factorial(i)))
    }

    /// The provenance of the order at `alpha` (the fold of every solve with
    /// `β ≤ α`).
    pub fn provenance(&self, alpha: &[u8]) -> Result<Provenance> {
        let i = self.converged_order(alpha)?;
        Ok(self.orders[i].provenance)
    }
}

fn outside(alpha: &[u8]) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "TaylorResponse: multi-index {alpha:?} is outside the truncation"
    ))
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "the arbitrary-order response Taylor response requires the {what}"
    ))
}

// ---------------------------------------------------------------------------
// MO helpers (square nmo × nmo)
// ---------------------------------------------------------------------------

/// `M · diag(d)`.
fn scale_columns(m: &Matrix, d: &[f64]) -> Matrix {
    let mut out = m.clone();
    for r in 0..out.nrows() {
        for c in 0..out.ncols() {
            out[(r, c)] *= d[c];
        }
    }
    out
}

/// The occupied identity `I_{·o}` embedded square (1 on occupied diagonals).
fn occupied_identity(norb: usize, occupied: &[usize]) -> Matrix {
    let mut v = Matrix::zeros(norb, norb);
    for &i in occupied {
        v[(i, i)] = 1.0;
    }
    v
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

/// The lower-order objects of one multi-index list, all square MO blocks.
pub(crate) struct Lower<'a> {
    /// `V_β` (`V_0 = I_{·o}`).
    rotations: &'a [Matrix],
    /// `𝔉_β` (`𝔉_0 = diag(ε)`).
    fock_mo: &'a [Matrix],
    /// `𝔰_β` (`𝔰_0 = 1`).
    overlap_mo: &'a [Matrix],
    /// `ε_β` (`ε_0 = diag(ε)`, square).
    multiplier_mo: &'a [Matrix],
}

/// The order-`a` right-hand side of the module docs on the `(virtual,
/// occupied)` block, in the legacy square layout
/// ([`Amplitude::from_ov_matrices`]). `fock_known_mo` is `Cᴴ(F_frozen,α +
/// K[P_α^known] + N_α)C`. Every lower-order product is written out as a
/// square product read at `(a, i)`, in the order the convolution lists them
/// — never symmetrized.
pub(crate) fn order_rhs(
    propagator: &OccVirtResponsePropagator,
    table: &MultiIndexTable,
    a: usize,
    lower: &Lower<'_>,
    fock_known_mo: &Matrix,
) -> Result<Matrix> {
    let norb = propagator.num_orbitals();
    let eps = &propagator.orbital_energies;
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    // Σ_{β+γ=α, β,γ≠0} 𝔉_β V_γ.
    let mut fock_terms = Matrix::zeros(norb, norb);
    for (b, c) in table.pairs_summing_to(a) {
        if b == 0 || c == 0 {
            continue;
        }
        fock_terms.add_assign(&lower.fock_mo[b].mul(&lower.rotations[c])?)?;
    }
    // Σ 𝔰_β V_γ ε_δ over every triple but (0,0,α), (0,α,0), (α,0,0).
    let mut metric_terms = Matrix::zeros(norb, norb);
    for (b, c, d) in table.triples_summing_to(a) {
        if (b == 0 && c == 0) || (b == 0 && d == 0) || (c == 0 && d == 0) {
            continue;
        }
        let product = lower.overlap_mo[b]
            .mul(&lower.rotations[c])?
            .mul(&lower.multiplier_mo[d])?;
        metric_terms.add_assign(&product)?;
    }
    let overlap_a = &lower.overlap_mo[a];
    let mut rhs = Matrix::zeros(norb, norb);
    for &i in &occupied {
        let eps_i = eps[i];
        for &v in &virtuals {
            rhs[(v, i)] = -(fock_known_mo[(v, i)] - overlap_a[(v, i)] * eps_i + fock_terms[(v, i)]
                - metric_terms[(v, i)]);
        }
    }
    Ok(rhs)
}

/// `ε_α` from the occupied ROWS of `G_α = 0` (module docs), with the FULL
/// `𝔉_α` and the completed `V_α` in `lower` (index `a` filled).
pub(crate) fn order_multiplier(
    propagator: &OccVirtResponsePropagator,
    table: &MultiIndexTable,
    a: usize,
    lower: &Lower<'_>,
) -> Result<Matrix> {
    let norb = propagator.num_orbitals();
    let occupied = propagator.occupied_indices();
    let mut e = Matrix::zeros(norb, norb);
    for (b, c) in table.pairs_summing_to(a) {
        e.add_assign(&lower.fock_mo[b].mul(&lower.rotations[c])?)?;
    }
    for (b, c, d) in table.triples_summing_to(a) {
        if b == 0 && c == 0 {
            // The (0,0,α) term IS ε_α.
            continue;
        }
        let product = lower.overlap_mo[b]
            .mul(&lower.rotations[c])?
            .mul(&lower.multiplier_mo[d])?;
        e.add_scaled_assign(&product, -1.0)?;
    }
    Ok(restrict_oo(&e, &occupied))
}

/// `T_α` of the normalization ([`ParallelTransport::order_n`]) from the
/// convolution triples of the table, `U_{α,oo} = −½ T_{α,oo}` embedded square.
fn order_rotation_oo(
    propagator: &OccVirtResponsePropagator,
    table: &MultiIndexTable,
    a: usize,
    rotations: &[Matrix],
    overlap_mo: &[Matrix],
) -> Result<Matrix> {
    let occupied = propagator.occupied_indices();
    let norb = propagator.num_orbitals();
    let mut terms: Vec<(&Matrix, &Matrix, &Matrix)> = Vec::new();
    for (b, c, d) in table.triples_summing_to(a) {
        if b == a || d == a {
            continue;
        }
        terms.push((&rotations[b], &overlap_mo[c], &rotations[d]));
    }
    let t = ParallelTransport::order_n::<f64>(&terms)?;
    let u_oo = ParallelTransport::order_n_occupied::<f64>(&t, &occupied);
    let mut out = Matrix::zeros(norb, norb);
    for (r, &i) in occupied.iter().enumerate() {
        for (c, &j) in occupied.iter().enumerate() {
            out[(i, j)] = u_oo[(r, c)];
        }
    }
    Ok(out)
}

/// `P_α = C [Σ_{β+γ=α} V_β f V_γᴴ] Cᴴ` with the supplied `V_α` (complete or
/// `oo`-only).
fn order_density(
    propagator: &OccVirtResponsePropagator,
    table: &MultiIndexTable,
    a: usize,
    rotations: &[Matrix],
    rotation_a: &Matrix,
) -> Result<Matrix> {
    let f = &propagator.occupations;
    let norb = propagator.num_orbitals();
    let mut core = Matrix::zeros(norb, norb);
    for (b, c) in table.pairs_summing_to(a) {
        let v_b = if b == a { rotation_a } else { &rotations[b] };
        let v_c = if c == a { rotation_a } else { &rotations[c] };
        core.add_assign(&scale_columns(v_b, f).mul(&v_c.transpose())?)?;
    }
    let coefficients = &propagator.orbital_coefficients;
    coefficients.mul(&core)?.mul(&coefficients.transpose())
}

/// `C (U f + f Uᴴ) Cᴴ` for a rotation block `u` (occupied columns).
fn first_variation_density(propagator: &OccVirtResponsePropagator, u: &Matrix) -> Result<Matrix> {
    let scaled = scale_columns(u, &propagator.occupations);
    let mut core = scaled.transpose();
    core.add_assign(&scaled)?;
    let coefficients = &propagator.orbital_coefficients;
    coefficients.mul(&core)?.mul(&coefficients.transpose())
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// Run an SCF and the Taylor-mode response of `directions` to `order`.
///
/// # Errors
/// See [`taylor_response_from_state`].
pub fn taylor_response(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    directions: &[PerturbationId],
    order: usize,
    taylor_options: &TaylorResponseOptions,
) -> Result<TaylorResponse> {
    if let [PerturbationId::NuclearDisplacement { atom, axis, q }] = directions {
        if q.iter().any(|component| *component != 0.0) {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "the Taylor-mode (arbitrary-order response) response to a q-modulated nuclear displacement \
                     (q = {q:?}): the Taylor coefficients of δq(λ) are complex in the e^{{iq·L}} \
                     pattern, which a real Jet cannot carry"
                ),
                stage: "periodic arbitrary-order response (design §4b; JetC, design §1.1)"
                    .to_string(),
            });
        }
        let nat = molecule.len();
        if *atom >= nat || *axis >= 3 {
            return Err(GxtbError::InvalidInput(format!(
                "arbitrary-order response: nuclear displacement (atom {atom}, axis {axis}) is outside the molecule \
                 ({nat} atoms)"
            )));
        }
        // One nuclear displacement is the unit pattern of that coordinate:
        // the geometry-aware source of `taylor_nuclear`.
        let mut pattern = vec![[0.0; 3]; nat];
        pattern[*atom][*axis] = 1.0;
        let mut response = taylor_response_along_pattern(
            calculator,
            molecule,
            scf_options,
            &pattern,
            order,
            taylor_options,
        )?;
        response.directions = directions.to_vec();
        return Ok(response);
    }
    if directions.iter().any(|id| {
        matches!(
            id,
            PerturbationId::NuclearDisplacement { .. } | PerturbationId::NuclearPattern { .. }
        )
    }) {
        return Err(GxtbError::NotImplemented {
            feature: "the Taylor-mode (arbitrary-order response) response over several nuclear directions, or \
                      nuclear and field directions mixed: a multi-variable Taylor Jet over the \
                      geometry (the frozen-kernel engine's single-direction instantiation \
                      carries one nuclear variable; a nuclear pattern is one direction — see \
                      `taylor_response_along_pattern`)"
                .to_string(),
            stage: "mixed-direction arbitrary-order response (design §4b nuclear directions, D > 1)".to_string(),
        });
    }
    let mut options = crate::nn::path::fitted(scf_options, molecule)?;
    options.include_derivative_buffers = false;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    taylor_response_from_state(&mut generated, &options, directions, order, taylor_options)
}

/// Run an SCF and the Taylor-mode response along ONE nuclear pattern
/// (`R(t) = R₀ + t·pattern`, a displacement per atom, the Jet variable `t`
/// scaling it) to `order` — the arbitrary-order response NUCLEAR direction (design §4b), through
/// the geometry-aware source of [`crate::response::taylor_nuclear`]. The
/// state is generated with the derivative buffers on (the frozen functional
/// reads them). The result's direction is `NuclearPattern {{ index: 0 }}`.
///
/// # Errors
/// See [`taylor_response_along_pattern_from_state`].
pub fn taylor_response_along_pattern(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    pattern: &[[f64; 3]],
    order: usize,
    taylor_options: &TaylorResponseOptions,
) -> Result<TaylorResponse> {
    let mut options = crate::nn::path::fitted(scf_options, molecule)?;
    options.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    taylor_response_along_pattern_from_state(
        calculator,
        molecule,
        &options,
        &mut generated,
        pattern,
        order,
        taylor_options,
    )
}

/// [`taylor_response_along_pattern`] on an already-converged state
/// (`options` must be the options the state was generated with). A
/// closed-shell Γ cell is admitted (the periodic frozen-kernel Jet): the pattern is a q = 0 nuclear
/// direction of the BvK cell, the frozen-kernel Jet and the frozen functional
/// carry the image sums, and the recursion's kernel is the periodic Γ kernel.
///
/// # Errors
/// The state refusals of the module docs (an open shell), the
/// engine's (a finite external field, solvation, NN shifts, a non-unified
/// exchange — typed, naming their stage), an order outside `1..=4`, a
/// pattern of the wrong length, fractional occupations (the solver's own
/// refusal), and every solver / kernel failure. An unconverged-but-finite
/// solve is RETURNED with `converged = false` and its warning (design §2.2).
pub fn taylor_response_along_pattern_from_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    pattern: &[[f64; 3]],
    order: usize,
    taylor_options: &TaylorResponseOptions,
) -> Result<TaylorResponse> {
    taylor_response_along_line_from_state(
        calculator,
        molecule,
        options,
        generated,
        pattern,
        [0.0; 3],
        order,
        taylor_options,
    )
}

/// [`taylor_response_along_pattern_from_state`] with the uniform electric
/// field moving along the same variable, `F(t) = F₀ + t·field`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn taylor_response_along_line_from_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    pattern: &[[f64; 3]],
    field: [f64; 3],
    order: usize,
    taylor_options: &TaylorResponseOptions,
) -> Result<TaylorResponse> {
    if crate::solvation::cpcmx_post::requested(options) {
        let mut reference_options = options.clone();
        reference_options.solvation.as_mut().unwrap().cpcmx = None;
        let mut response = taylor_response_along_line_from_state(
            calculator,
            molecule,
            &reference_options,
            generated,
            pattern,
            field,
            order,
            taylor_options,
        )?;
        crate::solvation::cpcmx_post::add_taylor_correction(
            calculator,
            molecule,
            options,
            &reference_options,
            generated,
            pattern,
            &mut response,
        )?;
        return Ok(response);
    }
    let start = Instant::now();
    admissible_closed_shell(generated)?;
    if !(1..=4).contains(&order) {
        return Err(GxtbError::InvalidInput(format!(
            "arbitrary-order response: the Taylor order along a nuclear pattern must be in 1..=4, got {order}"
        )));
    }
    if pattern.len() != molecule.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "arbitrary-order response nuclear pattern".to_string(),
            expected: format!("{} atom displacements", molecule.len()),
            actual: format!("{} atom displacements", pattern.len()),
        });
    }
    let table = MultiIndexTable::new(1, order)?;
    let source =
        NuclearTaylorSource::new(
        calculator, molecule, options, generated, pattern, field, order,
    )?;
    let directions = vec![PerturbationId::NuclearPattern { index: 0 }];
    let mut response = run_recursion(
        generated,
        options,
        Source::Nuclear(&source),
        &directions,
        table,
        taylor_options,
    )?;
    response.wall_time = start.elapsed();
    Ok(response)
}

/// [`taylor_response`] on an already-converged state (`options` must be the
/// options the state was generated with).
///
/// # Errors
/// The typed refusals of the module docs (a cell, an open shell, a
/// perturbation with a density partner, fractional occupations), an empty or
/// repeated direction list, `order = 0`, a coefficient count above the
/// materialization bound, and every solver / kernel failure. An
/// unconverged-but-finite solve is RETURNED with `converged = false` and its
/// warning (design §2.2).
pub fn taylor_response_from_state(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    directions: &[PerturbationId],
    order: usize,
    taylor_options: &TaylorResponseOptions,
) -> Result<TaylorResponse> {
    let start = Instant::now();
    admissible_directions(generated, directions)?;
    if crate::solvation::cpcmx_post::requested(options) {
        use crate::solvation::cpcmx_post::electric;
        electric::require_static_reference(&generated.scc_potential.molecule, options, order)?;
        if order > 4 {
            return Err(GxtbError::NotImplemented {
                feature: format!("post-SCF CPCM-X electric Taylor energy at order {order}"),
                stage: "post-SCF CPCM-X electric restoration above fourth order".into(),
            });
        }
        let conductor = electric::conductor_options(options);
        let mut response = taylor_response_from_state(
            generated, &conductor, directions, order, taylor_options,
        )?;
        if !response.converged && !taylor_options.assembly.allow_unconverged {
            return Err(GxtbError::InvalidInput(
                "CPCM-X post-SCF restoration requires a converged conductor Taylor density".into(),
            ));
        }
        let correction = electric::restoring_field_energy(generated, options, &response)?;
        for part in response.orders.iter_mut().skip(1) {
            let alpha = electric::field_multi_index(directions, &part.alpha)?;
            let value = correction.taylor(&alpha).ok_or_else(|| {
                GxtbError::InvalidInput("CPCM-X restoring coefficient exceeds its Taylor order".into())
            })?;
            part.energy += value;
        }
        let note = "MODEL [CPCM-X post-SCF] The electric energy derivatives include the restoring correction on the conductor Taylor density.";
        response.report.warnings.push(note.into());
        response.warnings.push(note.into());
        response.wall_time = start.elapsed();
        return Ok(response);
    }
    let table = MultiIndexTable::new(directions.len(), order)?;
    let axes: Vec<usize> = directions
        .iter()
        .map(|id| match id {
            PerturbationId::ElectricField { axis } => *axis,
            // `admissible_directions` admits fields only.
            _ => unreachable!("admissible_directions admits electric fields only"),
        })
        .collect();
    let frozen = TaylorFrozen::electric_fields(
        &generated.electronic_state,
        &mut generated.scc_potential,
        &axes,
        &table,
    )?;
    let mut response =
        taylor_response_with_frozen(generated, options, &frozen, table, taylor_options)?;
    response.wall_time = start.elapsed();
    Ok(response)
}

/// The state refusals of the module docs: a cell, an open shell.
fn admissible_state(generated: &GeneratedScfState) -> Result<()> {
    if generated.scc_potential.molecule.cell().is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the Taylor-mode (arbitrary-order response) response under periodic boundary conditions: at \
                      q = 0 the recursion runs on real Jets over the Γ state, and at q ≠ 0 the \
                      Taylor coefficients of δq(λ) are complex in the e^{iq·L} pattern, which a \
                      real Jet cannot carry"
                .to_string(),
            // The ledger audit (`error.rs`) requires an UPPERCASE roadmap code
            // at the head; the owning stages follow verbatim.
            stage: "arbitrary-order response (design §4b), JetC (design §1.1) / periodic arbitrary-order response".to_string(),
        });
    }
    admissible_closed_shell(generated)
}

/// The open-shell refusal alone — the nuclear-pattern entry's state check
/// (a closed-shell Γ cell is admitted there, the periodic frozen-kernel Jet).
fn admissible_closed_shell(generated: &GeneratedScfState) -> Result<()> {
    if generated.electronic_state.alpha_density.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the open-shell Taylor-mode (arbitrary-order response) response (it needs per-spin Jet \
                      densities and the coupled UCPHF kernel on every coefficient; the \
                      closed-shell path is the only one implemented)"
                .to_string(),
            stage: "arbitrary-order response (design §4b: open shell = per-spin Jet densities, after the periodic open-shell response)".to_string(),
        });
    }
    Ok(())
}

/// The direction refusals of the module docs on a state alone: an empty or
/// repeated list, a non-field perturbation (a single nuclear displacement is
/// admitted by [`taylor_response`], which routes it to the pattern entry;
/// here the field is the only direction).
fn admissible_directions(
    generated: &GeneratedScfState,
    directions: &[PerturbationId],
) -> Result<()> {
    admissible_state(generated)?;
    if directions.is_empty() {
        return Err(GxtbError::InvalidInput(
            "arbitrary-order response: at least one perturbation direction is required".to_string(),
        ));
    }
    for (i, id) in directions.iter().enumerate() {
        if directions[..i].contains(id) {
            return Err(GxtbError::InvalidInput(format!(
                "arbitrary-order response: direction {id} is listed twice; a repeated direction is a pure-direction \
                 multi-index (a higher power of ONE Jet variable), not a second variable"
            )));
        }
        match id {
            PerturbationId::ElectricField { axis } if *axis < 3 => {}
            PerturbationId::ElectricField { axis } => {
                return Err(GxtbError::InvalidInput(format!(
                    "arbitrary-order response: electric-field axis {axis} is not a Cartesian axis"
                )));
            }
            other => {
                return Err(GxtbError::NotImplemented {
                    feature: format!(
                        "the Taylor-mode (arbitrary-order response) response to {other}: its SCC kernels depend on \
                         the perturbation parameter themselves (a non-zero density partner \
                         F^(a)_P, design §2.1), so F(λ) = F[P(λ); λ] needs the MIXED (λ, P) Jet — \
                         FrozenJet::fock_p at every order — and the frozen Jet objects of order \
                         ≥ 2; on a state alone the uniform electric field is the only direction \
                         admitted (density-independent coupling, constant metric) — a single \
                         nuclear displacement goes through `taylor_response` and a nuclear \
                         pattern through `taylor_response_along_pattern` (the geometry-aware \
                         source of `taylor_nuclear`), while several nuclear directions or a \
                         nuclear–field mix are the multi-variable Jet of mixed-direction arbitrary-order response"
                    ),
                    stage: "arbitrary-order response (design §4b / §2.1 FrozenJet::fock_p; nuclear = taylor_nuclear, \
                            D > 1 = mixed-direction arbitrary-order response)"
                        .to_string(),
                });
            }
        }
    }
    Ok(())
}

/// The recursion proper, on explicit frozen coefficients (the synthetic
/// metric gate reaches it with a hand-built [`TaylorFrozen`]).
///
/// # Errors
/// See [`taylor_response_from_state`].
pub fn taylor_response_with_frozen(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    frozen: &TaylorFrozen,
    table: MultiIndexTable,
    taylor_options: &TaylorResponseOptions,
) -> Result<TaylorResponse> {
    // The same admissibility screen `taylor_response_from_state` applies,
    // here too (a review, H8): this entry point is `pub use`d, and
    // without the screen a periodic or open-shell state — whose propagator
    // SYNTHESIZES `f ∈ {0, 2}`, so `BandBlock`'s fractional-occupation refusal
    // never fires downstream — returned a plausible number under an analytic
    // label.
    admissible_directions(generated, frozen.ids())?;
    taylor_response_with_sources(generated, options, frozen, table, taylor_options)
}

/// [`taylor_response_with_frozen`] for frozen coefficients whose directions
/// need not be uniform fields. The caller vouches that every direction acts
/// through its frozen Fock and metric coefficients alone.
pub(crate) fn taylor_response_with_sources(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    frozen: &TaylorFrozen,
    table: MultiIndexTable,
    taylor_options: &TaylorResponseOptions,
) -> Result<TaylorResponse> {
    admissible_state(generated)?;
    frozen
        .provenance()
        .require_analytic("arbitrary-order response frozen coefficients")?;
    if frozen.ids().len() != table.directions() {
        return Err(GxtbError::DimensionMismatch {
            context: "arbitrary-order response frozen coefficients".to_string(),
            expected: format!("{} directions", table.directions()),
            actual: format!("{}", frozen.ids().len()),
        });
    }
    let functional = TaylorFunctional::new(
        &generated.electronic_state,
        &generated.scc_potential,
        options,
        table.clone(),
    )?;
    let directions = frozen.ids().to_vec();
    run_recursion(
        generated,
        options,
        Source::Fixed {
            frozen,
            functional: Box::new(functional),
        },
        &directions,
        table,
        taylor_options,
    )
}

/// The Fock / metric / energy source of the recursion: the fixed-geometry
/// split of a field (frozen coefficients plus the density functional), or the
/// geometry-aware nuclear source (one Jet-valued object per order).
enum Source<'s, 'a> {
    Fixed {
        frozen: &'s TaylorFrozen,
        /// Boxed: the functional carries the coefficient tables and is far
        /// larger than the nuclear source's reference.
        functional: Box<TaylorFunctional>,
    },
    Nuclear(&'s NuclearTaylorSource<'a>),
}

/// The recursion proper over a [`Source`] (module docs; `taylor_nuclear` for
/// the pattern source's three replacements).
fn run_recursion(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    mut source: Source<'_, '_>,
    directions: &[PerturbationId],
    table: MultiIndexTable,
    taylor_options: &TaylorResponseOptions,
) -> Result<TaylorResponse> {
    let start = Instant::now();
    taylor_options.solver.validate()?;
    if matches!(source, Source::Nuclear(_)) && table.directions() != 1 {
        return Err(GxtbError::InvalidInput(format!(
            "arbitrary-order response: the nuclear source is a single-direction source, got a {}-direction table",
            table.directions()
        )));
    }
    let (propagator, system) = restricted_system(generated)?;
    let norb = propagator.num_orbitals();
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let eps = propagator.orbital_energies.clone();
    let labels: Vec<String> = directions.iter().map(ToString::to_string).collect();

    let base_density = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| missing("converged density"))?;
    let base_fock = generated
        .electronic_state
        .fock
        .clone()
        .ok_or_else(|| missing("converged Fock"))?;
    if let Source::Fixed { functional, .. } = &mut source {
        functional.set_density(
            &generated.electronic_state,
            &mut generated.scc_potential,
            options,
            0,
            base_density.clone(),
        )?;
    }

    // Order-0 objects.
    let n = table.len();
    let identity_o = occupied_identity(norb, &occupied);
    let mut eps_full = Matrix::zeros(norb, norb);
    for p in 0..norb {
        eps_full[(p, p)] = eps[p];
    }
    let mut rotations: Vec<Matrix> = vec![identity_o.clone(); n];
    let mut fock_mo: Vec<Matrix> = vec![eps_full.clone(); n];
    let mut overlap_mo: Vec<Matrix> = vec![Matrix::identity(norb); n];
    let mut multiplier_mo: Vec<Matrix> = vec![restrict_oo(&eps_full, &occupied); n];
    let mut orders: Vec<TaylorOrder> = Vec::with_capacity(n);
    orders.push(TaylorOrder {
        alpha: table.multi_index(0).to_vec(),
        rotation: identity_o.clone(),
        density: base_density.clone(),
        fock_ao: base_fock.clone(),
        fock_mo: eps_full.clone(),
        overlap_mo: Matrix::identity(norb),
        multiplier_mo: restrict_oo(&eps_full, &occupied),
        energy: 0.0,
        stationarity_defect: 0.0,
        normalization_energy: 0.0,
        solve: None,
        provenance: Provenance::Analytic,
    });
    let mut report = ResponseReport::new();
    let mut solve_converged: Vec<bool> = vec![true; n];
    let mut solve_residual: Vec<f64> = vec![0.0; n];
    let mut solve_iterations: Vec<usize> = vec![0; n];

    for degree in 1..=table.order() {
        // The remainders of this degree depend on the lower degrees only.
        if let Source::Fixed { functional, .. } = &mut source {
            functional.remainders_at_degree(
                &generated.electronic_state,
                &generated.scc_potential,
                degree,
            )?;
        }
        for a in table.degree_range(degree) {
            // 𝔰_α.
            let overlap_ao = match &source {
                Source::Fixed { frozen, .. } => frozen.overlap(a).cloned(),
                Source::Nuclear(nuclear) => nuclear.overlap(a).cloned(),
            };
            overlap_mo[a] = match overlap_ao {
                Some(s) => propagator.fock_to_mo(&s)?,
                None => Matrix::zeros(norb, norb),
            };
            // U_{α,oo} (closed form) and P_α^known.
            let rotation_oo = order_rotation_oo(&propagator, &table, a, &rotations, &overlap_mo)?;
            let density_known = order_density(&propagator, &table, a, &rotations, &rotation_oo)?;
            let fock_known_ao = match &mut source {
                Source::Fixed { frozen, functional } => {
                    let kernel_known = cpscf_analytic_kernel_apply(
                        &generated.electronic_state,
                        &mut generated.scc_potential,
                        options,
                        &density_known,
                    )?;
                    let mut fock_known_ao = kernel_known;
                    fock_known_ao.add_assign(functional.nonlinear_fock(a)?)?;
                    if let Some(frozen_fock) = frozen.fock(a) {
                        fock_known_ao.add_assign(frozen_fock)?;
                    }
                    fock_known_ao
                }
                Source::Nuclear(nuclear) => {
                    // `[F[P^known(t); R(t)]]_a`: the lower coefficients
                    // complete, this one with `U_{α,vo} := 0`
                    // (`taylor_nuclear` module docs). One variable: the
                    // coefficient position IS the degree.
                    if orders.len() != a {
                        return Err(GxtbError::InvalidInput(format!(
                            "arbitrary-order response nuclear recursion: {} completed orders before degree {a}",
                            orders.len()
                        )));
                    }
                    let mut densities: Vec<Matrix> =
                        orders.iter().map(|order| order.density.clone()).collect();
                    densities.push(density_known.clone());
                    let mut coefficients = nuclear.fock_taylor(generated, &densities)?;
                    coefficients.swap_remove(a)
                }
            };
            let fock_known_mo = propagator.fock_to_mo(&fock_known_ao)?;
            let lower = Lower {
                rotations: &rotations,
                fock_mo: &fock_mo,
                overlap_mo: &overlap_mo,
                multiplier_mo: &multiplier_mo,
            };
            let rhs = order_rhs(&propagator, &table, a, &lower, &fock_known_mo)?;
            let amplitudes = Amplitude::from_ov_matrices(&system, &[&rhs])?;
            let label = format!(
                "arbitrary-order response order {} [{}]",
                degree,
                table.describe(a, &labels)
            );
            let solution = {
                let state = &generated.electronic_state;
                let potential = &mut generated.scc_potential;
                let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                    Ok(Density::restricted(cpscf_analytic_kernel_apply(
                        state,
                        potential,
                        options,
                        dp.single()?,
                    )?))
                };
                solver::solve(
                    &system,
                    &mut solver_kernel,
                    &amplitudes,
                    &label,
                    &taylor_options.solver,
                )?
            };
            report.absorb(&solution);
            solve_converged[a] = solution.converged;
            solve_residual[a] = solution.residual;
            solve_iterations[a] = solution.iterations;

            // The completed rotation: closed-form oo + solved vo.
            let solved = solution.amplitudes.to_ov_matrices(&system)?.remove(0);
            let mut rotation = rotation_oo.clone();
            let mut rotation_vo = Matrix::zeros(norb, norb);
            for &v in &virtuals {
                for &i in &occupied {
                    rotation[(v, i)] = solved[(v, i)];
                    rotation_vo[(v, i)] = solved[(v, i)];
                }
            }
            rotations[a] = rotation.clone();
            let density = order_density(&propagator, &table, a, &rotations, &rotation)?;
            // F_α, 𝔉_α, ε_α (after the solve, the design notes the post-solve multiplier).
            let fock_ao = match &mut source {
                Source::Fixed { frozen, functional } => {
                    functional.set_density(
                        &generated.electronic_state,
                        &mut generated.scc_potential,
                        options,
                        a,
                        density.clone(),
                    )?;
                    let mut fock_ao = functional.fock(a)?;
                    if let Some(frozen_fock) = frozen.fock(a) {
                        fock_ao.add_assign(frozen_fock)?;
                    }
                    fock_ao
                }
                Source::Nuclear(_) => {
                    // `F_α = F_α^known + K[P_α − P_α^known]` — the base
                    // kernel on the solved block (`taylor_nuclear`).
                    let mut delta = density.clone();
                    delta.add_scaled_assign(&density_known, -1.0)?;
                    let mut fock_ao = fock_known_ao.clone();
                    fock_ao.add_assign(&cpscf_analytic_kernel_apply(
                        &generated.electronic_state,
                        &mut generated.scc_potential,
                        options,
                        &delta,
                    )?)?;
                    fock_ao
                }
            };
            fock_mo[a] = propagator.fock_to_mo(&fock_ao)?;
            let lower = Lower {
                rotations: &rotations,
                fock_mo: &fock_mo,
                overlap_mo: &overlap_mo,
                multiplier_mo: &multiplier_mo,
            };
            multiplier_mo[a] = order_multiplier(&propagator, &table, a, &lower)?;

            // E_α (module docs; the functional on the complete coefficients
            // for the pattern source, `taylor_nuclear`).
            let energy = match &source {
                Source::Fixed { frozen, functional } => {
                    let mut energy = frozen.energy(a) + functional.energy(a)?;
                    for (b, c) in table.pairs_summing_to(a) {
                        if b == 0 || c == 0 {
                            continue;
                        }
                        if let Some(frozen_fock) = frozen.fock(b) {
                            energy += frozen_fock.trace_product(&orders[c].density)?;
                        }
                    }
                    energy
                }
                Source::Nuclear(nuclear) => {
                    let mut densities: Vec<Matrix> =
                        orders.iter().map(|order| order.density.clone()).collect();
                    densities.push(density.clone());
                    nuclear.energy_taylor(generated, &densities)?[a]
                }
            };
            // `Tr(F₀ δP)` of the solved and of the closed-form blocks (the
            // functional's first-order energy is this trace).
            let stationarity_defect =
                base_fock.trace_product(&first_variation_density(&propagator, &rotation_vo)?)?;
            let normalization_energy =
                base_fock.trace_product(&first_variation_density(&propagator, &rotation_oo)?)?;

            // Provenance: the fold over every β ≤ α.
            let mut converged = true;
            let mut residual = 0.0_f64;
            let mut iterations = 0usize;
            for b in 1..=a {
                let below = table
                    .multi_index(b)
                    .iter()
                    .zip(table.multi_index(a).iter())
                    .all(|(x, y)| x <= y);
                if below {
                    converged &= solve_converged[b];
                    residual = residual.max(solve_residual[b]);
                    iterations += solve_iterations[b];
                }
            }
            orders.push(TaylorOrder {
                alpha: table.multi_index(a).to_vec(),
                rotation,
                density,
                fock_ao,
                fock_mo: fock_mo[a].clone(),
                overlap_mo: overlap_mo[a].clone(),
                multiplier_mo: multiplier_mo[a].clone(),
                energy,
                stationarity_defect,
                normalization_energy,
                solve: Some(SolveSummary {
                    perturbation: solution.perturbation.clone(),
                    residual: solution.residual,
                    iterations: solution.iterations,
                    converged: solution.converged,
                }),
                provenance: Provenance::from_convergence(converged, residual, iterations),
            });
        }
    }
    report.emit();
    Ok(TaylorResponse {
        directions: directions.to_vec(),
        table,
        solve_count: n - 1,
        converged: report.converged,
        warnings: report.warnings.clone(),
        report,
        orders,
        wall_time: start.elapsed(),
    })
}

/// The restricted propagator and response system of a converged state (the
/// same construction `assembly_2np1::restricted_system` uses).
fn restricted_system(
    generated: &GeneratedScfState,
) -> Result<(OccVirtResponsePropagator, ResponseSystem<f64>)> {
    let state = &generated.electronic_state;
    crate::hessian::cpscf::refuse_smeared_reference(
        state,
        "the arbitrary-order Taylor-mode (arbitrary-order response) response",
    )?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::response::assembly_2np1::{
        second_order_multiplier, second_order_multiplier_from_rows,
    };
    use crate::response::second_order::{FirstOrderLeg, SecondOrderRhs};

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

    fn random_symmetric(n: usize, seed: u64, scale: f64) -> Matrix {
        let m = random_matrix(n, seed, scale);
        let mut s = m.transpose();
        s.add_assign(&m).expect("symmetrize");
        s.scaled(0.5)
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

    /// A synthetic propagator: 3 occupied, 4 virtual, random orthogonal-ish
    /// coefficients (the RHS algebra never uses `C`, only `ε` and `f`).
    fn toy_propagator() -> OccVirtResponsePropagator {
        let n_occ = 3;
        let n = 7;
        OccVirtResponsePropagator {
            orbital_coefficients: Matrix::identity(n),
            orbital_energies: vec![-1.1, -0.8, -0.5, 0.2, 0.45, 0.9, 1.3],
            occupations: (0..n).map(|i| if i < n_occ { 2.0 } else { 0.0 }).collect::<Vec<_>>().into(),
        }
    }

    /// `U_{·o}` with the closed-form oo block and a random vo block.
    fn rotation(propagator: &OccVirtResponsePropagator, seed: u64, s: &Matrix) -> Matrix {
        let n = propagator.num_orbitals();
        let occupied = propagator.occupied_indices();
        let raw = random_matrix(n, seed, 0.3);
        let mut u = Matrix::zeros(n, n);
        for &i in &occupied {
            for &j in &occupied {
                u[(i, j)] = -0.5 * s[(i, j)];
            }
        }
        for &a in propagator.virtuals() {
            for &i in &occupied {
                u[(a, i)] = raw[(a, i)];
            }
        }
        u
    }

    /// design §4b (ii) at the RHS level, on SYNTHETIC metric-moving legs: the
    /// order-(1,1) right-hand side of the recursion equals
    /// `SecondOrderRhs::fixed_projector` term for term (random `𝔉^a, 𝔉^b, 𝔰^a,
    /// 𝔰^b, 𝔰^{(ab)}`, random vo amplitudes, the closed-form oo blocks), and
    /// the order-(1,1) multiplier equals `second_order_multiplier_from_rows`
    /// AND the Hermitian `second_order_multiplier`.
    #[test]
    fn order_two_rhs_is_the_fixed_projector_rhs() {
        let propagator = toy_propagator();
        let n = propagator.num_orbitals();
        let eps = propagator.orbital_energies.clone();
        let occupied = propagator.occupied_indices();
        let s_a = random_symmetric(n, 11, 0.2);
        let s_b = random_symmetric(n, 13, 0.25);
        let s_ab = random_symmetric(n, 17, 0.18);
        let f_a = random_symmetric(n, 19, 0.4);
        let f_b = random_symmetric(n, 23, 0.35);
        let f_ab_known = random_symmetric(n, 29, 0.3);
        let u_a = rotation(&propagator, 31, &s_a);
        let u_b = rotation(&propagator, 37, &s_b);
        let leg_a = FirstOrderLeg::new(
            &propagator,
            PerturbationId::ElectricField { axis: 0 },
            u_a.clone(),
            f_a.clone(),
            s_a.clone(),
            Matrix::zeros(n, n),
        )
        .expect("leg a");
        let leg_b = FirstOrderLeg::new(
            &propagator,
            PerturbationId::ElectricField { axis: 1 },
            u_b.clone(),
            f_b.clone(),
            s_b.clone(),
            Matrix::zeros(n, n),
        )
        .expect("leg b");
        let reference =
            SecondOrderRhs::fixed_projector(&propagator, &leg_a, &leg_b, &s_ab, &f_ab_known)
                .expect("fixed projector");

        // The recursion's lower-order lists for D = 2, order 2: [0, a, b, aa, ab, bb].
        let table = MultiIndexTable::new(2, 2).unwrap();
        let ab = table.index_of(&[1, 1]).unwrap();
        let mut eps_full = Matrix::zeros(n, n);
        for p in 0..n {
            eps_full[(p, p)] = eps[p];
        }
        let identity_o = occupied_identity(n, &occupied);
        let mut rotations = vec![identity_o.clone(); table.len()];
        let mut fock_mo = vec![eps_full.clone(); table.len()];
        let mut overlap_mo = vec![Matrix::identity(n); table.len()];
        let mut multiplier_mo = vec![restrict_oo(&eps_full, &occupied); table.len()];
        rotations[1] = u_a.clone();
        rotations[2] = u_b.clone();
        fock_mo[1] = f_a.clone();
        fock_mo[2] = f_b.clone();
        overlap_mo[1] = s_a.clone();
        overlap_mo[2] = s_b.clone();
        overlap_mo[ab] = s_ab.clone();
        multiplier_mo[1] = leg_a.multiplier_mo.clone();
        multiplier_mo[2] = leg_b.multiplier_mo.clone();
        // The first-order multipliers of the legs must be what the recursion
        // itself produces at order 1 (rows form).
        for (i, leg) in [(1usize, &leg_a), (2usize, &leg_b)] {
            let lower = Lower {
                rotations: &rotations,
                fock_mo: &fock_mo,
                overlap_mo: &overlap_mo,
                multiplier_mo: &multiplier_mo,
            };
            let mine = order_multiplier(&propagator, &table, i, &lower).expect("ε_1");
            let worst = max_abs_difference(&mine, &leg.multiplier_mo);
            assert!(worst <= 1.0e-15, "order-1 multiplier: {worst:e}");
        }
        let lower = Lower {
            rotations: &rotations,
            fock_mo: &fock_mo,
            overlap_mo: &overlap_mo,
            multiplier_mo: &multiplier_mo,
        };
        let mine = order_rhs(&propagator, &table, ab, &lower, &f_ab_known).expect("rhs");
        let worst = max_abs_difference(&mine, &reference);
        eprintln!(
            "arbitrary-order response order-(1,1) RHS vs SecondOrderRhs::fixed_projector: {worst:.3e} (scale {:.3e})",
            reference.max_abs()
        );
        assert!(reference.max_abs() > 1.0e-2, "vacuous fixture");
        assert!(worst <= 1.0e-14, "RHS mismatch {worst:e}");

        // The (1,1) closed-form oo block is −½T^{(ab)}_oo.
        let u_ab_oo = order_rotation_oo(&propagator, &table, ab, &rotations, &overlap_mo).unwrap();
        let t_ab = ParallelTransport::second_order::<f64>(&s_ab, &u_a, &u_b, &s_a, &s_b).unwrap();
        let t_oo = ParallelTransport::second_order_occupied::<f64>(&t_ab, &occupied);
        let mut expected = Matrix::zeros(n, n);
        for (r, &i) in occupied.iter().enumerate() {
            for (c, &j) in occupied.iter().enumerate() {
                expected[(i, j)] = t_oo[(r, c)];
            }
        }
        let worst_oo = max_abs_difference(&u_ab_oo, &expected);
        assert!(worst_oo <= 1.0e-15, "U_(1,1),oo vs −½T^(ab): {worst_oo:e}");

        // The (1,1) multiplier: rows form == assembly_2np1's rows form, and
        // the Hermitian form to the toy's own consistency (which is exact
        // here only if the vo rows satisfy their equations; assert the ROWS
        // agreement exactly and report the Hermitian one).
        let mut u_ab = u_ab_oo.clone();
        let raw = random_matrix(n, 41, 0.3);
        for &a in propagator.virtuals() {
            for &i in &occupied {
                u_ab[(a, i)] = raw[(a, i)];
            }
        }
        rotations[ab] = u_ab.clone();
        let f_ab_full = random_symmetric(n, 43, 0.3);
        fock_mo[ab] = f_ab_full.clone();
        let lower = Lower {
            rotations: &rotations,
            fock_mo: &fock_mo,
            overlap_mo: &overlap_mo,
            multiplier_mo: &multiplier_mo,
        };
        let mine = order_multiplier(&propagator, &table, ab, &lower).expect("ε_(1,1)");
        let rows = second_order_multiplier_from_rows(
            &propagator,
            &leg_a,
            &leg_b,
            &u_ab,
            &f_ab_full,
            &s_ab,
        )
        .unwrap();
        let hermitian =
            second_order_multiplier(&propagator, &leg_a, &leg_b, &u_ab, &f_ab_full).unwrap();
        let worst_rows = max_abs_difference(&mine, &rows);
        let worst_hermitian = max_abs_difference(&mine, &hermitian);
        eprintln!(
            "arbitrary-order response order-(1,1) multiplier vs rows form: {worst_rows:.3e}; vs Hermitian form \
             (random legs, not stationary): {worst_hermitian:.3e}"
        );
        assert!(rows.max_abs() > 1.0e-2, "vacuous multiplier");
        assert!(
            worst_rows <= 1.0e-14,
            "multiplier (rows) mismatch {worst_rows:e}"
        );
    }

    /// `T_α` at α = 2e_a (pure direction, Taylor normalization) is ½ of the
    /// derivative-normalized `T^{(aa)}` — the kernel-hierarchy check factor.
    #[test]
    fn pure_direction_normalization_carries_the_taylor_half() {
        let propagator = toy_propagator();
        let n = propagator.num_orbitals();
        let s_a = random_symmetric(n, 51, 0.2);
        let s_aa = random_symmetric(n, 53, 0.18);
        let u_a = rotation(&propagator, 57, &s_a);
        let table = MultiIndexTable::new(1, 2).unwrap();
        let aa = table.index_of(&[2]).unwrap();
        let identity_o = occupied_identity(n, &propagator.occupied_indices());
        let rotations = vec![identity_o, u_a.clone(), Matrix::zeros(n, n)];
        // 𝔰_(2) = ½ 𝔰^{(aa)} (Taylor).
        let overlap_mo = vec![Matrix::identity(n), s_a.clone(), s_aa.scaled(0.5)];
        let u_oo = order_rotation_oo(&propagator, &table, aa, &rotations, &overlap_mo).expect("oo");
        let t_aa = ParallelTransport::second_order::<f64>(&s_aa, &u_a, &u_a, &s_a, &s_a).unwrap();
        let occupied = propagator.occupied_indices();
        let t_oo = ParallelTransport::second_order_occupied::<f64>(&t_aa, &occupied);
        let mut worst = 0.0_f64;
        for (r, &i) in occupied.iter().enumerate() {
            for (c, &j) in occupied.iter().enumerate() {
                worst = worst.max((2.0 * u_oo[(i, j)] - t_oo[(r, c)]).abs());
            }
        }
        assert!(t_oo.max_abs() > 1.0e-3, "vacuous fixture");
        assert!(worst <= 1.0e-15, "2·U_(2),oo vs −½T^(aa)_oo: {worst:e}");
    }
}
