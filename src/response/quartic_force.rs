// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic QUARTIC force constants `Φ_abcd = ∂⁴E/∂R_a∂R_b∂R_c∂R_d` of a
//! molecule by the `2n+2` assembly on four NUCLEAR legs — the closed shell
//! here, an open shell through [`super::quartic_force_uhf`] (the same
//! engine spin block by spin block, reached by the dispatch of
//! [`analytic_fourth_derivatives_along`], so every entry point of this
//! module serves both) —
//! (theory §6; design §5 (the 2n+1/2n+2 assembly), the §13 "quartic FC" row). The observable design §13 lists
//! with "`U^{(RR)}` pairs" — the nuclear second-order response opened by the frozen Fock Hessian Jet
//! (`JetFrozenAdapter::fock([R, R])`).
//!
//! # What is assembled
//!
//! `assembly_2np2::fourth_derivative` implements theory §6's `|Λ| = 0` line
//! (`h`, the six `g[P^{(ij)}_UU, P^k, P^l]`, the three `⟨P^{(ij)}_UU, K[P^{(kl)}_UU]⟩`)
//! and the three pairing functionals `ρ^{(kl)}(x^{(ij)})` in their
//! frozen-free form. Every term that carries an explicit nuclear derivative
//! of the model — the `|Λ| ≥ 1` lines of §6.2, the constraint traces with
//! `S^{(a)}…S^{(abcd)}`, and the frozen pieces of §6.3 — is a Taylor
//! coefficient of the density-Jet frozen functional (`strain_frozen`,
//! The generic frozen-energy engine) on a Route-A seed of the coordinates involved, read off here per
//! quadruple ([`NuclearFrozenScalars`]):
//!
//! ```text
//!   E^{(abcd)}_frozen − Tr(W S^{(abcd)})            = [t_a t_b t_c t_d]                     (Jet<4,4,70>, the base (P, W))
//!   Tr(F^{(abc)} P^d)                                = [t_a t_b t_c s],  P(s) = P + s P^d    (Jet<4,4,70>)
//!   Tr(S^{(abc)} W^d)                                = the raw-overlap builder's contraction with W^d
//!   ⟨P^c, F^{(ab)}_P[P^d]⟩,  Tr(F^{(ab)} P^{(cd)}_UU) = [t_a t_b s u], [t_a t_b v],
//!                                                      P = P + sP^c + uP^d + vP^{(cd)}_UU     (Jet<5,4,126>)
//!   Tr(S^{(ab)} W^{(cd)}_UU)                         = S^{(ab)} (the pair's frozen overlap) · W_UU
//!   g^{(a)}[P^b,P^c,P^d]                             = [t_a s u v]                           (Jet<4,4,70>)
//!   ⟨P^{(bc)}_UU, F^{(a)}_P[P^d]⟩                     = [t_a s u]                             (Jet<3,3,20>)
//!   Tr(S^{(a)} W^{(bcd)}_ΛUU)                        = S^{(a)} (the state's overlap derivative) · W_ΛUU
//!   pairing: Tr(F^{(kl)}P^δ), ⟨P^δ, F^{(k)}_P[P^l]⟩, ⟨P^δ, F^{(l)}_P[P^k]⟩ = [t_k t_l s], [t_k s u], [t_l s v]
//!                                                      P = P + sP^δ + uP^l + vP^k            (Jet<5,3,56>)
//!            − Tr(S^{(kl)}W^δ) − Tr(S^{(k)}W^{(lδ)}_UU) − Tr(S^{(l)}W^{(kδ)}_UU)
//! ```
//!
//! with `W^d`, `W^{(cd)}_UU`, `W^δ`, `W^{(lδ)}_UU` the energy-weighted
//! objects of theory §4 (`assembly_2np1`'s cores) and
//! `W^{(bcd)}_ΛUU = C Σ_{perm} U^z f ε^y_o U^{xᵀ} Cᵀ`.
//!
//! # Cost and shape
//!
//! `3N` first-order legs, one second-order pair per distinct unordered
//! coordinate pair a requested quadruple touches (six per quadruple; at
//! most `3N(3N+1)/2`), and per quadruple ~30 frozen-functional evaluations
//! of orders 3–4. The value is assembled in the SLOT ORDER given — nothing
//! is symmetrized; a caller measures the permutation asymmetry by asking
//! for a quadruple twice in different orders (the gate does).
//!
//! # Mixed slots
//!
//! [`analytic_fourth_derivatives_along`] takes SLOTS ([`Slot`]): a
//! displacement pattern or a uniform-field axis. Field legs are the
//! production field CPHF (`static_polarizability_and_response`), `(R, F)`
//! pairs read `F^{(RF)}_frozen` from the adapter's mixed field-geometry
//! table, `(F, F)` pairs are the proven zeros, and every frozen scalar is
//! the same density-Jet functional seeded on the slot directions — the
//! field enters it through its `external_field` sector, so a field slot is
//! read exactly like a nuclear one (`S^{(F)} = 0`, `W^F` from its leg). The
//! hyper-Raman derivatives `∂β/∂R = −Φ(R, F, F, F)` (`response::hyper_raman`)
//! are the first consumer.
//!
//! # Patterns
//!
//! [`analytic_quartic_force_constants_along`] takes displacement PATTERNS
//! (one 3-vector per atom each) instead of coordinates: `r → r⁰ + Σ_i t_i v_i`
//! and `Φ = ∂⁴E/∂t_a∂t_b∂t_c∂t_d`. A mass-weighted normal mode `L/√m` gives
//! the quartic constant in the normal-coordinate units VPT2 uses
//! (`Eh·amu⁻²·bohr⁻⁴`), and the semi-diagonal set `Φ_iijj` then costs
//! `nmodes(nmodes+1)/2` pair solves instead of the full Cartesian tensor.
//! Every leg object is linear in the perturbation, so a pattern's leg is
//! the linear combination of the Cartesian legs; its second-order and
//! frozen objects are the Jet engines seeded on the pattern
//! ([`PerturbationId::NuclearPattern`]). A unit pattern keeps its Cartesian
//! identity and its bit-identical path, so the Cartesian entry point is
//! exactly this engine on the `3N` unit patterns.
//!
//! # Periodic cells (Γ, BvK) — the periodic frozen-kernel Jet
//!
//! A closed-shell cell with NUCLEAR slots only takes the SAME engine: the
//! Route-A seed is periodic (the periodic Jet seed), the density-Jet frozen functional carries
//! every sector with its images and Ewald parts, the frozen pair objects
//! `F^{(ab)}_frozen` and `F^{(a)}_P[P^b]` come from the periodic frozen-kernel
//! Jet (`response::kernel_jet`, the periodic frozen-kernel Jet), and the legs and pairs are the periodic
//! Γ CPHF. The quadruples then index the BvK supercell's coordinates, which
//! is the commensurate-q content of design §13's `Φ⁽⁴⁾(q)` row
//! (`phonon::quartic::periodic_quartic_force_constants_analytic` reshapes it
//! into the home-row export).
//!
//! As for the cubic tensor, every ingredient is analytic under PBC since
//! the periodic AES F_R ledger item closed; under the `DIAG_PERIODIC_AES_FR_FD` A/B
//! switch the AES `F_R` rows of the first-order legs are the retired
//! cell-preserving finite-difference rows again, and the result says so —
//! `provenance` is `FiniteDifference` and a `WARNING [provenance]` line
//! names the rows (`cubic_force::periodic_aes_fd_rows`, the same rule).
//!
//! # Open shells
//!
//! An open-shell MOLECULE (the open-shell frozen-kernel engine, fourth increment) and an open-shell Γ
//! CELL (the periodic open-shell response) route to the per-spin engine
//! (`quartic_force_uhf`): per-spin legs on the coupled UCPHF, per-spin
//! second-order pairs on the per-spin frozen pair objects (the
//! frozen-kernel Jet's per-spin entry, which carries the open-shell cell
//! since the periodic open-shell response), the open-shell density-Jet functional on the periodic seed.
//! The cell's gate is `tests/analytic_open_shell_periodic.rs`: `Φ_abc,d`
//! of the NH₂ doublet in a compact sheared cell against the Richardson
//! difference of the open-shell PERIODIC analytic cubic constants along
//! `d` — which exercises exactly the two objects the cell was refused for,
//! the unrestricted frozen functional under the image sums and the
//! per-spin second-order pairs on a periodic reference.
//!
//! # Refusals
//! A field slot on a cell (the periodic electric-field response: the periodic field is `d/dk`), a STRAIN
//! slot on an open shell (the periodic open-shell response: the open-shell strain response), a state the
//! frozen functional or the frozen-kernel Jet refuse (solvation, an
//! external field, a non-unified exchange), an unconverged response
//! unless `assembly.allow_unconverged`.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, cpscf_analytic_kernel_apply};
use crate::integrals::GeneratedScfOptions;
use crate::jet::builder::{JetDirections, MaterializeMask, MatrixKind, contract};
use crate::jet::seed::Direction;
use crate::matrix::Matrix;
use crate::molecule::Molecule;

use super::assembly_2np1::{
    AssemblyOptions, SolveStatus, energy_weighted_first_core, energy_weighted_uu_core,
    first_order_energy_weighted_density, nuclear_first_order_legs, restricted_system,
    scale_columns, second_order_pair_objects, to_ao,
};
use super::assembly_2np2::{
    FourthOrderFrozen, NuclearFrozenScalars, PAIRINGS, SLOT_PAIRS, UuBlock, VariationObjects,
    fourth_derivative,
};
use super::fourth_kernel::restricted_h_trilinear;
use super::observables::PerturbationKind;
use super::perturbation::{
    JetFrozenAdapter, MixedFieldGeometry, PerturbationId, Provenance, ResponseContext,
    unit_pattern_coordinate,
};
use super::polarizability::static_polarizability_and_response_with_config;
use super::second_order::field_first_order_legs_from_parts;
use super::second_order::{FirstOrderLeg, frozen_pair_objects, second_order_pair_response};
use super::solver_config::ResponseSolverConfig;
use super::strain_frozen::FrozenContext;
use super::third_derivative::restricted_g_bilinear;

/// Options of the analytic quartic force constants.
#[derive(Clone, Debug, Default)]
pub struct AnalyticQuarticOptions {
    /// The response solver of the legs and the pairs.
    pub solver: ResponseSolverConfig,
    /// The assembly policy (unconverged responses refuse by default).
    pub assembly: AssemblyOptions,
}

/// The analytic quartic force constants of the requested quadruples.
#[derive(Clone, Debug)]
pub struct AnalyticQuarticForceConstants {
    /// The quadruples, in the order requested (slot order = evaluation
    /// order): Cartesian coordinates for
    /// [`analytic_quartic_force_constants`], pattern indices for
    /// [`analytic_quartic_force_constants_along`].
    pub quadruples: Vec<[usize; 4]>,
    /// `Φ_abcd` per quadruple, assembled in its slot order — `Eh/bohr⁴` on
    /// Cartesian coordinates, `Eh` per unit⁴ of the pattern variables
    /// otherwise.
    pub values: Vec<f64>,
    /// The CPHF solves of the legs (`3N`).
    pub leg_solves: usize,
    /// The second-order pair solves (one per distinct unordered pair used).
    pub pair_solves: usize,
    /// Every leg and pair solve converged (design §2.2).
    pub converged: bool,
    /// The largest relative residual over those solves.
    pub max_residual: f64,
    /// [`Provenance::Analytic`], the unconverged marker, or
    /// `FiniteDifference` when the periodic AES `F_R` rows of the legs are
    /// the retired ledger-row finite-difference rows (module docs).
    pub provenance: Provenance,
    /// The `WARNING [cpscf]` / `WARNING [provenance]` lines of the run.
    pub warnings: Vec<String>,
}

impl AnalyticQuarticForceConstants {
    /// The largest `|Φ|`.
    pub fn max_abs(&self) -> f64 {
        self.values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    }
}

/// The default budget (MiB) for the transient Jet work matrices of the
/// frozen pair objects and the quadruples that run at once;
/// `GXTB_FROZEN_PARALLEL_BUDGET_MIB` overrides it.
const FROZEN_PARALLEL_BUDGET_MIB: usize = 2048;

/// Bytes per AO pair `(μ, ν)` one quadruple's frozen evaluations hold at
/// their peak: about a dozen `nao × nao` matrices of the widest Jet the
/// quadruple evaluates (`Jet<5, 4, 126>`, 1008 bytes an entry — the overlap,
/// the density Jet, `H0` and the staged exchange products).
pub(crate) const QUADRUPLE_WORK_BYTES_PER_AO_PAIR: usize = 16 * 1024;

/// Bytes per AO pair one frozen pair object holds at its peak: the
/// frozen-kernel Jet's `Jet<3, 3, 20>` Fock channels (160 bytes an entry,
/// a few dozen matrices).
pub(crate) const FROZEN_PAIR_WORK_BYTES_PER_AO_PAIR: usize = 8 * 1024;

/// How many independent quartic work items (frozen pair objects,
/// quadruples) run at once: the budget over one item's work bytes
/// (`bytes_per_ao_pair · nao²`), at least one, at most the pool's thread
/// count.
pub(crate) fn frozen_parallel_concurrency(nao: usize, bytes_per_ao_pair: usize) -> usize {
    let budget = crate::diagnostics::env_parse_or(
        "GXTB_FROZEN_PARALLEL_BUDGET_MIB",
        FROZEN_PARALLEL_BUDGET_MIB,
    )
    .saturating_mul(1024 * 1024);
    let per_item = nao.saturating_mul(nao).saturating_mul(bytes_per_ao_pair);
    (budget / per_item.max(1)).clamp(1, rayon::current_num_threads().max(1))
}

/// `f` over `items` in parallel, `concurrency` at a time, the results in item
/// order; the error returned is the FIRST in item order — exactly what the
/// serial `items.iter().map(f).collect::<Result<Vec<_>>>()` returns, since
/// every item is computed by the same code whatever the schedule.
pub(crate) fn ordered_parallel_map<T, R, F>(items: &[T], concurrency: usize, f: F) -> Result<Vec<R>>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> Result<R> + Sync,
{
    use rayon::prelude::*;
    let mut out = Vec::with_capacity(items.len());
    for chunk in items.chunks(concurrency.max(1)) {
        let solved: Vec<Result<R>> = chunk.par_iter().map(&f).collect();
        for value in solved {
            out.push(value?);
        }
    }
    Ok(out)
}

/// One distinct unordered coordinate pair, completed: the second-order
/// objects, its `P^{(ij)}_UU` block, its variation `x^{(ij)}`, its frozen
/// overlap `S^{(ij)}` and `W^{(ij)}_UU`.
struct PairData {
    uu: UuBlock,
    variation: VariationObjects,
    overlap: Matrix,
    w_uu: Matrix,
}

/// `Φ_abcd` for every requested quadruple of Cartesian coordinates
/// (`3·atom + axis`) of a molecule (module docs; an open shell routes to the
/// per-spin engine): the pattern
/// engine on the `3N` unit patterns.
///
/// # Errors
/// The refusals of the module docs, an index outside `0..3N`, an empty
/// request, any solver or frozen-functional error.
pub fn analytic_quartic_force_constants(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticQuarticOptions,
    quadruples: &[[usize; 4]],
) -> Result<AnalyticQuarticForceConstants> {
    let nat = molecule.len();
    let ndof = 3 * nat;
    for q in quadruples {
        if q.iter().any(|&c| c >= ndof) {
            return Err(GxtbError::InvalidInput(format!(
                "analytic quartic force constants: quadruple {q:?} is outside 0..{ndof}"
            )));
        }
    }
    let patterns: Vec<Vec<[f64; 3]>> = (0..ndof).map(|dof| unit_pattern(nat, dof)).collect();
    analytic_quartic_force_constants_along(
        calculator,
        molecule,
        scf_options,
        options,
        &patterns,
        quadruples,
    )
}

/// Assemble the canonical Cartesian entries and then their requested
/// independent reorderings, using the same prepared response for every batch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn visit_cartesian_quartic(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticQuarticOptions,
    home: usize,
    second: usize,
    reordered: &[[usize; 4]],
    sink: &mut dyn FnMut([usize; 4], f64) -> Result<()>,
) -> Result<QuarticEvaluation> {
    crate::response::solvent_smoothness::warn_higher_derivatives(
        scf_options,
        crate::response::solvent_smoothness::NuclearOrder::Fourth,
    );
    let nat = molecule.len();
    let ndof = 3 * nat;
    let patterns: Vec<_> = (0..ndof).map(|dof| unit_pattern(nat, dof)).collect();
    if scf_options.solvation.as_ref().is_some_and(|s| s.cpcmx.is_some()) {
        let requests: Vec<_> = canonical_quartic_indices(home, second, ndof)
            .chain(reordered.iter().copied())
            .collect();
        let (values, leg_solves, max_residual) =
            crate::solvation::cpcmx_post::mixed_nuclear_derivatives(
                calculator, molecule, scf_options, &patterns, &requests, &options.solver,
            )?;
        for (request, value) in requests.into_iter().zip(values) {
            sink(request, value)?;
        }
        return Ok(QuarticEvaluation {
            leg_solves,
            pair_solves: 0,
            converged: true,
            max_residual,
            provenance: Provenance::Analytic,
            warnings: Vec::new(),
        });
    }

    visit_fourth_derivatives(
        calculator, molecule, scf_options, options, &patterns,
        QuarticRequests::Cartesian { home, second, ndof, reordered },
        &mut |slots, value| {
            let q = slots.map(|slot| {
                let Slot::Pattern(index) = slot else { unreachable!("Cartesian request") };
                index
            });
            sink(q, value)
        },
    )
}

/// The unit pattern of one Cartesian coordinate.
fn unit_pattern(nat: usize, dof: usize) -> Vec<[f64; 3]> {
    let mut pattern = vec![[0.0; 3]; nat];
    pattern[dof / 3][dof % 3] = 1.0;
    pattern
}

/// `Σ_a v_a M_a` over the non-zero entries of a pattern; the column itself
/// (a clone) for a unit pattern.
pub(crate) fn combine_columns(columns: &[Matrix], pattern: &[[f64; 3]]) -> Result<Matrix> {
    combine_columns_by(|coordinate| columns.get(coordinate), pattern)
}

fn combine_columns_by<'a>(
    column: impl Fn(usize) -> Option<&'a Matrix>,
    pattern: &[[f64; 3]],
) -> Result<Matrix> {
    if let Some(coordinate) = unit_pattern_coordinate(pattern) {
        return column(coordinate).cloned().ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "analytic quartic force constants: no column for coordinate {coordinate}"
            ))
        });
    }
    let first = column(0).ok_or_else(|| {
        GxtbError::InvalidInput("analytic quartic force constants: no columns".to_string())
    })?;
    let mut sum = Matrix::zeros(first.nrows(), first.ncols());
    for (atom, shift) in pattern.iter().enumerate() {
        for (axis, &weight) in shift.iter().enumerate() {
            if weight == 0.0 {
                continue;
            }
            let column = column(3 * atom + axis).ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "analytic quartic force constants: no column for coordinate {}",
                    3 * atom + axis
                ))
            })?;
            sum.add_scaled_assign(column, weight)?;
        }
    }
    Ok(sum)
}

/// The first-order legs of the patterns from the `3N` Cartesian legs: the
/// Cartesian set itself when the patterns ARE the unit patterns in order
/// (no copy), otherwise per pattern the clone of a unit pattern's leg or the
/// linear combination of the Cartesian legs (every block of a leg is linear
/// in the perturbation, the multiplier `ε^v_o = [𝔉^v + U^{vᴴ}ε + εU^v]_oo`
/// included).
pub(crate) fn pattern_legs_from_cartesian(
    cartesian: Vec<FirstOrderLeg>,
    patterns: &[Vec<[f64; 3]>],
    ids: &[PerturbationId],
) -> Result<Vec<FirstOrderLeg>> {
    let ndof = cartesian.len();
    let identity = patterns.len() == ndof
        && patterns
            .iter()
            .enumerate()
            .all(|(dof, pattern)| unit_pattern_coordinate(pattern) == Some(dof));
    if identity {
        return Ok(cartesian);
    }
    let field =
        |pick: fn(&FirstOrderLeg) -> &Matrix, pattern: &[[f64; 3]]| -> Result<Matrix> {
            combine_columns_by(|coordinate| cartesian.get(coordinate).map(pick), pattern)
        };
    let mut legs = Vec::with_capacity(patterns.len());
    for (pattern, &id) in patterns.iter().zip(ids) {
        if let Some(coordinate) = unit_pattern_coordinate(pattern) {
            let mut leg = cartesian.get(coordinate).cloned().ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "analytic quartic force constants: no leg for coordinate {coordinate}"
                ))
            })?;
            leg.id = id;
            legs.push(leg);
            continue;
        }
        legs.push(FirstOrderLeg {
            id,
            rotation: field(|leg| &leg.rotation, pattern)?,
            fock_mo: field(|leg| &leg.fock_mo, pattern)?,
            overlap_mo: field(|leg| &leg.overlap_mo, pattern)?,
            multiplier_mo: field(|leg| &leg.multiplier_mo, pattern)?,
            density: field(|leg| &leg.density, pattern)?,
        });
    }
    Ok(legs)
}

/// One slot of a fourth-derivative request on the mixed engine
/// ([`analytic_fourth_derivatives_along`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Slot {
    /// A displacement pattern: an index into the pattern table.
    Pattern(usize),
    /// A uniform electric field along a Cartesian axis (unit field).
    Field(usize),
    /// A homogeneous strain: a Voigt index `0..6` in the crate's order
    /// (`xx, yy, zz, yz, xz, xy`) read in the ENGINEERING amplitude basis
    /// (`CONV-VOIGT`, [`crate::response::strain_frame::StrainBasis`]). Its
    /// leg is the strain response strain CPHF (`strain_response::strain_first_order_legs`)
    /// and its Jet direction the unit Voigt strain tensor — the SAME amplitude
    /// map `--elastic` and `--toec`/`--foec` use, so a derivative taken on
    /// these slots is comparable to theirs component for component.
    Strain(usize),
}

impl Slot {
    /// The perturbation family of the slot.
    pub fn kind(self) -> PerturbationKind {
        match self {
            Self::Pattern(_) => PerturbationKind::NuclearDisplacement,
            Self::Field(_) => PerturbationKind::ElectricField,
            Self::Strain(_) => PerturbationKind::Strain,
        }
    }
}

pub(crate) fn canonical_quartic_indices(
    home: usize,
    second: usize,
    ndof: usize,
) -> impl Iterator<Item = [usize; 4]> {
    (0..home).flat_map(move |a| {
        (a..second).flat_map(move |b| {
            (b..ndof).flat_map(move |c| (c..ndof).map(move |d| [a, b, c, d]))
        })
    })
}

#[derive(Clone, Copy)]
pub(crate) enum QuarticRequests<'a> {
    Explicit(&'a [[Slot; 4]]),
    Cartesian {
        home: usize,
        second: usize,
        ndof: usize,
        reordered: &'a [[usize; 4]],
    },
}

impl<'a> QuarticRequests<'a> {
    fn iter(self) -> Box<dyn Iterator<Item = [Slot; 4]> + 'a> {
        match self {
            Self::Explicit(requests) => Box::new(requests.iter().copied()),
            Self::Cartesian { home, second, ndof, reordered } => Box::new(
                canonical_quartic_indices(home, second, ndof)
                    .chain(reordered.iter().copied())
                    .map(|q| q.map(Slot::Pattern)),
            ),
        }
    }

    pub(crate) fn uses(self, predicate: impl Fn(Slot) -> bool) -> bool {
        match self {
            Self::Explicit(requests) => requests.iter().flatten().copied().any(predicate),
            Self::Cartesian { .. } => predicate(Slot::Pattern(0)),
        }
    }

    pub(crate) fn unordered_pairs(self) -> Vec<(Slot, Slot)> {
        match self {
            Self::Explicit(requests) => {
                let mut pairs = std::collections::BTreeSet::new();
                for q in requests {
                    for ((i, j), _) in SLOT_PAIRS {
                        pairs.insert((q[i].min(q[j]), q[i].max(q[j])));
                    }
                }
                pairs.into_iter().collect()
            }
            // Every pair occurs with two added home coordinates.
            Self::Cartesian { ndof, .. } => (0..ndof)
                .flat_map(|i| (i..ndof).map(move |j| (Slot::Pattern(i), Slot::Pattern(j))))
                .collect(),
        }
    }

    pub(crate) fn evaluate(
        self,
        concurrency: usize,
        evaluate: impl Fn(&[Slot; 4]) -> Result<f64> + Sync,
        sink: &mut dyn FnMut([Slot; 4], f64) -> Result<()>,
    ) -> Result<usize> {
        use rayon::prelude::*;
        let concurrency = concurrency.max(1);
        let mut requests = self.iter();
        let mut batch = Vec::with_capacity(concurrency);
        let mut values = Vec::with_capacity(concurrency);
        let mut count = 0;
        loop {
            batch.clear();
            batch.extend(requests.by_ref().take(concurrency));
            if batch.is_empty() {
                return Ok(count);
            }
            batch.par_iter().map(&evaluate).collect_into_vec(&mut values);
            for (&q, value) in batch.iter().zip(values.drain(..)) {
                sink(q, value?)?;
            }
            count += batch.len();
        }
    }
}

pub(crate) struct QuarticEvaluation {
    pub(crate) leg_solves: usize,
    pub(crate) pair_solves: usize,
    pub(crate) converged: bool,
    pub(crate) max_residual: f64,
    pub(crate) provenance: Provenance,
    pub(crate) warnings: Vec<String>,
}

/// The analytic fourth derivatives of the requested mixed quadruples
/// ([`analytic_fourth_derivatives_along`]): `Φ = ∂⁴E/∂t_a∂t_b∂t_c∂t_d` in
/// the slot order given, `Eh` per unit⁴ of the slot variables (bohr for a
/// unit pattern, a.u. field for a field axis).
#[derive(Clone, Debug)]
pub struct MixedFourthDerivatives {
    /// The quadruples, in the order requested (slot order = evaluation order).
    pub quadruples: Vec<[Slot; 4]>,
    /// `Φ` per quadruple, assembled in its slot order.
    pub values: Vec<f64>,
    /// The CPHF solves of the legs (`3N` when a pattern is used, `+3` when a
    /// field is).
    pub leg_solves: usize,
    /// The second-order pair solves (one per distinct unordered pair used).
    pub pair_solves: usize,
    /// Every leg and pair solve converged (design §2.2).
    pub converged: bool,
    /// The largest relative residual over those solves.
    pub max_residual: f64,
    /// [`Provenance::Analytic`], the unconverged marker, or `FiniteDifference`
    /// when the periodic AES `F_R` rows of the legs are the retired ledger-row
    /// finite-difference rows (module docs).
    pub provenance: Provenance,
    /// The `WARNING [provenance]` line of a periodic run whose legs read the
    /// retired the periodic AES F_R rows (the unconverged verdict travels in `converged` /
    /// `provenance` and is narrated by the report).
    pub warnings: Vec<String>,
}

impl MixedFourthDerivatives {
    /// The largest `|Φ|`.
    pub fn max_abs(&self) -> f64 {
        self.values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    }
}

/// `Φ(v_a, v_b, v_c, v_d) = ∂⁴E/∂t_a∂t_b∂t_c∂t_d` along four displacement
/// PATTERNS `r → r⁰ + Σ_i t_i v_i` (module docs, "Patterns"). Each
/// quadruple names four indices into `patterns`; a mass-weighted normal
/// mode `L/√m` as a pattern gives the constant in normal-coordinate units.
/// The mixed engine on pattern slots only.
///
/// # Errors
/// The refusals of the module docs, a pattern of the wrong length or with a
/// non-finite entry, an index outside `patterns`, an empty request, any
/// solver or frozen-functional error.
pub fn analytic_quartic_force_constants_along(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticQuarticOptions,
    patterns: &[Vec<[f64; 3]>],
    quadruples: &[[usize; 4]],
) -> Result<AnalyticQuarticForceConstants> {
    crate::response::solvent_smoothness::warn_higher_derivatives(
        scf_options,
        crate::response::solvent_smoothness::NuclearOrder::Fourth,
    );
    if scf_options
        .solvation
        .as_ref()
        .is_some_and(|s| s.cpcmx.is_some())
    {
        let (values, leg_solves, max_residual) =
            crate::solvation::cpcmx_post::mixed_nuclear_derivatives(
                calculator,
                molecule,
                scf_options,
                patterns,
                quadruples,
                &options.solver,
            )?;
        return Ok(AnalyticQuarticForceConstants {
            quadruples: quadruples.to_vec(),
            values,
            leg_solves,
            pair_solves: 0,
            converged: true,
            max_residual,
            provenance: Provenance::Analytic,
            warnings: Vec::new(),
        });
    }
    for q in quadruples {
        if q.iter().any(|&c| c >= patterns.len()) {
            return Err(GxtbError::InvalidInput(format!(
                "analytic quartic force constants: quadruple {q:?} names a pattern outside 0..{}",
                patterns.len()
            )));
        }
    }
    let slots: Vec<[Slot; 4]> = quadruples
        .iter()
        .map(|q| {
            [
                Slot::Pattern(q[0]),
                Slot::Pattern(q[1]),
                Slot::Pattern(q[2]),
                Slot::Pattern(q[3]),
            ]
        })
        .collect();
    let mixed = analytic_fourth_derivatives_along(
        calculator,
        molecule,
        scf_options,
        options,
        patterns,
        &slots,
    )?;
    Ok(AnalyticQuarticForceConstants {
        quadruples: quadruples.to_vec(),
        values: mixed.values,
        leg_solves: mixed.leg_solves,
        pair_solves: mixed.pair_solves,
        converged: mixed.converged,
        max_residual: mixed.max_residual,
        provenance: mixed.provenance,
        warnings: mixed.warnings,
    })
}

/// `Φ_abcd` for every `a ≤ b ≤ c ≤ d` quadruple WITHIN a subset of the
/// Cartesian coordinates — the quartic sibling of
/// [`super::cubic_force::analytic_cubic_force_constants_block`].
///
/// The subset is sorted and de-duplicated, the quadruples are enumerated in
/// `a ≤ b ≤ c ≤ d` order over it, and the result reports them as
/// COORDINATES again. It is [`analytic_quartic_force_constants_along`] on the
/// unit patterns of those coordinates, so a block entry is bit-identical to
/// the same entry of the full Cartesian request.
///
/// The count grows as `n(n+1)(n+2)(n+3)/24` in the size `n` of the subset
/// (9 coordinates → 495 quadruples), and each quadruple costs ~30
/// frozen-functional evaluations: the caller chooses `n`, and this function
/// imposes no ceiling of its own (the CLI does, because it PRINTS them).
///
/// # Errors
/// An empty coordinate list; a coordinate outside `0..3N`; everything
/// [`analytic_quartic_force_constants_along`] refuses.
pub fn analytic_quartic_force_constants_block(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticQuarticOptions,
    coordinates: &[usize],
) -> Result<AnalyticQuarticForceConstants> {
    let nat = molecule.len();
    let ndof = 3 * nat;
    if coordinates.is_empty() {
        return Err(GxtbError::InvalidInput(
            "analytic quartic force constants: no block coordinate requested".to_string(),
        ));
    }
    for &coordinate in coordinates {
        if coordinate >= ndof {
            return Err(GxtbError::InvalidInput(format!(
                "analytic quartic force constants: block coordinate {coordinate} is outside \
                 0..{ndof}"
            )));
        }
    }
    let mut sorted: Vec<usize> = coordinates.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let patterns: Vec<Vec<[f64; 3]>> = sorted
        .iter()
        .map(|&coordinate| unit_pattern(nat, coordinate))
        .collect();
    let mut pattern_quadruples = Vec::new();
    for ia in 0..sorted.len() {
        for ib in ia..sorted.len() {
            for ic in ib..sorted.len() {
                for id in ic..sorted.len() {
                    pattern_quadruples.push([ia, ib, ic, id]);
                }
            }
        }
    }
    let mut result = analytic_quartic_force_constants_along(
        calculator,
        molecule,
        scf_options,
        options,
        &patterns,
        &pattern_quadruples,
    )?;
    result.quadruples = pattern_quadruples
        .iter()
        .map(|[ia, ib, ic, id]| [sorted[*ia], sorted[*ib], sorted[*ic], sorted[*id]])
        .collect();
    Ok(result)
}

// ---------------------------------------------------------------------------
// Report (design §11c (the surface-wiring backlog)): one narration behind all three surfaces.
// ---------------------------------------------------------------------------

/// `Φ_abcd` plus the diagnostics every surface must be able to read.
///
/// [`AnalyticQuarticForceConstants`] carries `converged` and `max_residual`
/// but no WARNING TEXT: an unconverged leg or pair reached a caller as a bare
/// `false`. This type is what the three surfaces receive, so the decision
/// ("this response did not converge, and here is the residual") is made once
/// in the library rather than re-derived per surface.
pub struct AnalyticQuarticReport {
    /// The constants themselves.
    pub constants: AnalyticQuarticForceConstants,
    /// `true` when the quadruples index a caller-supplied PATTERN table
    /// ([`analytic_quartic_force_constants_along`]), `false` when they are
    /// Cartesian coordinates ([`analytic_quartic_force_constants`]). It is
    /// what the unit of `values` depends on, so it travels with them.
    pub along_patterns: bool,
    /// Every leg and pair solve converged (design §2.2).
    pub converged: bool,
    /// Every line a report printer emits, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that is a warning.
    pub warnings: Vec<String>,
}

/// `Φ_abcd` for the requested quadruples, narrated — the ONE entry point the
/// Python and ASE surfaces wrap.
///
/// `patterns = None` reads the quadruples as Cartesian coordinates
/// (`3·atom + axis`) and dispatches to [`analytic_quartic_force_constants`];
/// `patterns = Some(table)` reads them as indices into that table and
/// dispatches to [`analytic_quartic_force_constants_along`]. They are the same
/// engine on different slot tables, and the unit of the result differs
/// (`Eh/bohr⁴` against `Eh` per unit⁴ of the pattern variables), which is why
/// the choice is recorded in [`AnalyticQuarticReport::along_patterns`] rather
/// than left to the caller's memory.
///
/// # Errors
/// Everything the two entry points refuse.
pub fn analytic_quartic_force_constants_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticQuarticOptions,
    patterns: Option<&[Vec<[f64; 3]>]>,
    quadruples: &[[usize; 4]],
) -> Result<AnalyticQuarticReport> {
    let along_patterns = patterns.is_some();
    let constants = match patterns {
        Some(table) => analytic_quartic_force_constants_along(
            calculator,
            molecule,
            scf_options,
            options,
            table,
            quadruples,
        )?,
        None => analytic_quartic_force_constants(
            calculator,
            molecule,
            scf_options,
            options,
            quadruples,
        )?,
    };
    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    log.say(if scf_options.solvation.as_ref().is_some_and(|request| request.cpcmx.is_some()) {
        "analytic quartic force constants (CPCM-X nuclear Taylor polarization)"
    } else {
        "analytic quartic force constants (2n+2)"
    });
    log.say(format!(
        "  slots              = {} ({})",
        if along_patterns {
            "displacement patterns"
        } else {
            "Cartesian coordinates (3*atom + axis)"
        },
        if along_patterns {
            "values in Eh per unit^4 of the pattern variables"
        } else {
            "values in Eh/bohr^4"
        }
    ));
    log.say(format!(
        "  quadruples         = {} (each assembled in its OWN slot order; nothing is \
         symmetrized)",
        constants.quadruples.len()
    ));
    log.say(format!(
        "  solves             = {} leg(s) + {} pair(s); largest relative residual {:.3e}",
        constants.leg_solves, constants.pair_solves, constants.max_residual
    ));
    log.say(format!(
        "  max |Phi|          = {:.10e}",
        constants.max_abs()
    ));
    if !constants.converged {
        log.warn(format!(
            "  WARNING [cpscf] analytic quartic force constants: a leg or pair solve did not \
             converge (largest relative residual {:.3e}); Phi is built from an UNCONVERGED \
             response (design §2.2 propagation rule)",
            constants.max_residual
        ));
    }
    log.say(format!("  provenance         = {:?}", constants.provenance));
    for line in &constants.warnings {
        log.warn(format!("  {line}"));
    }
    let (messages, warnings) = log.into_parts();
    Ok(AnalyticQuarticReport {
        converged: constants.converged,
        constants,
        along_patterns,
        messages,
        warnings,
    })
}

/// The FULL molecular Cartesian quartic tensor `Φ_abcd` (Eh/bohr⁴), dense
/// `(3N)⁴`, index `((a·n + b)·n + c)·n + d` with `n = 3N`.
#[derive(Clone, Debug)]
pub struct AnalyticQuarticTensor {
    /// `3N`.
    pub ndof: usize,
    /// Every ordered entry, filled from the `a ≤ b ≤ c ≤ d` evaluations.
    pub values: Vec<f64>,
    /// The unordered quadruples assembled (`C(3N + 3, 4)`).
    pub evaluations: usize,
    /// The CPHF solves of the legs (`3N`).
    pub leg_solves: usize,
    /// The second-order pair solves (`3N(3N + 1)/2` at most).
    pub pair_solves: usize,
    /// Every leg and pair solve converged (design §2.2).
    pub converged: bool,
    /// The largest relative residual over those solves.
    pub max_residual: f64,
    /// [`Provenance::Analytic`] or the unconverged marker.
    pub provenance: Provenance,
    /// Quadruples re-assembled in two further slot orders; `0` means the
    /// asymmetry beside it was NOT measured.
    pub permutation_samples: usize,
    /// `max |Φ(permuted order) − Φ(a ≤ b ≤ c ≤ d)|` over the samples.
    pub permutation_asymmetry: f64,
    /// `max |Σ_κ Φ_{(κα) b c d}|` over `α` and every ordered `(b, c, d)`: a
    /// rigid translation changes no energy.
    pub translation_residual: f64,
    /// The `WARNING [cpscf]` / `WARNING [provenance]` lines of the run.
    pub warnings: Vec<String>,
}

impl AnalyticQuarticTensor {
    /// `Φ_abcd`.
    pub fn get(&self, a: usize, b: usize, c: usize, d: usize) -> f64 {
        let n = self.ndof;
        self.values[((a * n + b) * n + c) * n + d]
    }

    /// The largest `|Φ|`.
    pub fn max_abs(&self) -> f64 {
        self.values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    /// A self-describing `a b c d value` export of every ordered entry above
    /// `threshold`, in every slot order (the same layout as the cubic
    /// tensor's), with the residuals and the omitted count in its header.
    ///
    /// # Errors
    /// A negative or non-finite threshold.
    pub fn export_text(&self, threshold: f64) -> Result<String> {
        let mut bytes = Vec::new();
        self.write_text(&mut bytes, threshold)?;
        Ok(String::from_utf8(bytes).expect("tensor export writes only UTF-8"))
    }

    /// Write the tensor in text format and propagate I/O failures.
    pub fn write_text(&self, writer: &mut (impl std::io::Write + ?Sized), threshold: f64) -> Result<()> {
        if !(threshold.is_finite() && threshold >= 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "quartic tensor export threshold must be finite and non-negative, got {threshold}"
            )));
        }
        let n = self.ndof;
        let entries = || {
            (0..n).flat_map(move |a| {
                (0..n).flat_map(move |b| {
                    (0..n).flat_map(move |c| {
                        (0..n).map(move |d| (a, b, c, d, self.get(a, b, c, d)))
                    })
                })
            })
        };
        let written = entries().filter(|entry| entry.4.abs() > threshold).count();
        let total = n * n * n * n;
        let mut text = String::new();
        text.push_str("# gxtb-rs MOLECULAR analytic quartic force constants (Eh/bohr^4, 2n+2)\n");
        text.push_str(&format!(
            "# Cartesian DOF {n} (a = 3*atom + axis); {} unordered quadruple(s) assembled, {} \
             CPHF leg solve(s), {} pair solve(s)\n",
            self.evaluations, self.leg_solves, self.pair_solves
        ));
        text.push_str(&format!(
            "# max |Phi| {:.12e}; permutation asymmetry {:.6e} over {} sampled quadruple(s); \
             translation residual {:.6e}\n",
            self.max_abs(),
            self.permutation_asymmetry,
            self.permutation_samples,
            self.translation_residual
        ));
        text.push_str(&format!(
            "# provenance {:?}; converged {}; threshold {threshold:.3e}\n",
            self.provenance, self.converged
        ));
        for line in &self.warnings {
            text.push_str(&format!("# {line}\n"));
        }
        text.push_str(&format!(
            "# entries: {written} of the {total} ordered (a, b, c, d) written, every slot order; \
             the {} with |Phi| <= {threshold:.3e} are OMITTED and read as 0 (at a symmetric \
             geometry they are the symmetry zeros)\n",
            total - written
        ));
        text.push_str("# columns: a b c d value\n");
        writer.write_all(text.as_bytes())?;
        for (a, b, c, d, value) in entries() {
            if value.abs() > threshold {
                writeln!(writer, "{a} {b} {c} {d} {value:.12e}")?;
            }
        }
        Ok(())
    }
}

/// [`AnalyticQuarticTensor`] with its narration (design §11c (the surface-wiring backlog): one report
/// behind all three surfaces).
pub struct AnalyticQuarticTensorReport {
    pub tensor: AnalyticQuarticTensor,
    /// The reference was an OPEN shell (the per-spin engine ran).
    pub open_shell: bool,
    /// Every leg and pair solve converged (design §2.2).
    pub converged: bool,
    /// Every line a report printer emits, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that is a warning.
    pub warnings: Vec<String>,
}

/// Relative bars of the full quartic tensor's two measured identities,
/// scaled by `max |Φ|`: the ones `tests/analytic_quartic.rs` holds the
/// assembly to (`asymmetry ≤ 1e-7·scale`, `translation ≤ 1e-7·scale`).
pub const QUARTIC_PERMUTATION_TOLERANCE: f64 = 1.0e-7;
/// See [`QUARTIC_PERMUTATION_TOLERANCE`].
pub const QUARTIC_TRANSLATION_TOLERANCE: f64 = 1.0e-7;

/// The dense `(3N)⁴` array is refused above this many entries (2 GiB of
/// doubles, 42 atoms): past it the tensor is not the object to ask for, and
/// the selective entry points (`_block`, `_along`, explicit quadruples) are.
pub const QUARTIC_TENSOR_MAX_ENTRIES: usize = 1 << 28;

/// The 24 orderings of four slots.
/// All distinct orderings of a sorted quadruple, in lexicographic order.
pub(crate) fn quartic_orders(sorted: [usize; 4]) -> impl Iterator<Item = [usize; 4]> {
    debug_assert!(sorted.windows(2).all(|pair| pair[0] <= pair[1]));
    let mut next = Some(sorted);
    std::iter::from_fn(move || {
        let order = next?;
        next = (0..3).rev().find(|&i| order[i] < order[i + 1]).map(|i| {
            let mut successor = order;
            let j = (i + 1..4).rev().find(|&j| order[i] < order[j]).unwrap();
            successor.swap(i, j);
            successor[i + 1..].reverse();
            successor
        });
        Some(order)
    })
}

/// The FULL molecular Cartesian quartic tensor, narrated (0.4.1).
///
/// Every unordered quadruple `a ≤ b ≤ c ≤ d` of the `3N` coordinates is
/// assembled ONCE by the `2n+2` engine ([`analytic_quartic_force_constants`]:
/// `3N` legs, every distinct pair, ~30 frozen-functional evaluations of
/// orders 3–4 per quadruple) and written into all its orderings; that is the
/// definition of the symmetric tensor, not a symmetrization of computed
/// values. `permutation_samples` quadruples (four distinct coordinates where
/// the molecule has them) are assembled AGAIN in two further slot orders, and
/// their disagreement is the reported asymmetry — an identity of the exact
/// tensor, so an error bar on the assembly. The translational sum rule is
/// evaluated on the full array. Closed and open shell (the engine routes).
///
/// # Errors
/// A periodic cell (the periodic quartic tensor is the phonon route); a
/// tensor above [`QUARTIC_TENSOR_MAX_ENTRIES`]; everything
/// [`analytic_quartic_force_constants`] refuses.
pub fn analytic_quartic_force_constants_tensor_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticQuarticOptions,
    permutation_samples: usize,
) -> Result<AnalyticQuarticTensorReport> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "the full Cartesian quartic tensor is molecular-only: the periodic quartic tensor \
             lives on a BvK torus (phonon::quartic, --quartic-fc)"
                .to_string(),
        ));
    }
    let n = 3 * molecule.len();
    let total = n.checked_pow(4).unwrap_or(usize::MAX);
    if total > QUARTIC_TENSOR_MAX_ENTRIES {
        return Err(GxtbError::InvalidInput(format!(
            "the full quartic tensor of {n} coordinates has {total} entries, above the \
             {QUARTIC_TENSOR_MAX_ENTRIES} ceiling of the dense array: ask for the entries you \
             need (a coordinate block, normal-mode patterns or explicit quadruples)"
        )));
    }
    let open_shell = !matches!(
        scf_options.reference_class_for(molecule),
        crate::integrals::ReferenceClass::Restricted
    );
    let canonical = n * (n + 1) * (n + 2) * (n + 3) / 24;
    // Re-evaluate equally spaced samples among the quadruples with the most
    // distinct coordinates. The reference is the stored canonical entry.
    let most = n.min(4);
    let in_pool = |q: &[usize; 4]| {
        1 + q.windows(2).filter(|pair| pair[0] != pair[1]).count() == most
    };
    let pool_len = if permutation_samples == 0 {
        0
    } else {
        canonical_quartic_indices(n, n, n).filter(in_pool).count()
    };
    let taken = permutation_samples.min(pool_len);
    let mut pool = canonical_quartic_indices(n, n, n).filter(in_pool);
    let mut previous = 0;
    let mut reorderings = Vec::with_capacity(2 * taken);
    for k in 0..taken {
        let position = k * pool_len / taken;
        let q = pool.nth(position - previous).expect("sample index in the pool");
        previous = position + 1;
        reorderings.extend([[q[3], q[2], q[1], q[0]], [q[1], q[3], q[0], q[2]]]);
    }

    let mut values = Vec::new();
    let at = |[a, b, c, d]: [usize; 4]| ((a * n + b) * n + c) * n + d;
    let mut permutation_asymmetry = 0.0_f64;
    let mut entries = 0usize;
    let constants = visit_cartesian_quartic(
        calculator, molecule, scf_options, options, n, n, &reorderings,
        &mut |q, value| {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "non-finite analytic quartic force constant at {q:?}"
                )));
            }
            if entries == 0 {
                values.resize(total, 0.0);
            }
            if entries < canonical {
                for order in quartic_orders(q) {
                    values[at(order)] = value;
                }
            } else {
                permutation_asymmetry = permutation_asymmetry.max((values[at(q)] - value).abs());
            }
            entries += 1;
            Ok(())
        },
    )?;
    let nat = molecule.len();
    let mut translation_residual = 0.0_f64;
    for alpha in 0..3 {
        for b in 0..n {
            for c in 0..n {
                for d in 0..n {
                    let sum: f64 = (0..nat)
                        .map(|atom| values[at([3 * atom + alpha, b, c, d])])
                        .sum();
                    translation_residual = translation_residual.max(sum.abs());
                }
            }
        }
    }
    let tensor = AnalyticQuarticTensor {
        ndof: n,
        values,
        evaluations: canonical,
        leg_solves: constants.leg_solves,
        pair_solves: constants.pair_solves,
        converged: constants.converged,
        max_residual: constants.max_residual,
        provenance: constants.provenance,
        permutation_samples: taken,
        permutation_asymmetry,
        translation_residual,
        warnings: constants.warnings.clone(),
    };
    let scale = tensor.max_abs();
    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    log.say(if scf_options.solvation.as_ref().is_some_and(|request| request.cpcmx.is_some()) {
        "analytic quartic force constants Phi_abcd (Eh/bohr^4, CPCM-X Taylor polarization), the full tensor"
    } else {
        "analytic quartic force constants Phi_abcd (Eh/bohr^4, 2n+2), the FULL tensor"
    });
    log.say(format!(
        "  reference          = {}",
        if open_shell {
            "OPEN shell (the per-spin engine)"
        } else {
            "closed shell"
        }
    ));
    log.say(format!(
        "  evaluations        = {canonical} unordered quadruple(s) of {n} coordinates (+{} \
         re-assembled to measure the asymmetry); {} leg solve(s) + {} pair solve(s), largest \
         relative residual {:.3e}",
        2 * taken,
        tensor.leg_solves,
        tensor.pair_solves,
        tensor.max_residual
    ));
    log.say(format!("  max |Phi|          = {scale:.10e}"));
    if taken == 0 {
        log.say(
            "  permutation asymmetry = NOT MEASURED (permutation_samples = 0). The tensor is \
             filled from the a <= b <= c <= d evaluations either way.",
        );
    } else {
        log.say(format!(
            "  permutation asymmetry = {permutation_asymmetry:.3e} over {taken} sampled \
             quadruple(s), two further slot orders each (an IDENTITY of the exact tensor, \
             MEASURED and never symmetrized away)"
        ));
    }
    log.say(format!(
        "  translation residual  = {translation_residual:.3e} (the sum rule \
         Sum_kappa Phi_{{(kappa alpha) bcd}} = 0)"
    ));
    if !tensor.converged {
        log.warn(format!(
            "  WARNING [cpscf] the full quartic tensor: a leg or pair solve did not converge \
             (largest relative residual {:.3e}); Phi is built from an UNCONVERGED response \
             (design §2.2 propagation rule)",
            tensor.max_residual
        ));
    }
    if taken > 0 && scale > 0.0 && permutation_asymmetry > QUARTIC_PERMUTATION_TOLERANCE * scale {
        log.warn(format!(
            "  warning: two slot orders of the same quadruple disagree by \
             {permutation_asymmetry:.3e} on a largest element of {scale:.3e} (above \
             {QUARTIC_PERMUTATION_TOLERANCE:.0e} relative). Phi_abcd is symmetric in its four \
             indices, so this is an assembly residual, not physics."
        ));
    }
    if scale > 0.0 && translation_residual > QUARTIC_TRANSLATION_TOLERANCE * scale {
        log.warn(format!(
            "  warning: the translational sum rule is violated by {translation_residual:.3e} on \
             a largest element of {scale:.3e} (above {QUARTIC_TRANSLATION_TOLERANCE:.0e} \
             relative). A rigid translation changes no energy, so a non-zero sum is a defect of \
             the tensor rather than of the molecule."
        ));
    }
    log.say(format!("  provenance         = {:?}", tensor.provenance));
    for line in &tensor.warnings {
        log.warn(format!("  {line}"));
    }
    let (messages, warnings) = log.into_parts();
    Ok(AnalyticQuarticTensorReport {
        converged: tensor.converged,
        tensor,
        open_shell,
        messages,
        warnings,
    })
}

/// The per-slot first-order tables the frozen scalars read: `W^a` of every
/// leg and `S^{(a)}` (zero for a field slot). The open-shell engine fills it
/// with the SPIN-SUMMED `W^a` (the metric derivatives are spin-free).
pub(crate) struct SlotTables<'a> {
    pub(crate) w_pattern: &'a [Matrix],
    pub(crate) w_field: &'a [Matrix],
    pub(crate) w_strain: &'a [Matrix],
    pub(crate) s_pattern: &'a [Matrix],
    /// `S^{(ε_I)}` in the AO basis, per ENGINEERING Voigt column — the same
    /// `CONV-VOIGT` amplitude [`slot_direction`] seeds, never the raw tensor
    /// component (see that function's note on the two registries).
    pub(crate) s_strain: &'a [Matrix],
    pub(crate) zero: &'a Matrix,
}

impl SlotTables<'_> {
    pub(crate) fn w(&self, slot: Slot) -> Result<&Matrix> {
        match slot {
            Slot::Pattern(index) => self.w_pattern.get(index),
            Slot::Field(axis) => self.w_field.get(axis),
            Slot::Strain(voigt) => self.w_strain.get(voigt),
        }
        .ok_or_else(|| GxtbError::InvalidInput(format!("mixed quartic engine: no W for {slot:?}")))
    }

    pub(crate) fn s(&self, slot: Slot) -> Result<&Matrix> {
        match slot {
            Slot::Pattern(index) => self.s_pattern.get(index).ok_or_else(|| {
                GxtbError::InvalidInput(format!("mixed quartic engine: no S^(a) for {slot:?}"))
            }),
            Slot::Field(_) => Ok(self.zero),
            Slot::Strain(voigt) => self.s_strain.get(voigt).ok_or_else(|| {
                GxtbError::InvalidInput(format!("mixed quartic engine: no S^(eps) for {slot:?}"))
            }),
        }
    }
}

/// What is still missing from the `2n+2` engine's strain slot, said exactly
/// rather than falling back to anything.
///
/// The CLOSED-SHELL engine carries every strain slot: pure strain (analytic
/// fourth-order elastic constants) and, since v0.6.0, MIXED nuclear–strain
/// quadruples. Both kinds of second-order pair are built by
/// [`strain_frozen_pair`] on the frozen-kernel Jet seeded on the two slot
/// directions — `F^{(ij)}_frozen`, `S^{(ij)}` and the two `F^{(i)}_P[X]`
/// partners — in the CONV-VOIGT registry the strain legs use, never through
/// `frozen_pair_objects` (whose strain identity is the raw tensor component;
/// mixing the two registries puts a factor of two on every shear). The mixed
/// values are gated in `tests/analytic_mixed_strain_quartic.rs` against the
/// nuclear difference of the analytic third derivative plus the linear-seed
/// frame term.
///
/// This refusal now covers the OPEN-SHELL engine's strain arm
/// (`quartic_force_uhf`), which has no per-spin strain legs, and the
/// (strain, field) pairing, which cannot be requested on a cell.
///
/// # The structural guarantee this refusal carries
///
/// The arms that return it are the FIRST-ORDER slot objects and the pair,
/// never the assembly: `2n+2` needs the second-order response of every pair,
/// so a fourth derivative assembled while one `U^{(ab)}` is absent would be
/// wrong rather than partial.
pub(crate) fn strain_slot_refusal() -> GxtbError {
    GxtbError::NotImplemented {
        feature: "a strain leg paired with a field leg in the analytic fourth derivatives \
                  (a strain slot needs a cell and a periodic field slot is a d/dk \
                  perturbation). Both engines carry pure-strain and mixed nuclear-strain \
                  quadruples through the frozen-kernel Jet pairs in the CONV-VOIGT registry \
                  (the unrestricted one since v0.6.0, plan A2)"
            .to_string(),
        stage: "periodic open-shell response (design §9.1: the open-shell strain response)"
            .to_string(),
    }
}

/// The `FrozenPair` of TWO STRAIN directions, built directly on the
/// frozen-kernel Jet and never through `frozen_pair_objects`.
///
/// # Why this does not go through the shared adapter
///
/// [`super::second_order::frozen_pair_objects`] dispatches on
/// [`PerturbationId`], and the strain identity in that registry
/// (`PerturbationId::Strain { a, b }`) is the RAW TENSOR COMPONENT `∂/∂ε_ab`
/// with no Voigt weight, while a `Slot::Strain(voigt)` is an ENGINEERING Voigt
/// amplitude that carries the shear weight inside `tensor_from_voigt`
/// ([`slot_direction`] spells this out). The two registries differ by a factor
/// of two on every shear, so the fourth-order strain path stays in ONE of them
/// end to end: the direction that seeds the Jet here is literally
/// `slot_direction(_, Slot::Strain(voigt))`, the same object the frozen
/// quadruple and the first-order legs use.
///
/// # The two calls, and why there are two
///
/// One `fock_p_seeded_directions(dir_i, dir_j, X)` fixes ONE density direction
/// `X` and returns `F^{(ε_i)}_P[X]` at multi-index `[1,0]` and `F^{(ε_j)}_P[X]`
/// at `[0,1]`. The pair needs `F^{(ε_i)}_P[P^j]` and `F^{(ε_j)}_P[P^i]` — two
/// different `X` — so it needs two calls. `F^{(ε_iε_j)}_frozen` (the `[1,1]`
/// frozen slot) and `S^{(ε_iε_j)}` are the same in both and are read from the
/// first; a DIAGONAL pair (`P^i` and `P^j` the same matrix) needs one call
/// only, and takes it.
///
/// # Errors
/// Anything the frozen-kernel Jet refuses for this state (an open shell, a
/// finite field on a cell, solvation, NN shifts), a non-symmetric density
/// direction, or a refused frozen slot.
fn strain_frozen_pair(
    engine: &crate::response::kernel_jet::FrozenKernelJet<'_>,
    dir_i: &Direction,
    dir_j: &Direction,
    density_i: &Matrix,
    density_j: &Matrix,
) -> Result<super::second_order::FrozenPair> {
    use super::second_order::FrozenPair;
    let with_j = engine.fock_p_seeded_directions(dir_i, dir_j, density_j)?;
    let fock = with_j.frozen_fock([1, 1])?.clone();
    let overlap = with_j.overlap_ab.clone();
    let fock_p_a = with_j
        .derivative([1, 0])
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "strain pair: the frozen-kernel Jet returned no [1,0] slot for F^(eps_i)_P[P^j]"
                    .to_string(),
            )
        })?
        .clone();
    let fock_p_b = if std::ptr::eq(density_i, density_j) {
        // The diagonal pair: `X` is the same matrix, so `[0,1]` of the call
        // just made IS the second partner. Reusing it is bit-identical to a
        // second call and saves the ~25-28 s that call costs.
        with_j
            .derivative([0, 1])
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "strain pair: the frozen-kernel Jet returned no [0,1] slot".to_string(),
                )
            })?
            .clone()
    } else {
        engine
            .fock_p_seeded_directions(dir_i, dir_j, density_i)?
            .derivative([0, 1])
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "strain pair: the frozen-kernel Jet returned no [0,1] slot for \
                     F^(eps_j)_P[P^i]"
                        .to_string(),
                )
            })?
            .clone()
    };
    Ok(FrozenPair {
        fock: Some(fock),
        overlap,
        fock_p_a: Some(fock_p_a),
        fock_p_b: Some(fock_p_b),
        provenance: Provenance::Analytic,
    })
}

/// The Jet direction of a slot: the pattern, or the unit field along the
/// axis.
/// Every index is in range by the entry points' validation — the `Pattern`
/// arm has always indexed `patterns` directly, and the `Strain` arm indexes a
/// six-element amplitude vector on the same contract.
pub(crate) fn slot_direction(patterns: &[Vec<[f64; 3]>], slot: Slot) -> Direction {
    match slot {
        Slot::Pattern(index) => Direction::Cartesian(patterns[index].clone()),
        Slot::Field(axis) => {
            let mut field = [0.0; 3];
            field[axis] = 1.0;
            Direction::Field(field)
        }
        // The ONE amplitude map (`CONV-VOIGT`): a strain slot seeds the unit
        // ENGINEERING Voigt tensor through `StrainBasis`, never a hand-written
        // ½ — the factor that moves `C_44` by 2 to 4.
        //
        // TWO CONVENTIONS EXIST IN THIS CRATE AND THIS PATH SPEAKS ONE OF
        // THEM. `Slot::Strain(voigt)` is a CONV-VOIGT amplitude: the six
        // engineering columns, with the shear weight already inside
        // `tensor_from_voigt`. `response::perturbation::PerturbationId::Strain
        // { a, b }` is the RAW TENSOR COMPONENT `∂/∂ε_ab`, with no Voigt
        // weight at all — its own documentation says so ("the raw tensor
        // component, not a Voigt amplitude; the StrainBasis weights are the
        // caller's"). The fourth-order strain path therefore stays in the
        // Voigt convention END TO END and does NOT route through that
        // identity: the place two amplitude registries meet is exactly where
        // a factor of two walks into `C_44` without anyone choosing it, and
        // the cheapest way not to make that mistake is never to have both
        // conventions live in one call chain.
        Slot::Strain(voigt) => {
            let mut amplitudes = [0.0; 6];
            amplitudes[voigt] = 1.0;
            Direction::Strain(
                crate::response::strain_frame::StrainBasis::Engineering
                    .tensor_from_voigt(&amplitudes),
            )
        }
    }
}

/// `Φ = ∂⁴E/∂t_a∂t_b∂t_c∂t_d` for every requested quadruple of MIXED slots
/// (module docs, "Mixed slots"): displacement patterns and uniform-field
/// axes in any combination, assembled in the slot order given by the
/// `2n+2` machinery on the legs, the pairs and the frozen scalars of those
/// slots.
///
/// # Errors
/// The refusals of the module docs; a pattern of the wrong length or with a
/// non-finite entry; a slot outside its table; an empty request; any solver
/// or frozen-functional error (a field slot at a finite applied field refuses
/// in the frozen functional's field sector only under PBC — a molecule carries
/// its base field). An open-shell SCF state routes to
/// `super::quartic_force_uhf::analytic_fourth_derivatives_along_unrestricted`.
pub fn analytic_fourth_derivatives_along(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticQuarticOptions,
    patterns: &[Vec<[f64; 3]>],
    quadruples: &[[Slot; 4]],
) -> Result<MixedFourthDerivatives> {
    let strained = quadruples
        .iter()
        .flatten()
        .any(|slot| matches!(slot, Slot::Strain(_)));
    if !strained
        && scf_options
            .solvation
            .as_ref()
            .is_some_and(|request| request.cpcmx.is_some())
    {
        // CPCM-X in both modes: polarized Taylor lines through the nuclear
        // and field variables, which hold the restoring free energy.
        let (values, leg_solves, max_residual) =
            crate::solvation::cpcmx_post::mixed_slot_derivatives(
                calculator,
                molecule,
                scf_options,
                patterns,
                quadruples,
                &options.solver,
            )?;
        return Ok(MixedFourthDerivatives {
            quadruples: quadruples.to_vec(),
            values,
            leg_solves,
            pair_solves: 0,
            converged: true,
            max_residual,
            provenance: Provenance::Analytic,
            warnings: Vec::new(),
        });
    }
    let mut values = Vec::with_capacity(quadruples.len());
    let mut evaluation = visit_fourth_derivatives(
        calculator, molecule, scf_options, options, patterns,
        QuarticRequests::Explicit(quadruples),
        &mut |_, value| { values.push(value); Ok(()) },
    )?;
    evaluation.warnings.extend(super::cubic_force::uncompared_open_shell_strains(
        scf_options.reference_class_for(molecule),
        quadruples.iter(),
    ));
    Ok(MixedFourthDerivatives {
        quadruples: quadruples.to_vec(),
        values,
        leg_solves: evaluation.leg_solves,
        pair_solves: evaluation.pair_solves,
        converged: evaluation.converged,
        max_residual: evaluation.max_residual,
        provenance: evaluation.provenance,
        warnings: evaluation.warnings,
    })
}

#[allow(clippy::too_many_arguments)]
fn visit_fourth_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticQuarticOptions,
    patterns: &[Vec<[f64; 3]>],
    quadruples: QuarticRequests<'_>,
    sink: &mut dyn FnMut([Slot; 4], f64) -> Result<()>,
) -> Result<QuarticEvaluation> {
    // A MIXED strain quadruple is refused BEFORE any SCF: its second-order
    // frozen pair would have to cross two amplitude registries, and a caller
    // must hear that in milliseconds rather than after the response solves.
    // A PURE-strain quadruple is carried (analytic fourth-order elastic constants); see
    // `strain_slot_refusal`'s doc comment for exactly which arm is which.
    // A MIXED (nuclear, strain) quadruple is carried on the closed-shell
    // engine since v0.6.0: its mixed pairs are built on the frozen-kernel Jet
    // seeded on the two slot directions (`strain_frozen_pair`), in the SAME
    // CONV-VOIGT registry as the strain legs. A (field, strain) pairing cannot
    // arise: a strain slot needs a cell, and a field slot on a cell is refused
    // below.
    let uses_strain = quadruples.uses(|slot| matches!(slot, Slot::Strain(_)));
    if uses_strain && molecule.cell().is_none() {
        return Err(GxtbError::InvalidInput(
            "analytic fourth derivatives: a STRAIN slot requires a periodic input (a cell). \
             Strain is a deformation of the lattice; on a molecule the object the slot names \
             does not exist, and `strain_response::strain_first_order_legs` refuses it for the \
             same reason"
                .to_string(),
        ));
    }
    let periodic = molecule.cell().is_some();
    if periodic
        && quadruples.uses(|slot| matches!(slot, Slot::Field(_)))
    {
        return Err(GxtbError::NotImplemented {
            feature: "an electric-field slot of the analytic fourth derivatives on a periodic \
                      cell (the uniform field under PBC is a d/dk perturbation; the nuclear \
                      slots of a closed-shell cell are carried, the periodic frozen-kernel Jet)"
                .to_string(),
            stage: "the periodic electric-field response (design §6)".to_string(),
        });
    }
    // An ALLOW-LIST of reference classes, not a multiplicity test: the strain
    // legs exist for the restricted and (v0.6.0, plan A2) the unrestricted
    // reference; any other class (restricted open shell, noncollinear) has no
    // strain response and is refused before the SCF.
    let class = scf_options.reference_class_for(molecule);
    let strain_class = |class: &crate::integrals::ReferenceClass| {
        matches!(
            class,
            crate::integrals::ReferenceClass::Restricted
                | crate::integrals::ReferenceClass::Unrestricted { .. }
        )
    };
    if uses_strain && !strain_class(&class) {
        return Err(open_shell_strain_refusal(class));
    }
    if uses_strain {
        if let Some(refusal) = super::cubic_force::open_shell_strain_count_refusal(
            class,
            quadruples.iter().map(|q| q.iter().filter(|s| matches!(s, Slot::Strain(_))).count()),
            2,
            "fourth",
        ) {
            return Err(refusal);
        }
    }
    // The class-independent strain screen (field, solvation, iterated basis,
    // finite temperature), read before any SCF — the same screen the mixed
    // cubic engine reads.
    if uses_strain {
        if let Some(reason) = crate::elastic::strain_configuration_blocker(scf_options) {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "a STRAIN slot of the analytic fourth derivatives for this configuration: \
                     {reason}"
                ),
                stage: "strain response (design §7)".to_string(),
            });
        }
    }
    let nat = molecule.len();
    if quadruples.iter().next().is_none() {
        return Err(GxtbError::InvalidInput(
            "analytic fourth derivatives: no quadruple requested".to_string(),
        ));
    }
    for (index, pattern) in patterns.iter().enumerate() {
        if pattern.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: format!("analytic fourth derivatives: pattern {index}"),
                expected: format!("{nat} atom displacements"),
                actual: format!("{} atom displacements", pattern.len()),
            });
        }
        if pattern.iter().flatten().any(|value| !value.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "analytic fourth derivatives: pattern {index} has a non-finite entry"
            )));
        }
    }
    if let QuarticRequests::Explicit(explicit) = quadruples {
        for q in explicit {
            for slot in q {
                match *slot {
                    Slot::Pattern(index) if index >= patterns.len() => {
                        return Err(GxtbError::InvalidInput(format!(
                            "analytic fourth derivatives: quadruple {q:?} names a pattern outside 0..{}",
                            patterns.len()
                        )));
                    }
                    Slot::Field(axis) if axis >= 3 => {
                        return Err(GxtbError::InvalidInput(format!(
                            "analytic fourth derivatives: quadruple {q:?} names a field axis outside 0..3"
                        )));
                    }
                    Slot::Strain(voigt) if voigt >= 6 => {
                        return Err(GxtbError::InvalidInput(format!(
                            "analytic fourth derivatives: quadruple {q:?} names a Voigt column \
                             outside 0..6"
                        )));
                    }
                    _ => {}
                }
            }
            // The frozen-scalar kinds of every quadruple, checked BEFORE any SCF
            // or solve: a kind the density-Jet functional cannot seed must be
            // refused in milliseconds, not after the pair solves (the audit of
            // reached the assembly's refusal after 3 h 41 min).
            FourthOrderFrozen::check_kinds(q.map(Slot::kind))?;
        }
    }
    let uses_patterns = quadruples.uses(|slot| matches!(slot, Slot::Pattern(_)));
    let uses_fields = quadruples.uses(|slot| matches!(slot, Slot::Field(_)));

    let mut scf = crate::nn::path::fitted(scf_options, molecule)?;
    scf.include_derivative_buffers = true;
    super::mesh_reference::refuse_higher_derivatives(molecule, &scf, "an analytic fourth derivative")?;
    let mut generated = calculator.generate_scf_state(molecule, scf.clone())?;
    crate::response::degenerate_shell::warn_derivatives(&generated, "analytic fourth derivatives");
    let class = generated.reference_class();
    if !matches!(class, crate::integrals::ReferenceClass::Restricted) {
        if uses_strain && !strain_class(&class) {
            // The converged state's class decides (the request may have said
            // nothing about the reference).
            return Err(open_shell_strain_refusal(class));
        }
        if !matches!(class, crate::integrals::ReferenceClass::Unrestricted { .. }) {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "the analytic fourth derivatives of the {} reference (the per-spin engine \
                     serves the unrestricted class only)",
                    class.label()
                ),
                stage: "the open-shell frozen-kernel engine (design §5)".to_string(),
            });
        }
        // The open-shell frozen-kernel engine (molecules, fourth increment) and the periodic open-shell response (Γ cells): the same
        // engine spin block by spin block.
        return super::quartic_force_uhf::analytic_fourth_derivatives_along_unrestricted(
            calculator, molecule, &scf, generated, options, patterns, quadruples, sink,
        );
    }
    let (propagator, system) = restricted_system(&generated)?;
    let mut status = SolveStatus::clean();
    let mut leg_solves = 0usize;
    let stage_clock = std::time::Instant::now();

    // --- the pattern legs: the 3N Cartesian legs, combined -----------------
    let density =
        generated.electronic_state.density.clone().ok_or_else(|| {
            GxtbError::InvalidInput("the converged density is missing".to_string())
        })?;
    let nao = density.nrows();
    let mut pattern_legs: Vec<FirstOrderLeg> = Vec::new();
    let mut s_pattern: Vec<Matrix> = Vec::new();
    if uses_patterns {
        let (legs, leg_status) = nuclear_first_order_legs(
            calculator,
            molecule,
            &scf,
            &mut generated,
            &propagator,
            &system,
            &options.solver,
        )?;
        leg_status.check(
            "analytic fourth derivatives (nuclear legs)",
            &options.assembly,
        )?;
        leg_solves += legs.len();
        status = status.and(leg_status);
        let overlap_derivatives = generated
            .electronic_state
            .overlap_derivatives
            .clone()
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the converged state carries no overlap derivatives".to_string(),
                )
            })?;
        // The patterns' identities (a unit pattern keeps its Cartesian one),
        // their legs and their S^{(v)} = Σ_a v_a S^{(a)}.
        let ids: Vec<PerturbationId> = patterns
            .iter()
            .enumerate()
            .map(|(index, pattern)| match unit_pattern_coordinate(pattern) {
                Some(coordinate) => PerturbationId::NuclearDisplacement {
                    atom: coordinate / 3,
                    axis: coordinate % 3,
                    q: [0.0; 3],
                },
                None => PerturbationId::NuclearPattern { index },
            })
            .collect();
        pattern_legs = pattern_legs_from_cartesian(legs, patterns, &ids)?;
        s_pattern = patterns
            .iter()
            .map(|pattern| combine_columns(&overlap_derivatives, pattern))
            .collect::<Result<_>>()?;
    }

    // --- the field legs: the production field CPHF ------------------------
    let mut field_legs: Vec<FirstOrderLeg> = Vec::new();
    if uses_fields {
        let (polarizability, response) =
            static_polarizability_and_response_with_config(&mut generated, &scf, &options.solver)?;
        let field_status = SolveStatus {
            converged: polarizability.converged,
            max_residual: polarizability.max_cg_residual,
            iterations: polarizability.iterations,
        };
        field_status.check(
            "analytic fourth derivatives (field legs)",
            &options.assembly,
        )?;
        leg_solves += 3;
        status = status.and(field_status);
        let amplitudes = response.u_restricted.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput(
                "analytic fourth derivatives: the restricted field amplitudes are missing"
                    .to_string(),
            )
        })?;
        let mut field_operators: Vec<Matrix> = Vec::with_capacity(3);
        for axis in 0..3 {
            let mut unit = [0.0; 3];
            unit[axis] = 1.0;
            field_operators.push(generated.scc_potential.field_coupling_fock(unit)?);
        }
        field_legs = field_first_order_legs_from_parts(
            &mut generated,
            &scf,
            &propagator,
            &field_operators,
            &response.dp_dfield,
            amplitudes,
        )?;
    }
    // --- the strain legs: the strain response strain CPHF, in the ENGINEERING Voigt
    // amplitude basis (`CONV-VOIGT`), the same registry `slot_direction`
    // seeds. The AO `S^{(ε_I)}` table comes from the same two builders the
    // legs are built from, so the metric the frozen scalars read and the
    // metric the legs carry cannot drift apart.
    let mut strain_legs: Vec<FirstOrderLeg> = Vec::new();
    let mut s_strain: Vec<Matrix> = Vec::new();
    if uses_strain {
        use super::strain_frame::StrainBasis;
        use super::strain_response::{
            strain_fock_derivatives_for_state, strain_legs_on_propagator,
            strain_overlap_derivatives_for_state,
        };
        let basis = StrainBasis::Engineering;
        let strain_fock =
            strain_fock_derivatives_for_state(calculator, molecule, &scf, &generated, &density)?;
        let strain_overlap =
            strain_overlap_derivatives_for_state(calculator, molecule, &scf, &generated)?;
        s_strain = (0..6)
            .map(|voigt| strain_overlap.voigt(basis, voigt))
            .collect::<Result<_>>()?;
        let (legs, report) = strain_legs_on_propagator(
            &mut generated,
            &scf,
            &propagator,
            &system,
            &strain_fock,
            &strain_overlap,
            basis,
            &options.solver,
        )?;
        let strain_status = SolveStatus::from_report(&report);
        strain_status.check(
            "analytic fourth derivatives (strain legs)",
            &options.assembly,
        )?;
        leg_solves += legs.len();
        status = status.and(strain_status);
        strain_legs = legs;
    }
    let leg = |slot: Slot| -> Result<&FirstOrderLeg> {
        match slot {
            Slot::Pattern(index) => pattern_legs.get(index),
            Slot::Field(axis) => field_legs.get(axis),
            Slot::Strain(voigt) => strain_legs.get(voigt),
        }
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!("analytic fourth derivatives: no leg for {slot:?}"))
        })
    };

    // --- the distinct unordered pairs the request touches -------------------
    let needed = quadruples.unordered_pairs();
    let pair_index = |i: Slot, j: Slot| -> Result<usize> {
        let key = (i.min(j), i.max(j));
        needed.binary_search(&key).map_err(|_| {
            GxtbError::InvalidInput(format!(
                "analytic fourth derivatives: pair {key:?} was not prepared"
            ))
        })
    };
    let needs_mixed = needed.iter().any(|(a, b)| {
        matches!(a, Slot::Pattern(_)) && matches!(b, Slot::Field(_))
            || matches!(a, Slot::Field(_)) && matches!(b, Slot::Pattern(_))
    });
    // The mixed (R, F) frozen Fock table needs the state mutably: built
    // before the shared context borrows it.
    let mixed_table = if needs_mixed {
        Some(MixedFieldGeometry::build(
            calculator,
            molecule,
            &scf,
            &mut generated,
        )?)
    } else {
        None
    };

    // --- phase 1: the frozen pair objects (F^{(ij)}_frozen, S^{(ij)}, the
    // two F_P partners) through the shared adapter (immutable state) ---
    let frozen_pairs = {
        let context = ResponseContext {
            calculator,
            molecule,
            options: &scf,
            state: &generated,
            density: &density,
        };
        let mut adapter = JetFrozenAdapter::new(&context).with_nuclear_patterns(patterns);
        if let Some(mixed) = mixed_table.as_ref() {
            adapter = adapter.with_mixed_field_geometry(mixed);
        }
        // The frozen-kernel Jet, built once, for the STRAIN pairs only. It is
        // a separate route from the adapter ON PURPOSE: the adapter dispatches
        // on `PerturbationId`, whose strain identity is the RAW tensor
        // component, while a `Slot::Strain` is a CONV-VOIGT amplitude — see
        // `strain_frozen_pair`.
        let strain_engine = uses_strain.then(|| {
            crate::response::kernel_jet::FrozenKernelJet::new(
                calculator, molecule, &scf, &generated, &density,
            )
        });
        // Independent per pair (the adapter and the engine are read-only apart
        // from their build-once caches): in parallel, a memory-bounded number
        // at a time, collected in pair order (`ordered_parallel_map`).
        ordered_parallel_map(
            &needed,
            frozen_parallel_concurrency(nao, FROZEN_PAIR_WORK_BYTES_PER_AO_PAIR),
            |&(i, j)| {
                let (leg_i, leg_j) = (leg(i)?, leg(j)?);
                match (i, j) {
                    (Slot::Strain(_), Slot::Strain(_))
                    | (Slot::Strain(_), Slot::Pattern(_))
                    | (Slot::Pattern(_), Slot::Strain(_)) => {
                        let engine = strain_engine.as_ref().ok_or_else(|| {
                            GxtbError::InvalidInput(
                                "analytic fourth derivatives: a strain pair was requested \
                                 without the frozen-kernel Jet being built"
                                    .to_string(),
                            )
                        })?;
                        strain_frozen_pair(
                            engine,
                            &slot_direction(patterns, i),
                            &slot_direction(patterns, j),
                            &leg_i.density,
                            &leg_j.density,
                        )
                    }
                    // (strain, field) cannot be requested: a strain slot needs a
                    // cell and a periodic field slot is refused before the SCF.
                    // This arm answers rather than panics.
                    (Slot::Strain(_), _) | (_, Slot::Strain(_)) => Err(strain_slot_refusal()),
                    _ => frozen_pair_objects(
                        Some(&adapter),
                        leg_i.id,
                        leg_j.id,
                        &leg_i.density,
                        &leg_j.density,
                    ),
                }
            },
        )?
    };

    let legs_and_frozen_seconds = stage_clock.elapsed().as_secs_f64();
    // --- phase 2: the pair solves and their completed objects (mutable state)
    let mut pairs: Vec<PairData> = Vec::with_capacity(needed.len());
    for (k, &(i, j)) in needed.iter().enumerate() {
        let frozen = &frozen_pairs[k];
        let (leg_i, leg_j) = (leg(i)?, leg(j)?);
        let response = second_order_pair_response(
            &mut generated,
            &scf,
            &options.solver,
            &propagator,
            &system,
            leg_i,
            leg_j,
            frozen,
        )?;
        let objects = second_order_pair_objects(
            &mut generated,
            &scf,
            &propagator,
            &system,
            leg_i,
            leg_j,
            frozen,
            &response,
        )?;
        status = status.and(objects.status);
        let (uu, variation) = {
            let state = &generated.electronic_state;
            let potential = &mut generated.scc_potential;
            let mut kernel = |dp: &Matrix| -> Result<Matrix> {
                cpscf_analytic_kernel_apply(state, potential, &scf, dp)
            };
            (
                UuBlock::new(&propagator, leg_i, leg_j, &mut kernel)?,
                VariationObjects::new(&propagator, &objects, &mut kernel)?,
            )
        };
        // S^{(ij)}: the nuclear pair's frozen overlap; a proven zero for any
        // pair with a field slot (the AO basis is field-independent).
        let overlap = match frozen.overlap.clone() {
            Some(overlap) => overlap,
            None if matches!(i, Slot::Field(_)) || matches!(j, Slot::Field(_)) => {
                Matrix::zeros(nao, nao)
            }
            None => {
                return Err(GxtbError::InvalidInput(format!(
                    "analytic fourth derivatives: the nuclear pair {:?} has no S^(ij)",
                    (i, j)
                )));
            }
        };
        let w_uu = to_ao(
            &propagator,
            &energy_weighted_uu_core(
                &propagator,
                &leg_i.rotation,
                &leg_i.multiplier_mo,
                &leg_j.rotation,
                &leg_j.multiplier_mo,
            )?,
        )?;
        pairs.push(PairData {
            uu,
            variation,
            overlap,
            w_uu,
        });
    }
    status.check("analytic fourth derivatives (pairs)", &options.assembly)?;
    let w_pattern: Vec<Matrix> = pattern_legs
        .iter()
        .map(|leg| first_order_energy_weighted_density(&propagator, leg))
        .collect::<Result<_>>()?;
    let w_field: Vec<Matrix> = field_legs
        .iter()
        .map(|leg| first_order_energy_weighted_density(&propagator, leg))
        .collect::<Result<_>>()?;
    let w_strain: Vec<Matrix> = strain_legs
        .iter()
        .map(|leg| first_order_energy_weighted_density(&propagator, leg))
        .collect::<Result<_>>()?;
    let zero = Matrix::zeros(nao, nao);
    let tables = SlotTables {
        w_pattern: &w_pattern,
        w_field: &w_field,
        w_strain: &w_strain,
        s_pattern: &s_pattern,
        s_strain: &s_strain,
        zero: &zero,
    };

    // --- phase 3: the frozen scalars and the assembly (immutable state) ----
    let context = FrozenContext::gather(calculator, molecule, &scf, &generated, &density)?;
    let pairs_seconds = stage_clock.elapsed().as_secs_f64() - legs_and_frozen_seconds;
    // One quadruple's value — the body of the former serial loop. The
    // quadruples are independent (every input is read-only, `g` and `h` are
    // pure), so they run in parallel, a memory-bounded number at a time, and
    // the values are collected in request order: each is computed by the same
    // code on the same inputs, so the list is the serial one bit for bit.
    let quadruple_value = |q: &[Slot; 4]| -> Result<f64> {
        let mut g = |x: &Matrix, y: &Matrix| -> Result<Matrix> {
            restricted_g_bilinear(
                &generated.electronic_state,
                &generated.scc_potential,
                &scf,
                x,
                y,
            )
        };
        let mut h = |x: &Matrix, y: &Matrix, z: &Matrix| -> Result<Matrix> {
            restricted_h_trilinear(
                &generated.electronic_state,
                &generated.scc_potential,
                &scf,
                x,
                y,
                z,
            )
        };
        let leg_refs = [leg(q[0])?, leg(q[1])?, leg(q[2])?, leg(q[3])?];
        let mut uu_refs: Vec<&UuBlock> = Vec::with_capacity(6);
        for ((i, j), _) in SLOT_PAIRS {
            uu_refs.push(&pairs[pair_index(q[i], q[j])?].uu);
        }
        let mut var_refs: Vec<&VariationObjects> = Vec::with_capacity(3);
        for [(i, j), _] in PAIRINGS {
            var_refs.push(&pairs[pair_index(q[i], q[j])?].variation);
        }
        let scope_frozen = crate::profiler::profile_scope("quartic.quadruple.frozen");
        let scalars = quadruple_frozen(
            &context,
            &propagator,
            patterns,
            *q,
            leg_refs,
            &pairs,
            &pair_index,
            &tables,
        )?;
        drop(scope_frozen);
        let _scope_assembly = crate::profiler::profile_scope("quartic.quadruple.assembly");
        let frozen = FourthOrderFrozen::with_scalars(q.map(Slot::kind), scalars)?;
        fourth_derivative(
            &propagator,
            leg_refs,
            [
                uu_refs[0], uu_refs[1], uu_refs[2], uu_refs[3], uu_refs[4], uu_refs[5],
            ],
            [var_refs[0], var_refs[1], var_refs[2]],
            &frozen,
            &mut g,
            &mut h,
            status,
            &options.assembly,
        )
    };
    let evaluations = quadruples.evaluate(
        frozen_parallel_concurrency(nao, QUADRUPLE_WORK_BYTES_PER_AO_PAIR),
        quadruple_value,
        sink,
    )?;
    // The periodic frozen-kernel Jet: on a cell the NUCLEAR legs read the periodic AES F_R terms, which
    // are the retired ledger-row FD rows only under DIAG_PERIODIC_AES_FR_FD;
    // the tensor then says what it is. Only a pattern slot has such a leg: the strain carriers are analytic in every
    // sector (the rule `cubic_force::analytic_third_derivatives_along` keeps),
    // so a pure-strain request — the analytic C4 — is not relabelled. Until
    // it was, and the C1111 gate failed on exactly that assertion
    // the first time it ran to completion.
    let uses_patterns = quadruples.uses(|slot| matches!(slot, Slot::Pattern(_)));
    let inherited = if uses_patterns {
        super::cubic_force::periodic_aes_fd_rows(molecule, &generated)
    } else {
        None
    };
    let mut warnings = Vec::new();
    if let Some(step) = inherited {
        warnings.push(super::cubic_force::periodic_aes_warning(step));
    }
    // The stage costs, MEASURED and reported (design section 12 the heavy-gate backlog): a
    // caller pricing a tensor needs to know which stage is the cost, and a
    // run that prints nothing for hours is an audit finding, not a feature.
    //
    // ONE path: the warning sink, and NOT also `warnings`. The line used to
    // take both, and every surface that reads both showed it twice -- the
    // report printers re-log a carried line indented (`log.warn("  {line}")`)
    // while the sink carries it bare, so Python's exact-text merge of the
    // capture with `report.warnings` raised two UserWarnings, and the CLI's
    // `--quartic-cartesian` printed the sink's copy and then the report's.
    // The sink is the path that reaches EVERY caller: the VPT2 force field,
    // the analytic hyper-Raman derivatives, the analytic FOEC and the CLI's
    // `--quartic-along` / block routes never print this struct's `warnings`,
    // and `tests/cli_golden/anharm` pins the sink's line. It is a cost
    // measurement, not a verdict on the tensor, so `warnings` keeps its
    // documented content (the `[provenance]` line) and `converged` is
    // untouched -- the rule `vibrational`'s APT cache counter already follows.
    let quadruples_seconds =
        stage_clock.elapsed().as_secs_f64() - legs_and_frozen_seconds - pairs_seconds;
    let timing = format!(
        "MEASURED [quartic-engine] {leg_solves} first-order legs + the frozen pair objects in \
         {legs_and_frozen_seconds:.1} s, {} second-order pair solves in {pairs_seconds:.1} s, \
         {} quadruples (frozen scalars + 2n+2 assembly) in {quadruples_seconds:.1} s",
        pairs.len(),
        evaluations
    );
    crate::diagnostics::warning_sink::emit(&timing);
    Ok(QuarticEvaluation {
        leg_solves,
        pair_solves: pairs.len(),
        converged: status.converged,
        max_residual: status.max_residual,
        provenance: match (status.provenance(), inherited) {
            (Provenance::Analytic, Some(step)) => Provenance::FiniteDifference { step },
            (other, _) => other,
        },
        warnings,
    })
}

/// A STRAIN slot on an OPEN-SHELL reference: the open-shell engine has no
/// strain legs (`strain_response::strain_first_order_legs` is
/// restricted-only) and no per-spin strain pair; refused before any SCF with
/// the stage the cubic engine and the production `--elastic` analytic route
/// name for the same configuration.
fn open_shell_strain_refusal(class: crate::integrals::ReferenceClass) -> GxtbError {
    GxtbError::NotImplemented {
        feature: format!(
            "a STRAIN slot of the analytic fourth derivatives on the {} reference (strain \
             slots are carried on the restricted and the unrestricted reference; this class \
             has no strain response)",
            class.label()
        ),
        stage: "periodic open-shell response (design §9.1: the open-shell strain response)"
            .to_string(),
    }
}

/// The frozen scalars of one quadruple (module docs), read off the
/// density-Jet frozen functional and the raw-overlap builder.
/// Reuse a scalar only when its complete ordered request is identical.
/// The diagnostic bypass evaluates the original route for independent gates.
fn reuse_scalar<K: PartialEq, T: Clone>(
    cache: &mut Vec<(K, T)>,
    key: K,
    enabled: bool,
    evaluate: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if enabled {
        if let Some((_, value)) = cache.iter().find(|(held, _)| *held == key) {
            return Ok(value.clone());
        }
    }
    let value = evaluate()?;
    if enabled {
        cache.push((key, value.clone()));
    }
    Ok(value)
}

#[allow(clippy::too_many_arguments)]
/// The four Cartesian patterns of `q` when every slot is a pattern.
pub(super) fn polarization_patterns(
    patterns: &[Vec<[f64; 3]>],
    q: [Slot; 4],
) -> Option<[&[[f64; 3]]; 4]> {
    let mut out: [&[[f64; 3]]; 4] = [&[]; 4];
    for (k, slot) in q.iter().enumerate() {
        match slot {
            Slot::Pattern(index) => out[k] = patterns.get(*index)?.as_slice(),
            _ => return None,
        }
    }
    Some(out)
}

/// The three Cartesian patterns of `slots` when every slot is a pattern.
pub(super) fn polarization_triple(
    patterns: &[Vec<[f64; 3]>],
    slots: [Slot; 3],
) -> Option<[&[[f64; 3]]; 3]> {
    let mut out: [&[[f64; 3]]; 3] = [&[]; 3];
    for (k, slot) in slots.iter().enumerate() {
        match slot {
            Slot::Pattern(index) => out[k] = patterns.get(*index)?.as_slice(),
            _ => return None,
        }
    }
    Some(out)
}

fn signed_pattern<const K: usize>(patterns: &[&[[f64; 3]]; K], eps: &[f64; K]) -> Vec<[f64; 3]> {
    (0..patterns[0].len())
        .map(|atom| {
            std::array::from_fn(|axis| (0..K).map(|k| eps[k] * patterns[k][atom][axis]).sum::<f64>())
        })
        .collect()
}

/// `∂_s D³E[a,b,c]` at the density `P + s X` for three Cartesian patterns, by
/// the polarization identity of the symmetric trilinear form
/// `T(a,b,c) = (1/24) Σ_{ε₂,ε₃ = ±1} ε₂ε₃ T(v_ε)³`, `v_ε = a + ε₂b + ε₃c`
/// (`ε₁ = +1`: the cubic form is odd and so is the sign product).
///
/// §12 PERF: per sign one `Jet<2, 4, 15>` (the path and the density) with its
/// geometry factors staged on a `Jet<1, 3, 4>`, against one `Jet<4, 4, 70>`
/// staged on a `Jet<3, 3, 20>`.
pub(super) fn polarized_third_with_density(
    context: &FrozenContext<'_>,
    patterns: &[&[[f64; 3]]; 3],
    density: &Matrix,
) -> Result<f64> {
    polarized_third(context, patterns, PolarizedDensity::Total(density))
}

/// The density direction of [`polarized_third`]: the total density of a
/// closed-shell reference, or the per-spin pair of an open-shell one.
pub(super) enum PolarizedDensity<'a> {
    Total(&'a Matrix),
    Spin(&'a Matrix, &'a Matrix),
}

/// [`polarized_third_with_density`] for either reference class.
pub(super) fn polarized_third(
    context: &FrozenContext<'_>,
    patterns: &[&[[f64; 3]]; 3],
    density: PolarizedDensity<'_>,
) -> Result<f64> {
    let _scope = crate::profiler::profile_scope("quartic.frozen.b.polarized");
    let mut total = 0.0;
    for e2 in [1.0f64, -1.0] {
        for e3 in [1.0f64, -1.0] {
            let path = Direction::Cartesian(signed_pattern(patterns, &[1.0, e2, e3]));
            let stage = build_stage::<1, 3, 4>(context, vec![path.clone()])?;
            let geometry = context.seed().seed_route_a::<2, 4, 15>(&JetDirections::new(
                vec![path, Direction::Field([0.0; 3])],
                4,
            )?)?;
            let energy = match density {
                PolarizedDensity::Total(x) => {
                    let dens = context.density_jet::<2, 4, 15>(&[(1, x)])?;
                    context.on_seeds(&stage.0, &stage.1, &geometry, &dens, None)?
                }
                PolarizedDensity::Spin(x_alpha, x_beta) => {
                    let (alpha, beta) =
                        context.spin_density_jets::<2, 4, 15>(&[(1, x_alpha, x_beta)])?;
                    let total: super::strain_frozen::JetMat<crate::jet::Jet<2, 4, 15>> = alpha
                        .iter()
                        .zip(beta.iter())
                        .map(|(a, b)| a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect())
                        .collect();
                    context.on_seeds(&stage.0, &stage.1, &geometry, &total, Some((&alpha, &beta)))?
                }
            };
            let value = energy
                .total
                .derivative(&[3, 1])
                .ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "analytic quartic force constants: the polarized frozen functional \
                         carries no (3,1) derivative"
                            .to_string(),
                    )
                })?;
            total += e2 * e3 * value;
        }
    }
    Ok(total / 24.0)
}

/// `E^{(abcd)}_frozen` on the base density for four Cartesian slot patterns,
/// by the polarization identity of the symmetric four-linear form
/// `D⁴E[a,b,c,d] = (1/192) Σ_{ε₂,ε₃,ε₄ = ±1} ε₂ε₃ε₄ D⁴E[v_ε]⁴`,
/// `v_ε = a + ε₂b + ε₃c + ε₄d` (`ε₁ = +1`: the quartic form is even).
///
/// §12 PERF: one `Jet<1, 4, 5>` per sign (a product costs 15 multiply-adds
/// against the 495 of the `Jet<4, 4, 70>` on the four directions), eight in
/// all. The identity is exact; its rounding is that of an eight-term sum of
/// directional derivatives of the size of `D⁴E[v]`.
pub(super) fn polarized_fourth(
    context: &FrozenContext<'_>,
    patterns: &[&[[f64; 3]]; 4],
) -> Result<f64> {
    let _scope = crate::profiler::profile_scope("quartic.frozen.a.polarized");
    let mut signs = Vec::with_capacity(8);
    for e2 in [1.0f64, -1.0] {
        for e3 in [1.0f64, -1.0] {
            for e4 in [1.0f64, -1.0] {
                signs.push([1.0, e2, e3, e4]);
            }
        }
    }
    let values: Vec<f64> = signs
        .iter()
        .map(|eps| -> Result<f64> {
            let combined = signed_pattern(patterns, eps);
            let geometry = context
                .seed()
                .seed_route_a::<1, 4, 5>(&JetDirections::new(vec![Direction::Cartesian(combined)], 4)?)?;
            context
                .on_seed(&geometry)?
                .total
                .derivative(&[4])
                .ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "analytic quartic force constants: the polarized frozen functional \
                         carries no fourth directional derivative"
                            .to_string(),
                    )
                })
                .map(|value| eps[1] * eps[2] * eps[3] * value)
        })
        .collect::<Result<_>>()?;
    Ok(values.iter().sum::<f64>() / 192.0)
}

/// The geometry-only factors of the frozen functional (the seed and its
/// AO-pair blocks) on `GD` slot directions, differentiated to order `GO`
/// (§12 PERF: the staged frozen functional).
///
/// Every density-carrying evaluation of [`quadruple_frozen`] reads a
/// coefficient whose GEOMETRY multi-index has total order `GD` (each seeded
/// slot direction once), so the integral Jets (S, H0, the ACP projector, the
/// H0 anisotropy, the AES moment blocks and their interactions) need only
/// that order on those `GD` variables, not the full `Jet<D, O, N>` of the
/// evaluation. [`FrozenContext::on_seeds`] promotes them; the coefficients of
/// geometry order `<= GO` are those of the one-seed functional
/// (`frozen_energy_staged`), so the value is the one-seed value up to the
/// rounding of a shorter product.
pub(super) type Stage<const GD: usize, const GO: usize, const GN: usize> = (
    crate::jet::builder::SeededGeometry<crate::jet::Jet<GD, GO, GN>>,
    super::strain_frozen::FrozenBlocks<crate::jet::Jet<GD, GO, GN>>,
);

pub(super) fn build_stage<const GD: usize, const GO: usize, const GN: usize>(
    context: &FrozenContext<'_>,
    directions: Vec<Direction>,
) -> Result<Stage<GD, GO, GN>> {
    let _scope = crate::profiler::profile_scope("quartic.frozen.stage");
    let factors = context
        .seed()
        .seed_route_a::<GD, GO, GN>(&JetDirections::new(directions, GO)?)?;
    let blocks = context.blocks(&factors)?;
    Ok((factors, blocks))
}

/// The memoized stage of `key` (bounded by the per-quadruple key count).
pub(super) fn stage_for<'m, K: PartialEq + Copy, const GD: usize, const GO: usize, const GN: usize>(
    memo: &'m mut Vec<(K, Stage<GD, GO, GN>)>,
    key: K,
    build: impl FnOnce() -> Result<Stage<GD, GO, GN>>,
) -> Result<&'m Stage<GD, GO, GN>> {
    if let Some(index) = memo.iter().position(|(held, _)| *held == key) {
        return Ok(&memo[index].1);
    }
    memo.push((key, build()?));
    Ok(&memo.last().expect("just pushed").1)
}

/// Whether the staged route is disabled (`DIAG_QUARTIC_UNSTAGED`): the
/// one-seed functional, kept as the reference the staged one is gated on.
pub(super) fn quartic_unstaged() -> bool {
    crate::diagnostics::flag("DIAG_QUARTIC_UNSTAGED")
}

fn quadruple_frozen(
    context: &FrozenContext<'_>,
    propagator: &OccVirtResponsePropagator,
    patterns: &[Vec<[f64; 3]>],
    q: [Slot; 4],
    legs: [&FirstOrderLeg; 4],
    pairs: &[PairData],
    pair_index: &dyn Fn(Slot, Slot) -> Result<usize>,
    tables: &SlotTables<'_>,
) -> Result<NuclearFrozenScalars> {
    let direction = |slot: Slot| -> Direction { slot_direction(patterns, slot) };
    let field0 = || Direction::Field([0.0; 3]);
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!(
            "analytic quartic force constants: the frozen functional carries no {what}"
        ))
    };
    let seed = context.seed();
    let f = &propagator.occupations;
    let pair = |i: usize, j: usize| -> Result<usize> { pair_index(q[i], q[j]) };

    // (A) E^{(abcd)}_frozen − Tr(W S^{(abcd)}) on the base (P, W).
    let scope_a = crate::profiler::profile_scope("quartic.frozen.a");
    let geom4 = seed.seed_route_a::<4, 4, 70>(&JetDirections::new(
        vec![
            direction(q[0]),
            direction(q[1]),
            direction(q[2]),
            direction(q[3]),
        ],
        4,
    )?)?;
    let mut explicit = match polarization_patterns(patterns, q) {
        // §12 PERF: four Cartesian slots — the multilinear coefficient by the
        // polarization identity over eight one-variable fourth-order Jets.
        Some(patterns4) if !crate::diagnostics::flag("DIAG_QUARTIC_UNPOLARIZED") => {
            polarized_fourth(context, &patterns4)?
        }
        _ => context
            .on_seed(&geom4)?
            .total
            .derivative(&[1, 1, 1, 1])
            .ok_or_else(|| missing("(1,1,1,1)"))?,
    };
    // Tr(S^{(abc)} W^d): the raw-overlap builder on the same four-direction
    // seed, contracted with the four W^d; the multi-index with the zero on
    // slot d is S^{(abc)}.
    let alphas: Vec<[u8; 4]> = vec![[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]];
    let weights: Vec<&Matrix> = q
        .iter()
        .map(|&slot| tables.w(slot))
        .collect::<Result<_>>()?;
    let traces = contract(
        &seed.builder(&geom4, MatrixKind::RawOverlap)?,
        &weights,
        &MaterializeMask::<4>::exactly(alphas.clone())?,
    )?;

    // Semi-diagonal force constants repeat identical ordered geometry and
    // density requests. Retain only scalar results inside this quadruple,
    // so memory does not grow with the number of modes or quadruples.
    let mut b_values = Vec::new();
    let mut c_values = Vec::new();
    let mut d_values = Vec::new();
    let mut duu_values = Vec::new();
    let mut e_values = Vec::new();
    let reuse = !crate::diagnostics::flag("DIAG_QUARTIC_DISABLE_SCALAR_REUSE");
    let staged = !quartic_unstaged();
    let polarized = !crate::diagnostics::flag("DIAG_QUARTIC_UNPOLARIZED");
    // Stages on one slot (blocks D) and on an ordered slot pair (blocks C and
    // E): per-quadruple, at most 4 and 12 entries.
    let mut slot_stage: Vec<(Slot, Stage<1, 1, 2>)> = Vec::with_capacity(4);
    let mut pair_stage: Vec<((Slot, Slot), Stage<2, 2, 6>)> = Vec::with_capacity(12);

    drop(scope_a);
    // (B) Σ_4 [Tr(F^{(abc)} P^d) − Tr(S^{(abc)} W^d)].
    let scope_b = crate::profiler::profile_scope("quartic.frozen.b");
    for d in 0..4 {
        let others: Vec<usize> = (0..4).filter(|&s| s != d).collect();
        let key = [q[others[0]], q[others[1]], q[others[2]], q[d]];
        explicit += reuse_scalar(&mut b_values, key, reuse, || {
            let dirs = JetDirections::new(
                vec![
                    direction(q[others[0]]),
                    direction(q[others[1]]),
                    direction(q[others[2]]),
                    field0(),
                ],
                4,
            )?;
            if let (Some(three), true) = (
                polarization_triple(patterns, [q[others[0]], q[others[1]], q[others[2]]]),
                polarized,
            ) {
                return polarized_third_with_density(context, &three, &legs[d].density);
            }
            let geom = seed.seed_route_a::<4, 4, 70>(&dirs)?;
            let dens = context.density_jet::<4, 4, 70>(&[(3, &legs[d].density)])?;
            let energy = if staged {
                let stage = build_stage::<3, 3, 20>(
                    context,
                    vec![
                        direction(q[others[0]]),
                        direction(q[others[1]]),
                        direction(q[others[2]]),
                    ],
                )?;
                context.on_seeds(&stage.0, &stage.1, &geom, &dens, None)?
            } else {
                context.on_seed_with_density(&geom, &dens)?
            };
            let value = energy
                .total
                .derivative(&[1, 1, 1, 1])
                .ok_or_else(|| missing("(1,1,1,s)"))?;
            Ok(value)
        })?;
        explicit -= traces
            .trace(d, &alphas[d])
            .ok_or_else(|| missing("S^(abc) W^d trace"))?;
    }

    // The Route-A seeds below depend ONLY on the slot directions they are
    // built from, never on the densities placed on the remaining variables —
    // so a quadruple that repeats a slot (the semi-diagonal Φ_iijj of the
    // anharmonic route repeats two of four) rebuilds the same descriptor Jet
    // several times. These three memos are per-QUADRUPLE and therefore
    // bounded by 6, 4 and 3 entries; nothing is cached across quadruples, so
    // no budget is needed. The seeds are pure functions of their keys, so
    // reusing one is bit-identical to rebuilding it.
    let mut pair_seed_5_4: Vec<((Slot, Slot), _)> = Vec::with_capacity(6);
    let mut slot_seed_4_4: Vec<(Slot, _)> = Vec::with_capacity(4);
    let mut slot_seed_3_3: Vec<(Slot, _)> = Vec::with_capacity(4);

    drop(scope_b);
    // (C) Σ_6 [⟨P^c, F^{(ab)}_P[P^d]⟩ + Tr(F^{(ab)} P^{(cd)}_UU) − Tr(S^{(ab)} W^{(cd)}_UU)].
    let scope_c = crate::profiler::profile_scope("quartic.frozen.c");
    for ((i, j), (k, l)) in SLOT_PAIRS {
        let pair_ij = &pairs[pair(i, j)?];
        let pair_kl = &pairs[pair(k, l)?];
        let scalar_key = [q[i], q[j], q[k], q[l]];
        let contribution = reuse_scalar(&mut c_values, scalar_key, reuse, || {
            let key = (q[i], q[j]);
            if !pair_seed_5_4.iter().any(|(held, _)| *held == key) {
                let dirs = JetDirections::new(
                    vec![
                        direction(q[i]),
                        direction(q[j]),
                        field0(),
                        field0(),
                        field0(),
                    ],
                    4,
                )?;
                pair_seed_5_4.push((key, seed.seed_route_a::<5, 4, 126>(&dirs)?));
            }
            let geom = &pair_seed_5_4
                .iter()
                .find(|(held, _)| *held == key)
                .expect("just inserted")
                .1;
            let dens = context.density_jet::<5, 4, 126>(&[
                (2, &legs[k].density),
                (3, &legs[l].density),
                (4, &pair_kl.uu.density),
            ])?;
            let energy = if staged {
                let stage = stage_for(&mut pair_stage, key, || {
                    build_stage::<2, 2, 6>(context, vec![direction(q[i]), direction(q[j])])
                })?;
                context.on_seeds(&stage.0, &stage.1, geom, &dens, None)?
            } else {
                context.on_seed_with_density(geom, &dens)?
            };
            let first = energy
                .total
                .derivative(&[1, 1, 1, 1, 0])
                .ok_or_else(|| missing("(1,1,s,u)"))?;
            let second = energy
                .total
                .derivative(&[1, 1, 0, 0, 1])
                .ok_or_else(|| missing("(1,1,v)"))?;
            Ok([first, second])
        })?;
        explicit += contribution[0];
        explicit += contribution[1];
        explicit -= pair_ij.overlap.trace_product(&pair_kl.w_uu)?;
    }

    drop(scope_c);
    // (D) Σ_4 [g^{(a)}[P^b,P^c,P^d] − Tr(S^{(a)} W^{(bcd)}_ΛUU)] + Σ_12 ⟨P^{(bc)}_UU, F^{(a)}_P[P^d]⟩.
    let scope_d = crate::profiler::profile_scope("quartic.frozen.d");
    let norb = propagator.num_orbitals();
    for a in 0..4 {
        let others: Vec<usize> = (0..4).filter(|&s| s != a).collect();
        let key = q[a];
        if !slot_seed_4_4.iter().any(|(held, _)| *held == key) {
            let dirs = JetDirections::new(vec![direction(key), field0(), field0(), field0()], 4)?;
            slot_seed_4_4.push((key, seed.seed_route_a::<4, 4, 70>(&dirs)?));
        }
        let geom = &slot_seed_4_4
            .iter()
            .find(|(held, _)| *held == key)
            .expect("just inserted")
            .1;
        let scalar_key = [q[a], q[others[0]], q[others[1]], q[others[2]]];
        explicit += reuse_scalar(&mut d_values, scalar_key, reuse, || {
            let dens = context.density_jet::<4, 4, 70>(&[
                (1, &legs[others[0]].density),
                (2, &legs[others[1]].density),
                (3, &legs[others[2]].density),
            ])?;
            let energy = if staged {
                let stage = stage_for(&mut slot_stage, key, || {
                    build_stage::<1, 1, 2>(context, vec![direction(key)])
                })?;
                context.on_seeds(&stage.0, &stage.1, geom, &dens, None)?
            } else {
                context.on_seed_with_density(geom, &dens)?
            };
            let value = energy
                .total
                .derivative(&[1, 1, 1, 1])
                .ok_or_else(|| missing("(1,s,u,v)"))?;
            Ok(value)
        })?;
        // The order-3 seed below depends on slot `a` ALONE, so it used to be
        // rebuilt three times per `a` (twelve times per quadruple) for three
        // evaluations that differ only in their densities. Hoisted into the
        // per-quadruple memo: four builds per quadruple at most, and two when
        // the quadruple repeats a slot.
        if !slot_seed_3_3.iter().any(|(held, _)| *held == key) {
            let dirs3 = JetDirections::new(vec![direction(key), field0(), field0()], 3)?;
            slot_seed_3_3.push((key, seed.seed_route_a::<3, 3, 20>(&dirs3)?));
        }
        let geom3 = &slot_seed_3_3
            .iter()
            .find(|(held, _)| *held == key)
            .expect("just inserted")
            .1;
        for (x, y, z) in [(0usize, 1usize, 2usize), (0, 2, 1), (1, 2, 0)] {
            let (b, c, d) = (others[x], others[y], others[z]);
            let puu = &pairs[pair(b, c)?].uu.density;
            let scalar_key = [q[a], q[b].min(q[c]), q[b].max(q[c]), q[d]];
            explicit += reuse_scalar(&mut duu_values, scalar_key, reuse, || {
                let dens3 = context.density_jet::<3, 3, 20>(&[(1, puu), (2, &legs[d].density)])?;
                let energy = if staged {
                    let stage = stage_for(&mut slot_stage, key, || {
                        build_stage::<1, 1, 2>(context, vec![direction(key)])
                    })?;
                    context.on_seeds(&stage.0, &stage.1, geom3, &dens3, None)?
                } else {
                    context.on_seed_with_density(geom3, &dens3)?
                };
                let value = energy
                    .total
                    .derivative(&[1, 1, 1])
                    .ok_or_else(|| missing("(1,s,u) with P_UU"))?;
                Ok(value)
            })?;
        }
        // W^{(bcd)}_ΛUU = C Σ_{perm (x,y,z)} U^z f ε^y_o U^{xᵀ} Cᵀ.
        let mut core = Matrix::zeros(norb, norb);
        for (x, y, z) in [
            (0usize, 1usize, 2usize),
            (0, 2, 1),
            (1, 0, 2),
            (1, 2, 0),
            (2, 0, 1),
            (2, 1, 0),
        ] {
            let (lx, ly, lz) = (legs[others[x]], legs[others[y]], legs[others[z]]);
            core.add_assign(
                &scale_columns(&lz.rotation, f)
                    .mul(&ly.multiplier_mo)?
                    .mul(&lx.rotation.transpose())?,
            )?;
        }
        let w = to_ao(propagator, &core)?;
        explicit -= tables.s(q[a])?.trace_product(&w)?;
    }

    drop(scope_d);
    // (E) the frozen pieces of the three pairing functionals.
    let _scope_e = crate::profiler::profile_scope("quartic.frozen.e");
    let mut pairing = [0.0_f64; 3];
    // Its own memo: the order is 3 here, not 4, so these seeds are a
    // different type from block (C)'s and cannot be shared with them. At
    // most three entries.
    let mut pairing_seed_5_3: Vec<((Slot, Slot), _)> = Vec::with_capacity(3);
    for (p, [(i, j), (k, l)]) in PAIRINGS.iter().enumerate() {
        let variation = &pairs[pair(*i, *j)?].variation;
        let pair_kl = &pairs[pair(*k, *l)?];
        let scalar_key = [q[*i].min(q[*j]), q[*i].max(q[*j]), q[*k], q[*l]];
        let mut value = reuse_scalar(&mut e_values, scalar_key, reuse, || {
            let key = (q[*k], q[*l]);
            if !pairing_seed_5_3.iter().any(|(held, _)| *held == key) {
                let dirs = JetDirections::new(
                    vec![
                        direction(q[*k]),
                        direction(q[*l]),
                        field0(),
                        field0(),
                        field0(),
                    ],
                    3,
                )?;
                pairing_seed_5_3.push((key, seed.seed_route_a::<5, 3, 56>(&dirs)?));
            }
            let geom = &pairing_seed_5_3
                .iter()
                .find(|(held, _)| *held == key)
                .expect("just inserted")
                .1;
            let dens = context.density_jet::<5, 3, 56>(&[
                (2, &variation.density),
                (3, &legs[*l].density),
                (4, &legs[*k].density),
            ])?;
            let energy = if staged {
                let stage = stage_for(&mut pair_stage, key, || {
                    build_stage::<2, 2, 6>(context, vec![direction(q[*k]), direction(q[*l])])
                })?;
                context.on_seeds(&stage.0, &stage.1, geom, &dens, None)?
            } else {
                context.on_seed_with_density(geom, &dens)?
            };
            let mut value = energy
                .total
                .derivative(&[1, 1, 1, 0, 0])
                .ok_or_else(|| missing("(k,l,δ)"))?;
            value += energy
                .total
                .derivative(&[1, 0, 1, 1, 0])
                .ok_or_else(|| missing("(k,δ,l)"))?;
            value += energy
                .total
                .derivative(&[0, 1, 1, 0, 1])
                .ok_or_else(|| missing("(l,δ,k)"))?;
            Ok(value)
        })?;
        let w_delta = to_ao(
            propagator,
            &energy_weighted_first_core(propagator, &variation.rotation, &variation.multiplier_mo)?,
        )?;
        value -= pair_kl.overlap.trace_product(&w_delta)?;
        let w_l_delta = to_ao(
            propagator,
            &energy_weighted_uu_core(
                propagator,
                &legs[*l].rotation,
                &legs[*l].multiplier_mo,
                &variation.rotation,
                &variation.multiplier_mo,
            )?,
        )?;
        let w_k_delta = to_ao(
            propagator,
            &energy_weighted_uu_core(
                propagator,
                &legs[*k].rotation,
                &legs[*k].multiplier_mo,
                &variation.rotation,
                &variation.multiplier_mo,
            )?,
        )?;
        value -= tables.s(q[*k])?.trace_product(&w_l_delta)?;
        value -= tables.s(q[*l])?.trace_product(&w_k_delta)?;
        pairing[p] = value;
    }
    Ok(NuclearFrozenScalars { explicit, pairing })
}

#[cfg(test)]
mod convention_tests {
    use super::*;
    use crate::elastic::voigt_strain_in;
    use crate::response::strain_frame::StrainBasis;

    /// CONVENTION GATE (free, no SCF): the direction a `Slot::Strain` seeds is
    /// the ENGINEERING VOIGT amplitude — `CONV-VOIGT` — for every one of the
    /// six columns, and in particular the three SHEARS carry the `½` that
    /// `StrainBasis::Engineering::tensor_from_voigt` puts there.
    ///
    /// This is the cheapest possible statement of the constraint the whole
    /// fourth-order strain path stands on. [`slot_direction`] is the ONE place
    /// a `Slot::Strain(voigt)` becomes a geometry direction: the first-order
    /// legs, the frozen pair ([`strain_frozen_pair`]) and the frozen quadruple
    /// ([`quadruple_frozen`]) all seed from it. The competing registry —
    /// `PerturbationId::Strain { a, b }`, the RAW tensor component — differs
    /// by exactly a factor of two on every shear, and this gate is what makes
    /// "the path speaks one convention" a checked statement rather than a
    /// comment.
    #[test]
    fn a_strain_slot_seeds_the_engineering_voigt_amplitude_including_the_shear_half() {
        let mut shears_checked = 0usize;
        let mut normals_checked = 0usize;
        for voigt in 0..6 {
            let Direction::Strain(seeded) = slot_direction(&[], Slot::Strain(voigt)) else {
                panic!("Slot::Strain({voigt}) must seed a strain direction");
            };
            let expected =
                voigt_strain_in(StrainBasis::Engineering, voigt, 1.0).expect("unit amplitude");
            for i in 0..3 {
                for j in 0..3 {
                    assert_eq!(
                        seeded[i][j].to_bits(),
                        expected[i][j].to_bits(),
                        "Slot::Strain({voigt}) seeds {seeded:?}, not the engineering Voigt \
                         tensor {expected:?}"
                    );
                }
            }
            let (a, b) = crate::response::strain_frame::VOIGT_PAIRS[voigt];
            if a == b {
                normals_checked += 1;
                assert_eq!(seeded[a][a], 1.0, "the normal column {voigt} must seed 1");
            } else {
                shears_checked += 1;
                // The half is the whole point: the RAW component registry has
                // 1 here, and using it would double C_44.
                assert_eq!(
                    seeded[a][b], 0.5,
                    "the shear column {voigt} must seed 1/2 off the diagonal (CONV-VOIGT), got {}",
                    seeded[a][b]
                );
                assert_eq!(seeded[a][a], 0.0, "a shear column must not seed a normal");
            }
        }
        assert_eq!(
            (normals_checked, shears_checked),
            (3, 3),
            "all six columns must be exercised, or this gate is vacuous"
        );
    }
}

#[cfg(test)]
mod tensor_request_tests {
    use super::*;

    #[test]
    fn canonical_home_requests_use_every_pair_without_materializing_all_tuples() {
        for (home, second, ndof) in [
            (1, 1, 6), (3, 3, 3), (3, 3, 6), (6, 6, 9), (3, 6, 6), (1, 9, 9),
        ] {
            let reordered = [[ndof - 1, 0, ndof - 1, 0]];
            let requests = QuarticRequests::Cartesian { home, second, ndof, reordered: &reordered };
            let explicit = requests.iter().collect::<Vec<_>>();
            assert_eq!(
                requests.unordered_pairs(),
                QuarticRequests::Explicit(&explicit).unordered_pairs()
            );
            assert_eq!(explicit.last(), Some(&reordered[0].map(Slot::Pattern)));
            assert!(explicit[..explicit.len() - 1].windows(2).all(|w| w[0] < w[1]));
            let mut seen = Vec::new();
            let count = requests
                .evaluate(
                    3,
                    |q| {
                        let id = q.iter().fold(0usize, |id, slot| {
                            let Slot::Pattern(i) = slot else { unreachable!() };
                            id * ndof + *i
                        });
                        Ok(id as f64)
                    },
                    &mut |q, value| { seen.push((q, value)); Ok(()) },
                )
                .unwrap();
            assert_eq!(count, explicit.len());
            assert!(seen.iter().zip(&explicit).all(|(actual, q)| actual.0 == *q));
        }
    }

    #[test]
    fn permutations_visit_each_distinct_index_order_once() {
        for (canonical, count) in [
            ([0, 0, 0, 0], 1),
            ([0, 0, 0, 1], 4),
            ([0, 0, 1, 1], 6),
            ([0, 1, 1, 2], 12),
            ([0, 1, 2, 3], 24),
        ] {
            let orderings = quartic_orders(canonical).collect::<Vec<_>>();
            assert_eq!(orderings.len(), count);
            assert!(orderings.windows(2).all(|w| w[0] < w[1]));
            for mut indices in orderings {
                indices.sort_unstable();
                assert_eq!(indices, canonical);
            }
        }
    }
}

/// Gates of the §12 PERF evaluation routes of [`quadruple_frozen`]: the
/// staged geometry factors and the polarization identity, each against the
/// one-seed `Jet` evaluation it replaces (the pre-PERF route, kept behind
/// `DIAG_QUARTIC_UNSTAGED` / `DIAG_QUARTIC_UNPOLARIZED`).
///
/// Tolerances: the staged route promotes geometry coefficients that are
/// identical in exact arithmetic, so only the order of the final products
/// differs — `1e-13` relative. The polarization identity is exact but sums
/// eight (four) signed directional derivatives `D⁴E[v_ε]`, each up to
/// `4⁴ = 256` (`3³ = 27`) times a unit-direction derivative, so the bound is
/// `1e-12 · (1 + max |D⁴E[v_ε]|)`, still eight orders below the
/// finite-difference gates of `tests/analytic_quartic.rs`.
#[cfg(test)]
mod staging_tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    struct Fixture {
        generated: crate::integrals::GeneratedScfState,
        density: Matrix,
        scf: GeneratedScfOptions,
        calculator: GxtbCalculator,
        molecule: Molecule,
    }

    fn fixture() -> Fixture {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let atom = |z: u8, position: [f64; 3]| Atom { atomic_number: z, position };
        let molecule = Molecule::new(
            vec![
                atom(8, [0.03, 0.05, 0.10]),
                atom(1, [1.45, 1.10, -0.20]),
                atom(1, [-1.52, 1.04, 0.17]),
            ],
            0,
        )
        .expect("water");
        let mut scf = GeneratedScfOptions::default();
        scf.include_derivative_buffers = true;
        scf.scf.energy_tolerance = 1.0e-11;
        scf.scf.density_tolerance = 1.0e-9;
        let generated = calculator.generate_scf_state(&molecule, scf.clone()).expect("scf");
        let density = generated.electronic_state.density.clone().expect("density");
        Fixture { generated, density, scf, calculator, molecule }
    }

    fn context(fx: &Fixture) -> FrozenContext<'_> {
        FrozenContext::gather(&fx.calculator, &fx.molecule, &fx.scf, &fx.generated, &fx.density)
            .expect("context")
    }

    fn symmetric(n: usize, seed: u64) -> Matrix {
        let mut state = seed;
        let mut m = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = 0.1 * (((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5);
                m[(i, j)] = v;
                m[(j, i)] = v;
            }
        }
        m
    }

    fn unit(nat: usize, coordinate: usize) -> Vec<[f64; 3]> {
        let mut p = vec![[0.0; 3]; nat];
        p[coordinate / 3][coordinate % 3] = 1.0;
        p
    }

    /// A non-unit pattern (a normal-mode-like combination).
    fn generic(nat: usize) -> Vec<[f64; 3]> {
        (0..nat)
            .map(|a| [0.3 + 0.1 * a as f64, -0.7 + 0.2 * a as f64, 0.5 - 0.15 * a as f64])
            .collect()
    }

    fn cart(p: &[[f64; 3]]) -> Direction {
        Direction::Cartesian(p.to_vec())
    }

    fn field0() -> Direction {
        Direction::Field([0.0; 3])
    }

    fn reference_fourth(ctx: &FrozenContext<'_>, p: [&[[f64; 3]]; 4]) -> f64 {
        let geom = ctx
            .seed()
            .seed_route_a::<4, 4, 70>(
                &JetDirections::new(p.iter().map(|x| cart(x)).collect(), 4).unwrap(),
            )
            .unwrap();
        ctx.on_seed(&geom).unwrap().total.derivative(&[1, 1, 1, 1]).unwrap()
    }

    fn largest_directional(ctx: &FrozenContext<'_>, p: &[&[[f64; 3]]]) -> f64 {
        let mut largest = 0.0f64;
        let k = p.len();
        for mask in 0..(1usize << (k - 1)) {
            let mut eps = vec![1.0; k];
            for (bit, e) in eps.iter_mut().enumerate().skip(1) {
                if mask >> (bit - 1) & 1 == 1 {
                    *e = -1.0;
                }
            }
            let v: Vec<[f64; 3]> = (0..p[0].len())
                .map(|a| std::array::from_fn(|x| (0..k).map(|i| eps[i] * p[i][a][x]).sum()))
                .collect();
            let geom = ctx
                .seed()
                .seed_route_a::<1, 4, 5>(&JetDirections::new(vec![Direction::Cartesian(v)], 4).unwrap())
                .unwrap();
            let e = ctx.on_seed(&geom).unwrap().total;
            largest = largest.max(e.derivative(&[4]).unwrap().abs()).max(e.derivative(&[3]).unwrap().abs());
        }
        largest
    }

    /// The polarized four-linear coefficient against the `Jet<4, 4, 70>` one
    /// on four distinct unit directions, a repeated pair, a fully repeated
    /// slot, a generic (non-unit) pattern and an all-zero pattern.
    #[test]
    fn the_polarized_fourth_derivative_is_the_four_direction_jet_coefficient() {
        let fx = fixture();
        let ctx = context(&fx);
        let nat = fx.molecule.len();
        let u: Vec<Vec<[f64; 3]>> = (0..3 * nat).map(|c| unit(nat, c)).collect();
        let g = generic(nat);
        let zero = vec![[0.0; 3]; nat];
        let cases: Vec<[&[[f64; 3]]; 4]> = vec![
            [&u[0], &u[1], &u[4], &u[8]],
            [&u[0], &u[0], &u[5], &u[5]],
            [&u[2], &u[2], &u[2], &u[2]],
            [&g, &u[3], &g, &u[7]],
            [&zero, &u[1], &u[2], &u[3]],
        ];
        for p in cases {
            let reference = reference_fourth(&ctx, p);
            let polarized = polarized_fourth(&ctx, &p).unwrap();
            let bound = 1e-12 * (1.0 + largest_directional(&ctx, &p));
            eprintln!("fourth: reference {reference:.15e}, polarized {polarized:.15e}, bound {bound:.2e}");
            assert!((reference - polarized).abs() <= bound, "{reference} vs {polarized}");
        }
    }

    /// The polarized `∂_s D³E[a,b,c]` against the unstaged `Jet<4, 4, 70>`
    /// with the density on the fourth variable, including a repeated
    /// direction and a zero density direction (the coefficient must vanish).
    #[test]
    fn the_polarized_third_derivative_with_density_is_the_four_variable_jet_coefficient() {
        let fx = fixture();
        let ctx = context(&fx);
        let nat = fx.molecule.len();
        let nao = fx.density.nrows();
        let u: Vec<Vec<[f64; 3]>> = (0..3 * nat).map(|c| unit(nat, c)).collect();
        let g = generic(nat);
        let x = symmetric(nao, 7);
        let zero = Matrix::zeros(nao, nao);
        let cases: Vec<([&[[f64; 3]]; 3], &Matrix)> = vec![
            ([&u[0], &u[4], &u[8]], &x),
            ([&u[1], &u[1], &u[6]], &x),
            ([&g, &u[2], &g], &x),
            ([&u[0], &u[4], &u[8]], &zero),
        ];
        for (p, dens) in cases {
            let geom = ctx
                .seed()
                .seed_route_a::<4, 4, 70>(
                    &JetDirections::new(vec![cart(p[0]), cart(p[1]), cart(p[2]), field0()], 4).unwrap(),
                )
                .unwrap();
            let jet_density = ctx.density_jet::<4, 4, 70>(&[(3, dens)]).unwrap();
            let reference = ctx
                .on_seed_with_density(&geom, &jet_density)
                .unwrap()
                .total
                .derivative(&[1, 1, 1, 1])
                .unwrap();
            let polarized = polarized_third_with_density(&ctx, &p, dens).unwrap();
            let bound = 1e-12 * (1.0 + 27.0 * reference.abs().max(1.0));
            eprintln!("third: reference {reference:.15e}, polarized {polarized:.15e}");
            assert!((reference - polarized).abs() <= bound, "{reference} vs {polarized}");
            if std::ptr::eq(dens, &zero) {
                assert!(polarized.abs() <= 1e-13, "a zero density direction gave {polarized}");
            }
        }
    }

    fn staged_matches<
        const GD: usize,
        const GO: usize,
        const GN: usize,
        const D: usize,
        const O: usize,
        const N: usize,
    >(
        ctx: &FrozenContext<'_>,
        geometry: Vec<Direction>,
        densities: &[(usize, &Matrix)],
        alpha: &[u8; D],
    ) {
        let mut all = geometry.clone();
        all.resize(D, field0());
        let seeded = ctx.seed().seed_route_a::<D, O, N>(&JetDirections::new(all, O).unwrap()).unwrap();
        let dens = ctx.density_jet::<D, O, N>(densities).unwrap();
        let reference = ctx.on_seed_with_density(&seeded, &dens).unwrap().total.derivative(alpha).unwrap();
        let stage = build_stage::<GD, GO, GN>(ctx, geometry).unwrap();
        let staged = ctx.on_seeds(&stage.0, &stage.1, &seeded, &dens, None).unwrap().total.derivative(alpha).unwrap();
        eprintln!("stage <{GD},{GO},{GN}> into <{D},{O},{N}> at {alpha:?}: {reference:.15e} vs {staged:.15e}");
        assert!(
            (reference - staged).abs() <= 1e-13 * reference.abs().max(1e-3),
            "{reference} vs {staged}"
        );
    }

    /// Every stage shape [`quadruple_frozen`] uses, at every coefficient it
    /// reads, against the one-seed functional.
    #[test]
    fn every_staged_shape_reproduces_the_one_seed_coefficients() {
        let fx = fixture();
        let ctx = context(&fx);
        let nat = fx.molecule.len();
        let nao = fx.density.nrows();
        let (a, b, c) = (cart(&unit(nat, 0)), cart(&unit(nat, 4)), cart(&generic(nat)));
        let (x, y, z) = (symmetric(nao, 3), symmetric(nao, 5), symmetric(nao, 9));
        // (B): three geometry slots and one density.
        staged_matches::<3, 3, 20, 4, 4, 70>(&ctx, vec![a.clone(), b.clone(), c.clone()], &[(3, &x)], &[1, 1, 1, 1]);
        // (C): a slot pair and three densities, both coefficients.
        for alpha in [[1u8, 1, 1, 1, 0], [1, 1, 0, 0, 1]] {
            staged_matches::<2, 2, 6, 5, 4, 126>(
                &ctx,
                vec![a.clone(), c.clone()],
                &[(2, &x), (3, &y), (4, &z)],
                &alpha,
            );
        }
        // (D): one slot and three (two) densities.
        staged_matches::<1, 1, 2, 4, 4, 70>(&ctx, vec![b.clone()], &[(1, &x), (2, &y), (3, &z)], &[1, 1, 1, 1]);
        staged_matches::<1, 1, 2, 3, 3, 20>(&ctx, vec![c.clone()], &[(1, &x), (2, &y)], &[1, 1, 1]);
        // (E): a slot pair, order 3, its three coefficients.
        for alpha in [[1u8, 1, 1, 0, 0], [1, 0, 1, 1, 0], [0, 1, 1, 0, 1]] {
            staged_matches::<2, 2, 6, 5, 3, 56>(
                &ctx,
                vec![b.clone(), a.clone()],
                &[(2, &x), (3, &y), (4, &z)],
                &alpha,
            );
        }
        // The polarized (B) path's stage: one path direction, order 3.
        staged_matches::<1, 3, 4, 2, 4, 15>(&ctx, vec![c.clone()], &[(1, &x)], &[3, 1]);
        // A repeated slot direction on a pair stage.
        staged_matches::<2, 2, 6, 5, 4, 126>(&ctx, vec![a.clone(), a.clone()], &[(2, &x), (3, &y), (4, &z)], &[1, 1, 1, 1, 0]);
    }

    /// The open-shell polarized routes: the fourth derivative on the converged
    /// spin densities and `∂_s D³E` along a per-spin density pair, against
    /// the four-direction Jets of the per-spin functional (a CH2F radical).
    #[test]
    fn the_open_shell_polarized_routes_match_the_per_spin_jets() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let atom = |z: u8, position: [f64; 3]| Atom { atomic_number: z, position };
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![
                atom(6, [0.01, -0.02, 0.03]),
                atom(9, [2.55, 0.04, -0.06]),
                atom(1, [-0.95, 1.78, 0.22]),
                atom(1, [-0.90, -1.70, 0.35]),
            ],
            0,
            2,
        )
        .expect("CH2F");
        let mut scf = GeneratedScfOptions::default();
        scf.include_derivative_buffers = true;
        let generated = calculator.generate_scf_state(&molecule, scf.clone()).expect("scf");
        let a = generated.electronic_state.alpha_density.clone().expect("open shell");
        let b = generated.electronic_state.beta_density.clone().expect("open shell");
        let mut total = a.clone();
        total.add_assign(&b).unwrap();
        let ctx = FrozenContext::gather(&calculator, &molecule, &scf, &generated, &total).unwrap();
        let nat = molecule.len();
        let nao = total.nrows();
        let u: Vec<Vec<[f64; 3]>> = (0..3 * nat).map(|c| unit(nat, c)).collect();
        let g = generic(nat);
        let p4: [&[[f64; 3]]; 4] = [&u[0], &g, &u[5], &u[11]];
        let reference = reference_fourth(&ctx, p4);
        let polarized = polarized_fourth(&ctx, &p4).unwrap();
        let bound = 1e-12 * (1.0 + largest_directional(&ctx, &p4));
        eprintln!("open-shell fourth: {reference:.15e} vs {polarized:.15e} (bound {bound:.2e})");
        assert!((reference - polarized).abs() <= bound);

        let (xa, xb) = (symmetric(nao, 21), symmetric(nao, 23));
        let p3: [&[[f64; 3]]; 3] = [&u[1], &g, &u[7]];
        let geom = ctx
            .seed()
            .seed_route_a::<4, 4, 70>(
                &JetDirections::new(vec![cart(p3[0]), cart(p3[1]), cart(p3[2]), field0()], 4).unwrap(),
            )
            .unwrap();
        let (ja, jb) = ctx.spin_density_jets::<4, 4, 70>(&[(3, &xa, &xb)]).unwrap();
        let reference = ctx
            .on_seed_with_spin_densities(&geom, &ja, &jb)
            .unwrap()
            .total
            .derivative(&[1, 1, 1, 1])
            .unwrap();
        let polarized = polarized_third(&ctx, &p3, PolarizedDensity::Spin(&xa, &xb)).unwrap();
        eprintln!("open-shell third: {reference:.15e} vs {polarized:.15e}");
        assert!((reference - polarized).abs() <= 1e-12 * (1.0 + 27.0 * reference.abs().max(1.0)));
        // A closed-shell density route on an open-shell context is refused,
        // not silently split between the spins.
        assert!(polarized_third(&ctx, &p3, PolarizedDensity::Total(&xa)).is_err());
    }

    /// The polarization routes are taken for Cartesian patterns only: a field
    /// or strain slot, or a pattern index outside the table, falls back to
    /// the multi-direction Jet (`None`).
    #[test]
    fn polarization_is_refused_for_non_pattern_slots() {
        let patterns = vec![vec![[1.0, 0.0, 0.0]], vec![[0.0, 1.0, 0.0]]];
        let p = Slot::Pattern;
        assert!(polarization_patterns(&patterns, [p(0), p(1), p(0), p(1)]).is_some());
        assert!(polarization_patterns(&patterns, [p(0), p(1), p(0), Slot::Field(2)]).is_none());
        assert!(polarization_patterns(&patterns, [Slot::Strain(0), p(1), p(0), p(1)]).is_none());
        assert!(polarization_patterns(&patterns, [p(0), p(1), p(2), p(1)]).is_none());
        assert!(polarization_triple(&patterns, [p(0), p(1), p(1)]).is_some());
        assert!(polarization_triple(&patterns, [p(0), Slot::Field(0), p(1)]).is_none());
        assert!(polarization_triple(&patterns, [p(0), p(1), Slot::Strain(3)]).is_none());
        assert!(polarization_triple(&patterns, [p(5), p(1), p(1)]).is_none());
    }
}
