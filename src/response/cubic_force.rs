// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic cubic force constants `Φ_abc = ∂³E/∂R_a∂R_b∂R_c` (design §13 row
//! "cubic FC (R,R,R)" row, §5): the symmetric `2n+1` form
//! (`assembly_2np1::third_derivative`, theory §4) on three first-order
//! NUCLEAR legs, with every frozen object read off ONE density-Jet frozen
//! functional per triple (`response::strain_frozen`, the generic frozen-energy engine part 4).
//!
//! # The objects, and where each coefficient lives
//!
//! For a triple `(a, b, c)` the frozen functional is evaluated on a Route-A
//! seed (design §1.4(b)) of the three Cartesian directions and a density Jet
//! `P(s) = P + s_a P^a + s_b P^b + s_c P^c` (the legs' first-order
//! densities), one `Jet<6, 3, 84>` over `(t_a, t_b, t_c, s_a, s_b, s_c)`:
//!
//! ```text
//!   E^{(abc)}_frozen       = [t_a t_b t_c]   of the ENERGY sectors (the constraint leg excluded)
//!   Tr(W S^{(abc)})        = −[t_a t_b t_c]  of the `overlap.pulay` sector
//!   Tr(F^{(bc)}_frozen P^a) = [t_b t_c s_a]  (and its two siblings)
//!   ⟨P^b, F^{(a)}_P[P^c]⟩  = [t_a s_b s_c]   (and its two siblings)
//!   S^{(bc)}                = the (t_b t_c) block of the seed's raw overlap
//! ```
//!
//! — the traces the density-Jet functional delivers directly, so the AO
//! matrix `F^{(bc)}_frozen` (design §5's "matrix form", which the crate's frozen
//! Hessian never forms) is not needed: `ThirdOrderFrozen::f_ab_trace` and
//! `w_s_abc` carry the pre-contracted forms.
//!
//! # Cost
//!
//! `3N` CPHF solves (the legs; the analytic Hessian's own, shared with it
//! once design §12 (response caching and streaming (ii)) lands) and one order-3, six-variable frozen
//! functional per unordered triple — `(3N)³/6` evaluations of an
//! 84-coefficient Jet over `nao²` matrices: an `O(N³·nao²)` frozen part,
//! which is the same order the finite-difference-of-Hessians route pays in
//! SCF+CPHF work but with no step and no truncation error.
//!
//! # What is asserted, what is measured
//!
//! The assembly is written in the NON-symmetric slot order; the tensor is
//! filled from the `a ≤ b ≤ c` triples and the deviation between two slot
//! orders of the same triple is MEASURED on a sample and reported
//! (`permutation_asymmetry`), never symmetrized away. The translational
//! sum rule `Σ_κ Φ_{ab,(κβ)} = 0` is measured as `translation_residual`.
//! The gate (`tests/analytic_cubic.rs`) holds the tensor against a
//! Richardson-arbitrated difference of the analytic Hessian along one
//! coordinate, and the mode-basis projection against
//! `anharmonic::cubic_force_constants` (the finite-difference route this
//! module supersedes for closed-shell molecules; it stays as the cross
//! gate, design §15(a)).
//!
//! # Periodic cells (Γ, BvK)
//!
//! A closed-shell cell takes the SAME route: the Route-A seed is periodic
//! (the periodic Jet seed: every descriptor an image sum over its production image set,
//! the lattice rows constants under a Cartesian direction), the frozen
//! functional carries every sector with its images and Ewald parts (the
//! strain track gated them sector by sector), the raw-overlap builder folds
//! the images, and the legs are the periodic Γ CPHF of the analytic Hessian.
//! The tensor is then the BvK supercell tensor `Φ_{(Tκβ),(T'κ'β'),(T''κ''β'')}`
//! with every index inside the cell handed in -- the commensurate-q content
//! of design §13's `Φ⁽³⁾(q₁,q₂,q₃)` row, exactly as the analytic supercell
//! Hessian is the commensurate-q content of `D(q)` -- and
//! `phonon::cubic::periodic_cubic_force_constants_analytic` reshapes it into
//! the home-row form the phonon export and the finite-difference route
//! share. `translation_residual` is the acoustic sum rule there.
//!
//! Under PBC every ingredient is analytic: the AES `F_R`
//! rows of the legs were the cell-preserving finite-difference rows of
//! `hessian::fock_geometry` (FD-inventory item the periodic AES F_R) until then, and are now
//! its analytic periodic AES route. Under the `DIAG_PERIODIC_AES_FR_FD` A/B
//! switch the retired rows come back and the result says so --
//! `provenance` is `FiniteDifference` and a `WARNING [provenance]` line
//! names the rows (`periodic_aes_fd_rows`).
//!
//! # Open shells
//!
//! An open-shell molecule (the open-shell frozen-kernel engine) AND an open-shell Γ cell (the periodic open-shell response,
//!) route to the per-spin engines: the `3N` per-spin nuclear
//! legs on the coupled UCPHF (the same construction the open-shell
//! periodic analytic Hessian runs under PBC), the open-shell density-Jet
//! frozen functional over the per-spin first-order densities on the
//! periodic seed, and the unrestricted `2n+1` assembly with the
//! spin-summed scalars added once. Nothing uses a k stack. The cell was
//! refused until the unrestricted branch of the frozen functional had been
//! measured on a cell; that measurement is
//! `tests/analytic_open_shell_periodic.rs` (the tensor against the
//! Richardson difference of the open-shell periodic analytic Hessian on
//! the NH₂ doublet in a compact sheared cell) with the per-spin pair object
//! of `response::kernel_jet` gated against three production references on
//! the same cell. The periodic AES provenance rule applies unchanged.
//!
//! Refusals name their stage: a STRAIN slot on an open shell (the periodic open-shell response, the
//! open-shell strain response), an open shell on the MIXED third
//! derivatives (the open-shell frozen-kernel engine), and whatever the frozen functional refuses
//! (solvation, an external field, the non-unified exchange).

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::integrals::GeneratedScfState;
use crate::jet::builder::ReciprocalPhase;
use crate::jet::builder::{JetDirections, MaterializeMask, MatrixKind, materialize};
use crate::jet::seed::Direction;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::assembly_2np1::{
    AssemblyOptions, SolveStatus, ThirdOrderFrozenRef, nuclear_first_order_legs,
    nuclear_first_order_legs_unrestricted, restricted_system, third_derivative_unrestricted_view,
    third_derivative_view, unrestricted_system,
};
use crate::response::observables::PerturbationKind;
use crate::response::perturbation::{PerturbationId, Provenance, unit_pattern_coordinate};
use crate::response::quartic_force::{Slot, pattern_legs_from_cartesian};
use crate::response::solver::ResponseSystem;
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::strain_frozen::FrozenContext;
use crate::response::third_derivative::{
    SpinDensities, restricted_g_bilinear, unrestricted_g_bilinear,
};

// ---------------------------------------------------------------------------
// The pair-keyed raw-overlap cache (design §12 (the heavy-gate backlog))
// ---------------------------------------------------------------------------

/// Default memory budget of the pair-keyed `S^{(jk)}` cache, in MEBIBYTES.
///
/// 512 MiB holds `512·2²⁰ / (8·nbf²)` pairs: ~16 000 at `nbf = 64`, ~1 000 at
/// `nbf = 256`, ~64 at `nbf = 1024`. The full pair set is
/// `ndof(ndof+1)/2`, so the budget is comfortable for the molecules this
/// engine is used on today (water: 45 pairs × 24² × 8 B = 207 kB) and
/// degrades to "some pairs cached" rather than to an allocation failure on
/// the ones it is not.
pub const DEFAULT_PAIR_OVERLAP_CACHE_MIB: usize = 512;

/// What the pair-keyed raw-overlap cache did during one assembly.
///
/// Reported rather than inferred: a cache whose hit rate silently collapsed
/// (a budget too small for the molecule) must be visible in reported counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OverlapCacheStats {
    /// Distinct coordinate/pattern pairs held at the end of the run.
    pub entries: usize,
    /// Tuples whose three overlap blocks all came from the cache.
    pub hits: usize,
    /// Tuples with at least one cache miss.
    pub misses: usize,
    /// Bytes held.
    pub bytes: usize,
    /// The budget in force (`0` = the cache was disabled).
    pub budget_bytes: usize,
    /// Insertions the budget refused. Non-zero means the hit rate below is
    /// budget-limited, not structural.
    pub refused: usize,
}

/// `S^{(jk)}` keyed by the ordered pair of direction slots.
///
/// # Why a pair key is the right one
///
/// `triple_frozen_directions` reads three raw-overlap blocks per tuple, and
/// each is the second mixed derivative of the metric with respect to TWO of
/// the three seeded directions: `S^{(jk)}` is a function of `(v_j, v_k)`
/// alone. Across the `(ndof)³/6` tuples of the full tensor each pair recurs
/// `O(ndof)` times, so materializing per tuple is an `O(ndof³)` sweep over
/// an `O(ndof²)` set of distinct objects. The key is built from the SLOT
/// indices into the caller's direction table, which is why the Cartesian
/// route (unit patterns) and the directional route (arbitrary patterns)
/// share one implementation: a slot is a pattern identity in both. The key
/// is ORDERED rather than unordered, for the bit-identity reason
/// [`triple_pair_keys`] documents.
///
/// # Memory budget and the eviction rule
///
/// One entry is `nbf² · 8` bytes and there are up to `ndof(ndof+1)` of
/// them, which is gigabytes at a few hundred atoms — so the cache is
/// BOUNDED, by [`AnalyticCubicOptions::pair_overlap_cache_mib`].
///
/// The eviction rule is: **nothing is ever evicted; admission stops at the
/// budget.** Once the held bytes would exceed it, further pairs are simply
/// not inserted and their tuples materialize exactly as they do with no
/// cache at all. That is the right rule here rather than an LRU because the
/// access pattern carries no recency signal to evict on — every pair recurs
/// `O(ndof)` times, spread over the whole sweep — so an LRU would evict
/// entries that are about to be needed and pay the eviction bookkeeping for
/// a lower hit rate. The counters in [`OverlapCacheStats`] make a
/// budget-limited run visible.
///
/// # Determinism
///
/// Every entry is a pure function of its key, so which thread computes it
/// and in what order does not change its mathematical value. Floating-point
/// summation can move the last bits of the assembled tensor.
/// `tests/analytic_cubic.rs::the_pair_overlap_cache_agrees_to_machine_precision`
/// checks every entry against a tensor-scaled f64::EPSILON tolerance.
pub(crate) struct PairOverlapCache {
    entries: std::sync::RwLock<std::collections::HashMap<(usize, usize), std::sync::Arc<Matrix>>>,
    bytes: std::sync::atomic::AtomicUsize,
    hits: std::sync::atomic::AtomicUsize,
    misses: std::sync::atomic::AtomicUsize,
    refused: std::sync::atomic::AtomicUsize,
    budget_bytes: usize,
}

impl PairOverlapCache {
    /// A cache with `mib` mebibytes of budget; `0` disables it (every lookup
    /// misses, nothing is stored, the path is the pre-cache one).
    pub(crate) fn new(mib: usize) -> Self {
        Self {
            entries: std::sync::RwLock::new(std::collections::HashMap::new()),
            bytes: std::sync::atomic::AtomicUsize::new(0),
            hits: std::sync::atomic::AtomicUsize::new(0),
            misses: std::sync::atomic::AtomicUsize::new(0),
            refused: std::sync::atomic::AtomicUsize::new(0),
            budget_bytes: mib.saturating_mul(1024 * 1024),
        }
    }

    fn enabled(&self) -> bool {
        self.budget_bytes > 0
    }

    /// The three blocks of a tuple, or `None` if any of them is cold.
    ///
    /// Fast lookup for a fully cached tuple. On partial misses, each missing
    /// block is evaluated with its own ordered two-direction seed.
    /// The returned handles keep the full-hit path free of matrix copies.
    fn get(&self, keys: &[(usize, usize); 3]) -> Option<[std::sync::Arc<Matrix>; 3]> {
        if !self.enabled() {
            return None;
        }
        let held = self.entries.read().ok()?;
        let first = held.get(&keys[0])?;
        let second = held.get(&keys[1])?;
        let third = held.get(&keys[2])?;
        Some([first.clone(), second.clone(), third.clone()])
    }

    fn get_pair(&self, key: (usize, usize)) -> Option<std::sync::Arc<Matrix>> {
        if !self.enabled() {
            return None;
        }
        self.entries.read().ok()?.get(&key).cloned()
    }

    fn insert_pair(&self, key: (usize, usize), block: &std::sync::Arc<Matrix>) {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.enabled() {
            return;
        }
        let Ok(mut held) = self.entries.write() else {
            return;
        };
        if held.contains_key(&key) {
            return;
        }
        let cost = std::mem::size_of_val(block.data());
        let current = self.bytes.load(Relaxed);
        if cost > self.budget_bytes.saturating_sub(current) {
            self.refused.fetch_add(1, Relaxed);
            return;
        }
        self.bytes.store(current + cost, Relaxed);
        held.insert(key, block.clone());
    }

    #[cfg(test)]
    fn insert(&self, keys: &[(usize, usize); 3], blocks: &[std::sync::Arc<Matrix>; 3]) {
        for (&key, block) in keys.iter().zip(blocks) {
            self.insert_pair(key, block);
        }
    }

    fn stats(&self) -> OverlapCacheStats {
        OverlapCacheStats {
            entries: self.entries.read().map(|held| held.len()).unwrap_or(0),
            hits: self.hits.load(std::sync::atomic::Ordering::Relaxed),
            misses: self.misses.load(std::sync::atomic::Ordering::Relaxed),
            bytes: self.bytes.load(std::sync::atomic::Ordering::Relaxed),
            budget_bytes: self.budget_bytes,
            refused: self.refused.load(std::sync::atomic::Ordering::Relaxed),
        }
    }
}

/// The three cache keys of a tuple, in the order
/// `triple_frozen_directions` reads its blocks: `S^{(12)}`, `S^{(02)}`,
/// `S^{(01)}`.
///
/// A key is the ORDERED pair `(slot at the lower Jet variable, slot at the
/// higher Jet variable)`. The UNORDERED pair is not a sufficient key, and
/// the gate found that out: the coefficient of a mixed second derivative is
/// a convolution `Σ_β f_β g_{α−β}` enumerated in the Jet's multi-index
/// order, so the same two directions with their roles EXCHANGED add the same
/// products in a different order and may differ in the last bit. With an
/// unordered key the original bit-identity gate failed on the
/// open-shell cation — not in the tensor, which stayed bit-identical, but in
/// the measured `permutation_asymmetry`, whose samples are deliberately
/// assembled in the REVERSED slot order `(b, c, a)`.
///
/// Ordering costs nothing on the sweep: every `a ≤ b ≤ c` triple presents
/// all three blocks with their slots ascending, so the whole `ndof³/6`
/// sweep shares one `ndof(ndof+1)/2` pool. A permutation sample gets its own
/// keys and recomputes, which is exactly what keeps its residual
/// bit-identical to the uncached run.
fn triple_pair_keys(slots: [usize; 3]) -> [(usize, usize); 3] {
    [
        (slots[1], slots[2]),
        (slots[0], slots[2]),
        (slots[0], slots[1]),
    ]
}

/// Options of the analytic cubic force constants.
#[derive(Clone, Debug)]
pub struct AnalyticCubicOptions {
    /// The response solver of the `3N` legs.
    pub solver: ResponseSolverConfig,
    /// The assembly policy (unconverged responses refuse by default).
    pub assembly: AssemblyOptions,
    /// How many distinct triples are re-assembled in a second slot order to
    /// MEASURE the permutation asymmetry (0 disables the measurement; the
    /// tensor is filled from the `a ≤ b ≤ c` evaluations either way).
    pub permutation_samples: usize,
    /// `Some(n)`: evaluate only the triples containing at least one of the
    /// first `n` coordinates, and leave the entries whose three indices all
    /// lie beyond them at zero. On a BvK supercell whose home cell is listed
    /// first (`phonon::supercell::build_supercell`) and `n = 3·N_primitive`,
    /// this is exactly the home-row tensor `Φ_{(0κβ), i, j}` the phonon export
    /// needs — translation invariance supplies the rest — at `1/N_cells` of
    /// the frozen evaluations. `translation_residual` is then measured over
    /// the leading first indices only. `None` (the default) evaluates every
    /// triple.
    pub leading_coordinates: Option<usize>,
    /// Memory budget of the pair-keyed `S^{(jk)}` cache, in MEBIBYTES. `0`
    /// disables the cache and restores the per-tuple
    /// `materialize(RawOverlap)` call.
    ///
    /// One entry is `nbf²·8` bytes and there are up to `ndof(ndof+1)` of
    /// them. The eviction rule is: nothing is ever evicted, admission stops
    /// at the budget — the access pattern carries no recency signal to evict
    /// on (every pair recurs `O(ndof)` times over the whole sweep), so an
    /// LRU would evict entries that are about to be needed. A
    /// budget-limited run is visible in
    /// [`AnalyticCubicForceConstants::overlap_cache`]'s `refused` count.
    ///
    /// The default is [`DEFAULT_PAIR_OVERLAP_CACHE_MIB`]. Bit-identical
    /// either way — the cache changes how often a pure function of the pair
    /// is evaluated, never what it returns.
    pub pair_overlap_cache_mib: usize,
}

impl Default for AnalyticCubicOptions {
    fn default() -> Self {
        Self {
            solver: ResponseSolverConfig::default(),
            assembly: AssemblyOptions::default(),
            permutation_samples: 0,
            leading_coordinates: None,
            pair_overlap_cache_mib: DEFAULT_PAIR_OVERLAP_CACHE_MIB,
        }
    }
}

/// The analytic cubic force constants of a closed-shell molecule.
#[derive(Clone, Debug)]
pub struct AnalyticCubicForceConstants<T = Vec<Vec<Vec<f64>>>> {
    /// `cartesian[a][b][c] = Φ_abc` (Eh/bohr³), `3N × 3N × 3N`, filled from
    /// the `a ≤ b ≤ c` evaluations.
    pub cartesian: T,
    /// `max |Φ(a,b,c) − Φ(b,c,a)|` over the sampled triples (0 when no
    /// sample was taken).
    pub permutation_asymmetry: f64,
    /// `max_{ab,β} |Σ_κ Φ_{ab,(κβ)}|` — the translational sum rule.
    pub translation_residual: f64,
    /// The unordered triples evaluated.
    pub evaluations: usize,
    /// The CPHF solves (`3N`).
    pub solve_count: usize,
    /// Every leg solve converged (design §2.2).
    pub converged: bool,
    /// The solver's warnings.
    pub warnings: Vec<String>,
    /// [`Provenance::Analytic`], or the unconverged marker of the legs.
    pub provenance: Provenance,
    /// What the pair-keyed `S^{(jk)}` cache did. A zero `budget_bytes`
    /// means the cache was switched off
    /// ([`AnalyticCubicOptions::pair_overlap_cache_mib`]); a non-zero
    /// `refused` means the budget, not the structure of the sweep, limited
    /// the hit rate.
    pub overlap_cache: OverlapCacheStats,
}

impl AnalyticCubicForceConstants {
    /// The largest `|Φ_abc|`.
    pub fn max_abs(&self) -> f64 {
        self.cartesian
            .iter()
            .flatten()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    /// Loadtxt-able export of the FULL molecular Cartesian tensor: a
    /// self-describing header plus one `a b c value` line per entry above
    /// `threshold`.
    ///
    /// `(3N)³` doubles is 8 MB at ten atoms and 8 GB at a hundred, so the
    /// CLI never prints this tensor and always writes it; the threshold
    /// keeps the file finite. The two measured identities travel in the
    /// header, because a tensor read back without its residuals has lost
    /// its error bar.
    ///
    /// # Errors
    /// A non-finite or negative `threshold`.
    pub fn export_text(&self, threshold: f64) -> Result<String> {
        let mut bytes = Vec::new();
        self.write_text(&mut bytes, threshold)?;
        Ok(String::from_utf8(bytes).expect("tensor export writes only UTF-8"))
    }

    /// Write the tensor in text format and propagate I/O failures.
    pub fn write_text(&self, writer: &mut (impl std::io::Write + ?Sized), threshold: f64) -> Result<()> {
        if !(threshold.is_finite() && threshold >= 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "cubic tensor export threshold must be finite and non-negative, got {threshold}"
            )));
        }
        let ndof = self.cartesian.len();
        let mut text = String::new();
        text.push_str("# gxtb-rs MOLECULAR analytic cubic force constants (Eh/bohr^3, 2n+1)\n");
        text.push_str(&format!(
            "# Cartesian DOF {ndof} (a = 3*atom + axis); {} unordered triple(s) assembled, \
             {} CPHF leg solve(s)\n",
            self.evaluations, self.solve_count
        ));
        text.push_str(&format!(
            "# max |Phi| {:.12e}; permutation asymmetry {:.6e}; translation residual {:.6e}\n",
            self.max_abs(),
            self.permutation_asymmetry,
            self.translation_residual
        ));
        text.push_str(&format!(
            "# provenance {:?}; converged {}; threshold {threshold:.3e}\n",
            self.provenance, self.converged
        ));
        for line in &self.warnings {
            text.push_str(&format!("# {line}\n"));
        }
        let entries = || {
            self.cartesian.iter().enumerate().flat_map(|(a, plane)| {
                plane.iter().enumerate().flat_map(move |(b, row)| {
                    row.iter().enumerate().map(move |(c, &value)| (a, b, c, value))
                })
            })
        };
        let written = entries().filter(|entry| entry.3.abs() > threshold).count();
        // Say what the sparse listing leaves out: without this line a reader
        // cannot tell an omitted entry from a missing one.
        text.push_str(&format!(
            "# entries: {written} of the {} ordered (a, b, c) written, every slot order; the {} \
             with |Phi| <= {threshold:.3e} are OMITTED and read as 0 (at a symmetric geometry \
             they are the symmetry zeros)\n",
            ndof * ndof * ndof,
            ndof * ndof * ndof - written
        ));
        text.push_str("# columns: a b c value\n");
        writer.write_all(text.as_bytes())?;
        for (a, b, c, value) in entries() {
            if value.abs() > threshold {
                writeln!(writer, "{a} {b} {c} {value:.12e}")?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Report (design §11c (the surface-wiring backlog)): one narration behind all three surfaces.
// ---------------------------------------------------------------------------

/// `Φ_abc` plus the diagnostics every surface must be able to read.
///
/// The two measured residuals are the reason this type exists. They are
/// IDENTITIES of the exact tensor — the six slot orders of a triple are equal,
/// and `Σ_κ Φ_{ab,(κβ)} = 0` because a rigid translation changes no energy —
/// so their size is an error bar on the assembly and nothing else. Leaving
/// them as bare numbers made every surface invent its own threshold; the
/// judgement is made here, once, and travels as `warnings`.
pub struct AnalyticCubicReport {
    /// The constants themselves.
    pub constants: AnalyticCubicForceConstants,
    /// The reference was an OPEN shell, so the open-shell frozen-kernel engine branch ran (the per-spin
    /// legs on the coupled UCPHF and the unrestricted `2n+1` assembly). Read
    /// off the REQUEST's spin multiplicity, which is what selects the branch.
    pub open_shell: bool,
    /// How many triples were re-assembled in a second slot order to MEASURE
    /// the permutation asymmetry. `0` — the default — means the number beside
    /// it was never measured, which is not the same as measuring zero.
    pub permutation_samples: usize,
    /// Every leg solve converged (design §2.2).
    pub converged: bool,
    /// Every line a report printer emits, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that is a warning.
    pub warnings: Vec<String>,
}

/// Relative thresholds of the two measured identities, scaled by `max |Φ|`.
///
/// These are the bars `tests/analytic_cubic.rs` holds the tensor to
/// (`permutation ≤ 1e-9·scale`, `translation ≤ 1e-8·scale`), reused verbatim
/// so a report that says "clean" says the same thing the gate does. The wave-16
/// run measured `1.2e-16` and `1.3e-12` against a `0.827` scale.
pub const PERMUTATION_TOLERANCE: f64 = 1.0e-9;
/// See [`PERMUTATION_TOLERANCE`].
pub const TRANSLATION_TOLERANCE: f64 = 1.0e-8;

/// `Φ_abc` for every Cartesian triple, narrated — the ONE entry point the
/// Python and ASE surfaces wrap. Closed AND open shell (the branch is chosen
/// inside [`analytic_cubic_force_constants`] from the converged reference).
///
/// # Errors
/// Everything [`analytic_cubic_force_constants`] refuses (a periodic cell,
/// whatever the frozen functional refuses, an unconverged leg under the
/// default assembly policy).
pub fn analytic_cubic_force_constants_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticCubicOptions,
) -> Result<AnalyticCubicReport> {
    // The reference CLASS decides the engine (a `force_unrestricted` singlet
    // runs the per-spin one), not the multiplicity.
    let open_shell = !matches!(
        scf_options.reference_class_for(molecule),
        crate::integrals::ReferenceClass::Restricted
    );
    let constants = analytic_cubic_force_constants(calculator, molecule, scf_options, options)?;
    let taylor = scf_options.solvation.as_ref().is_some_and(|request| request.cpcmx.is_some());
    let ndof = molecule.len() * 3;
    let leading = options.leading_coordinates.unwrap_or(ndof);
    let choose_three = |n: usize| n.saturating_mul(n.saturating_sub(1)).saturating_mul(n.saturating_sub(2)) / 6;
    let sample_count = options.permutation_samples.min(choose_three(ndof) - choose_three(ndof - leading));
    let scale = constants.max_abs();
    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    log.say(if taylor {
        "analytic cubic force constants Phi_abc (Eh/bohr^3, CPCM-X nuclear Taylor polarization)"
    } else {
        "analytic cubic force constants Phi_abc (Eh/bohr^3, 2n+1)"
    });
    log.say(format!(
        "  reference          = {} ({})",
        if open_shell {
            "OPEN shell"
        } else {
            "closed shell"
        },
        if taylor && open_shell {
            "spin-coupled nuclear Taylor response"
        } else if taylor {
            "restricted nuclear Taylor response"
        } else if open_shell {
            "the open-shell frozen-kernel engine: per-spin legs on the coupled UCPHF, the unrestricted 2n+1 assembly"
        } else {
            "the restricted 2n+1 assembly"
        }
    ));
    log.say(format!(
        "  evaluations        = {} unordered triple(s), {} CPHF leg solve(s)",
        constants.evaluations, constants.solve_count
    ));
    log.say(format!("  max |Phi|          = {scale:.10e}"));
    if sample_count == 0 {
        log.say(
            "  permutation asymmetry = NOT MEASURED (no samples). The tensor is \
             filled from the a <= b <= c evaluations either way; measuring costs one extra \
             assembly per sampled triple.",
        );
    } else {
        log.say(format!(
            "  permutation asymmetry = {:.3e} over {} sampled triple(s) (an IDENTITY of the \
             exact tensor, MEASURED and never symmetrized away)",
            constants.permutation_asymmetry, sample_count
        ));
    }
    log.say(format!(
        "  translation residual  = {:.3e} (the sum rule Sum_kappa Phi_{{ab,(kappa beta)}} = 0)",
        constants.translation_residual
    ));
    // The pair cache changes the COST and nothing else, so it is reported as
    // a cost and never as a qualification of the numbers.
    let cache = constants.overlap_cache;
    if cache.budget_bytes == 0 {
        log.say(
            "  pair overlap cache    = OFF (every triple materializes its own three S^(jk) \
             blocks; the values are the same either way)"
                .to_string(),
        );
    } else {
        log.say(format!(
            "  pair overlap cache    = {} pair(s), {:.1} MiB of {:.0} MiB; {} triple(s) served \
             from it, {} materialized",
            cache.entries,
            cache.bytes as f64 / (1024.0 * 1024.0),
            cache.budget_bytes as f64 / (1024.0 * 1024.0),
            cache.hits,
            cache.misses
        ));
        if cache.refused > 0 {
            log.warn(format!(
                "  warning: the pair overlap cache refused {} insertion(s) at its {:.0} MiB \
                 budget, so the hit rate above is budget-limited rather than structural; \
                 raise AnalyticCubicOptions::pair_overlap_cache_mib to trade memory for \
                 frozen-functional evaluations. The tensor is unaffected.",
                cache.refused,
                cache.budget_bytes as f64 / (1024.0 * 1024.0)
            ));
        }
    }
    if sample_count > 0
        && scale > 0.0
        && constants.permutation_asymmetry > PERMUTATION_TOLERANCE * scale
    {
        log.warn(format!(
            "  warning: two slot orders of the same triple disagree by {:.3e} on a largest \
             element of {scale:.3e} ({:.3e} relative, above {:.0e}). Phi_abc is symmetric in \
             its three indices, so this is an assembly residual, not physics.",
            constants.permutation_asymmetry,
            constants.permutation_asymmetry / scale,
            PERMUTATION_TOLERANCE
        ));
    }
    if scale > 0.0 && constants.translation_residual > TRANSLATION_TOLERANCE * scale {
        log.warn(format!(
            "  warning: the translational sum rule is violated by {:.3e} on a largest element \
             of {scale:.3e} ({:.3e} relative, above {:.0e}). A rigid translation changes no \
             energy, so a non-zero sum is a defect of the tensor rather than of the molecule.",
            constants.translation_residual,
            constants.translation_residual / scale,
            TRANSLATION_TOLERANCE
        ));
    }
    for line in &constants.warnings {
        log.warn(format!("  {line}"));
    }
    let (messages, warnings) = log.into_parts();
    Ok(AnalyticCubicReport {
        converged: constants.converged,
        constants,
        open_shell,
        permutation_samples: sample_count,
        messages,
        warnings,
    })
}

/// The nuclear tuple of one triple from its frozen parts (the pre-contracted
/// forms the density-Jet functional delivers).
fn frozen_tuple(parts: &TripleFrozen) -> ThirdOrderFrozenRef<'_> {
    frozen_tuple_with_kinds(parts, [PerturbationKind::NuclearDisplacement; 3])
}

/// [`frozen_tuple`] for a tuple whose slots are not all nuclear.
///
/// The frozen objects themselves do not depend on the kinds — every one of
/// them is a Taylor coefficient of the same density-Jet functional on whatever
/// three directions were seeded. The `kinds` are what
/// [`ThirdOrderFrozenRef::validate`] reads to decide which `None` is a PROVEN
/// zero, and what the `2n+1` assembly cross-checks against the legs' own
/// [`PerturbationId`]s: handing a strain tuple the nuclear kinds would make
/// that cross-check vacuous.
pub(crate) fn frozen_tuple_with_kinds(
    parts: &TripleFrozen,
    kinds: [PerturbationKind; 3],
) -> ThirdOrderFrozenRef<'_> {
    ThirdOrderFrozenRef {
        kinds,
        e_abc: Some(parts.e_abc),
        f_ab: [None, None, None],
        s_ab: parts.s_ab.each_ref().map(|block| Some(block.as_ref())),
        s_abc: None,
        fp: [Some(parts.fp[0]), Some(parts.fp[1]), Some(parts.fp[2])],
        f_ab_trace: [
            Some(parts.f_ab_trace[0]),
            Some(parts.f_ab_trace[1]),
            Some(parts.f_ab_trace[2]),
        ],
        w_s_abc: Some(parts.w_s_abc),
        provenance: Provenance::Analytic,
    }
}

/// The step of the periodic AES `F_R` rows a consumer inherits, or `None`
/// when nothing finite-differenced enters.
///
/// Ledger item the periodic AES F_R closed: under PBC `hessian::fock_geometry`
/// builds the `aes_mult` / `charge.aes` terms analytically
/// (`aes_fock_geometry_terms_periodic`, gate G3), so production answers
/// `None` for every molecule and cell. The retired cell-preserving central
/// differences survive only behind the `DIAG_PERIODIC_AES_FR_FD` A/B switch;
/// with it set on a cell whose state carries the AES term, the `F_R` columns
/// ARE those rows again, and every consumer that asks here reports
/// `FiniteDifference` with the row's step (the switch must never make a
/// number look analytic). This function and the branch in `fock_geometry`
/// read the same flag, so the label follows the columns.
pub(crate) fn periodic_aes_fd_rows(
    molecule: &Molecule,
    generated: &GeneratedScfState,
) -> Option<f64> {
    let aes_active = generated.scc_potential.aes_enabled
        && generated.scc_potential.aes_multipole_parameters.is_some();
    (molecule.cell().is_some() && aes_active && crate::diagnostics::flag("DIAG_PERIODIC_AES_FR_FD"))
        .then_some(crate::hessian::fock_geometry::FOCK_GEOMETRY_FALLBACK_FD_STEP)
}

/// The `WARNING [provenance]` line of a periodic run whose `F_R` columns are
/// the retired ledger-row AES rows (`periodic_aes_fd_rows`, diagnostic switch
/// only). One wording for every consumer.
pub(crate) fn periodic_aes_warning(step: f64) -> String {
    format!(
        "WARNING [provenance] periodic AES: DIAG_PERIODIC_AES_FR_FD replaced the analytic \
         periodic AES F_R terms by the retired cell-preserving finite-difference rows \
         (aes_mult / charge.aes, step {step:.1e} bohr, FD-inventory item the periodic AES F_R, closed \
        ); the result is analytic in every other sector and reports \
         Provenance::FiniteDifference"
    )
}

/// The assembled Cartesian tensor and its measured residuals.
struct CartesianTensor<T> {
    cartesian: T,
    evaluations: usize,
    permutation_asymmetry: f64,
    translation_residual: f64,
}

trait CubicStorage {
    fn zeros(ndof: usize, leading: usize) -> Self;
    fn set(&mut self, i: usize, j: usize, k: usize, value: f64);
    fn get(&self, i: usize, j: usize, k: usize) -> f64;
}

impl CubicStorage for Vec<Vec<Vec<f64>>> {
    fn zeros(ndof: usize, _leading: usize) -> Self {
        vec![vec![vec![0.0; ndof]; ndof]; ndof]
    }

    fn set(&mut self, i: usize, j: usize, k: usize, value: f64) {
        self[i][j][k] = value;
    }

    fn get(&self, i: usize, j: usize, k: usize) -> f64 {
        self[i][j][k]
    }
}

impl CubicStorage for Vec<Matrix> {
    fn zeros(ndof: usize, leading: usize) -> Self {
        vec![Matrix::zeros(ndof, ndof); leading]
    }

    fn set(&mut self, i: usize, j: usize, k: usize, value: f64) {
        if let Some(plane) = self.get_mut(i) {
            plane[(j, k)] = value;
        }
    }

    fn get(&self, i: usize, j: usize, k: usize) -> f64 {
        self[i][(j, k)]
    }
}

/// Every `a ≤ b ≤ c` assembled once in that slot order and scattered to the
/// six index orders; the permutation asymmetry measured on the first
/// `options.permutation_samples` strictly ordered triples re-assembled as
/// `(b, c, a)`; the translational sum rule over the third index.
fn assemble_cartesian<T: CubicStorage>(
    ndof: usize,
    nat: usize,
    options: &AnalyticCubicOptions,
    assemble: &(dyn Fn([usize; 3]) -> Result<f64> + Sync),
) -> Result<CartesianTensor<T>> {
    // In `a ≤ b ≤ c` order a triple touches the leading block iff its
    // smallest index does, so the restriction is the bound on `a`.
    let leading = match options.leading_coordinates {
        Some(n) if n == 0 || n > ndof => {
            return Err(GxtbError::InvalidInput(format!(
                "analytic cubic force constants: leading_coordinates = {n} outside 1..={ndof}"
            )));
        }
        Some(n) => n,
        None => ndof,
    };
    let mut cartesian = T::zeros(ndof, leading);
    // Evaluate consecutive canonical triples in parallel batches and scatter
    // in lexicographic order. Keep the independently re-ordered samples for
    // after the canonical sweep so that the cache sees the same two passes.
    const TRIPLE_BATCH_SIZE: usize = 256;
    let mut triples = (0..leading)
        .flat_map(|a| (a..ndof).flat_map(move |b| (b..ndof).map(move |c| [a, b, c])));
    let mut batch = Vec::with_capacity(TRIPLE_BATCH_SIZE);
    let mut values = Vec::new();
    let mut samples = Vec::new();
    let mut evaluations = 0usize;
    use rayon::prelude::*;
    loop {
        batch.clear();
        batch.extend(triples.by_ref().take(TRIPLE_BATCH_SIZE));
        if batch.is_empty() {
            break;
        }
        batch
            .par_iter()
            .map(|&triple| assemble(triple))
            .collect_into_vec(&mut values);
        for (&[a, b, c], value) in batch.iter().zip(values.drain(..)) {
            let value = value?;
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "non-finite analytic cubic force constant at ({a}, {b}, {c})"
                )));
            }
            evaluations += 1;
            for (i, j, k) in [
                (a, b, c),
                (a, c, b),
                (b, a, c),
                (b, c, a),
                (c, a, b),
                (c, b, a),
            ] {
                cartesian.set(i, j, k, value);
            }
            if a < b && b < c && samples.len() < options.permutation_samples {
                samples.push(([b, c, a], value));
            }
        }
    }
    let mut permutation_asymmetry = 0.0_f64;
    for samples in samples.chunks(TRIPLE_BATCH_SIZE) {
        samples
            .par_iter()
            .map(|&(permutation, _)| assemble(permutation))
            .collect_into_vec(&mut values);
        for (&(triple, canonical), permuted) in samples.iter().zip(values.drain(..)) {
            let permuted = permuted?;
            if !permuted.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "non-finite analytic cubic force constant on sampled order {triple:?}"
                )));
            }
            permutation_asymmetry = permutation_asymmetry.max((canonical - permuted).abs());
        }
    }
    let mut translation_residual = 0.0_f64;
    for a in 0..leading {
        for b in 0..ndof {
            for axis in 0..3 {
                let sum: f64 = (0..nat).map(|atom| cartesian.get(a, b, 3 * atom + axis)).sum();
                translation_residual = translation_residual.max(sum.abs());
            }
        }
    }
    Ok(CartesianTensor {
        cartesian,
        evaluations,
        permutation_asymmetry,
        translation_residual,
    })
}

/// The open-shell engine (the open-shell frozen-kernel engine): the `3N` per-spin nuclear legs on the
/// coupled UCPHF, the open-shell density-Jet frozen functional over the
/// per-spin first-order densities (every scalar it delivers is `Σ_σ`), the
/// hoisted per-spin `g_σ[P^b, P^c]` blocks of `unrestricted_g_bilinear`, and
/// the unrestricted `2n+1` assembly with the scalars added once.
fn analytic_cubic_force_constants_unrestricted<T: CubicStorage>(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    mut generated: GeneratedScfState,
    options: &AnalyticCubicOptions,
) -> Result<AnalyticCubicForceConstants<T>> {
    let nat = molecule.len();
    let ndof = 3 * nat;
    // the periodic open-shell response: an open-shell cell's legs read the same periodic AES F_R terms as
    // a closed-shell cell's (the retired the periodic AES F_R rows only under the diagnostic
    // switch), and the result says so.
    let inherited = periodic_aes_fd_rows(molecule, &generated);
    let system = unrestricted_system(&generated)?;
    let response_system = ResponseSystem::molecular_unrestricted(&system)?;
    let (legs, status) = nuclear_first_order_legs_unrestricted(
        calculator,
        molecule,
        scf,
        &mut generated,
        &system,
        &response_system,
        &options.solver,
    )?;
    status.check(
        "analytic cubic force constants (unrestricted)",
        &options.assembly,
    )?;
    let (p_alpha, p_beta) =
        {
            let state = &generated.electronic_state;
            (
                state.alpha_density.clone().ok_or_else(|| {
                    GxtbError::InvalidInput("the α density is missing".to_string())
                })?,
                state.beta_density.clone().ok_or_else(|| {
                    GxtbError::InvalidInput("the β density is missing".to_string())
                })?,
            )
        };
    let mut total = p_alpha.clone();
    total.add_assign(&p_beta)?;
    let context = FrozenContext::gather(calculator, molecule, scf, &generated, &total)?;
    let base = SpinDensities {
        alpha: &p_alpha,
        beta: &p_beta,
    };
    // The metric is SPIN-FREE, so the open-shell branch shares the same
    // pair-keyed S^{(jk)} cache as the closed-shell one.
    let cache = PairOverlapCache::new(options.pair_overlap_cache_mib);
    let assemble = |triple: [usize; 3]| -> Result<f64> {
        let alpha_refs = [
            &legs[0][triple[0]],
            &legs[0][triple[1]],
            &legs[0][triple[2]],
        ];
        let beta_refs = [
            &legs[1][triple[0]],
            &legs[1][triple[1]],
            &legs[1][triple[2]],
        ];
        let parts = triple_frozen(
            &context,
            nat,
            TripleDensities::Unrestricted([
                (&alpha_refs[0].density, &beta_refs[0].density),
                (&alpha_refs[1].density, &beta_refs[1].density),
                (&alpha_refs[2].density, &beta_refs[2].density),
            ]),
            triple,
            Some(&cache),
        )?;
        let frozen = frozen_tuple(&parts);
        let (g_alpha, g_beta) = unrestricted_g_bilinear(
            &generated.electronic_state,
            &generated.scc_potential,
            scf,
            base,
            SpinDensities {
                alpha: &alpha_refs[1].density,
                beta: &beta_refs[1].density,
            },
            SpinDensities {
                alpha: &alpha_refs[2].density,
                beta: &beta_refs[2].density,
            },
        )?;
        third_derivative_unrestricted_view(
            [&system.alpha, &system.beta],
            [alpha_refs, beta_refs],
            frozen,
            [&g_alpha, &g_beta],
            status,
            &options.assembly,
        )
    };
    let tensor = assemble_cartesian(ndof, nat, options, &assemble)?;
    Ok(AnalyticCubicForceConstants {
        cartesian: tensor.cartesian,
        permutation_asymmetry: tensor.permutation_asymmetry,
        translation_residual: tensor.translation_residual,
        evaluations: tensor.evaluations,
        solve_count: ndof,
        converged: status.converged,
        warnings: {
            let mut warnings = if status.converged {
                Vec::new()
            } else {
                vec![format!(
                    "WARNING [cpscf] the unrestricted nuclear legs of the analytic cubic force \
                     constants did not all converge (max residual {:.3e})",
                    status.max_residual
                )]
            };
            if let Some(step) = inherited {
                warnings.push(periodic_aes_warning(step));
            }
            warnings
        },
        provenance: match (status.provenance(), inherited) {
            (Provenance::Analytic, Some(step)) => Provenance::FiniteDifference { step },
            (other, _) => other,
        },
        overlap_cache: cache.stats(),
    })
}

/// The frozen objects of one ordered triple, read off the density-Jet frozen
/// functional (module docs).
pub(crate) struct TripleFrozen {
    /// `E^{(abc)}_frozen` (the Pulay third coefficient split off).
    pub(crate) e_abc: f64,
    /// `Tr(W S^{(abc)})` pre-contracted.
    pub(crate) w_s_abc: f64,
    /// `Tr(F^{(jk)}_frozen P^i)` for `i = 0, 1, 2`.
    pub(crate) f_ab_trace: [f64; 3],
    /// `⟨P^j, F^{(i)}_P[P^k]⟩` for `i = 0, 1, 2`.
    pub(crate) fp: [f64; 3],
    /// `S^{(jk)}` for the pair complementary to slot `i`.
    pub(crate) s_ab: [std::sync::Arc<Matrix>; 3],
}

/// The first-order densities of one triple: the total densities of a
/// closed-shell reference, or the per-spin pairs of an open-shell one (the
/// frozen functional then sums the spins inside, so every scalar it
/// delivers is already `Σ_σ`).
pub(crate) enum TripleDensities<'a> {
    Restricted([&'a Matrix; 3]),
    Unrestricted([(&'a Matrix, &'a Matrix); 3]),
}

fn triple_frozen(
    context: &FrozenContext<'_>,
    nat: usize,
    densities: TripleDensities<'_>,
    triple: [usize; 3],
    cache: Option<&PairOverlapCache>,
) -> Result<TripleFrozen> {
    let unit = |dof: usize| -> Direction {
        let mut pattern = vec![[0.0; 3]; nat];
        pattern[dof / 3][dof % 3] = 1.0;
        Direction::Cartesian(pattern)
    };
    // A Cartesian coordinate IS its own slot identity, so the cache key is
    // the coordinate pair.
    triple_frozen_directions(
        context,
        [unit(triple[0]), unit(triple[1]), unit(triple[2])],
        densities,
        cache.map(|cache| (cache, triple)),
    )
}

/// The frozen objects of a third-order tuple on THREE seeded directions of
/// the frozen functional — the general form behind [`triple_frozen`].
///
/// A direction with no geometry tangent (`Direction::Field([0; 3])`) is a
/// legal slot: every coefficient that touches it is then exactly zero, which
/// is how a `P`-independent operator perturbation with no metric (a fixed
/// shell potential, `solvation::cpcmx_post`) shares this evaluation with the
/// two nuclear slots it is paired with — its own frozen contributions are
/// added by the caller on top of the zeros this returns.
/// `cache` is the pair-keyed `S^{(jk)}` cache and the tuple's three SLOT
/// indices into the caller's direction table (module docs,
/// [`PairOverlapCache`]); `None` materializes the three blocks per tuple, as
/// this function did before the cache existed. Callers with no stable slot
/// identity for their directions (a one-off tuple) pass `None`.
pub(crate) fn triple_frozen_directions(
    context: &FrozenContext<'_>,
    directions: [Direction; 3],
    densities: TripleDensities<'_>,
    cache: Option<(&PairOverlapCache, [usize; 3])>,
) -> Result<TripleFrozen> {
    let [first, second, third] = directions;
    let all_strain = [&first, &second, &third]
        .iter()
        .all(|direction| matches!(direction, Direction::Strain(_)));
    let dirs = JetDirections::new(
        vec![
            first,
            second,
            third,
            Direction::Field([0.0; 3]),
            Direction::Field([0.0; 3]),
            Direction::Field([0.0; 3]),
        ],
        3,
    )?;
    let seed = context.seed();
    let geometry = seed.seed_route_a::<6, 3, 84>(&dirs)?;
    // The reciprocal phase: `General` unless EVERY geometry direction is a
    // pure strain, in which case `G(F)·r(F) = G⁰·r⁰` makes the phase a
    // constant and the Ewald long range stops carrying an 84-coefficient Jet.
    // The three padding slots are `Direction::Field([0; 3])` — they move no
    // nucleus, so they carry no phase component either.
    let phase = if all_strain {
        ReciprocalPhase::StrainInvariant
    } else {
        ReciprocalPhase::General
    };
    let frozen = match densities {
        TripleDensities::Restricted(p) => {
            let density = context.density_jet::<6, 3, 84>(&[(3, p[0]), (4, p[1]), (5, p[2])])?;
            context.on_seed_with_density_phase(&geometry, &density, phase)?
        }
        TripleDensities::Unrestricted(p) => {
            // The open-shell branch keeps `General`: an unrestricted STRAIN
            // leg does not exist (periodic open-shell response), so its directions are nuclear
            // and the constant-phase reduction would be wrong there.
            let (alpha, beta) = context.spin_density_jets::<6, 3, 84>(&[
                (3, p[0].0, p[0].1),
                (4, p[1].0, p[1].1),
                (5, p[2].0, p[2].1),
            ])?;
            context.on_seed_with_spin_densities(&geometry, &alpha, &beta)?
        }
    };
    let coefficient = |alpha: [u8; 6]| -> Result<f64> {
        frozen.total.derivative(&alpha).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "the frozen functional carries no coefficient {alpha:?}"
            ))
        })
    };
    let pulay = frozen
        .sectors
        .iter()
        .find(|sector| sector.name == "overlap.pulay")
        .ok_or_else(|| {
            GxtbError::InvalidInput("the frozen functional has no overlap.pulay sector".to_string())
        })?;
    let pulay_third = pulay
        .energy
        .derivative(&[1, 1, 1, 0, 0, 0])
        .ok_or_else(|| {
            GxtbError::InvalidInput("the Pulay sector carries no third coefficient".to_string())
        })?;
    // The total's [t t t] slot is E_frozen + (−Tr[W S])'''; split it.
    let e_abc = coefficient([1, 1, 1, 0, 0, 0])? - pulay_third;
    let w_s_abc = -pulay_third;
    // Tr(F^{(jk)}_frozen P^i) for i = 0, 1, 2 (complements (1,2), (0,2), (0,1)).
    let f_ab_trace = [
        coefficient([0, 1, 1, 1, 0, 0])?,
        coefficient([1, 0, 1, 0, 1, 0])?,
        coefficient([1, 1, 0, 0, 0, 1])?,
    ];
    // ⟨P^j, F^{(i)}_P[P^k]⟩ for i = 0, 1, 2.
    let fp = [
        coefficient([1, 0, 0, 0, 1, 1])?,
        coefficient([0, 1, 0, 1, 0, 1])?,
        coefficient([0, 0, 1, 1, 1, 0])?,
    ];
    // Evaluate the metric from a two-variable seed in a fixed slot order.
    // A coefficient read from the six-variable tuple could round differently
    // when the same pair occupied different Jet slots. Its cached value then
    // depended on which tuple arrived first.
    let overlap = |index: usize| -> Result<std::sync::Arc<Matrix>> {
        const PAIRS: [[usize; 2]; 3] = [[1, 2], [0, 2], [0, 1]];
        let [a, b] = PAIRS[index];
        let pair_dirs = JetDirections::new(vec![dirs.dirs()[a].clone(), dirs.dirs()[b].clone()], 2)?;
        let pair_geometry = seed.seed_route_a::<2, 2, 6>(&pair_dirs)?;
        let builder = seed.builder(&pair_geometry, MatrixKind::RawOverlap)?;
        let mask = MaterializeMask::exactly(vec![[1, 1]])?;
        let block = materialize(&builder, &mask)?
            .into_derivative(&[1, 1])
            .ok_or_else(|| GxtbError::InvalidInput("the overlap builder returned no mixed block".into()))?;
        Ok(std::sync::Arc::new(block))
    };
    let cached = cache.map(|(cache, slots)| (cache, triple_pair_keys(slots)));
    let s_ab = if let Some((cache, keys)) = cached {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some(blocks) = cache.get(&keys) {
            cache.hits.fetch_add(1, Relaxed);
            blocks
        } else {
            cache.misses.fetch_add(1, Relaxed);
            let block = |index: usize| -> Result<_> {
                if let Some(hit) = cache.get_pair(keys[index]) {
                    return Ok(hit);
                }
                let value = overlap(index)?;
                cache.insert_pair(keys[index], &value);
                Ok(value)
            };
            [block(0)?, block(1)?, block(2)?]
        }
    } else {
        [overlap(0)?, overlap(1)?, overlap(2)?]
    };
    Ok(TripleFrozen {
        e_abc,
        w_s_abc,
        f_ab_trace,
        fp,
        s_ab,
    })
}

/// `Φ_abc` for every triple of Cartesian coordinates of a molecule or of a
/// Γ (BvK) cell, closed or open shell (module docs, "Periodic cells" and
/// "Open shells").
///
/// # Errors
/// A state the frozen functional refuses, an unconverged leg without
/// `assembly.allow_unconverged`, any solver error.
pub fn analytic_cubic_force_constants(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticCubicOptions,
) -> Result<AnalyticCubicForceConstants> {
    analytic_cubic_force_constants_impl(calculator, molecule, scf_options, options)
}

/// Assemble only the first-index planes needed for a periodic home cell.
pub(crate) fn analytic_cubic_force_constants_home(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticCubicOptions,
) -> Result<AnalyticCubicForceConstants<Vec<Matrix>>> {
    analytic_cubic_force_constants_impl(calculator, molecule, scf_options, options)
}

fn analytic_cubic_force_constants_impl<T: CubicStorage>(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticCubicOptions,
) -> Result<AnalyticCubicForceConstants<T>> {
    crate::response::solvent_smoothness::warn_higher_derivatives(
        scf_options,
        crate::response::solvent_smoothness::NuclearOrder::Third,
    );
    if scf_options
        .solvation
        .as_ref()
        .is_some_and(|s| s.cpcmx.is_some())
    {
        let ndof = molecule.len() * 3;
        let patterns: Vec<_> = (0..ndof)
            .map(|i| {
                let mut p = vec![[0.0; 3]; molecule.len()];
                p[i / 3][i % 3] = 1.0;
                p
            })
            .collect();
        let mut triples: Vec<_> = (0..ndof)
            .flat_map(|i| (i..ndof).flat_map(move |j| (j..ndof).map(move |k| [i, j, k])))
            .collect();
        let leading = options.leading_coordinates.unwrap_or(ndof);
        let probes: Vec<_> = triples.iter().copied()
            .filter(|&[a, b, c]| a < leading && a < b && b < c)
            .take(options.permutation_samples)
            .map(|[a, b, c]| [b, c, a])
            .collect();
        triples.extend(probes);
        let (derivatives, solve_count, _) = crate::solvation::cpcmx_post::mixed_nuclear_derivatives(
            calculator,
            molecule,
            scf_options,
            &patterns,
            &triples,
            &options.solver,
        )?;
        let values: std::collections::BTreeMap<_, _> =
            triples.into_iter().zip(derivatives).collect();
        let tensor = assemble_cartesian(ndof, molecule.len(), options, &|triple| Ok(values[&triple]))?;
        return Ok(AnalyticCubicForceConstants {
            cartesian: tensor.cartesian,
            permutation_asymmetry: tensor.permutation_asymmetry,
            translation_residual: tensor.translation_residual,
            evaluations: tensor.evaluations,
            solve_count,
            converged: true,
            warnings: Vec::new(),
            provenance: Provenance::Analytic,
            // The CPCM-X route assembles through `cpcmx_post`, which walks
            // each unordered pair once and therefore has no pair cache.
            overlap_cache: OverlapCacheStats::default(),
        });
    }
    let mut scf = crate::nn::path::fitted(scf_options, molecule)?;
    scf.include_derivative_buffers = true;
    super::mesh_reference::refuse_higher_derivatives(molecule, &scf, "an analytic third derivative")?;
    let mut generated = calculator.generate_scf_state(molecule, scf.clone())?;
    crate::response::degenerate_shell::warn_derivatives(&generated, "analytic cubic force constants");
    if generated.electronic_state.alpha_density.is_some() {
        // The open-shell frozen-kernel engine (molecules) and the periodic open-shell response (Γ cells): the per-spin legs on the coupled UCPHF, the open-shell frozen
        // functional over per-spin density directions, the unrestricted 2n+1
        // assembly with the (spin-summed) scalars added once.
        return analytic_cubic_force_constants_unrestricted(
            calculator, molecule, &scf, generated, options,
        );
    }
    let nat = molecule.len();
    let ndof = 3 * nat;
    let (propagator, system) = restricted_system(&generated)?;
    let (legs, status) = nuclear_first_order_legs(
        calculator,
        molecule,
        &scf,
        &mut generated,
        &propagator,
        &system,
        &options.solver,
    )?;
    status.check("analytic cubic force constants", &options.assembly)?;
    let density =
        generated.electronic_state.density.clone().ok_or_else(|| {
            GxtbError::InvalidInput("the converged density is missing".to_string())
        })?;
    let context = FrozenContext::gather(calculator, molecule, &scf, &generated, &density)?;
    // Pure in its captures (shared refs only): a fresh `g` per triple keeps
    // the parallel assembly free of shared mutable state, with identical
    // arithmetic to the old single hoisted closure. The one piece of shared
    // state is the pair-keyed S^{(jk)} cache, which is a memo of a pure
    // function of its key and therefore does not make the result depend on
    // the schedule.
    let cache = PairOverlapCache::new(options.pair_overlap_cache_mib);
    let assemble = |triple: [usize; 3]| -> Result<f64> {
        let leg_refs = [&legs[triple[0]], &legs[triple[1]], &legs[triple[2]]];
        let parts = triple_frozen(
            &context,
            nat,
            TripleDensities::Restricted([
                &leg_refs[0].density,
                &leg_refs[1].density,
                &leg_refs[2].density,
            ]),
            triple,
            Some(&cache),
        )?;
        let frozen = frozen_tuple(&parts);
        let mut g_one = |x: &Matrix, y: &Matrix| -> Result<Matrix> {
            restricted_g_bilinear(
                &generated.electronic_state,
                &generated.scc_potential,
                &scf,
                x,
                y,
            )
        };
        third_derivative_view(
            &propagator,
            leg_refs,
            frozen,
            &mut g_one,
            status,
            &options.assembly,
        )
    };
    let tensor = assemble_cartesian(ndof, nat, options, &assemble)?;
    let mut warnings = Vec::new();
    if !status.converged {
        warnings.push(format!(
            "WARNING [cpscf] analytic cubic force constants: a nuclear leg did not converge \
             (max residual {:.3e})",
            status.max_residual
        ));
    }
    let inherited = periodic_aes_fd_rows(molecule, &generated);
    if let Some(step) = inherited {
        warnings.push(periodic_aes_warning(step));
    }
    Ok(AnalyticCubicForceConstants {
        cartesian: tensor.cartesian,
        permutation_asymmetry: tensor.permutation_asymmetry,
        translation_residual: tensor.translation_residual,
        evaluations: tensor.evaluations,
        solve_count: ndof,
        converged: status.converged,
        warnings,
        provenance: match (status.provenance(), inherited) {
            (Provenance::Analytic, Some(step)) => Provenance::FiniteDifference { step },
            (other, _) => other,
        },
        overlap_cache: cache.stats(),
    })
}

// ---------------------------------------------------------------------------
// Directional and block cubic force constants (the selective 3rd order).
// ---------------------------------------------------------------------------

/// `Φ_ijk` on caller-supplied displacement patterns: `∂³E/∂t_i∂t_j∂t_k` in
/// `Eh` per unit³ of the pattern variables (bohr for Cartesian patterns).
///
/// The same 2n+1 engine as [`analytic_cubic_force_constants`] on pattern
/// legs (the `3N` Cartesian legs combined): a triple that never touches a
/// pattern of interest costs nothing, so selective anharmonic analysis does
/// not pay the `(3N)³/6` full tensor. A unit pattern keeps its Cartesian
/// identity ([`PerturbationId::NuclearDisplacement`]); anything else is a
/// [`PerturbationId::NuclearPattern`].
#[derive(Clone, Debug)]
pub struct PatternCubicForceConstants {
    /// The requested triples, as pattern indices.
    pub triples: Vec<[usize; 3]>,
    /// `values[m]` = `Φ` of `triples[m]`.
    pub values: Vec<f64>,
    /// The unordered triples evaluated (requested + permutation samples).
    pub evaluations: usize,
    /// `max |Φ(i,j,k) − Φ(j,k,i)|` over the sampled strict triples (`0`
    /// when nothing was sampled).
    pub permutation_asymmetry: f64,
    /// The CPHF solves (`3N`).
    pub solve_count: usize,
    /// Every leg solve converged (design §2.2).
    pub converged: bool,
    /// The largest relative residual over the leg solves.
    pub max_residual: f64,
    /// Every line a report printer emits, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that is a warning.
    pub warnings: Vec<String>,
    /// [`Provenance::Analytic`], or the unconverged marker of the legs.
    pub provenance: Provenance,
}

impl PatternCubicForceConstants {
    /// The largest `|Φ|`.
    pub fn max_abs(&self) -> f64 {
        self.values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    }
}

/// `Φ_ijk` for the requested triples of displacement patterns of a molecule
/// or of a closed-shell Γ (BvK) cell (an open shell routes to the per-spin
/// engine): the directional form of the analytic third order.
///
/// Each pattern is one Cartesian displacement per atom (`bohr` per unit of
/// the pattern variable); `triples` names pattern indices. The per-triple
/// arithmetic is the same 2n+1 assembly the full tensor uses, so a triple
/// evaluated here is bit-identical to the same contraction of the full
/// tensor.
///
/// # Errors
/// An empty pattern table or request; a pattern of the wrong length or with
/// a non-finite entry; a triple naming a pattern outside the table; a
/// state the frozen functional refuses; an unconverged leg without
/// `assembly.allow_unconverged`; any solver error.
pub fn analytic_cubic_force_constants_along(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticCubicOptions,
    patterns: &[Vec<[f64; 3]>],
    triples: &[[usize; 3]],
) -> Result<PatternCubicForceConstants> {
    crate::response::solvent_smoothness::warn_higher_derivatives(
        scf_options,
        crate::response::solvent_smoothness::NuclearOrder::Third,
    );
    if scf_options
        .solvation
        .as_ref()
        .is_some_and(|s| s.cpcmx.is_some())
    {
        let samples: Vec<_> = triples.iter().enumerate()
            .filter(|&(_, &[a, b, c])| a < b && b < c)
            .take(options.permutation_samples)
            .map(|(index, &[a, b, c])| (index, [b, c, a]))
            .collect();
        let requests: Vec<_> = triples.iter().copied()
            .chain(samples.iter().map(|&(_, probe)| probe))
            .collect();
        let (mut values, solve_count, max_residual) =
            crate::solvation::cpcmx_post::mixed_nuclear_derivatives(
                calculator,
                molecule,
                scf_options,
                patterns,
                &requests,
                &options.solver,
            )?;
        let comparisons = values.split_off(triples.len());
        let permutation_asymmetry = samples.iter().zip(comparisons)
            .map(|(&(index, _), value)| (values[index] - value).abs())
            .fold(0.0, f64::max);
        return Ok(PatternCubicForceConstants {
            triples: triples.to_vec(),
            values,
            evaluations: triples.len(),
            permutation_asymmetry,
            solve_count,
            converged: true,
            max_residual,
            messages: vec!["Analytic CPCM-X cubic derivatives by Taylor polarization".into()],
            warnings: Vec::new(),
            provenance: Provenance::Analytic,
        });
    }
    let nat = molecule.len();
    if patterns.is_empty() {
        return Err(GxtbError::InvalidInput(
            "analytic cubic force constants: no displacement pattern supplied".to_string(),
        ));
    }
    if triples.is_empty() {
        return Err(GxtbError::InvalidInput(
            "analytic cubic force constants: no triple requested".to_string(),
        ));
    }
    for (index, pattern) in patterns.iter().enumerate() {
        if pattern.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: format!("analytic cubic force constants: pattern {index}"),
                expected: format!("{nat} atom displacements"),
                actual: format!("{} atom displacements", pattern.len()),
            });
        }
        if pattern.iter().flatten().any(|value| !value.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "analytic cubic force constants: pattern {index} has a non-finite entry"
            )));
        }
    }
    for triple in triples {
        if triple.iter().any(|&slot| slot >= patterns.len()) {
            return Err(GxtbError::InvalidInput(format!(
                "analytic cubic force constants: triple {triple:?} names a pattern outside \
                 0..{}",
                patterns.len()
            )));
        }
    }
    let mut scf = crate::nn::path::fitted(scf_options, molecule)?;
    scf.include_derivative_buffers = true;
    super::mesh_reference::refuse_higher_derivatives(molecule, &scf, "an analytic third derivative")?;
    let mut generated = calculator.generate_scf_state(molecule, scf.clone())?;
    crate::response::degenerate_shell::warn_derivatives(&generated, "analytic cubic force constants");
    if generated.electronic_state.alpha_density.is_some() {
        return analytic_cubic_force_constants_along_unrestricted(
            calculator, molecule, &scf, generated, options, patterns, triples,
        );
    }
    let (propagator, system) = restricted_system(&generated)?;
    let (legs, status) = nuclear_first_order_legs(
        calculator,
        molecule,
        &scf,
        &mut generated,
        &propagator,
        &system,
        &options.solver,
    )?;
    status.check(
        "analytic cubic force constants (patterns)",
        &options.assembly,
    )?;
    let density =
        generated.electronic_state.density.clone().ok_or_else(|| {
            GxtbError::InvalidInput("the converged density is missing".to_string())
        })?;
    let context = FrozenContext::gather(calculator, molecule, &scf, &generated, &density)?;
    // The patterns' identities (a unit pattern keeps its Cartesian one) and
    // their legs: the same linear combinations the quartic pattern engine
    // uses, so a unit pattern reproduces the Cartesian leg bit for bit.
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
    let pattern_legs = pattern_legs_from_cartesian(legs, patterns, &ids)?;
    let directions: Vec<Direction> = patterns
        .iter()
        .map(|pattern| Direction::Cartesian(pattern.clone()))
        .collect();
    // The slot identity of a directional request is the PATTERN INDEX, which
    // is what lets this route share the pair-keyed S^{(jk)} cache with the
    // Cartesian one (module docs, `PairOverlapCache`).
    let cache = PairOverlapCache::new(options.pair_overlap_cache_mib);
    let assemble = |triple: [usize; 3]| -> Result<f64> {
        let leg_refs = [
            &pattern_legs[triple[0]],
            &pattern_legs[triple[1]],
            &pattern_legs[triple[2]],
        ];
        let parts = triple_frozen_directions(
            &context,
            [
                directions[triple[0]].clone(),
                directions[triple[1]].clone(),
                directions[triple[2]].clone(),
            ],
            TripleDensities::Restricted([
                &leg_refs[0].density,
                &leg_refs[1].density,
                &leg_refs[2].density,
            ]),
            Some((&cache, triple)),
        )?;
        let frozen = frozen_tuple(&parts);
        let mut g_one = |x: &Matrix, y: &Matrix| -> Result<Matrix> {
            restricted_g_bilinear(
                &generated.electronic_state,
                &generated.scc_potential,
                &scf,
                x,
                y,
            )
        };
        third_derivative_view(
            &propagator,
            leg_refs,
            frozen,
            &mut g_one,
            status,
            &options.assembly,
        )
    };
    // Samples: the first strict pattern-triples in request order.
    let mut samples = Vec::new();
    for triple in triples {
        let (a, b, c) = (triple[0], triple[1], triple[2]);
        if a < b && b < c && samples.len() < options.permutation_samples {
            samples.push([b, c, a]);
        }
    }
    use rayon::prelude::*;
    let values: Vec<f64> = triples
        .par_iter()
        .map(|triple| assemble(*triple))
        .collect::<Result<Vec<_>>>()?;
    let sample_values: Vec<f64> = samples
        .par_iter()
        .map(|triple| assemble(*triple))
        .collect::<Result<Vec<_>>>()?;
    for (triple, value) in triples.iter().zip(values.iter()) {
        if !value.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "non-finite analytic cubic force constant at pattern triple {triple:?}"
            )));
        }
    }
    let mut permutation_asymmetry = 0.0_f64;
    let mut sample_iter = sample_values.iter();
    for (triple, value) in triples.iter().zip(values.iter()) {
        let (a, b, c) = (triple[0], triple[1], triple[2]);
        if a < b && b < c {
            if let Some(permuted) = sample_iter.next() {
                permutation_asymmetry = permutation_asymmetry.max((permuted - value).abs());
            }
        }
    }
    let mut warnings = Vec::new();
    if !status.converged {
        warnings.push(format!(
            "WARNING [cpscf] analytic cubic force constants (patterns): a nuclear leg did not \
             converge (max residual {:.3e})",
            status.max_residual
        ));
    }
    // The provenance the warning announces is the provenance reported (the
    // pattern engine used to print it and return `Analytic`).
    let inherited = periodic_aes_fd_rows(molecule, &generated);
    if let Some(step) = inherited {
        warnings.push(periodic_aes_warning(step));
    }
    Ok(PatternCubicForceConstants {
        triples: triples.to_vec(),
        values,
        evaluations: triples.len() + samples.len(),
        permutation_asymmetry,
        solve_count: 3 * nat,
        converged: status.converged,
        max_residual: status.max_residual,
        messages: Vec::new(),
        warnings,
        provenance: match (status.provenance(), inherited) {
            (Provenance::Analytic, Some(step)) => Provenance::FiniteDifference { step },
            (other, _) => other,
        },
    })
}

/// The OPEN-SHELL directional engine (the open-shell frozen-kernel engine): per-spin pattern legs on the
/// coupled UCPHF with the unrestricted 2n+1 assembly.
fn analytic_cubic_force_constants_along_unrestricted(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    mut generated: GeneratedScfState,
    options: &AnalyticCubicOptions,
    patterns: &[Vec<[f64; 3]>],
    triples: &[[usize; 3]],
) -> Result<PatternCubicForceConstants> {
    let nat = molecule.len();
    let inherited = periodic_aes_fd_rows(molecule, &generated);
    let system = unrestricted_system(&generated)?;
    let response_system = ResponseSystem::molecular_unrestricted(&system)?;
    let (legs, status) = nuclear_first_order_legs_unrestricted(
        calculator,
        molecule,
        scf,
        &mut generated,
        &system,
        &response_system,
        &options.solver,
    )?;
    status.check(
        "analytic cubic force constants (patterns, unrestricted)",
        &options.assembly,
    )?;
    let (p_alpha, p_beta) =
        {
            let state = &generated.electronic_state;
            (
                state.alpha_density.clone().ok_or_else(|| {
                    GxtbError::InvalidInput("the α density is missing".to_string())
                })?,
                state.beta_density.clone().ok_or_else(|| {
                    GxtbError::InvalidInput("the β density is missing".to_string())
                })?,
            )
        };
    let mut total = p_alpha.clone();
    total.add_assign(&p_beta)?;
    let context = FrozenContext::gather(calculator, molecule, scf, &generated, &total)?;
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
    let [alpha_cartesian, beta_cartesian] = legs;
    let alpha_legs = pattern_legs_from_cartesian(alpha_cartesian, patterns, &ids)?;
    let beta_legs = pattern_legs_from_cartesian(beta_cartesian, patterns, &ids)?;
    let directions: Vec<Direction> = patterns
        .iter()
        .map(|pattern| Direction::Cartesian(pattern.clone()))
        .collect();
    // The metric is spin-free: the open-shell directional route keys the
    // same pair cache on the same pattern indices.
    let cache = PairOverlapCache::new(options.pair_overlap_cache_mib);
    let assemble = |triple: [usize; 3]| -> Result<f64> {
        let alpha_refs = [
            &alpha_legs[triple[0]],
            &alpha_legs[triple[1]],
            &alpha_legs[triple[2]],
        ];
        let beta_refs = [
            &beta_legs[triple[0]],
            &beta_legs[triple[1]],
            &beta_legs[triple[2]],
        ];
        let parts = triple_frozen_directions(
            &context,
            [
                directions[triple[0]].clone(),
                directions[triple[1]].clone(),
                directions[triple[2]].clone(),
            ],
            TripleDensities::Unrestricted([
                (&alpha_refs[0].density, &beta_refs[0].density),
                (&alpha_refs[1].density, &beta_refs[1].density),
                (&alpha_refs[2].density, &beta_refs[2].density),
            ]),
            Some((&cache, triple)),
        )?;
        let frozen = frozen_tuple(&parts);
        let (g_alpha, g_beta) = unrestricted_g_bilinear(
            &generated.electronic_state,
            &generated.scc_potential,
            scf,
            SpinDensities {
                alpha: &p_alpha,
                beta: &p_beta,
            },
            SpinDensities {
                alpha: &alpha_refs[1].density,
                beta: &beta_refs[1].density,
            },
            SpinDensities {
                alpha: &alpha_refs[2].density,
                beta: &beta_refs[2].density,
            },
        )?;
        third_derivative_unrestricted_view(
            [&system.alpha, &system.beta],
            [alpha_refs, beta_refs],
            frozen,
            [&g_alpha, &g_beta],
            status,
            &options.assembly,
        )
    };
    let mut samples = Vec::new();
    for triple in triples {
        let (a, b, c) = (triple[0], triple[1], triple[2]);
        if a < b && b < c && samples.len() < options.permutation_samples {
            samples.push([b, c, a]);
        }
    }
    use rayon::prelude::*;
    let values: Vec<f64> = triples
        .par_iter()
        .map(|triple| assemble(*triple))
        .collect::<Result<Vec<_>>>()?;
    let sample_values: Vec<f64> = samples
        .par_iter()
        .map(|triple| assemble(*triple))
        .collect::<Result<Vec<_>>>()?;
    for (triple, value) in triples.iter().zip(values.iter()) {
        if !value.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "non-finite analytic cubic force constant at pattern triple {triple:?}"
            )));
        }
    }
    let mut permutation_asymmetry = 0.0_f64;
    let mut sample_iter = sample_values.iter();
    for (triple, value) in triples.iter().zip(values.iter()) {
        let (a, b, c) = (triple[0], triple[1], triple[2]);
        if a < b && b < c {
            if let Some(permuted) = sample_iter.next() {
                permutation_asymmetry = permutation_asymmetry.max((permuted - value).abs());
            }
        }
    }
    Ok(PatternCubicForceConstants {
        triples: triples.to_vec(),
        values,
        evaluations: triples.len() + samples.len(),
        permutation_asymmetry,
        solve_count: 3 * nat,
        converged: status.converged,
        max_residual: status.max_residual,
        messages: Vec::new(),
        warnings: inherited.map(periodic_aes_warning).into_iter().collect(),
        provenance: match (status.provenance(), inherited) {
            (Provenance::Analytic, Some(step)) => Provenance::FiniteDifference { step },
            (other, _) => other,
        },
    })
}

/// `Φ_abc` on a coordinate BLOCK: the sub-tensor over `coordinates`
/// (`3·atom + axis`), in `Eh/bohr³`.
///
/// A block is patterns-plus-selection: unit patterns for the requested
/// coordinates through [`analytic_cubic_force_constants_along`], with the
/// pattern triples mapped back to coordinates, so a block entry is
/// bit-identical to the same entry of the full tensor.
///
/// # Errors
/// An empty coordinate list; a coordinate outside `0..3N`.
pub fn analytic_cubic_force_constants_block(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticCubicOptions,
    coordinates: &[usize],
) -> Result<PatternCubicForceConstants> {
    let ndof = 3 * molecule.len();
    if coordinates.is_empty() {
        return Err(GxtbError::InvalidInput(
            "analytic cubic force constants: no block coordinate requested".to_string(),
        ));
    }
    for &coordinate in coordinates {
        if coordinate >= ndof {
            return Err(GxtbError::InvalidInput(format!(
                "analytic cubic force constants: block coordinate {coordinate} is outside \
                 0..{ndof}"
            )));
        }
    }
    let mut sorted: Vec<usize> = coordinates.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let patterns: Vec<Vec<[f64; 3]>> = sorted
        .iter()
        .map(|&coordinate| {
            let mut pattern = vec![[0.0; 3]; molecule.len()];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            pattern
        })
        .collect();
    // Triples over the SORTED coordinates in `a ≤ b ≤ c` order, as pattern
    // indices into the unit-pattern table built above.
    let mut pattern_triples = Vec::new();
    for ia in 0..sorted.len() {
        for ib in ia..sorted.len() {
            for ic in ib..sorted.len() {
                pattern_triples.push([ia, ib, ic]);
            }
        }
    }
    let mut result = analytic_cubic_force_constants_along(
        calculator,
        molecule,
        scf_options,
        options,
        &patterns,
        &pattern_triples,
    )?;
    // Report triples as coordinates again.
    result.triples = pattern_triples
        .iter()
        .map(|[ia, ib, ic]| [sorted[*ia], sorted[*ib], sorted[*ic]])
        .collect();
    Ok(result)
}

// ---------------------------------------------------------------------------
// Mixed slots: the third order on nuclear patterns AND homogeneous strains
// ---------------------------------------------------------------------------

/// The analytic third derivatives of the requested MIXED triples
/// ([`analytic_third_derivatives_along`]): `Φ = ∂³E/∂t_a∂t_b∂t_c` in the slot
/// order given, `Eh` per unit³ of the slot variables (bohr for a unit
/// displacement pattern, dimensionless for an ENGINEERING Voigt strain
/// amplitude).
#[derive(Clone, Debug)]
pub struct MixedThirdDerivatives {
    /// The triples, in the order requested (slot order = evaluation order).
    pub triples: Vec<[Slot; 3]>,
    /// `Φ` per triple, assembled IN ITS OWN SLOT ORDER — nothing here is
    /// symmetrized, which is what makes a caller's permutation comparison a
    /// real measurement of two independent assemblies.
    pub values: Vec<f64>,
    /// The first-order CPHF solves (`3N` when a pattern slot is used, `+6`
    /// when a strain slot is).
    pub leg_solves: usize,
    /// Every leg solve converged (design §2.2).
    pub converged: bool,
    /// The largest relative residual over those solves.
    pub max_residual: f64,
    /// [`Provenance::Analytic`], the unconverged marker, or `FiniteDifference`
    /// when a NUCLEAR leg read the retired periodic AES `F_R` rows of
    /// FD-inventory item the periodic AES F_R (`DIAG_PERIODIC_AES_FR_FD` only). A pure-strain
    /// request on a cell never reads them.
    pub provenance: Provenance,
    /// The `WARNING [cpscf]` / `WARNING [provenance]` lines of the run.
    pub warnings: Vec<String>,
}

impl MixedThirdDerivatives {
    /// The largest `|Φ|`.
    pub fn max_abs(&self) -> f64 {
        self.values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    }
}

/// The open-shell strain slots carried (v0.6.0): up to TWO per tuple at third
/// and at fourth order. A tuple with more strain slots on an unrestricted
/// reference is refused by name rather than computed unchecked. Which of the
/// carried strains have been compared with differences is a narrower statement:
/// [`uncompared_open_shell_strains`].
pub(crate) fn open_shell_strain_count_refusal(
    class: crate::integrals::ReferenceClass,
    strain_counts: impl Iterator<Item = usize>,
    carried: usize,
    order: &str,
) -> Option<GxtbError> {
    if !matches!(class, crate::integrals::ReferenceClass::Unrestricted { .. }) {
        return None;
    }
    let most = strain_counts.max().unwrap_or(0);
    (most > carried).then(|| GxtbError::NotImplemented {
        feature: format!(
            "{most} STRAIN slot(s) in one {order}-derivative tuple on the {} reference (the \
             open-shell engine carries at most {carried} strain slot(s) per tuple at this \
             order; tuples with more have not been compared with differences yet)",
            class.label()
        ),
        stage: "periodic open-shell response (design §9.1: the open-shell strain response \
                beyond the gated slot counts)"
            .to_string(),
    })
}

/// The warning of an open-shell request that holds strain slots no comparison
/// with finite differences covers, or `None`. Covered, on the NH2-radical cell
/// (`tests/analytic_open_shell_strain.rs`, `tests/open_shell_strain_orders.rs`):
/// third order with one strain `ε_xx` and with every pair of strains, fourth
/// order with one strain `ε_xx` and with the pair `(ε_xx, ε_yy)`.
pub(crate) fn uncompared_open_shell_strains<'a, const M: usize>(
    class: crate::integrals::ReferenceClass,
    tuples: impl Iterator<Item = &'a [Slot; M]>,
) -> Option<String> {
    if !matches!(class, crate::integrals::ReferenceClass::Unrestricted { .. }) {
        return None;
    }
    let mut uncompared = std::collections::BTreeSet::new();
    for tuple in tuples {
        let mut strains: Vec<usize> = tuple
            .iter()
            .filter_map(|slot| match slot {
                Slot::Strain(voigt) => Some(*voigt),
                _ => None,
            })
            .collect();
        strains.sort_unstable();
        let compared = match strains.as_slice() {
            [] | [0] => true,
            [_, _] if M == 3 => true,
            [0, 1] => true,
            _ => false,
        };
        if !compared {
            uncompared.insert(
                strains.iter().map(|voigt| format!("e{voigt}")).collect::<Vec<_>>().join(","),
            );
        }
    }
    if uncompared.is_empty() {
        return None;
    }
    let (order, covered) = if M == 3 {
        ("third", "e0, and every pair of strains")
    } else {
        ("fourth", "e0, and the pair e0,e1")
    };
    Some(format!(
        "WARNING [strain]: RESULT MAY BE WRONG: the analytic {order} derivatives of an open-shell \
         cell with the strain slots {} have not been compared with finite differences (compared: \
         {covered})",
        uncompared.into_iter().collect::<Vec<_>>().join("; ")
    ))
}

fn open_shell_strain_refusal(class: crate::integrals::ReferenceClass) -> GxtbError {
    GxtbError::NotImplemented {
        feature: format!(
            "a STRAIN slot of the analytic third derivatives on the {} reference (strain \
             slots are carried on the restricted and the unrestricted reference; this class \
             has no strain response)",
            class.label()
        ),
        stage: "periodic open-shell response (design §9.1: the open-shell strain response)"
            .to_string(),
    }
}

/// The mixed nuclear and field third derivatives from polarized Taylor lines
/// through both variables. It serves the references whose mixed terms the
/// `2n+1` assembly above does not hold: CPCM-X in both modes and open shells.
fn mixed_third_derivatives_by_lines(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticCubicOptions,
    patterns: &[Vec<[f64; 3]>],
    triples: &[[Slot; 3]],
) -> Result<MixedThirdDerivatives> {
    let (values, leg_solves, max_residual) = crate::solvation::cpcmx_post::mixed_slot_derivatives(
        calculator,
        molecule,
        scf_options,
        patterns,
        triples,
        &options.solver,
    )?;
    Ok(MixedThirdDerivatives {
        triples: triples.to_vec(),
        values,
        leg_solves,
        converged: true,
        max_residual,
        provenance: Provenance::Analytic,
        warnings: Vec::new(),
    })
}

/// `Φ = ∂³E/∂t_a∂t_b∂t_c` for every requested triple of MIXED slots:
/// displacement patterns and ENGINEERING Voigt strain components in any
/// combination, assembled in the slot order given by the SAME `2n+1`
/// machinery [`analytic_cubic_force_constants`] uses.
///
/// # What a strain slot is
///
/// [`Slot::Strain(I)`](Slot::Strain) is the Voigt component `I` of the crate's
/// one amplitude map (`CONV-VOIGT`, [`crate::response::strain_frame::StrainBasis::Engineering`]) — the same
/// map `--elastic`, `--toec`/`--foec` and the strain response seeds use. Its two
/// ingredients are:
///
/// * the LEG: the strain response strain CPHF `U^{ε_I}`
///   (`strain_response::strain_first_order_legs`), which is the very solve the
///   analytic SECOND-order elastic constants already run — lifted here onto
///   the caller's propagator so a strain leg sits beside a nuclear one;
/// * the frozen TRIPLE: `triple_frozen_directions` on
///   [`Direction::Strain`], i.e. one order-3 six-variable density-Jet pass of
///   the frozen functional on the deformation family
///   `F(t) = 1 + Σ_I t_I ε^{(I)}`.
///
/// That family is EXACTLY the one the stress-difference route of
/// `elastic::third_order` probes (`x(ε) = (1+ε)x₀`, additive about the
/// reference cell), so the two routes differentiate the same function of six
/// variables and their tensors are comparable component for component.
///
/// The `2n+1` assembly needs FIRST-order responses only, which is why a strain
/// slot reaches the third order and not the fourth
/// (`quartic_force::strain_slot_refusal` says what is missing there).
///
/// # Options
///
/// Only [`AnalyticCubicOptions::solver`] and
/// [`AnalyticCubicOptions::assembly`] are read here.
/// `permutation_samples` and `leading_coordinates` belong to the full
/// Cartesian tensor's own fill-and-scatter logic, which this entry point does
/// not have: it evaluates EXACTLY the triples it is handed, in the slot order
/// it is handed them, so a caller measures a permutation asymmetry by asking
/// for the same triple twice in two orders.
///
/// # Errors
/// An empty request; a slot outside its table; a FIELD slot on a periodic
/// cell (the uniform field under PBC is a `d/dk` perturbation) or with
/// implicit CPCM-X solvation; a strain slot without a cell, on an open shell
/// (`open_shell_strain_refusal`) or on a configuration the strain response strain
/// carriers refuse ([`crate::elastic::analytic_route_blocker`], as a typed
/// `NotImplemented` naming the stage); an unconverged leg without
/// `assembly.allow_unconverged`; any solver or frozen-functional error.
///
/// A field slot is NOT refused outright. This entry point carries all three
/// slot families -- nuclear patterns, uniform-field axes and Voigt strains --
/// and a request naming NEITHER a field nor a strain is routed to
/// [`analytic_cubic_force_constants_along`], which is the one that serves
/// open shells, periodic cells and the CPCM-X Taylor route.
pub fn analytic_third_derivatives_along(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &AnalyticCubicOptions,
    patterns: &[Vec<[f64; 3]>],
    triples: &[[Slot; 3]],
) -> Result<MixedThirdDerivatives> {
    if triples.is_empty() {
        return Err(GxtbError::InvalidInput(
            "analytic third derivatives: no triple requested".to_string(),
        ));
    }
    let nat = molecule.len();
    for triple in triples {
        for slot in triple {
            match *slot {
                Slot::Field(axis) if axis >= 3 => {
                    return Err(GxtbError::InvalidInput(format!(
                        "analytic third derivatives: triple {triple:?} names a field axis \
                         outside 0..3"
                    )));
                }
                Slot::Pattern(index) if index >= patterns.len() => {
                    return Err(GxtbError::InvalidInput(format!(
                        "analytic third derivatives: triple {triple:?} names a pattern outside \
                         0..{}",
                        patterns.len()
                    )));
                }
                Slot::Strain(voigt) if voigt >= 6 => {
                    return Err(GxtbError::InvalidInput(format!(
                        "analytic third derivatives: triple {triple:?} names a Voigt strain \
                         component outside 0..6"
                    )));
                }
                _ => {}
            }
        }
    }
    let uses_fields = triples
        .iter()
        .flatten()
        .any(|slot| matches!(slot, Slot::Field(_)));
    let uses_patterns = triples
        .iter()
        .flatten()
        .any(|slot| matches!(slot, Slot::Pattern(_)));
    let uses_strain = triples
        .iter()
        .flatten()
        .any(|slot| matches!(slot, Slot::Strain(_)));
    for (index, pattern) in patterns.iter().enumerate() {
        if pattern.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: format!("analytic third derivatives: pattern {index}"),
                expected: format!("{nat} atom displacements"),
                actual: format!("{} atom displacements", pattern.len()),
            });
        }
        if pattern.iter().flatten().any(|value| !value.is_finite()) {
            return Err(GxtbError::InvalidInput(format!(
                "analytic third derivatives: pattern {index} has a non-finite entry"
            )));
        }
    }
    // A request with neither a field NOR a strain slot IS the directional
    // cubic force constants; route it there rather than keeping a second
    // implementation of the same arithmetic (and so that open shells,
    // periodic cells and the CPCM-X Taylor route keep working through the
    // entry point that serves them).
    //
    // The `!uses_strain` half is NOT optional and the compiler cannot ask for
    // it: `analytic_cubic_force_constants_along` takes PATTERN INDICES, so a
    // strain request routed here would read a Voigt index 0..6 as an index
    // into the pattern table -- a wrong number, not an error.
    if !uses_fields && !uses_strain {
        let pattern_triples: Vec<[usize; 3]> = triples
            .iter()
            .map(|t| {
                [0, 1, 2].map(|slot| match t[slot] {
                    Slot::Pattern(index) => index,
                    Slot::Field(_) => unreachable!("no field slot in this branch"),
                    Slot::Strain(_) => unreachable!("no strain slot in this branch"),
                })
            })
            .collect();
        let constants = analytic_cubic_force_constants_along(
            calculator,
            molecule,
            scf_options,
            options,
            patterns,
            &pattern_triples,
        )?;
        return Ok(MixedThirdDerivatives {
            triples: triples.to_vec(),
            values: constants.values,
            leg_solves: constants.solve_count,
            converged: constants.converged,
            max_residual: constants.max_residual,
            provenance: constants.provenance,
            warnings: constants.warnings,
        });
    }
    if uses_fields && molecule.cell().is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "an electric-field slot of the analytic third derivatives on a periodic \
                      cell (the uniform field under PBC is a d/dk perturbation; the nuclear \
                      slots of a cell are carried by analytic_cubic_force_constants_along)"
                .to_string(),
            stage: "the periodic electric-field response (design §6)".to_string(),
        });
    }
    if uses_fields
        && !uses_strain
        && scf_options
            .solvation
            .as_ref()
            .is_some_and(|request| request.cpcmx.is_some())
    {
        return mixed_third_derivatives_by_lines(
            calculator, molecule, scf_options, options, patterns, triples,
        );
    }
    if uses_strain {
        if molecule.cell().is_none() {
            return Err(GxtbError::InvalidInput(
                "analytic third derivatives: a STRAIN slot requires a periodic input (a cell) — \
                 there is nothing to strain in a molecule"
                    .to_string(),
            ));
        }
        // An ALLOW-LIST of reference classes, not a multiplicity test: the
        // strain legs exist for the restricted and (v0.6.0, plan A2) the
        // unrestricted reference.
        let class = scf_options.reference_class_for(molecule);
        if !matches!(
            class,
            crate::integrals::ReferenceClass::Restricted
                | crate::integrals::ReferenceClass::Unrestricted { .. }
        ) {
            return Err(open_shell_strain_refusal(class));
        }
        if let Some(refusal) = open_shell_strain_count_refusal(
            class,
            triples.iter().map(|t| t.iter().filter(|s| matches!(s, Slot::Strain(_))).count()),
            2,
            "third",
        ) {
            return Err(refusal);
        }
        // The SAME screen the production --elastic analytic route uses, read
        // before any SCF so the refusal costs nothing.
        if let Some(reason) = crate::elastic::strain_configuration_blocker(scf_options) {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "a STRAIN slot of the analytic third derivatives for this configuration: \
                     {reason}. The stress-difference route elastic::third_order \
                     (--toec-route stress-differences) covers it"
                ),
                stage: "strain response (design §7)".to_string(),
            });
        }
    }
    let mut scf = crate::nn::path::fitted(scf_options, molecule)?;
    scf.include_derivative_buffers = true;
    super::mesh_reference::refuse_higher_derivatives(molecule, &scf, "an analytic third derivative")?;
    let mut generated = calculator.generate_scf_state(molecule, scf.clone())?;
    crate::response::degenerate_shell::warn_derivatives(&generated, "analytic third derivatives");
    let class = generated.reference_class();
    if matches!(class, crate::integrals::ReferenceClass::Unrestricted { .. })
        && !uses_fields
    {
        // v0.6.0 (plan A2): pattern and strain slots on the unrestricted
        // reference — the per-spin legs and the unrestricted 2n+1 assembly.
        let mut result =
            super::cubic_force_uhf_mixed::analytic_third_derivatives_along_unrestricted(
                calculator, molecule, &scf, generated, options, patterns, triples,
            )?;
        result.warnings.extend(uncompared_open_shell_strains(class, triples.iter()));
        return Ok(result);
    }
    if !matches!(class, crate::integrals::ReferenceClass::Restricted) {
        // The converged state's class decides (the request may have said
        // nothing about the reference).
        if uses_strain {
            return Err(open_shell_strain_refusal(class));
        }
        if class.is_unrestricted() {
            return mixed_third_derivatives_by_lines(
                calculator, molecule, scf_options, options, patterns, triples,
            );
        }
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "the {} reference on the MIXED analytic third derivatives with a field slot \
                 (the unrestricted reference carries pattern and strain slots here, and the \
                 pure-nuclear open shell analytic_cubic_force_constants_along)",
                class.label()
            ),
            stage: "the open-shell frozen-kernel engine (design §5)".to_string(),
        });
    }
    let (propagator, system) = restricted_system(&generated)?;
    let mut status = SolveStatus::clean();
    let mut leg_solves = 0usize;
    let mut warnings = Vec::new();

    let mut pattern_legs: Vec<crate::response::second_order::FirstOrderLeg> = Vec::new();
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
            "analytic third derivatives (nuclear legs)",
            &options.assembly,
        )?;
        leg_solves += legs.len();
        status = status.and(leg_status);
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
    }

    let field_legs: Vec<crate::response::second_order::FirstOrderLeg> = if uses_fields {
        let (polarizability, response) =
            crate::response::polarizability::static_polarizability_and_response_with_config(
                &mut generated,
                &scf,
                &options.solver,
            )?;
        let field_status = SolveStatus {
            converged: polarizability.converged,
            max_residual: polarizability.max_cg_residual,
            iterations: polarizability.iterations,
        };
        field_status.check("analytic third derivatives (field legs)", &options.assembly)?;
        leg_solves += 3;
        status = status.and(field_status);
        let amplitudes = response.u_restricted.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput(
                "analytic third derivatives: the restricted field amplitudes are missing"
                    .to_string(),
            )
        })?;
        let mut field_operators: Vec<Matrix> = Vec::with_capacity(3);
        for axis in 0..3 {
            let mut unit = [0.0; 3];
            unit[axis] = 1.0;
            field_operators.push(generated.scc_potential.field_coupling_fock(unit)?);
        }
        crate::response::second_order::field_first_order_legs_from_parts(
            &mut generated,
            &scf,
            &propagator,
            &field_operators,
            &response.dp_dfield,
            amplitudes,
        )?
    } else {
        Vec::new()
    };
    let mut strain_legs: Vec<crate::response::second_order::FirstOrderLeg> = Vec::new();
    if uses_strain {
        let (legs, report) = crate::response::strain_response::strain_first_order_legs(
            calculator,
            molecule,
            &scf,
            &mut generated,
            &propagator,
            &system,
            crate::response::strain_frame::StrainBasis::Engineering,
            &options.solver,
        )?;
        let strain_status = SolveStatus::from_report(&report);
        strain_status.check(
            "analytic third derivatives (strain legs)",
            &options.assembly,
        )?;
        leg_solves += legs.len();
        status = status.and(strain_status);
        warnings.extend(report.warnings.iter().cloned());
        strain_legs = legs;
    }

    let leg = |slot: Slot| -> Result<&crate::response::second_order::FirstOrderLeg> {
        match slot {
            Slot::Pattern(index) => pattern_legs.get(index),
            Slot::Strain(voigt) => strain_legs.get(voigt),
            Slot::Field(axis) => field_legs.get(axis),
        }
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!("analytic third derivatives: no leg for {slot:?}"))
        })
    };

    let density =
        generated.electronic_state.density.clone().ok_or_else(|| {
            GxtbError::InvalidInput("the converged density is missing".to_string())
        })?;
    let context = FrozenContext::gather(calculator, molecule, &scf, &generated, &density)?;
    let assemble = |triple: [Slot; 3]| -> Result<f64> {
        let leg_refs = [leg(triple[0])?, leg(triple[1])?, leg(triple[2])?];
        let parts = triple_frozen_directions(
            &context,
            [
                crate::response::quartic_force::slot_direction(patterns, triple[0]),
                crate::response::quartic_force::slot_direction(patterns, triple[1]),
                crate::response::quartic_force::slot_direction(patterns, triple[2]),
            ],
            TripleDensities::Restricted([
                &leg_refs[0].density,
                &leg_refs[1].density,
                &leg_refs[2].density,
            ]),
            // No pair cache: a mixed request is a handful of triples chosen by
            // a caller, not the `ndof^3/6` sweep the cache exists for, and
            // neither a field nor a strain slot has a pattern-table identity
            // to key on.
            None,
        )?;
        let frozen = frozen_tuple_with_kinds(&parts, triple.map(Slot::kind));
        let mut g_one = |x: &Matrix, y: &Matrix| -> Result<Matrix> {
            restricted_g_bilinear(
                &generated.electronic_state,
                &generated.scc_potential,
                &scf,
                x,
                y,
            )
        };
        third_derivative_view(
            &propagator,
            leg_refs,
            frozen,
            &mut g_one,
            status,
            &options.assembly,
        )
    };
    // The evaluation SET is fixed by the request; the VALUES are computed in
    // parallel over that fixed list with an ORDERED collect, so the result is
    // bit-identical at any thread count.
    use rayon::prelude::*;
    let values: Vec<f64> = triples
        .par_iter()
        .map(|triple| assemble(*triple))
        .collect::<Result<Vec<_>>>()?;
    for (triple, value) in triples.iter().zip(values.iter()) {
        if !value.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "non-finite analytic third derivative at slot triple {triple:?}"
            )));
        }
    }
    if !status.converged {
        warnings.push(format!(
            "WARNING [cpscf] analytic third derivatives: a leg solve did not converge (max \
             relative residual {:.3e})",
            status.max_residual
        ));
    }
    // Only a NUCLEAR leg can inherit the retired ledger-row AES `F_R` rows
    // (diagnostic switch); the strain carriers never read them, so a
    // pure-strain request on a cell is not relabelled.
    let inherited = if uses_patterns {
        periodic_aes_fd_rows(molecule, &generated)
    } else {
        None
    };
    if let Some(step) = inherited {
        warnings.push(periodic_aes_warning(step));
    }
    Ok(MixedThirdDerivatives {
        triples: triples.to_vec(),
        values,
        leg_solves,
        converged: status.converged,
        max_residual: status.max_residual,
        provenance: match (status.provenance(), inherited) {
            (Provenance::Analytic, Some(step)) => Provenance::FiniteDifference { step },
            (other, _) => other,
        },
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    /// The pair cache's BUDGET and its eviction rule, without an SCF.
    ///
    /// The rule is "nothing is evicted, admission stops at the budget", and
    /// on any real molecule the default 512 MiB never reaches it — so it is
    /// exercised here on synthetic blocks, where the arithmetic is visible:
    /// a budget of three blocks admits three and refuses the fourth, the
    /// three it holds keep serving, and the held bytes never exceed the
    /// budget.
    #[test]
    fn the_pair_cache_stops_admitting_at_its_budget() {
        // 128 × 128 f64 = 128 KiB per block; a 1 MiB budget holds eight.
        let block = Matrix::zeros(128, 128);
        let bytes = 128 * 128 * std::mem::size_of::<f64>();
        let cache = PairOverlapCache::new(1);
        assert_eq!(cache.budget_bytes, 1024 * 1024);
        let blocks = [block.clone(), block.clone(), block].map(std::sync::Arc::new);
        // Three tuples of three distinct pairs each = nine blocks; the
        // budget holds eight.
        for tuple in 0..3usize {
            let keys = [
                (3 * tuple, 3 * tuple + 1),
                (3 * tuple, 3 * tuple + 2),
                (3 * tuple + 1, 3 * tuple + 2),
            ];
            cache.insert(&keys, &blocks);
        }
        let stats = cache.stats();
        assert_eq!(stats.entries, 8, "eight blocks fit in 1 MiB: {stats:?}");
        assert_eq!(stats.refused, 1, "the ninth is refused: {stats:?}");
        assert_eq!(stats.bytes, 8 * bytes);
        assert!(
            stats.bytes <= stats.budget_bytes,
            "the cache overran its budget: {stats:?}"
        );
        // Nothing was evicted: the first tuple still serves.
        assert!(
            cache.get(&[(0, 1), (0, 2), (1, 2)]).is_some(),
            "admission stopping must not evict what is already held"
        );
        // A disabled cache stores nothing and serves nothing.
        let off = PairOverlapCache::new(0);
        off.insert(
            &[(0, 1), (0, 2), (1, 2)],
            &std::array::from_fn(|_| std::sync::Arc::new(Matrix::zeros(2, 2))),
        );
        assert_eq!(off.stats().entries, 0);
        assert!(off.get(&[(0, 1), (0, 2), (1, 2)]).is_none());
    }

    /// TIMING PROBE (not a gate): where the periodic analytic cubic force
    /// constants spend their time — one frozen triple on the NaCl Γ cell
    /// against the same triple on the bare pair, and one analytic periodic
    /// Hessian for scale. Prints the numbers; asserts only that they exist.
    #[test]
    #[ignore = "timing probe; run explicitly"]
    fn timing_probe_one_frozen_triple() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        let atoms = vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h + 0.55, h, h],
            },
        ];
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        for (label, molecule) in [
            (
                "NaCl cell",
                Molecule::new(atoms.clone(), 0)
                    .expect("NaCl")
                    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc")),
            ),
            ("NaCl pair", Molecule::new(atoms.clone(), 0).expect("pair")),
        ] {
            let start = std::time::Instant::now();
            let mut generated = calculator
                .generate_scf_state(&molecule, options.clone())
                .expect("SCF");
            let scf_time = start.elapsed().as_secs_f64();
            let (propagator, system) = restricted_system(&generated).expect("system");
            let start = std::time::Instant::now();
            let (legs, _) = nuclear_first_order_legs(
                &calculator,
                &molecule,
                &options,
                &mut generated,
                &propagator,
                &system,
                &ResponseSolverConfig::default(),
            )
            .expect("legs");
            let legs_time = start.elapsed().as_secs_f64();
            let density = generated.electronic_state.density.clone().expect("P");
            let start = std::time::Instant::now();
            let context =
                FrozenContext::gather(&calculator, &molecule, &options, &generated, &density)
                    .expect("context");
            let gather_time = start.elapsed().as_secs_f64();
            // COLD: no cache, the pre-the heavy-gate backlog cost of one frozen triple.
            //
            // design §12 (the heavy-gate backlog) entry 1 prices the periodic penalty at a factor
            // **295 per triple** against the identical two atoms with no
            // lattice, and names the suspect as "the per-image cost, not the
            // assembly around it" — but that was never SPLIT. The scopes now
            // exist (`frozen.jet_matrix.builder` is the seed, and
            // `frozen.jet_matrix.per_pair_block` is the image sum of one
            // shell pair), so the profile is reset HERE and reported
            // immediately after the triple: what is printed is ONE triple's
            // attribution and nothing else. Without the reset the cell's and
            // the pair's scopes merge into one map and the comparison — which
            // is the entire point of the two-system loop — is destroyed.
            //
            // Run this probe with `--test-threads=1`: the profiler map is
            // process-global and a concurrent test's `reset_profile` silently
            // eats these samples.
            crate::profiler::reset_profile();
            let start = std::time::Instant::now();
            let parts = triple_frozen(
                &context,
                molecule.len(),
                TripleDensities::Restricted([&legs[0].density, &legs[1].density, &legs[3].density]),
                [0, 1, 3],
                None,
            )
            .expect("triple");
            let triple_time = start.elapsed().as_secs_f64();
            if let Some(report) = crate::profiler::format_profile_report() {
                eprintln!("---- ONE COLD frozen triple [{label}] ----\n{report}");
            }
            // WARM: the same triple with every pair already in the cache —
            // the cost the assembly pays for all but the first O(ndof^2) of
            // its O(ndof^3) triples once the heavy-gate backlog's pair cache is in force. The
            // difference between the two IS the materialize(RawOverlap)
            // share of a triple.
            let cache = PairOverlapCache::new(DEFAULT_PAIR_OVERLAP_CACHE_MIB);
            let warm_triple = |cache: &PairOverlapCache| {
                triple_frozen(
                    &context,
                    molecule.len(),
                    TripleDensities::Restricted([
                        &legs[0].density,
                        &legs[1].density,
                        &legs[3].density,
                    ]),
                    [0, 1, 3],
                    Some(cache),
                )
                .expect("triple")
            };
            let filled = warm_triple(&cache);
            let start = std::time::Instant::now();
            let warm = warm_triple(&cache);
            let warm_time = start.elapsed().as_secs_f64();
            for slot in 0..3 {
                assert_eq!(
                    filled.s_ab[slot].data(),
                    warm.s_ab[slot].data(),
                    "the cached S^(jk) must be bit-identical to the materialized one"
                );
            }
            eprintln!(
                "cubic the heavy-gate backlog [{label}]: ONE triple COLD {triple_time:.3} s, WARM (pairs cached) \
                 {warm_time:.3} s, materialize(RawOverlap) share {:.1}% ({:?})",
                100.0 * (triple_time - warm_time) / triple_time.max(f64::MIN_POSITIVE),
                cache.stats()
            );
            let start = std::time::Instant::now();
            let _ = crate::hessian::analytic_hessian(&calculator, &molecule, &options)
                .expect("Hessian");
            let hessian_time = start.elapsed().as_secs_f64();
            eprintln!(
                "cubic timing [{label}]: SCF {scf_time:.2} s, 3N legs {legs_time:.2} s, frozen \
                 context {gather_time:.2} s, ONE triple {triple_time:.2} s (e_abc {:.6e}), analytic \
                 Hessian {hessian_time:.2} s",
                parts.e_abc
            );
        }
    }

    /// TIMING PROBE of the STRAIN slot (not a gate): the six strain legs and
    /// ONE frozen strain triple on the NaCl Γ cell, so the cost of the full
    /// `C⁽³⁾` (56 unordered / 216 ordered triples) is a MEASURED
    /// extrapolation rather than a guess before any long run starts.
    #[test]
    #[ignore = "timing probe; run explicitly"]
    fn timing_probe_one_strain_triple() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h, h, h],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));
        let options = AnalyticCubicOptions::default();
        let start = std::time::Instant::now();
        let one = analytic_third_derivatives_along(
            &calculator,
            &molecule,
            &GeneratedScfOptions::default(),
            &options,
            &[],
            &[[Slot::Strain(0), Slot::Strain(0), Slot::Strain(1)]],
        )
        .expect("one strain triple");
        let first = start.elapsed().as_secs_f64();
        // The second call must run its triples SERIALLY, or the difference
        // measures the machine's parallel efficiency instead of the per-triple
        // cost. The engine's `par_iter` obeys the pool it is installed in, so
        // a one-thread pool turns it into the serial loop this arithmetic
        // assumes. (An earlier version of this probe divided a PARALLEL
        // four-triple run by three and reported a "marginal" cost an order of
        // magnitude too small — the number below is the one a caller would
        // budget a full tensor with, so it has to be the serial one.)
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("one-thread pool");
        let start = std::time::Instant::now();
        let two = pool.install(|| {
            analytic_third_derivatives_along(
                &calculator,
                &molecule,
                &GeneratedScfOptions::default(),
                &options,
                &[],
                &[
                    [Slot::Strain(0), Slot::Strain(0), Slot::Strain(1)],
                    [Slot::Strain(1), Slot::Strain(0), Slot::Strain(0)],
                ],
            )
            .expect("two strain triples, serially")
        });
        let serial_two = start.elapsed().as_secs_f64();
        // first = fixed + 1 triple; serial_two = fixed + 2 triples.
        let per_triple = serial_two - first;
        let fixed = first - per_triple;
        eprintln!(
            "strain triple timing: 1 triple {first:.2} s, 2 triples (SERIAL) {serial_two:.2} s \
             => fixed SCF+legs+context {fixed:.2} s, per triple {per_triple:.2} s; a full \
             tensor costs {:.0} s CPU over 56 unordered / {:.0} s CPU over 216 ordered \
             triples; values {:?} (permutation |d| = {:.3e} on |value| {:.6e}); leg solves {}, \
             provenance {:?}",
            fixed + 56.0 * per_triple,
            fixed + 216.0 * per_triple,
            two.values,
            (two.values[0] - two.values[1]).abs(),
            two.values[0].abs(),
            two.leg_solves,
            two.provenance
        );
        assert!(one.values[0].is_finite());
    }
}
