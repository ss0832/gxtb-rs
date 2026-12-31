// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Molecular multipoles (design §16.2): MOLECULAR multipole moments to arbitrary order, their
//! AO integrals, and their coordinate derivatives.
//!
//! Property-list items 43/44 (the AO moment integrals as a returned object),
//! 45 (the molecular quadrupole in each of its conventions), 46 (the
//! octupole), 47 (arbitrary order) and 49 (the coordinate derivative).
//!
//! # Two routes to the same tensor, and why both are here
//!
//! The crate carries the electrostatics of the g-xTB model as a DISTRIBUTED
//! expansion — a Mulliken monopole `q_A`, an AES atomic dipole `μ_A` and an
//! AES atomic quadrupole `Θ_A` on every atom — and it carries the density
//! matrix `P` from which the exact moments of the model density follow. The
//! two give the SAME molecular multipole, and the identity is worth stating
//! because it is the gate that catches a partition or sign error:
//!
//! - **the density route**, `M^{(n)} = Σ_A Z_A (R_A−O)^{⊗n} − Tr(P X^{(n)})`
//!   with `X^{(n)}` the AO Cartesian moment matrix about `O` and `Z_A =
//!   Σ_{s∈A} q_ref,s` the model's effective nuclear charge. Exact at every
//!   order; this is [`molecular_multipole`].
//! - **the cumulative (AES) route**, `M^{(n)} = Σ_A Σ_k C(n,k) sym[(R_A−O)^{⊗(n−k)}
//!   ⊗ m_A^{(k)}]` with `m_A^{(k)}` the cumulative atomic moment. Exact only
//!   while `k ≤ 2` (the model carries no atomic octupole), and it is the route
//!   whose ingredients already have analytic geometric derivatives — so it is
//!   what [`molecular_multipole_gradient`] differentiates.
//!
//! At `n = 1` the cumulative route is `Σ_A q_A R_A + Σ_A μ_A`, which is
//! literally the assembly that fills [`crate::calculator::CalculationResult::dipole`].
//! [`cumulative_multipole_traceless`] exposes it so the two can be compared,
//! and `tests/obs_multipoles.rs` measures the difference rather than assuming it.
//!
//! # The three conventions
//!
//! [`MultipoleConvention`] has three variants because the literature has three
//! quadrupoles and they differ by a factor and a trace. Silently mixing them
//! is the classic error in this area, so there is no default: a caller states
//! which one it wants, and the returned [`MolecularMultipole`] carries the
//! answer.

use rayon::prelude::*;

use crate::error::{GxtbError, Result};
use crate::formula::{AesAtomicMultipoles, spherical_overlap_from_cartesian};
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::perturbation::Provenance;

/// The centre of mass of `molecule`, in bohr.
///
/// A multipole of rank `n` is origin dependent whenever a lower moment is
/// nonzero, so a surface that PRINTS a moment has to fix the origin: referred
/// to the coordinate origin, the octupole of a symmetric molecule changes when
/// the user translates the input file, and the components that symmetry forces
/// to zero do not vanish. Referred to the centre of mass they do, and two
/// translated copies of one molecule report the same numbers.
///
/// Masses are the same [`crate::hessian::atomic_mass`] table the harmonic
/// analysis uses, so the origin here and the one the vibrational routines use
/// agree by construction.
///
/// # Errors
/// [`GxtbError::InvalidInput`] when the molecule is empty, and whatever
/// [`crate::hessian::atomic_mass`] returns for an element it does not carry.
pub fn center_of_mass(molecule: &Molecule) -> Result<[f64; 3]> {
    let mut total = 0.0_f64;
    let mut centre = [0.0_f64; 3];
    for atom in molecule.atoms() {
        let mass = crate::hessian::atomic_mass(atom.atomic_number)?;
        total += mass;
        for (axis, value) in centre.iter_mut().enumerate() {
            *value += mass * atom.position[axis];
        }
    }
    if total <= 0.0 {
        return Err(GxtbError::InvalidInput(
            "centre of mass: the molecule carries no mass".to_string(),
        ));
    }
    for value in centre.iter_mut() {
        *value /= total;
    }
    Ok(centre)
}

/// Largest rank [`molecular_multipole`] will build.
///
/// The Cartesian tensor is dense (`3^n` entries) and the detracer enumerates
/// index pairings, so the cost grows as `3^n` × the pairing count. Rank 8 is
/// 6561 entries and 764 pairings — already far past any physical use — and a
/// caller asking for rank 20 wants a refusal, not a 3.5-billion-entry
/// allocation.
pub const MAX_MULTIPOLE_RANK: usize = 8;

// ---------------------------------------------------------------------------
// Cartesian tensors
// ---------------------------------------------------------------------------

/// A rank-`n` Cartesian tensor over `x, y, z`, stored dense and row-major.
///
/// Index `(a_1, …, a_n)` lives at `Σ_k a_k · 3^{n−1−k}`, so the LAST index runs
/// fastest. Rank 0 is a single scalar. The multipoles built here are symmetric
/// under any permutation of the indices; [`Self::symmetry_deviation`] measures
/// it rather than the constructors imposing it (design §15: assert, do not
/// symmetrize).
#[derive(Clone, Debug, PartialEq)]
pub struct CartesianTensor {
    rank: usize,
    data: Vec<f64>,
}

impl CartesianTensor {
    /// An all-zero rank-`n` tensor.
    pub fn zeros(rank: usize) -> Self {
        Self {
            rank,
            data: vec![0.0; 3usize.pow(rank as u32)],
        }
    }

    /// Build from a flat `3^rank` buffer.
    ///
    /// # Errors
    /// [`GxtbError::DimensionMismatch`] when `data.len() != 3^rank`.
    pub fn from_vec(rank: usize, data: Vec<f64>) -> Result<Self> {
        let expected = 3usize.pow(rank as u32);
        if data.len() != expected {
            return Err(GxtbError::DimensionMismatch {
                context: format!("rank-{rank} Cartesian tensor"),
                expected: format!("{expected} entries"),
                actual: format!("{} entries", data.len()),
            });
        }
        Ok(Self { rank, data })
    }

    /// The tensor rank `n`.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// The flat `3^n` buffer, last index fastest.
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// Flat offset of a Cartesian index tuple (no bounds check beyond `% 3`).
    fn offset(&self, indices: &[usize]) -> usize {
        indices.iter().fold(0, |acc, &axis| acc * 3 + axis)
    }

    /// The component at `indices` (length must be [`Self::rank`]).
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] on a wrong tuple length or an axis > 2.
    pub fn component(&self, indices: &[usize]) -> Result<f64> {
        self.check_indices(indices)?;
        Ok(self.data[self.offset(indices)])
    }

    fn check_indices(&self, indices: &[usize]) -> Result<()> {
        if indices.len() != self.rank || indices.iter().any(|&axis| axis > 2) {
            return Err(GxtbError::InvalidInput(format!(
                "rank-{} Cartesian tensor indexed with {indices:?}",
                self.rank
            )));
        }
        Ok(())
    }

    /// `max |T_{a…}|`.
    pub fn max_abs(&self) -> f64 {
        self.data.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
    }

    /// `max |T_{a_1…a_n} − T_{sorted(a)}|` — the permutation-symmetry residual.
    ///
    /// Zero for a moment tensor built from a symmetric density; a non-zero
    /// value means the construction lost the symmetry, which is exactly the
    /// bug a symmetrizing constructor would hide.
    pub fn symmetry_deviation(&self) -> f64 {
        let mut worst = 0.0_f64;
        for flat in 0..self.data.len() {
            let mut indices = self.unflatten(flat);
            let value = self.data[flat];
            indices.sort_unstable();
            let canonical = self.data[self.offset(&indices)];
            worst = worst.max((value - canonical).abs());
        }
        worst
    }

    fn unflatten(&self, mut flat: usize) -> Vec<usize> {
        let mut indices = vec![0usize; self.rank];
        for slot in (0..self.rank).rev() {
            indices[slot] = flat % 3;
            flat /= 3;
        }
        indices
    }

    /// Contract the last two indices with `δ`, giving a rank `n−2` tensor.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] for rank < 2.
    pub fn traced(&self) -> Result<Self> {
        if self.rank < 2 {
            return Err(GxtbError::InvalidInput(format!(
                "cannot trace a rank-{} Cartesian tensor",
                self.rank
            )));
        }
        let mut out = Self::zeros(self.rank - 2);
        for flat in 0..out.data.len() {
            let head = out.unflatten(flat);
            let mut total = 0.0;
            for axis in 0..3 {
                let mut indices = head.clone();
                indices.push(axis);
                indices.push(axis);
                total += self.data[self.offset(&indices)];
            }
            out.data[flat] = total;
        }
        Ok(out)
    }

    /// `max |Σ_a T_{a a a_3…a_n}|` — the trace residual, zero for a traceless
    /// tensor. `0.0` for rank < 2 (nothing to trace).
    pub fn trace_deviation(&self) -> f64 {
        match self.traced() {
            Ok(traced) => traced.max_abs(),
            Err(_) => 0.0,
        }
    }

    /// The trace-free (detraced) projection with UNIT leading coefficient:
    /// `T̃ = Σ_m (−1)^m ((2n−2m−1)!!/(2n−1)!!) Σ_{pairings} δ…δ T^{[m]}`.
    ///
    /// At rank 2 this is `T_ab − δ_ab tr(T)/3`; at rank 3 it is
    /// `T_abc − (δ_ab T_cdd + δ_bc T_add + δ_ca T_bdd)/5`. The input must be
    /// permutation-symmetric — the formula uses the `m`-fold trace, which is
    /// pair-independent only for a symmetric tensor.
    pub fn detraced(&self) -> Self {
        let n = self.rank;
        if n < 2 {
            return self.clone();
        }
        // T^{[m]} for m = 0 ..= n/2.
        let mut traces: Vec<Self> = vec![self.clone()];
        while traces.last().map(|t| t.rank).unwrap_or(0) >= 2 {
            let next = traces
                .last()
                .expect("non-empty by construction")
                .traced()
                .expect("rank >= 2 by the loop condition");
            traces.push(next);
        }
        let denominator = double_factorial_odd(2 * n);
        let mut out = Self::zeros(n);
        for flat in 0..out.data.len() {
            let indices = out.unflatten(flat);
            let mut total = 0.0;
            for m in 0..=(n / 2) {
                let coefficient = if m == 0 {
                    1.0
                } else {
                    let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
                    sign * double_factorial_odd(2 * n - 2 * m) / denominator
                };
                if coefficient == 0.0 {
                    continue;
                }
                let mut partial = 0.0;
                for pairing in pairings(n, m) {
                    let mut paired = vec![false; n];
                    let mut delta = true;
                    for &(left, right) in &pairing {
                        paired[left] = true;
                        paired[right] = true;
                        if indices[left] != indices[right] {
                            delta = false;
                        }
                    }
                    if !delta {
                        continue;
                    }
                    let rest: Vec<usize> = (0..n)
                        .filter(|slot| !paired[*slot])
                        .map(|slot| indices[slot])
                        .collect();
                    partial += traces[m].data[traces[m].offset(&rest)];
                }
                total += coefficient * partial;
            }
            out.data[flat] = total;
        }
        out
    }

    /// The traceless SPHERICAL (Buckingham) form: `((2n−1)!!/n!) ×`
    /// [`Self::detraced`].
    ///
    /// At rank 1 the factor is 1 (the dipole is the dipole); at rank 2 it is
    /// `3/2`, giving `Θ_ab = ½ Σ q (3 r_a r_b − r² δ_ab)`; at rank 3 it is
    /// `5/2`, giving `Ω_abc = ½ Σ q (5 r_a r_b r_c − r²(r_a δ_bc + …))`.
    pub fn buckingham(&self) -> Self {
        let n = self.rank;
        let factor = if n == 0 {
            1.0
        } else {
            double_factorial_odd(2 * n) / factorial(n)
        };
        let mut out = self.detraced();
        for value in &mut out.data {
            *value *= factor;
        }
        out
    }

    /// `self + scale · other` in place.
    ///
    /// # Errors
    /// [`GxtbError::DimensionMismatch`] on a rank mismatch.
    pub fn add_scaled_assign(&mut self, other: &Self, scale: f64) -> Result<()> {
        if self.rank != other.rank {
            return Err(GxtbError::DimensionMismatch {
                context: "Cartesian tensor add".to_string(),
                expected: format!("rank {}", self.rank),
                actual: format!("rank {}", other.rank),
            });
        }
        for (target, value) in self.data.iter_mut().zip(other.data.iter()) {
            *target += scale * value;
        }
        Ok(())
    }

    /// `max |self − other|`.
    ///
    /// # Errors
    /// [`GxtbError::DimensionMismatch`] on a rank mismatch.
    pub fn max_difference(&self, other: &Self) -> Result<f64> {
        if self.rank != other.rank {
            return Err(GxtbError::DimensionMismatch {
                context: "Cartesian tensor difference".to_string(),
                expected: format!("rank {}", self.rank),
                actual: format!("rank {}", other.rank),
            });
        }
        Ok(self
            .data
            .iter()
            .zip(other.data.iter())
            .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs())))
    }

    /// The outer power `v^{⊗n}` scaled by `weight`.
    pub fn outer_power(vector: [f64; 3], rank: usize, weight: f64) -> Self {
        let mut out = Self::zeros(rank);
        for flat in 0..out.data.len() {
            let indices = out.unflatten(flat);
            out.data[flat] = indices.iter().fold(weight, |acc, &axis| acc * vector[axis]);
        }
        out
    }

    /// Apply `convention` to a RAW Cartesian tensor.
    pub fn in_convention(&self, convention: MultipoleConvention) -> Self {
        match convention {
            MultipoleConvention::Cartesian => self.clone(),
            MultipoleConvention::Detraced => self.detraced(),
            MultipoleConvention::Buckingham => self.buckingham(),
        }
    }
}

/// `(2n−1)!!` for `even = 2n`, i.e. the product of the odd numbers below `even`.
/// `double_factorial_odd(0) = 1`.
fn double_factorial_odd(even: usize) -> f64 {
    let mut product = 1.0;
    let mut value = even as i64 - 1;
    while value > 1 {
        product *= value as f64;
        value -= 2;
    }
    product
}

fn factorial(n: usize) -> f64 {
    (1..=n).fold(1.0, |acc, k| acc * k as f64)
}

/// Every way of choosing `m` disjoint unordered pairs from the `n` index slots
/// `0..n`, each combination exactly once.
///
/// The recursion is "slot 0 is unpaired, or slot 0 pairs with one larger
/// slot", which enumerates `n!/((n−2m)! m! 2^m)` pairings without duplicates.
fn pairings(n: usize, m: usize) -> Vec<Vec<(usize, usize)>> {
    fn walk(
        slots: &[usize],
        m: usize,
        out: &mut Vec<Vec<(usize, usize)>>,
        acc: &mut Vec<(usize, usize)>,
    ) {
        if m == 0 {
            out.push(acc.clone());
            return;
        }
        if slots.len() < 2 * m {
            return;
        }
        // Slot 0 unpaired.
        walk(&slots[1..], m, out, acc);
        // Slot 0 paired with each larger slot.
        for partner in 1..slots.len() {
            acc.push((slots[0], slots[partner]));
            let rest: Vec<usize> = slots[1..]
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != partner - 1)
                .map(|(_, &slot)| slot)
                .collect();
            walk(&rest, m - 1, out, acc);
            acc.pop();
        }
    }
    let slots: Vec<usize> = (0..n).collect();
    let mut out = Vec::new();
    walk(&slots, m, &mut out, &mut Vec::new());
    out
}

// ---------------------------------------------------------------------------
// Conventions
// ---------------------------------------------------------------------------

/// Which multipole convention a returned tensor is in.
///
/// The three differ by a FACTOR and a TRACE, which is why they are variants of
/// one enum rather than three functions: a caller must state which it means,
/// and the returned [`MolecularMultipole`] repeats the answer so a tensor
/// cannot travel without its convention. design §16.2 names them "the raw
/// Cartesian form, the matrix form and the traceless (spherical) form".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultipoleConvention {
    /// The raw Cartesian moment `Σ q r_{a_1} ⋯ r_{a_n}`. No trace removed, no
    /// factor. Rank 2 is the second-moment matrix `Σ q r_a r_b`; its trace is
    /// `Σ q r²`, which the other two variants discard.
    Cartesian,
    /// The trace-free projection of [`Self::Cartesian`] with UNIT leading
    /// coefficient — the design notes's "matrix form". Rank 2 is
    /// `Σ q (r_a r_b − r² δ_ab/3)`.
    Detraced,
    /// The traceless SPHERICAL (Buckingham) convention: `((2n−1)!!/n!) ×`
    /// [`Self::Detraced`]. Rank 1 equals the other two; rank 2 is
    /// `Θ_ab = ½ Σ q (3 r_a r_b − r² δ_ab)`, which is the convention the AES
    /// atomic quadrupole `Θ_A` is already stored in.
    Buckingham,
}

impl MultipoleConvention {
    /// A short label for reports and file headers.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Cartesian => "cartesian",
            Self::Detraced => "detraced",
            Self::Buckingham => "buckingham",
        }
    }
}

// ---------------------------------------------------------------------------
// Items 43/44: the AO moment integrals
// ---------------------------------------------------------------------------

/// Property-list items 43/44: AO-basis Cartesian moment matrices
/// `⟨μ|(x−O_x)^{p_x}(y−O_y)^{p_y}(z−O_z)^{p_z}|ν⟩`, self-describing.
#[derive(Clone, Debug, PartialEq)]
pub struct AoMomentIntegrals {
    /// The moment origin `O` (bohr) the operators are referred to.
    pub origin: [f64; 3],
    /// The Cartesian powers, in the order [`Self::matrices`] follows.
    pub powers: Vec<[usize; 3]>,
    /// One symmetric `nao × nao` matrix per power.
    pub matrices: Vec<Matrix>,
}

impl AoMomentIntegrals {
    /// The matrix for one Cartesian power, or `None` when it was not requested.
    pub fn matrix_for(&self, power: [usize; 3]) -> Option<&Matrix> {
        self.powers
            .iter()
            .position(|candidate| *candidate == power)
            .map(|index| &self.matrices[index])
    }
}

/// Every Cartesian power `[p_x, p_y, p_z]` with `p_x + p_y + p_z = order`,
/// in descending `(p_x, p_y)` order — `(n+1)(n+2)/2` of them.
pub fn cartesian_moment_powers(order: usize) -> Vec<[usize; 3]> {
    let mut powers = Vec::with_capacity((order + 1) * (order + 2) / 2);
    for px in (0..=order).rev() {
        for py in (0..=(order - px)).rev() {
            powers.push([px, py, order - px - py]);
        }
    }
    powers
}

/// Items 43/44: build the AO moment matrices for an explicit power list.
///
/// This is [`crate::response::dipole::ao_dipole_matrices`] generalized: the
/// same shell-pair loop, the same Cartesian→spherical transform, the same
/// dynamic q-vSZP coefficients, with the hard-coded `[1,0,0],[0,1,0],[0,0,1]`
/// replaced by whatever the caller asks for. `moment_cgto_multi` already
/// evaluates an arbitrary power, so nothing here is new physics.
///
/// **Rank 0 is the RAW overlap**, not the production `S`. The SCF regularizes
/// its metric by `overlap_diagonal_shift · I` (`1e-8` by default) before
/// converging, so `state.overlap` = `X^{(0)} + shift·I` exactly; the raw
/// matrix is returned here because a moment of the basis functions is what
/// the name promises, and because adding the shift to rank 0 alone would make
/// the family inconsistent across ranks. Transition dipoles use the SCF
/// metric in the origin-dependent part of the response operator.
/// [`molecular_multipole`] takes every metric-dependent quantity in this raw
/// convention and reports the leak the shift causes elsewhere.
///
/// # Errors
/// How much transient the parallel batches of [`ao_moment_integrals`] may
/// hold live at once — see `integrals::PAIR_BATCH_BUDGET_BYTES`, which is the
/// one policy all three shell-pair loops now share.
///
/// The chunking exists to bound `chunk · powers · block²` — the per-pair
/// Cartesian blocks a batch stages before they are scattered — against the
/// hundreds of gigabytes a single collect over every pair would need at a
/// thousand atoms. That invariant is unchanged. What changed is the UNITS it
/// is stated in.
///
/// It used to be a fixed count, `MOMENT_PAIR_CHUNK = 1024`, which bounds the
/// right quantity only at the size it was chosen for. At 192 atoms and 8
/// threads that count costs a pool-wide barrier every 1024 pairs, MEASURED at
/// **6.656 s against 3.267 s** for a single unchunked batch (2.04×), while
/// the peak RSS across the whole chunk sweep moved by **0.2 %** — i.e. the
/// count was paying a factor of two for a bound that was not binding.
///
/// Stating the budget instead keeps the guarantee and recovers the time
/// wherever the transient is genuinely small: at 192 atoms with rank-4 powers
/// and an `l ≤ 1` basis the derived chunk exceeds the whole pair list, so the
/// loop runs as one batch; at a thousand atoms it does not, and the residency
/// is held at this number by construction.
/// The pair-chunk size for this loop, through the crate's ONE batch budget
/// (`integrals::PAIR_BATCH_BUDGET_BYTES`).
///
/// `block` is the largest Cartesian shell block, so `block²` bounds every
/// per-pair matrix, and `powers` is how many of them each pair stages.
fn moment_pair_chunk(powers: usize, block: usize) -> usize {
    crate::integrals::pair_batch_size(
        powers
            .saturating_mul(block)
            .saturating_mul(block)
            .saturating_mul(std::mem::size_of::<f64>()),
    )
}

/// Propagates the integral errors; [`GxtbError::InvalidInput`] on an empty
/// power list.
pub fn ao_moment_integrals(
    potential: &GeneratedSccPotential,
    origin: [f64; 3],
    powers: &[[usize; 3]],
) -> Result<AoMomentIntegrals> {
    if powers.is_empty() {
        return Err(GxtbError::InvalidInput(
            "AO moment integrals: no Cartesian power requested".to_string(),
        ));
    }
    // The CLI builds ranks 1..=4 on EVERY single point, so this loop is on the
    // default path and belongs in the profile (design §12 (the scaling survey): 58 % of a 648-atom
    // SCF-only run was outside every scope, and this was one of the candidates).
    let _scope = crate::profiler::profile_scope("multipole.ao_moment_integrals");
    let shells = &potential.shells;
    let nao = shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    let mut matrices: Vec<Matrix> = powers.iter().map(|_| Matrix::zeros(nao, nao)).collect();
    // The pair list, ascending in both indices — the enumeration the serial
    // double loop had.
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|left_index| (left_index..shells.len()).map(move |right| (left_index, right)))
        .collect();
    // Bit-identity: this loop SUMS NOTHING. Every pair writes its own block
    // into a disjoint `(ao_offset)` region, so the result does not depend on
    // the order the blocks are produced in — which is what makes parallelizing
    // it safe where the reductions elsewhere in this crate were not. The
    // scatter is nevertheless kept serial and in pair order, so the write
    // sequence is unchanged as well.
    //
    // BUDGETED chunks, not one collect over every pair: the blocks of a whole
    // pair list are `npairs * slots * block^2`, hundreds of gigabytes at a
    // thousand atoms. The chunk is derived from `MOMENT_PAIR_BUDGET_BYTES` so
    // the bound is stated in the units it is about, and so that a system whose
    // transient is small does not pay a pool-wide barrier for a bound that is
    // not binding.
    let block = shells
        .iter()
        .map(|shell| {
            let l = shell.angular_momentum;
            (l + 1) * (l + 2) / 2
        })
        .max()
        .unwrap_or(1);
    let chunk_size = moment_pair_chunk(powers.len(), block);
    for chunk in pairs.chunks(chunk_size) {
        let blocks = chunk
            .par_iter()
            .map(|&(left_index, right_index)| -> Result<Vec<Matrix>> {
                let left = &shells[left_index];
                let right = &shells[right_index];
                // Every power's Cartesian block from one tabulated pass (each
                // entry bit for bit the per-function `moment_cgto_multi`).
                let values = crate::formula::overlap::moment_blocks_shells_sets(
                    (left.angular_momentum, left.center, &left.exponents),
                    (right.angular_momentum, right.center, &right.exponents),
                    origin,
                    powers,
                    &[(&left.coefficients, &right.coefficients)],
                )?;
                let rows = crate::formula::cartesian_angular_tuples(left.angular_momentum).len();
                let cols = crate::formula::cartesian_angular_tuples(right.angular_momentum).len();
                (0..powers.len())
                    .map(|slot| {
                        let size = rows * cols;
                        let block = Matrix::from_vec(
                            rows,
                            cols,
                            values[slot * size..(slot + 1) * size].to_vec(),
                        )?;
                        spherical_overlap_from_cartesian(
                            &block,
                            left.angular_momentum,
                            right.angular_momentum,
                        )
                    })
                    .collect::<Result<Vec<Matrix>>>()
            })
            .collect::<Result<Vec<Vec<Matrix>>>>()?;
        for (&(left_index, right_index), spherical_blocks) in chunk.iter().zip(blocks.iter()) {
            let left = &shells[left_index];
            let right = &shells[right_index];
            for (slot, spherical) in spherical_blocks.iter().enumerate() {
                scatter_symmetric(
                    &mut matrices[slot],
                    spherical,
                    left.ao_offset,
                    right.ao_offset,
                );
            }
        }
    }
    Ok(AoMomentIntegrals {
        origin,
        powers: powers.to_vec(),
        matrices,
    })
}

/// Write a shell-pair block and, off the diagonal, its transpose.
fn scatter_symmetric(target: &mut Matrix, block: &Matrix, row_offset: usize, col_offset: usize) {
    for row in 0..block.nrows() {
        for col in 0..block.ncols() {
            let value = block[(row, col)];
            target[(row_offset + row, col_offset + col)] = value;
            if row_offset != col_offset {
                target[(col_offset + col, row_offset + row)] = value;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Items 45/46/47: the molecular multipole
// ---------------------------------------------------------------------------

/// Items 45/46/47: a molecular multipole moment, with the two halves it was
/// built from and the convention it is in.
#[derive(Clone, Debug)]
pub struct MolecularMultipole {
    /// The rank `n`.
    pub order: usize,
    /// Which convention [`Self::tensor`] is in.
    pub convention: MultipoleConvention,
    /// The origin `O` (bohr) the moment is referred to.
    pub origin: [f64; 3],
    /// The multipole itself, in `convention` (a.u.: `e·bohr^n`).
    pub tensor: CartesianTensor,
    /// `Σ_A Z_A (R_A − O)^{⊗n}` in the RAW Cartesian convention, where
    /// `Z_A = Σ_{s∈A} q_ref,s` is the model's effective nuclear charge.
    pub nuclear: CartesianTensor,
    /// `−Tr(P X^{(n)})` in the RAW Cartesian convention.
    pub electronic: CartesianTensor,
    /// `Σ_A Z_A − Tr(P X^{(0)}_raw)` — the model's net molecular charge in the
    /// SAME (raw) metric the moments are taken in. A non-zero value is what
    /// makes the moment origin-DEPENDENT.
    pub net_charge: f64,
    /// `Tr(P·S_production) − Tr(P·X^{(0)}_raw)`: the electron count the SCF's
    /// diagonal overlap regularizer (`overlap_diagonal_shift`, `1e-8·I` by
    /// default) leaks into every Mulliken-partitioned quantity. This route's
    /// moments and [`Self::net_charge`] are taken in the RAW metric, so they
    /// are exactly translationally covariant; the production dipole and the
    /// cumulative AES route are Mulliken-partitioned against the SHIFTED `S`
    /// and differ from this route by `O(leak × |R_A|)`. Reported so that a
    /// two-route comparison can bound its disagreement from a measured
    /// number instead of a guessed tolerance.
    pub metric_regularizer_leak: f64,
    /// `max |T_{a…} − T_{sorted(a)}|` on the raw tensor: the permutation
    /// symmetry, measured rather than imposed.
    pub symmetry_deviation: f64,
    /// `true` when the SCF converged.
    pub converged: bool,
    /// Non-fatal observations from the measurements above.
    pub warnings: Vec<String>,
}

/// Items 45/46/47: the molecular multipole of a converged state at arbitrary
/// order, through the DENSITY route
/// `M^{(n)} = Σ_A Z_A (R_A−O)^{⊗n} − Tr(P X^{(n)})`.
///
/// `order = 0` returns the net charge, `1` the dipole, `2` the quadrupole,
/// `3` the octupole, and so on to [`MAX_MULTIPOLE_RANK`]. `origin` is the
/// point the moment is referred to (bohr); the crate's own dipole uses the
/// COORDINATE origin `[0,0,0]`.
///
/// ```no_run
/// use gxtb_rs::multipole::{MultipoleConvention, molecular_multipole};
/// use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, Molecule, CoordinateUnit, ParameterStore};
///
/// let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
/// let molecule = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom)?;
/// let state = calculator.generate_scf_state(&molecule, GeneratedScfOptions::default())?;
/// let quadrupole = molecular_multipole(&state, 2, MultipoleConvention::Buckingham, [0.0; 3])?;
/// assert!(quadrupole.tensor.trace_deviation() < 1.0e-14);
/// # Ok::<(), gxtb_rs::GxtbError>(())
/// ```
///
/// # Errors
/// [`GxtbError::InvalidInput`] when the state carries no density, and
/// [`GxtbError::NotImplemented`] above [`MAX_MULTIPOLE_RANK`].
/// The Cartesian powers ONE [`ao_moment_integrals`] pass must carry to serve
/// every rank up to `max_order`.
///
/// Rank 0 is always included: the translational covariance of a rank-`n`
/// moment is fixed by the RAW monopole `Tr(P X^{(0)})`, so every rank needs it
/// (see the note beside `raw_electrons`). Without it the route ran a whole
/// second shell-pair pass to obtain one number.
fn moment_powers_up_to(max_order: usize) -> Vec<[usize; 3]> {
    let mut powers: Vec<[usize; 3]> = Vec::new();
    for rank in 0..=max_order {
        for power in cartesian_moment_powers(rank) {
            if !powers.contains(&power) {
                powers.push(power);
            }
        }
    }
    powers
}

/// Every rank from 1 to `max_order`, from ONE shell-pair pass.
///
/// The CLI prints four ranks, and each [`molecular_multipole`] call used to
/// run TWO passes over every shell pair — its own rank and a redundant rank-0
/// one — so four printed ranks cost EIGHT passes. Fitting the four measured
/// per-call costs gives a fixed **2231 ms per pass** against **80.5 ms per
/// power**, i.e. the pass and not the power is what is paid for: one pass
/// over all 35 powers measures **5.05 s against 11.98 s**, a 2.37× saving
/// (survey).
///
/// Bit-identical: `moment_cgto_multi` evaluates each requested power
/// independently for a shell pair, so widening the power list does not change
/// any power's value, and each rank is then assembled from the same matrices
/// and the same traces in the same order as before.
///
/// # Errors
/// As [`molecular_multipole`], plus a rank above [`MAX_MULTIPOLE_RANK`].
pub fn molecular_multipole_series(
    generated: &GeneratedScfState,
    max_order: usize,
    convention: MultipoleConvention,
    origin: [f64; 3],
) -> Result<Vec<MolecularMultipole>> {
    if max_order > MAX_MULTIPOLE_RANK {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "molecular multipole of rank {max_order} (the dense Cartesian tensor is 3^n and \
                 the detracer enumerates index pairings; the cap is {MAX_MULTIPOLE_RANK})"
            ),
            stage: "molecular multipoles (design §16.2)".to_string(),
        });
    }
    if max_order == 0 {
        return Ok(Vec::new());
    }
    require_molecular_position(generated)?;
    let powers = moment_powers_up_to(max_order);
    let integrals = ao_moment_integrals(&generated.scc_potential, origin, &powers)?;
    (1..=max_order)
        .map(|rank| molecular_multipole_with(generated, rank, convention, origin, &integrals))
        .collect()
}

pub fn molecular_multipole(
    generated: &GeneratedScfState,
    order: usize,
    convention: MultipoleConvention,
    origin: [f64; 3],
) -> Result<MolecularMultipole> {
    if order > MAX_MULTIPOLE_RANK {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "molecular multipole of rank {order} (the dense Cartesian tensor is 3^n and the \
                 detracer enumerates index pairings; the cap is {MAX_MULTIPOLE_RANK})"
            ),
            stage: "molecular multipoles (design §16.2)".to_string(),
        });
    }
    require_molecular_position(generated)?;
    // One pass carrying this rank AND rank 0 (the raw monopole the covariance
    // needs), where there used to be two.
    let mut powers = cartesian_moment_powers(order);
    if !powers.contains(&[0, 0, 0]) {
        powers.push([0, 0, 0]);
    }
    let integrals = ao_moment_integrals(&generated.scc_potential, origin, &powers)?;
    molecular_multipole_with(generated, order, convention, origin, &integrals)
}

/// [`molecular_multipole`] against an ALREADY-BUILT set of moment integrals.
///
/// `integrals` must carry every power of `order` and the rank-0 power; a
/// missing one is a refusal rather than a zero, because a silently zero
/// moment component is indistinguishable from a symmetry zero.
fn molecular_multipole_with(
    generated: &GeneratedScfState,
    order: usize,
    convention: MultipoleConvention,
    origin: [f64; 3],
    integrals: &AoMomentIntegrals,
) -> Result<MolecularMultipole> {
    let _scope = crate::profiler::profile_scope("multipole.molecular_multipole");
    let state = &generated.electronic_state;
    let density = state.density.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("molecular multipole: the state carries no density".to_string())
    })?;
    let overlap = state.overlap.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("molecular multipole: the state carries no overlap".to_string())
    })?;
    let molecule = &generated.scc_potential.molecule;

    let nuclear_charges = effective_nuclear_charges(generated)?;
    let mut nuclear = CartesianTensor::zeros(order);
    for (atom, &charge) in nuclear_charges.iter().enumerate() {
        let displaced = displacement(molecule, atom, origin);
        nuclear.add_scaled_assign(&CartesianTensor::outer_power(displaced, order, charge), 1.0)?;
    }

    let electronic = electronic_moment_from(integrals, density, order)?;

    let mut raw = nuclear.clone();
    raw.add_scaled_assign(&electronic, 1.0)?;

    // The net charge in the SAME metric the moments are taken in. The moments
    // are `−Tr(P X^{(n)})` over the RAW integrals, so the monopole that makes
    // the rank-n moment translationally covariant is the RAW rank-0 trace
    // `Tr(P X^{(0)})` — NOT `Tr(P S)` with the production overlap, which
    // carries the SCF's diagonal regularizer `S = S_raw + shift·I`
    // (`GeneratedScfOptions::overlap_diagonal_shift`, 1e-8 by default). Mixing
    // the two broke covariance by exactly `N_el · shift · |δ|` (measured
    // 7.9e-8 on water for a 1 bohr shift) before this was separated.
    let raw_electrons = -electronic_moment_from(integrals, density, 0)?.component(&[])?;
    let net_charge = nuclear_charges.iter().sum::<f64>() - raw_electrons;
    // What the regularizer leaks: the Mulliken electron count the production
    // SCF partitions (against the shifted S) minus the raw one. Reported, so a
    // caller comparing this route with the Mulliken/AES cumulative route knows
    // the size of the disagreement to expect and where it comes from.
    let mulliken_electrons = crate::scf::mulliken_ao_populations(density, overlap)?
        .iter()
        .sum::<f64>();
    let metric_regularizer_leak = mulliken_electrons - raw_electrons;

    let symmetry_deviation = raw.symmetry_deviation();
    let mut warnings = Vec::new();
    if !(symmetry_deviation <= 1.0e-10 * raw.max_abs().max(1.0)) {
        warnings.push(format!(
            "molecular multipole rank {order}: permutation-symmetry residual {symmetry_deviation:.3e}"
        ));
    }
    let converged = generated.scc_converged && generated.scf.converged;
    if !converged {
        warnings.push("the SCF did not converge; the multipole is of the last iterate".to_string());
    }
    if net_charge.abs() > 1.0e-8 && order > 0 {
        warnings.push(format!(
            "net charge {net_charge:+.6}: the rank-{order} moment is ORIGIN DEPENDENT (referred to \
             {origin:?})"
        ));
    }

    Ok(MolecularMultipole {
        order,
        convention,
        origin,
        tensor: raw.in_convention(convention),
        nuclear,
        electronic,
        net_charge,
        metric_regularizer_leak,
        symmetry_deviation,
        converged,
        warnings,
    })
}

/// `−Tr(P X^{(n)})`, the electronic half of the density route.
/// The rank-`order` electronic moment, READ from an already-built pass.
///
/// The pass is the cost (measured 2231 ms fixed against 80.5 ms per power),
/// so it is made once by the caller and every rank reads it. The traces are
/// the same `density.trace_product` over the same matrices in the same order,
/// so the tensor is bit-identical to the one the per-rank pass produced.
///
/// # Errors
/// A power of this rank that the pass does not carry — a refusal, never a
/// zero, because a zero moment component reads exactly like a symmetry zero.
fn electronic_moment_from(
    integrals: &AoMomentIntegrals,
    density: &Matrix,
    order: usize,
) -> Result<CartesianTensor> {
    let powers = cartesian_moment_powers(order);
    let mut selected = Vec::with_capacity(powers.len());
    for power in &powers {
        let matrix = integrals.matrix_for(*power).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "molecular multipole rank {order}: the moment-integral pass does not carry the \
                 Cartesian power {power:?}; it was built for {:?}",
                integrals.powers
            ))
        })?;
        selected.push(matrix);
    }
    let mut traces = Vec::with_capacity(powers.len());
    for matrix in selected {
        // `Tr(P X)` for the symmetric pair; `trace_product` is the elementwise
        // sum, which is `Tr(PᵀX) = Tr(PX)` here because both are symmetric.
        traces.push(density.trace_product(matrix)?);
    }
    let mut out = CartesianTensor::zeros(order);
    for flat in 0..out.data.len() {
        let indices = out.unflatten(flat);
        let mut power = [0usize; 3];
        for &axis in &indices {
            power[axis] += 1;
        }
        let slot = powers
            .iter()
            .position(|candidate| *candidate == power)
            .expect("every rank-n index tuple maps to a power of total degree n");
        out.data[flat] = -traces[slot];
    }
    Ok(out)
}

/// `Z_A = Σ_{s∈A} q_ref,s`, the effective nuclear charge of the g-xTB model —
/// the reference against which `q_A = q_ref,A − p_A` is measured.
fn effective_nuclear_charges(generated: &GeneratedScfState) -> Result<Vec<f64>> {
    let nat = generated.atomic_charges.len();
    if generated.shell_atoms.len() != generated.reference_shell_populations.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "effective nuclear charges".to_string(),
            expected: format!(
                "{} shell atoms",
                generated.reference_shell_populations.len()
            ),
            actual: format!("{} shell atoms", generated.shell_atoms.len()),
        });
    }
    let mut charges = vec![0.0; nat];
    for (shell, &atom) in generated.shell_atoms.iter().enumerate() {
        if atom >= nat {
            return Err(GxtbError::InvalidInput(format!(
                "shell {shell} maps to atom {atom} outside the {nat}-atom molecule"
            )));
        }
        charges[atom] += generated.reference_shell_populations[shell];
    }
    Ok(charges)
}

fn displacement(molecule: &Molecule, atom: usize, origin: [f64; 3]) -> [f64; 3] {
    let position = molecule.atoms()[atom].position;
    [
        position[0] - origin[0],
        position[1] - origin[1],
        position[2] - origin[2],
    ]
}

/// Why every molecular-moment entry point refuses a periodic cell.
///
/// `M^{(n)} = Σ q r^n` is built from the POSITION OPERATOR, which has no
/// well-defined matrix elements on the Born–von-Kármán torus: translating one
/// atom through a lattice vector leaves the state alone and changes the sum.
/// The periodic observable is the Berry-phase polarization, whose coordinate
/// derivative is the Born effective charge tensor — different objects with
/// different definitions. See
/// [King-Smith and Vanderbilt](https://doi.org/10.1103/PhysRevB.47.1651).
const PERIODIC_MOMENT: &str = "not defined for a periodic cell: the position operator r has no \
                 well-defined matrix elements on the Born-von-Karman torus, so sum q r^n \
                 depends on where the atoms sit in the cell rather than on the state. The \
                 periodic observables are the Berry-phase polarization and its coordinate \
                 derivative, the Born effective charges";

fn require_molecular_position(generated: &GeneratedScfState) -> Result<()> {
    if generated.scc_potential.molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(format!(
            "the molecular multipole is {PERIODIC_MOMENT}"
        )));
    }
    Ok(())
}

/// The CUMULATIVE (AES) route to the traceless molecular multipole, for
/// `order ∈ {0, 1, 2}` — the route [`molecular_multipole_gradient`]
/// differentiates, exposed so the two can be compared.
///
/// `M^{(n)} = Σ_A Σ_{k≤n} C(n,k) sym[(R_A−O)^{⊗(n−k)} ⊗ m_A^{(k)}]` with
/// `m_A^{(0)} = q_A`, `m_A^{(1)} = μ_A` and, for the traceless conventions
/// only, `detrace(m_A^{(2)}) = Θ_A`. The rank-2 RAW Cartesian form is NOT
/// available this way: the stored `Θ_A` is already traceless, so `tr m_A^{(2)}`
/// has been discarded — use [`molecular_multipole`] for that.
///
/// Rank zero returns the sum of the atomic charges on a molecule or a cell.
/// It does not require the atomic dipoles or quadrupoles.
///
/// # Errors
/// [`GxtbError::InvalidInput`] when a rank-one or rank-two request has
/// a periodic cell or the state lacks AES multipoles.
/// [`GxtbError::NotImplemented`] for rank > 2, or for rank 2 in
/// [`MultipoleConvention::Cartesian`].
pub fn cumulative_multipole_traceless(
    generated: &GeneratedScfState,
    order: usize,
    convention: MultipoleConvention,
) -> Result<CartesianTensor> {
    if order == 0 {
        return CartesianTensor::from_vec(0, vec![generated.atomic_charges.iter().sum()]);
    }
    if order <= 2 {
        require_molecular_position(generated)?;
    }
    let multipoles = generated
        .electronic_state
        .aes_atomic_multipoles
        .as_ref()
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "cumulative multipole: the state carries no AES atomic multipoles".to_string(),
            )
        })?;
    let molecule = &generated.scc_potential.molecule;
    let charges = &generated.atomic_charges;
    let raw = cumulative_tensor(
        molecule,
        charges,
        &multipoles.dipoles,
        &multipoles.quadrupoles,
        order,
        convention,
        [0.0; 3],
    )?;
    Ok(raw)
}

/// The cumulative-route tensor for a set of atomic moments, already in
/// `convention`.
///
/// `quadrupoles` must be in the AES storage convention, i.e. the BUCKINGHAM
/// detrace `Θ_A = 3/2 m^{(2)}_A − ½ tr(m^{(2)}_A) I` of the raw second moment.
#[allow(clippy::too_many_arguments)]
fn cumulative_tensor(
    molecule: &Molecule,
    charges: &[f64],
    dipoles: &[[f64; 3]],
    quadrupoles: &[[[f64; 3]; 3]],
    order: usize,
    convention: MultipoleConvention,
    origin: [f64; 3],
) -> Result<CartesianTensor> {
    match (order, convention) {
        (0, _) => {
            let mut out = CartesianTensor::zeros(0);
            out.data[0] = charges.iter().sum();
            Ok(out)
        }
        (1, _) => {
            // All three conventions coincide at rank 1 (no trace to remove,
            // factor (2·1−1)!!/1! = 1).
            let mut out = CartesianTensor::zeros(1);
            for (atom, &charge) in charges.iter().enumerate() {
                let displaced = displacement(molecule, atom, origin);
                for axis in 0..3 {
                    out.data[axis] += charge * displaced[axis];
                }
            }
            for dipole in dipoles.iter() {
                for axis in 0..3 {
                    out.data[axis] += dipole[axis];
                }
            }
            Ok(out)
        }
        (2, MultipoleConvention::Cartesian) => Err(GxtbError::NotImplemented {
            feature: "the RAW Cartesian rank-2 molecular moment through the cumulative (AES) \
                      route: the stored atomic quadrupole is already traceless, so tr m^{(2)}_A \
                      is not recoverable from it"
                .to_string(),
            stage: "molecular multipoles (design §16.2)".to_string(),
        }),
        (2, _) => {
            let mut raw = CartesianTensor::zeros(2);
            for (atom, &charge) in charges.iter().enumerate() {
                let r = displacement(molecule, atom, origin);
                let dipole = dipoles[atom];
                for a in 0..3 {
                    for b in 0..3 {
                        raw.data[3 * a + b] +=
                            charge * r[a] * r[b] + r[a] * dipole[b] + dipole[a] * r[b];
                    }
                }
            }
            // `detrace` is linear, so the atomic Θ (already Buckingham-detraced)
            // is added AFTER the detrace of the translated part, not before.
            let mut out = raw.buckingham();
            for quadrupole in quadrupoles.iter() {
                for a in 0..3 {
                    for b in 0..3 {
                        out.data[3 * a + b] += quadrupole[a][b];
                    }
                }
            }
            if convention == MultipoleConvention::Detraced {
                let factor = factorial(2) / double_factorial_odd(4);
                for value in &mut out.data {
                    *value *= factor;
                }
            }
            Ok(out)
        }
        (order, _) => Err(GxtbError::NotImplemented {
            feature: format!(
                "the cumulative (AES) route at rank {order}: the g-xTB electrostatic model carries \
                 atomic moments to rank 2 only, so ranks above 2 have no cumulative form"
            ),
            stage: "molecular multipoles (design §16.2)".to_string(),
        }),
    }
}

// ---------------------------------------------------------------------------
// Item 49: the coordinate derivative
// ---------------------------------------------------------------------------

/// Item 49: `dM^{(n)}/dR` — the coordinate derivative of a molecular multipole.
#[derive(Clone, Debug)]
pub struct MolecularMultipoleGradient {
    /// The rank `n` of the differentiated moment.
    pub order: usize,
    /// Which convention [`Self::derivatives`] is in.
    pub convention: MultipoleConvention,
    /// The origin `O` (bohr) the moment is referred to.
    pub origin: [f64; 3],
    /// `derivatives[3·atom + axis]` is `∂M^{(n)}/∂R_{atom,axis}`.
    pub derivatives: Vec<CartesianTensor>,
    /// `true` when every response solve behind [`Self::derivatives`] converged.
    pub converged: bool,
    /// [`Provenance::Analytic`] when it did; [`Provenance::Unconverged`]
    /// otherwise (design §2.2 — the two cannot disagree, both come from
    /// [`Provenance::from_convergence`]).
    pub provenance: Provenance,
    /// The `WARNING [cpscf]` lines of the response solves, unchanged.
    pub warnings: Vec<String>,
}

impl MolecularMultipoleGradient {
    /// The translational sum rule residual: `max |Σ_atoms ∂M/∂R_{atom,axis}|`
    /// away from its exact value.
    ///
    /// A rigid translation by `δ` sends `M^{(n)} → Σ_k C(n,k) sym[δ^{⊗k} ⊗
    /// M^{(n−k)}]`, so `Σ_A ∂M^{(n)}/∂R_{A,α}` is `n · sym[ê_α ⊗ M^{(n−1)}]`,
    /// which for a NEUTRAL system at rank 1 is zero. `reference` is that
    /// value; the caller supplies it because it needs the lower moment.
    ///
    /// # Errors
    /// [`GxtbError::DimensionMismatch`] when `reference` has the wrong rank or
    /// the wrong number of axes.
    pub fn translational_residual(&self, reference: &[CartesianTensor; 3]) -> Result<f64> {
        let mut worst = 0.0_f64;
        for axis in 0..3 {
            let mut total = CartesianTensor::zeros(self.order);
            for atom in 0..self.derivatives.len() / 3 {
                total.add_scaled_assign(&self.derivatives[3 * atom + axis], 1.0)?;
            }
            worst = worst.max(total.max_difference(&reference[axis])?);
        }
        Ok(worst)
    }
}

/// Item 49: the analytic coordinate derivative of the molecular multipole.
///
/// The construction is the four-part one [`crate::response::apt`] already uses
/// for the atomic polar tensor, with the dipole replaced by the rank-`n`
/// cumulative expansion:
///
/// 1. the STATIC term — the moved atom's own charge and moments riding its
///    position,
/// 2. the Mulliken CHARGE FLOW `dq_A = −(pop(dP,S) + pop(P,dS))`,
/// 3. the FROZEN AES moment derivatives (`aes_atomic_multipole_derivatives`,
///    which carry the q-vSZP dynamic-basis channel), and
/// 4. the RESPONSE AES term, the same moment functional evaluated at `dP`.
///
/// # Scope
///
/// Rank 1 in every convention (they coincide), and rank 2 in
/// [`MultipoleConvention::Detraced`] / [`MultipoleConvention::Buckingham`].
/// Rank 2 raw Cartesian and every rank above 2 are typed refusals — see the
/// error text for exactly what is missing. Closed shell, zero external field,
/// no NN shifts, molecular (the restrictions of the underlying `dP/dR`).
///
/// # Errors
/// [`GxtbError::NotImplemented`] outside the scope above;
/// [`GxtbError::InvalidInput`] for an open-shell / finite-field / NN / periodic
/// state, or a state without the derivative buffers.
pub fn molecular_multipole_gradient(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    order: usize,
    convention: MultipoleConvention,
    origin: [f64; 3],
) -> Result<MolecularMultipoleGradient> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(format!(
            "dM/dR is {PERIODIC_MOMENT}"
        )));
    }
    match (order, convention) {
        (1, _) | (2, MultipoleConvention::Detraced) | (2, MultipoleConvention::Buckingham) => {}
        (2, MultipoleConvention::Cartesian) => {
            return Err(GxtbError::NotImplemented {
                feature: "d/dR of the RAW Cartesian rank-2 molecular moment: its trace needs \
                          d(tr m^{(2)}_A)/dR, and the production AES derivative buffer stores the \
                          TRACELESS Θ_A only. The missing ingredient is the arbitrary-power frozen \
                          moment derivative of the q-vSZP dynamic basis (the coefficient channel \
                          `integrals::aes_build::aes_pair_response_moments` provides for the 9 AES \
                          powers alone)"
                    .to_string(),
                stage: "molecular multipoles rank-2 raw leg (design §16.2)".to_string(),
            });
        }
        (order, _) => {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "d/dR of the rank-{order} molecular moment: the cumulative route stops at the \
                     model's rank-2 atomic moments, and the density route needs the \
                     arbitrary-power FROZEN moment derivative of the q-vSZP dynamic basis (the \
                     coefficient channel `integrals::aes_build::aes_pair_response_moments` \
                     provides for the 9 AES powers alone)"
                ),
                stage: "molecular multipoles rank-≥3 leg (design §16.2)".to_string(),
            });
        }
    }

    let mut options = crate::nn::path::fitted(scf_options, molecule)?;
    options.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    {
        let state = &generated.electronic_state;
        if state.electric_field.is_some() {
            return Err(GxtbError::InvalidInput(
                "dM/dR: the analytic route is zero-field only (the field channel of the moment \
                 derivative is not wired in)"
                    .to_string(),
            ));
        }
        if state.nn_shifts.is_some() {
            return Err(GxtbError::InvalidInput(
                "dM/dR: the analytic route does not carry the NN parameter-shift channel"
                    .to_string(),
            ));
        }
        if state.alpha_density.is_some() {
            return Err(GxtbError::InvalidInput(
                "dM/dR: closed shell only (the UCPHF geometry response is not wired in)"
                    .to_string(),
            ));
        }
    }

    let nat = molecule.len();
    let coordinates: Vec<usize> = (0..3 * nat).collect();
    let (responses, report) =
        crate::response::geometry_density::density_geometry_derivatives_for_with_report(
            calculator,
            molecule,
            &options,
            &mut generated,
            &coordinates,
            &crate::response::ResponseSolverConfig::default(),
        )?;

    let missing = |what: &str| GxtbError::InvalidInput(format!("dM/dR requires {what}"));
    let base_charges = generated.atomic_charges.clone();
    let base_multipoles = generated
        .electronic_state
        .aes_atomic_multipoles
        .clone()
        .ok_or_else(|| missing("the AES atomic multipoles"))?;
    let frozen = generated
        .electronic_state
        .aes_atomic_multipole_derivatives
        .clone()
        .ok_or_else(|| missing("the AES atomic multipole derivatives (derivative buffers)"))?;
    let overlap = generated
        .electronic_state
        .overlap
        .clone()
        .ok_or_else(|| missing("the overlap"))?;
    let density = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| missing("the converged density"))?;
    let overlap_derivatives = generated
        .electronic_state
        .overlap_derivatives
        .clone()
        .ok_or_else(|| missing("overlap derivatives (derivative buffers)"))?;
    let ao_shell = generated
        .electronic_state
        .h0_ao_shell
        .clone()
        .ok_or_else(|| missing("the AO-to-shell map"))?;
    let shell_atoms = generated.shell_atoms.clone();

    let mut derivatives = Vec::with_capacity(3 * nat);
    for coordinate in 0..3 * nat {
        let moved_atom = coordinate / 3;
        let moved_axis = coordinate % 3;

        // Part 2: the Mulliken charge flow, `dq_A = −(pop(dP,S) + pop(P,dS))`.
        let from_density = crate::scf::mulliken_ao_populations(&responses[coordinate], &overlap)?;
        let from_metric =
            crate::scf::mulliken_ao_populations(&density, &overlap_derivatives[coordinate])?;
        let mut charge_flow = vec![0.0; nat];
        for (ao, (dp, dm)) in from_density.iter().zip(from_metric.iter()).enumerate() {
            charge_flow[shell_atoms[ao_shell[ao]]] -= dp + dm;
        }

        // Parts 3 + 4: the frozen AES moment derivatives plus the same moment
        // functional evaluated at `dP`.
        let (response_multipoles, _) = crate::hessian::frozen_aes_row::aes_frozen_multipoles(
            calculator,
            molecule,
            &options,
            &generated,
            &responses[coordinate],
            false,
        )?;
        let mut dipole_derivative = vec![[0.0; 3]; nat];
        let mut quadrupole_derivative = vec![[[0.0; 3]; 3]; nat];
        for atom in 0..nat {
            for a in 0..3 {
                dipole_derivative[atom][a] =
                    frozen[coordinate].dipoles[atom][a] + response_multipoles.dipoles[atom][a];
                for b in 0..3 {
                    quadrupole_derivative[atom][a][b] = frozen[coordinate].quadrupoles[atom][a][b]
                        + response_multipoles.quadrupoles[atom][a][b];
                }
            }
        }

        derivatives.push(cumulative_tensor_derivative(
            molecule,
            &base_charges,
            &base_multipoles,
            &charge_flow,
            &dipole_derivative,
            &quadrupole_derivative,
            moved_atom,
            moved_axis,
            order,
            convention,
            origin,
        )?);
    }

    let converged = report.converged;
    Ok(MolecularMultipoleGradient {
        order,
        convention,
        origin,
        derivatives,
        converged,
        provenance: report.provenance(),
        warnings: report.warnings.clone(),
    })
}

/// One column of `dM^{(n)}/dR`, assembled from the four parts.
#[allow(clippy::too_many_arguments)]
fn cumulative_tensor_derivative(
    molecule: &Molecule,
    charges: &[f64],
    base: &AesAtomicMultipoles,
    charge_flow: &[f64],
    dipole_derivative: &[[f64; 3]],
    quadrupole_derivative: &[[[f64; 3]; 3]],
    moved_atom: usize,
    moved_axis: usize,
    order: usize,
    convention: MultipoleConvention,
    origin: [f64; 3],
) -> Result<CartesianTensor> {
    match order {
        1 => {
            let mut out = CartesianTensor::zeros(1);
            // Part 1: the static term — the moved atom's own charge.
            out.data[moved_axis] += charges[moved_atom];
            // Part 2: the charge flow.
            for (atom, &dq) in charge_flow.iter().enumerate() {
                let r = displacement(molecule, atom, origin);
                for axis in 0..3 {
                    out.data[axis] += dq * r[axis];
                }
            }
            // Parts 3 + 4: the atomic dipole derivative.
            for dipole in dipole_derivative.iter() {
                for axis in 0..3 {
                    out.data[axis] += dipole[axis];
                }
            }
            Ok(out)
        }
        2 => {
            // The translated (charge + dipole) part, differentiated, then
            // detraced; the atomic Θ derivative is added afterwards because
            // detracing is linear and Θ is already detraced.
            let mut raw = CartesianTensor::zeros(2);
            for (atom, &charge) in charges.iter().enumerate() {
                let r = displacement(molecule, atom, origin);
                let dq = charge_flow[atom];
                let mu = base.dipoles[atom];
                let dmu = dipole_derivative[atom];
                // dr_A/dR_c = δ_{A,moved} ê_{moved_axis}
                let mut dr = [0.0; 3];
                if atom == moved_atom {
                    dr[moved_axis] = 1.0;
                }
                for a in 0..3 {
                    for b in 0..3 {
                        raw.data[3 * a + b] += dq * r[a] * r[b]
                            + charge * (dr[a] * r[b] + r[a] * dr[b])
                            + dr[a] * mu[b]
                            + mu[a] * dr[b]
                            + r[a] * dmu[b]
                            + dmu[a] * r[b];
                    }
                }
            }
            let mut out = raw.buckingham();
            for quadrupole in quadrupole_derivative.iter() {
                for a in 0..3 {
                    for b in 0..3 {
                        out.data[3 * a + b] += quadrupole[a][b];
                    }
                }
            }
            if convention == MultipoleConvention::Detraced {
                let factor = factorial(2) / double_factorial_odd(4);
                for value in &mut out.data {
                    *value *= factor;
                }
            }
            Ok(out)
        }
        order => Err(GxtbError::NotImplemented {
            feature: format!("d/dR of the rank-{order} molecular moment"),
            stage: "molecular multipoles rank-≥3 leg (design §16.2)".to_string(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_detracer_reproduces_the_textbook_rank_two_and_rank_three_forms() {
        // Rank 2: T̃_ab = T_ab − δ_ab tr(T)/3.
        let data = vec![1.0, 2.0, 3.0, 2.0, 4.0, 5.0, 3.0, 5.0, 6.0];
        let tensor = CartesianTensor::from_vec(2, data).unwrap();
        let detraced = tensor.detraced();
        let trace = (1.0 + 4.0 + 6.0) / 3.0;
        assert!((detraced.component(&[0, 0]).unwrap() - (1.0 - trace)).abs() < 1.0e-15);
        assert!((detraced.component(&[0, 1]).unwrap() - 2.0).abs() < 1.0e-15);
        assert!(detraced.trace_deviation() < 1.0e-14);

        // Buckingham at rank 2 is 3/2 the detraced form.
        let buckingham = tensor.buckingham();
        assert!(
            (buckingham.component(&[0, 1]).unwrap() - 1.5 * 2.0).abs() < 1.0e-15,
            "rank-2 Buckingham factor"
        );

        // Rank 3 from an outer power: v⊗v⊗v detraces to
        // v_a v_b v_c − (δ_ab v_c + δ_bc v_a + δ_ca v_b) v²/5.
        let v = [0.3, -0.7, 1.1];
        let cube = CartesianTensor::outer_power(v, 3, 1.0);
        let detraced = cube.detraced();
        let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let delta = |i: usize, j: usize| if i == j { 1.0 } else { 0.0 };
                    let expected = v[a] * v[b] * v[c]
                        - v2 / 5.0 * (delta(a, b) * v[c] + delta(b, c) * v[a] + delta(c, a) * v[b]);
                    let got = detraced.component(&[a, b, c]).unwrap();
                    assert!(
                        (got - expected).abs() < 1.0e-14,
                        "rank-3 detrace ({a},{b},{c}): {got} vs {expected}"
                    );
                }
            }
        }
        assert!(detraced.trace_deviation() < 1.0e-14);
        // Non-vacuity: the tensor itself is not zero.
        assert!(detraced.max_abs() > 1.0e-2);
    }

    #[test]
    fn detracing_is_a_projection_at_every_rank_up_to_five() {
        for rank in 2..=5 {
            let v = [0.31, -0.62, 0.83];
            let w = [1.1, 0.2, -0.4];
            // A symmetric tensor that is not an outer power: v^n + w^n.
            let mut tensor = CartesianTensor::outer_power(v, rank, 1.0);
            tensor
                .add_scaled_assign(&CartesianTensor::outer_power(w, rank, 0.7), 1.0)
                .unwrap();
            let once = tensor.detraced();
            let twice = once.detraced();
            assert!(
                once.max_difference(&twice).unwrap() < 1.0e-12,
                "rank {rank}: detrace is not idempotent"
            );
            assert!(
                once.trace_deviation() < 1.0e-12,
                "rank {rank}: detraced tensor has trace {}",
                once.trace_deviation()
            );
            assert!(once.max_abs() > 1.0e-3, "rank {rank}: vacuous fixture");
        }
    }

    #[test]
    fn the_pairing_enumerator_counts_the_combinatorial_formula() {
        for n in 0..=6usize {
            for m in 0..=(n / 2) {
                let expected =
                    factorial(n) / (factorial(n - 2 * m) * factorial(m) * 2f64.powi(m as i32));
                let got = pairings(n, m).len() as f64;
                assert!(
                    (got - expected).abs() < 0.5,
                    "pairings({n}, {m}) = {got}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn cartesian_moment_powers_cover_every_multi_index() {
        for order in 0..=5usize {
            let powers = cartesian_moment_powers(order);
            assert_eq!(powers.len(), (order + 1) * (order + 2) / 2);
            assert!(powers.iter().all(|p| p[0] + p[1] + p[2] == order));
            let mut sorted = powers.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), powers.len(), "duplicate power in the list");
        }
    }
}
