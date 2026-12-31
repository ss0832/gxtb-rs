// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Where a derivative family's blocks GO — materialized as `3N` matrices, or
//! contracted against an adjoint the moment they are produced (design §12
//! Response caching and streaming(iv)).
//!
//! # Why this seam exists
//!
//! Every geometry-derivative family the SCC build produces (`∂S_Γ/∂R`,
//! `∂S̃_Γ/∂R`, `∂H0_Γ/∂R`, the shell kernels, …) is written by a builder that
//! walks pairs once and emits, per pair, either a dense block or single
//! elements. Until now the only destination was `Vec<Matrix>` of length
//! `3N` — one dense matrix per Cartesian component — parked on
//! `ElectronicState` and read back by `calculator::calculate` as
//! `Σ_ij A_ij · ∂M_c[ij]` for some adjoint `A` fixed per family and leg.
//! Measured on the 54-atom NaCl supercell (nao 351, `DIAG_RSS`):
//! the final derivative pass grows the resident set from 93 MiB to 1410 MiB,
//! and every step of that growth is a family being materialized —
//! `∂S`/`∂S̃`/`∂H0` alone are 3 × 152 MiB, and the shell-level MFX-γ and
//! BOCORR kernels cost the same each because they are stored AO-EXPANDED.
//! That is the `O(3N·nao²)` wall design §12 (response caching and streaming (iv)) names, and it is what stops
//! the 255-atom gradient at an estimated 23.7 GiB.
//!
//! The consumers never need the matrices; they need the contractions. This
//! trait lets the SAME builder feed either destination:
//!
//! * [`MaterializeSink`] — today's `Vec<Matrix>` families, produced by the same
//!   `+=` sequence in the same order as the former in-builder scatter, so the
//!   materialized route stays BIT-IDENTICAL (the Hessian, the response
//!   solver and every cross gate keep reading these tables);
//! * [`ContractSink`] — holds an adjoint per family and accumulates
//!   `Σ A_ij·b_ij` into `3N` scalars per slot as blocks arrive. Memory is
//!   `O(n²)` per adjoint in the family's own index space (AO, shell or atom)
//!   instead of `O(3N·nao²)` per family.
//!
//! # What the contracted route changes, stated exactly
//!
//! Each `∂M_c[ij]` element is produced by exactly one pair (image sums are
//! folded INSIDE the pair), so the contracted route sees every element
//! bit-for-bit. What moves is the ORDER of the trace: row-major over the
//! full matrix when materialized, pair order when contracted. That is a
//! summation-order change of the GRADIENT only; the SCF, the energies, the
//! strict bit-parity snapshot (charges / P / F) and the oracle parity are
//! untouched. design §12 (neighbour lists) already rules on this shape ("where the
//! enumeration order changes, state relative ≤1e-12"): the contracted
//! gradient is gated against the materialized one at that bound
//! (`tests/pbc_forces_stress`, measured 3.8e-16 on the first increment), and
//! the materialized route stays as the cross gate.
//!
//! Atom-major or row-band staging — which would keep the row-major order and
//! be bit-identical — was rejected: the q-vSZP basis response makes every pair
//! contribute to EVERY component (`∂S_ij/∂R_A ≠ 0` for a pair not touching
//! `A`), so an atom-major pass has to revisit all pairs per atom, `N×` the
//! work.
//!
//! # Chain blocks: the rank-one structure of the response
//!
//! That same response is what makes the `3N` factor removable on the
//! CONTRACTED route. It enters every component as `s(c)·B`: a block `B` that
//! does not depend on `c`, times a chain scalar read from a per-atom table
//! (`dq_A/dR_c`, `dCN_A/dR_c`, an atom-field derivative). A builder whose sink
//! [`contracts`](DerivativeSink::contracts) emits such a term ONCE through
//! [`add_chain_block`](DerivativeSink::add_chain_block): the contracting sink
//! traces `B` once and accumulates the trace per table row ([`ChainKey`]), and
//! [`resolve_chains`](DerivativeSink::resolve_chains) multiplies each
//! accumulated trace into the `3N` outputs — `O(b²)` per pair instead of
//! `O(3N·b²)`. The materializing sink expands a chain block component by
//! component, but the builders keep their per-component path for it (they
//! branch on `contracts()`), so the materialized families stay bit-identical;
//! the contracted gradient moves at the summation-order level only, inside
//! the same ≤1e-12 relative bar.

use std::collections::{BTreeMap, HashMap};

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;

/// One geometry-derivative family, named so a sink can route a block to the
/// right destination without the builder knowing which sink it writes to.
/// The doc of each variant states the INDEX SPACE the blocks arrive in — an
/// adjoint registered for the family must live in that space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DerivativeFamily {
    /// `∂S_Γ/∂R` — the raw (metric) overlap, AO×AO.
    RawOverlap,
    /// `∂S̃_Γ/∂R` — the diatomic-frame-scaled overlap, AO×AO.
    ScaledOverlap,
    /// `∂H0_Γ/∂R` — the folded EHT Hamiltonian with the full product rule,
    /// AO×AO.
    H0,
    /// `∂A/∂R` — the H0 anisotropy operator, AO×AO.
    H0Anisotropy,
    /// `∂B/∂R` — the ACP projector–AO overlap, `projector rows × AO`.
    AcpProjector,
    /// `∂γ₂/∂R` — the second-order charge kernel, SHELL×SHELL.
    ChargeGamma2,
    /// `∂τ₃/∂R` — the third-order two-body kernel, SHELL×SHELL.
    ChargeTau3,
    /// `∂γ_MFX/∂R` — the exchange kernel in SHELL space (the materialized
    /// family is this AO-expanded; the contracted route never expands).
    MfxGamma,
    /// `∂κ_BOCORR/∂R` — the bond-order-correction kernel in ATOM space (same
    /// remark).
    MfxBocorr,
}

impl DerivativeFamily {
    /// Every family, in the order the streamed driver reports them.
    pub(crate) const ALL: [DerivativeFamily; 9] = [
        DerivativeFamily::RawOverlap,
        DerivativeFamily::ScaledOverlap,
        DerivativeFamily::H0,
        DerivativeFamily::H0Anisotropy,
        DerivativeFamily::AcpProjector,
        DerivativeFamily::ChargeGamma2,
        DerivativeFamily::ChargeTau3,
        DerivativeFamily::MfxGamma,
        DerivativeFamily::MfxBocorr,
    ];
}

/// The per-atom chain-table row a rank-one derivative block is scaled by (see
/// [`DerivativeSink::add_chain_block`]). Ordered, so a contracting sink folds
/// its accumulated traces in a fixed order and stays deterministic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum ChainKey {
    /// `dq_A/dR_c`: the EEQ charge response of atom `A`'s q-vSZP basis.
    Charge(usize),
    /// `dCN_A/dR_c`: the q-vSZP basis coordination number of atom `A`.
    Coordination(usize),
    /// `∂F_{A,a}/∂R_c`: component `a` of atom `A`'s field (H0 anisotropy).
    Field(usize, usize),
}

/// Destination of derivative blocks and elements. `component` is the
/// Cartesian index `3·atom + axis`; positions are in the family's own index
/// space (see [`DerivativeFamily`]).
pub(crate) trait DerivativeSink {
    /// Announce a family's shape before its first block. A materializing
    /// sink allocates here; a contracting one checks that the registered
    /// adjoint has this shape, which is the ONE place a wrong-space adjoint
    /// (AO where shell was meant) is caught.
    fn reserve(
        &mut self,
        family: DerivativeFamily,
        nrows: usize,
        ncols: usize,
        components: usize,
    ) -> Result<()>;

    /// Add a dense block at `(row0, col0)`; `mirror` also adds its transpose
    /// at `(col0, row0)` — the two-sided scatter of an off-diagonal block of a
    /// symmetric matrix.
    fn add_block(
        &mut self,
        family: DerivativeFamily,
        component: usize,
        row0: usize,
        col0: usize,
        block: &Matrix,
        mirror: bool,
    );

    /// `M_c[row, col] += value`.
    fn add_element(
        &mut self,
        family: DerivativeFamily,
        component: usize,
        row: usize,
        col: usize,
        value: f64,
    );

    /// `M_c[row, col] = value` — used where a builder ASSIGNS a diagonal
    /// entry that nothing else touches. Contracting sinks treat it as an
    /// add (the entry was zero), materializing ones as the assignment it is,
    /// so a `−0.0` keeps its sign in the materialized table.
    fn set_element(
        &mut self,
        family: DerivativeFamily,
        component: usize,
        row: usize,
        col: usize,
        value: f64,
    );

    /// `M_c[block at (row0, col0)] += chain[c/3][c%3] · block` for EVERY
    /// component `c`: a contribution of RANK ONE in the component index. The
    /// `chain` row (`nat` entries, `[moved atom][axis]`) is the table row the
    /// scalar is read from and `key` names it; one key must carry one row
    /// until [`Self::resolve_chains`]. `mirror` as in [`Self::add_block`].
    #[allow(clippy::too_many_arguments)]
    fn add_chain_block(
        &mut self,
        family: DerivativeFamily,
        row0: usize,
        col0: usize,
        block: &Matrix,
        mirror: bool,
        key: ChainKey,
        chain: &[[f64; 3]],
    );

    /// Fold every chain trace accumulated since the last call into the
    /// component outputs. A builder that emitted chain blocks calls it before
    /// it returns, so no key outlives the tables its rows came from.
    fn resolve_chains(&mut self) {}

    /// Whether blocks are CONTRACTED on arrival, so a builder may emit the
    /// rank-one structure of a derivative through [`Self::add_chain_block`]
    /// instead of forming one block per component. A materializing sink
    /// answers `false` and the builders keep their per-component path for it
    /// — which is what keeps the materialized families bit-identical.
    fn contracts(&self) -> bool {
        false
    }

    /// Of how many equal cells the system is made, for a sink that takes the
    /// derivative of one of them: a builder leaves out the pairs with no
    /// member among the first `1/cells` of the atoms. What it returns beside
    /// the derivatives is then incomplete.
    fn cells(&self) -> usize {
        1
    }
}

/// `Σ_ij adjoint[row0+i, col0+j]·block_ij` (plus the transposed half when
/// `mirror`), in the element order both contracting entry points share.
fn trace_block(adjoint: &Matrix, row0: usize, col0: usize, block: &Matrix, mirror: bool) -> f64 {
    let mut acc = 0.0;
    for i in 0..block.nrows() {
        for j in 0..block.ncols() {
            let value = block[(i, j)];
            acc += adjoint[(row0 + i, col0 + j)] * value;
            if mirror {
                acc += adjoint[(col0 + j, row0 + i)] * value;
            }
        }
    }
    acc
}

/// Materializes each family as `3N` dense matrices — the pre-response caching and streaming(iv) layout,
/// produced by the identical `+=` sequence.
#[derive(Debug, Default)]
pub(crate) struct MaterializeSink {
    families: HashMap<DerivativeFamily, Vec<Matrix>>,
}

impl MaterializeSink {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Move a family's matrices out (empty if never reserved).
    pub(crate) fn take(&mut self, family: DerivativeFamily) -> Vec<Matrix> {
        self.families.remove(&family).unwrap_or_default()
    }
}

impl DerivativeSink for MaterializeSink {
    /// Allocate the family's `components` matrices.
    ///
    /// # This RESIDENT, not reserved
    ///
    /// `vec![elem; n]` clones the element `n − 1` times, and every clone
    /// allocates and memcpys, so this call touches every page of
    /// `components × nrows × ncols × 8` bytes immediately. It is NOT the lazy
    /// virtual reservation the name suggests: a caller that reserves a family
    /// and then never writes to it has still paid for it in full.
    ///
    /// That is why `aux_build::build_acp_projector_overlap_into` reserves only
    /// on the branch that actually expands, and why moving that call back out
    /// of its `if` silently reinstates the cost the rank-2 route exists to
    /// remove (design §12 (the scaling survey)).
    fn reserve(
        &mut self,
        family: DerivativeFamily,
        nrows: usize,
        ncols: usize,
        components: usize,
    ) -> Result<()> {
        self.families
            .insert(family, vec![Matrix::zeros(nrows, ncols); components]);
        Ok(())
    }

    fn add_block(
        &mut self,
        family: DerivativeFamily,
        component: usize,
        row0: usize,
        col0: usize,
        block: &Matrix,
        mirror: bool,
    ) {
        let Some(matrices) = self.families.get_mut(&family) else {
            return;
        };
        let matrix = &mut matrices[component];
        // The loop nest and the two `+=` per element mirror
        // `integrals::basis::add_symmetric_block` exactly, which is what makes
        // this destination bit-identical to the former in-builder scatter.
        if !mirror {
            for i in 0..block.nrows() {
                for j in 0..block.ncols() {
                    matrix[(row0 + i, col0 + j)] += block[(i, j)];
                }
            }
            return;
        }
        for i in 0..block.nrows() {
            for j in 0..block.ncols() {
                let row = row0 + i;
                let col = col0 + j;
                matrix[(row, col)] += block[(i, j)];
                matrix[(col, row)] += block[(i, j)];
            }
        }
    }

    fn add_element(
        &mut self,
        family: DerivativeFamily,
        component: usize,
        row: usize,
        col: usize,
        value: f64,
    ) {
        if let Some(matrices) = self.families.get_mut(&family) {
            matrices[component][(row, col)] += value;
        }
    }

    fn set_element(
        &mut self,
        family: DerivativeFamily,
        component: usize,
        row: usize,
        col: usize,
        value: f64,
    ) {
        if let Some(matrices) = self.families.get_mut(&family) {
            matrices[component][(row, col)] = value;
        }
    }

    /// Expanded component by component (a zero scalar adds nothing). No
    /// production builder reaches this — they branch on `contracts()` — but it
    /// is the definition the contracting sink is gated against.
    fn add_chain_block(
        &mut self,
        family: DerivativeFamily,
        row0: usize,
        col0: usize,
        block: &Matrix,
        mirror: bool,
        _key: ChainKey,
        chain: &[[f64; 3]],
    ) {
        let Some(matrices) = self.families.get_mut(&family) else {
            return;
        };
        for (moved, scalars) in chain.iter().enumerate() {
            for (axis, &scalar) in scalars.iter().enumerate() {
                if scalar == 0.0 {
                    continue;
                }
                let matrix = &mut matrices[3 * moved + axis];
                for i in 0..block.nrows() {
                    for j in 0..block.ncols() {
                        let value = scalar * block[(i, j)];
                        matrix[(row0 + i, col0 + j)] += value;
                        if mirror {
                            matrix[(col0 + j, row0 + i)] += value;
                        }
                    }
                }
            }
        }
    }
}

/// Contracts every incoming block or element against the adjoints registered
/// for its family and keeps only the `3N` scalars per slot.
#[derive(Debug, Default)]
pub(crate) struct ContractSink {
    slots: Vec<ContractSlot>,
    record_chain_traces: bool,
    /// `n > 1`: the adjoints and matrices repeat over `n` cells
    /// ([`ContractSink::over_cells`]).
    cells: Option<usize>,
}

#[derive(Debug)]
struct ContractSlot {
    family: DerivativeFamily,
    adjoint: Matrix,
    output: Vec<f64>,
    /// Chain traces since the last `resolve_chains`: per key, the summed
    /// trace and a copy of the key's table row.
    chains: BTreeMap<ChainKey, (f64, Vec<[f64; 3]>)>,
    /// Every trace ever resolved, per key: `Σ_ij adjoint_ij · B_key[ij]`, the
    /// derivative of the contracted quantity with respect to the key's
    /// per-atom driver (for `ChainKey::Charge(A)`, `∂/∂q_A` of the q-vSZP
    /// basis charge). Read by [`ContractSink::chain_traces`].
    recorded: Option<BTreeMap<ChainKey, f64>>,
}

impl ContractSlot {
    fn resolve_chains(&mut self) {
        for (key, (weight, chain)) in std::mem::take(&mut self.chains) {
            if let Some(recorded) = &mut self.recorded {
                *recorded.entry(key).or_insert(0.0) += weight;
            }
            debug_assert_eq!(3 * chain.len(), self.output.len());
            for (moved, scalars) in chain.iter().enumerate() {
                for (axis, &scalar) in scalars.iter().enumerate() {
                    self.output[3 * moved + axis] += weight * scalar;
                }
            }
        }
    }
}

impl ContractSink {
    pub(crate) fn with_chain_traces() -> Self {
        Self {
            record_chain_traces: true,
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// A sink for a system of `cells` translated copies of the first cell,
    /// with all indices ordered by cell and adjoints of the same symmetry.
    ///
    /// Every pair `(i, j)` has `cells` translated copies. Those with a member
    /// in the first cell are kept: two of them, weighted ½, for members in
    /// different cells, and one for members in the same cell. What the kept
    /// pairs give to any copy of an atom belongs to the atom itself.
    pub(crate) fn over_cells(cells: usize) -> Self {
        Self {
            cells: Some(cells),
            ..Self::default()
        }
    }

    /// The weight of every element that [`Self::over_cells`] describes. A row
    /// of the projector overlaps is no atom pair of a symmetric matrix: the
    /// projectors of the first cell stand for all.
    fn keep_first_cell(&self, family: DerivativeFamily, adjoint: &mut Matrix) {
        let cells = self.cells();
        if cells == 1 {
            return;
        }
        let (rows, columns) = (adjoint.nrows(), adjoint.ncols());
        for row in 0..rows {
            let first_row = row < rows / cells;
            for column in 0..columns {
                let first_column = column < columns / cells;
                adjoint[(row, column)] *= match (family, first_row, first_column) {
                    (DerivativeFamily::AcpProjector, true, _) | (_, true, true) => 1.0,
                    (DerivativeFamily::AcpProjector, false, _) | (_, false, false) => 0.0,
                    _ => 0.5,
                };
            }
        }
    }

    /// Register `adjoint` for `family`: the sink will accumulate
    /// `Σ_ij adjoint_ij · ∂M_c[ij]` over every block and element it receives,
    /// into a `components`-long vector returned by [`Self::finish`] in
    /// registration order. The adjoint is in the family's own index space
    /// and need not be symmetric: a mirrored block contracts against
    /// `adjoint_ji` for its transposed half, which is exactly the full-matrix
    /// trace the materialized consumer computes.
    pub(crate) fn register(
        &mut self,
        family: DerivativeFamily,
        mut adjoint: Matrix,
        components: usize,
    ) {
        self.keep_first_cell(family, &mut adjoint);
        self.slots.push(ContractSlot {
            family,
            adjoint,
            output: vec![0.0; components],
            chains: BTreeMap::new(),
            recorded: self.record_chain_traces.then(BTreeMap::new),
        });
    }

    /// The chain traces resolved so far, summed over every registered slot:
    /// per key, `Σ_slots Σ_ij adjoint_ij · B_key[ij]`. With the adjoints of a
    /// gradient registered, `ChainKey::Charge(A)`'s entry is the derivative
    /// of the energy with respect to atom `A`'s q-vSZP basis charge through
    /// every matrix family that carries it — the parameter chain an NN-xTB
    /// `eeqbc_chi` slope contracts with `∂q/∂χ`.
    pub(crate) fn chain_traces(&self) -> BTreeMap<ChainKey, f64> {
        let mut out = BTreeMap::new();
        for slot in &self.slots {
            for (key, value) in slot.recorded.iter().flatten() {
                *out.entry(*key).or_insert(0.0) += value;
            }
            for (key, (value, _)) in &slot.chains {
                *out.entry(*key).or_insert(0.0) += value;
            }
        }
        out
    }

    /// The per-slot contractions, in registration order (any chain trace a
    /// builder left unresolved is folded first).
    pub(crate) fn finish(self) -> Vec<Vec<f64>> {
        self.finish_with_adjoints(None)
    }

    pub(crate) fn finish_with_adjoints(
        self,
        mut capture: Option<&mut Vec<(DerivativeFamily, Matrix)>>,
    ) -> Vec<Vec<f64>> {
        let cells = self.cells();
        self.slots
            .into_iter()
            .map(|mut slot| {
                slot.resolve_chains();
                if let Some(families) = &mut capture {
                    families.push((slot.family, slot.adjoint));
                }
                if cells > 1 {
                    let first = slot.output.len() / cells;
                    for component in first..slot.output.len() {
                        slot.output[component % first] += slot.output[component];
                    }
                    for component in first..slot.output.len() {
                        slot.output[component] = slot.output[component % first];
                    }
                }
                slot.output
            })
            .collect()
    }
}

impl DerivativeSink for ContractSink {
    fn reserve(
        &mut self,
        family: DerivativeFamily,
        nrows: usize,
        ncols: usize,
        components: usize,
    ) -> Result<()> {
        for slot in self.slots.iter().filter(|slot| slot.family == family) {
            if slot.adjoint.nrows() != nrows
                || slot.adjoint.ncols() != ncols
                || slot.output.len() != components
            {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("contracting sink, family {family:?}"),
                    expected: format!("a {nrows}x{ncols} adjoint with {components} components"),
                    actual: format!(
                        "a {}x{} adjoint with {} components",
                        slot.adjoint.nrows(),
                        slot.adjoint.ncols(),
                        slot.output.len()
                    ),
                });
            }
        }
        Ok(())
    }

    fn add_block(
        &mut self,
        family: DerivativeFamily,
        component: usize,
        row0: usize,
        col0: usize,
        block: &Matrix,
        mirror: bool,
    ) {
        for slot in self.slots.iter_mut().filter(|slot| slot.family == family) {
            slot.output[component] += trace_block(&slot.adjoint, row0, col0, block, mirror);
        }
    }

    fn add_element(
        &mut self,
        family: DerivativeFamily,
        component: usize,
        row: usize,
        col: usize,
        value: f64,
    ) {
        for slot in self.slots.iter_mut().filter(|slot| slot.family == family) {
            slot.output[component] += slot.adjoint[(row, col)] * value;
        }
    }

    fn set_element(
        &mut self,
        family: DerivativeFamily,
        component: usize,
        row: usize,
        col: usize,
        value: f64,
    ) {
        self.add_element(family, component, row, col, value);
    }

    /// The block is traced ONCE per slot and the trace accumulated under
    /// `key`; the `3N` scalars multiply it in `resolve_chains`.
    fn add_chain_block(
        &mut self,
        family: DerivativeFamily,
        row0: usize,
        col0: usize,
        block: &Matrix,
        mirror: bool,
        key: ChainKey,
        chain: &[[f64; 3]],
    ) {
        for slot in self.slots.iter_mut().filter(|slot| slot.family == family) {
            let trace = trace_block(&slot.adjoint, row0, col0, block, mirror);
            slot.chains
                .entry(key)
                .or_insert_with(|| (0.0, chain.to_vec()))
                .0 += trace;
        }
    }

    fn resolve_chains(&mut self) {
        for slot in &mut self.slots {
            slot.resolve_chains();
        }
    }

    fn contracts(&self) -> bool {
        true
    }

    fn cells(&self) -> usize {
        self.cells.unwrap_or(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(rows: usize, cols: usize, seed: f64) -> Matrix {
        let mut m = Matrix::zeros(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                m[(i, j)] = seed + (i as f64) * 0.5 - (j as f64) * 0.25;
            }
        }
        m
    }

    /// The contracted sink equals the materialized sink followed by the
    /// full-matrix trace, block by block and for a NON-symmetric adjoint —
    /// which pins the mirror handling (a symmetric adjoint would hide a
    /// transposed read).
    #[test]
    fn contracting_equals_materializing_then_tracing() {
        let nao = 5;
        let components = 6;
        let mut adjoint = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                adjoint[(i, j)] = 1.0 + (i as f64) * 3.0 + (j as f64) * 0.7;
            }
        }
        let mut materialize = MaterializeSink::new();
        materialize
            .reserve(DerivativeFamily::RawOverlap, nao, nao, components)
            .unwrap();
        let mut contract = ContractSink::new();
        contract.register(DerivativeFamily::RawOverlap, adjoint.clone(), components);
        contract
            .reserve(DerivativeFamily::RawOverlap, nao, nao, components)
            .unwrap();

        let emits: Vec<(usize, usize, usize, Matrix, bool)> = vec![
            (0, 0, 2, block(2, 3, 0.3), true),
            (0, 2, 2, block(3, 3, -0.1), false),
            (4, 0, 0, block(2, 2, 1.2), false),
            (4, 2, 0, block(3, 2, 0.9), true),
            (5, 0, 2, block(2, 3, 0.05), true),
        ];
        for (component, row0, col0, b, mirror) in &emits {
            materialize.add_block(
                DerivativeFamily::RawOverlap,
                *component,
                *row0,
                *col0,
                b,
                *mirror,
            );
            contract.add_block(
                DerivativeFamily::RawOverlap,
                *component,
                *row0,
                *col0,
                b,
                *mirror,
            );
        }
        // Elements too, on a component the blocks touched and one they did not.
        for (component, row, col, value) in [(0usize, 4usize, 1usize, 0.7), (3, 1, 4, -2.0)] {
            materialize.add_element(DerivativeFamily::RawOverlap, component, row, col, value);
            contract.add_element(DerivativeFamily::RawOverlap, component, row, col, value);
        }
        let tables = materialize.take(DerivativeFamily::RawOverlap);
        let streamed = contract.finish();
        assert_eq!(streamed.len(), 1);
        for component in 0..components {
            let reference = adjoint.trace_product(&tables[component]).unwrap();
            let got = streamed[0][component];
            let scale = reference.abs().max(1.0);
            assert!(
                (reference - got).abs() <= 1.0e-13 * scale,
                "component {component}: materialized+trace {reference:e} vs contracted {got:e}"
            );
        }
        // Non-vacuity: the components that received anything are not zero.
        assert!(streamed[0][0].abs() > 1e-3);
        assert!(streamed[0][3].abs() > 1e-3);
        assert!(streamed[0][4].abs() > 1e-3);
        assert_eq!(streamed[0][1], 0.0);
    }

    /// A chain block is the per-component expansion it stands for: the
    /// contracting sink's once-traced, key-accumulated route equals the
    /// materialized expansion followed by the full-matrix trace, for two keys
    /// sharing blocks, a mirrored and an unmirrored block, and a
    /// non-symmetric adjoint.
    #[test]
    fn chain_blocks_contract_to_their_expansion() {
        let nao = 5;
        let nat = 3;
        let components = 3 * nat;
        let mut adjoint = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                adjoint[(i, j)] = 0.4 + (i as f64) * 1.3 - (j as f64) * 0.6;
            }
        }
        let chain_a: Vec<[f64; 3]> = (0..nat)
            .map(|m| [0.1 * m as f64 - 0.2, 0.0, 0.7 + m as f64])
            .collect();
        let chain_b: Vec<[f64; 3]> = (0..nat)
            .map(|m| [1.5 - m as f64, -0.3 * m as f64, 0.25])
            .collect();
        let mut materialize = MaterializeSink::new();
        materialize
            .reserve(DerivativeFamily::ScaledOverlap, nao, nao, components)
            .unwrap();
        let mut contract = ContractSink::new();
        contract.register(DerivativeFamily::ScaledOverlap, adjoint.clone(), components);
        contract
            .reserve(DerivativeFamily::ScaledOverlap, nao, nao, components)
            .unwrap();
        assert!(contract.contracts() && !materialize.contracts());
        let emits: Vec<(usize, usize, Matrix, bool, ChainKey, &[[f64; 3]])> = vec![
            (0, 2, block(2, 3, 0.3), true, ChainKey::Charge(1), &chain_a),
            (
                2,
                2,
                block(3, 3, -0.4),
                false,
                ChainKey::Charge(1),
                &chain_a,
            ),
            (
                0,
                0,
                block(2, 2, 0.8),
                false,
                ChainKey::Coordination(2),
                &chain_b,
            ),
            (
                3,
                0,
                block(2, 3, 1.1),
                true,
                ChainKey::Coordination(2),
                &chain_b,
            ),
        ];
        for (row0, col0, b, mirror, key, chain) in &emits {
            for sink in [
                &mut materialize as &mut dyn DerivativeSink,
                &mut contract as &mut dyn DerivativeSink,
            ] {
                sink.add_chain_block(
                    DerivativeFamily::ScaledOverlap,
                    *row0,
                    *col0,
                    b,
                    *mirror,
                    *key,
                    chain,
                );
            }
        }
        // A plain block on top, to pin that the two kinds add.
        materialize.add_block(
            DerivativeFamily::ScaledOverlap,
            4,
            1,
            1,
            &block(2, 2, 0.2),
            true,
        );
        contract.add_block(
            DerivativeFamily::ScaledOverlap,
            4,
            1,
            1,
            &block(2, 2, 0.2),
            true,
        );
        contract.resolve_chains();
        let tables = materialize.take(DerivativeFamily::ScaledOverlap);
        let streamed = contract.finish();
        for component in 0..components {
            let reference = adjoint.trace_product(&tables[component]).unwrap();
            let got = streamed[0][component];
            assert!(
                (reference - got).abs() <= 1.0e-13 * reference.abs().max(1.0),
                "component {component}: expanded+trace {reference:e} vs chain {got:e}"
            );
        }
        // Non-vacuity: a component whose scalars are zero in both rows (m = 0,
        // axis 1 of chain_a, and chain_b's axis 1 at m = 0) got nothing but the
        // plain block (component 4 = atom 1, axis 1).
        assert_eq!(streamed[0][1], 0.0);
        assert!(streamed[0][2].abs() > 1e-3);
    }

    /// The materialized sink reproduces `add_symmetric_block`'s convention:
    /// a diagonal block (same offset) is added once, an off-diagonal one on
    /// both sides; `set_element` assigns.
    #[test]
    fn optional_capture_keeps_resolved_and_pending_chain_contributions() {
        let family = DerivativeFamily::RawOverlap;
        let key = ChainKey::Charge(0);
        let chain = [[1.0, 0.5, -0.25]];
        let adjoint = Matrix::from_vec(2, 2, vec![1.0, 2.0, -3.0, 4.0]).unwrap();
        let block = Matrix::from_vec(1, 1, vec![0.5]).unwrap();
        let mut force = ContractSink::new();
        let mut training = ContractSink::with_chain_traces();
        for sink in [&mut force, &mut training] {
            sink.register(family, adjoint.clone(), 3);
            sink.add_chain_block(family, 1, 1, &block, false, key, &chain);
            sink.resolve_chains();
            sink.add_chain_block(family, 0, 1, &block, true, key, &chain);
        }
        // The resolved diagonal contributes 2 and the pending mirrored pair -0.5.
        assert_eq!(training.chain_traces()[&key], 1.5);
        let mut captured = Vec::new();
        let outputs = training.finish_with_adjoints(Some(&mut captured));
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].0, family);
        assert_eq!(captured[0].1.data(), adjoint.data());
        assert_eq!(outputs, vec![vec![1.5, 0.75, -0.375]]);
        assert_eq!(force.finish(), outputs);
    }

    #[test]
    fn materialize_mirrors_only_off_diagonal_blocks() {
        let mut sink = MaterializeSink::new();
        sink.reserve(DerivativeFamily::H0, 4, 4, 3).unwrap();
        sink.add_block(DerivativeFamily::H0, 1, 0, 0, &block(2, 2, 1.0), false);
        sink.add_block(DerivativeFamily::H0, 1, 0, 2, &block(2, 2, 2.0), true);
        sink.set_element(DerivativeFamily::H0, 2, 3, 3, -0.0);
        let tables = sink.take(DerivativeFamily::H0);
        assert_eq!(tables.len(), 3);
        let m = &tables[1];
        assert_eq!(m[(0, 0)], 1.0);
        assert_eq!(m[(0, 2)], 2.0);
        assert_eq!(m[(2, 0)], 2.0);
        assert_eq!(m[(3, 1)], m[(1, 3)]);
        assert_eq!(tables[0].max_abs(), 0.0);
        assert!(tables[2][(3, 3)].is_sign_negative());
        // An unreserved family drops its blocks instead of panicking.
        sink.add_block(
            DerivativeFamily::RawOverlap,
            0,
            0,
            0,
            &block(1, 1, 1.0),
            false,
        );
        assert!(sink.take(DerivativeFamily::RawOverlap).is_empty());
    }

    /// A contracting sink refuses an adjoint in the wrong index space at
    /// `reserve` time — the one place an AO-sized adjoint handed to a
    /// shell-space family is visible before it silently mis-indexes.
    #[test]
    fn contracting_refuses_a_wrong_space_adjoint() {
        let mut contract = ContractSink::new();
        contract.register(DerivativeFamily::ChargeGamma2, Matrix::zeros(7, 7), 6);
        assert!(
            contract
                .reserve(DerivativeFamily::ChargeGamma2, 4, 4, 6)
                .is_err()
        );
        assert!(
            contract
                .reserve(DerivativeFamily::ChargeGamma2, 7, 7, 6)
                .is_ok()
        );
        // A family without a slot reserves without complaint.
        assert!(
            contract
                .reserve(DerivativeFamily::MfxBocorr, 3, 3, 6)
                .is_ok()
        );
    }

    /// A symmetric matrix over two, three and four cells of two atoms whose
    /// elements depend on the relative cell: keeping the pairs of the first
    /// cell gives the whole contraction, for pairs in one cell, in cells `±T`
    /// and in a cell that is its own opposite.
    #[test]
    fn the_first_cell_stands_for_all() {
        for cells in [2usize, 3, 4] {
            let atoms = 2 * cells;
            let number = |a: usize, b: usize, relative: usize| {
                ((3 * a + 5 * b + 7 * relative) % 11) as f64 - 4.3
            };
            let periodic = |i: usize, j: usize| {
                let forward = number(i % 2, j % 2, (j / 2 + cells - i / 2) % cells);
                let backward = number(j % 2, i % 2, (i / 2 + cells - j / 2) % cells);
                forward + backward
            };
            let mut adjoint = Matrix::zeros(atoms, atoms);
            let mut projector = Matrix::zeros(atoms, atoms);
            for i in 0..atoms {
                for j in 0..atoms {
                    adjoint[(i, j)] = periodic(i, j);
                    projector[(i, j)] = number(i % 2, j % 2, (j / 2 + cells - i / 2) % cells);
                }
            }
            let run = |mut sink: ContractSink| {
                sink.register(DerivativeFamily::RawOverlap, adjoint.clone(), 3 * atoms);
                sink.register(DerivativeFamily::AcpProjector, projector.clone(), 3 * atoms);
                let first = atoms / sink.cells();
                for i in 0..first {
                    for j in 0..atoms {
                        let slope = 0.3 * number(i % 2, j % 2, (j / 2 + cells - i / 2) % cells);
                        for (atom, slope) in [(i, slope), (j, -slope)] {
                            sink.add_element(DerivativeFamily::AcpProjector, 3 * atom, i, j, slope);
                        }
                        if j < i {
                            continue;
                        }
                        // Antisymmetric in the pair, as a distance slope is.
                        let slope = periodic(i, j) * 0.1 * (j as f64 % 2.0 - i as f64 % 2.0);
                        for (atom, slope) in [(i, slope), (j, -slope)] {
                            for (row, col) in [(i, j), (j, i)] {
                                sink.add_element(DerivativeFamily::RawOverlap, 3 * atom + 1, row, col, slope);
                            }
                        }
                        // A chain through each member.
                        for atom in [i, j] {
                            sink.add_element(DerivativeFamily::RawOverlap, 3 * atom + 2, i, j, periodic(i, j));
                        }
                    }
                }
                sink.finish()
            };
            let (whole, folded) = (run(ContractSink::new()), run(ContractSink::over_cells(cells)));
            for (whole, folded) in whole.iter().zip(&folded) {
                assert!(whole.iter().any(|v| v.abs() > 1.0));
                for (a, b) in whole.iter().zip(folded) {
                    assert!((a - b).abs() < 1.0e-12, "{cells} cells: {a} against {b}");
                }
            }
        }
    }
}
