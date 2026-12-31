// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Per-atom parameter shifts, and how they reach the calculation.
//!
//! [`NnParameterShifts`] is what a network produces and what the calculation
//! consumes: for each registered class, one raw network output per atom (or per
//! atom-shell). Raw, not applied — the bounded parameterization runs at the
//! point of use so the training adjoint has a single well-defined `dp/dx`.
//!
//! # Why the shift is per-ATOM and the table is per-ELEMENT
//!
//! g-xTB's parameters are per-element: `pa_hubbard_parameter[Z]` is one number
//! for all carbons. NN-xTB's entire premise is that the right number depends on
//! the environment — a carbonyl carbon and a methyl carbon should not share a
//! hardness. So the shift is indexed by ATOM, and resolving it needs an atom
//! index at the point of use.
//!
//! Consumer sites in this codebase carry `atom_index` alongside `atomic_number`
//! (the shell descriptors have both), so the resolution is local. What it is
//! NOT is a modified [`crate::parameters::ParameterStore`]: a store has one slot
//! per element and physically cannot hold two different carbons. Any design that
//! "injects into the store" collapses the per-atom shifts back to per-element
//! and throws away the model.
//!
//! # Absent means bit-identical
//!
//! [`ShiftView::none`] resolves every lookup to the baseline value with no
//! arithmetic performed on it — not `baseline + 0.0`, which is a different f64
//! operation and would move a signed zero. A calculation without a model must be
//! byte-for-byte what it was before this module existed, and the bit-parity
//! fixtures check exactly that.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::error::{GxtbError, Result};

use super::bound::{apply, apply_derivative};
use super::density::DensityFunctional;
use super::registry::{Layout, NnParameterClass, class, implemented_classes};

/// Raw network outputs for every class, for one molecule.
#[derive(Clone, Debug, Default)]
pub struct NnParameterShifts {
    /// `class id → raw outputs`, laid out per the class's [`Layout`].
    values: BTreeMap<String, Vec<f64>>,
    atom_count: usize,
    shells_per_atom: usize,
    /// The correction that reads the charges and spins of the SCF, for models
    /// with a density head.
    density: Option<Arc<DensityFunctional>>,
    /// How the values move with the structure; `None` for shifts that stay
    /// what they are ([`Self::following`]).
    path: Option<Arc<super::path::NnPath>>,
}

/// Equality of the values: the parameter point, not how it moves.
impl PartialEq for NnParameterShifts {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
            && self.atom_count == other.atom_count
            && self.shells_per_atom == other.shells_per_atom
            && self.density == other.density
    }
}

impl NnParameterShifts {
    /// The density head at this geometry, or `None` for a model without one.
    pub fn density(&self) -> Option<&Arc<DensityFunctional>> {
        self.density.as_ref()
    }

    /// Install (or remove) the density head's functional.
    ///
    /// # Errors
    /// A functional of another number of atoms.
    pub fn set_density(&mut self, density: Option<Arc<DensityFunctional>>) -> Result<()> {
        if let Some(density) = &density
            && density.len() != self.atom_count
        {
            return Err(GxtbError::DimensionMismatch {
                context: "the density head".into(),
                expected: format!("{} atoms", self.atom_count),
                actual: format!("{} atoms", density.len()),
            });
        }
        self.density = density;
        Ok(())
    }

    /// An all-zero shift set, sized for `atom_count` atoms.
    ///
    /// Zero raw outputs give zero shifts exactly (`tanh(0) = 0`), so this is the
    /// identity: a freshly constructed set reproduces baseline g-xTB.
    pub fn zeros(atom_count: usize, shells_per_atom: usize) -> Self {
        let mut values = BTreeMap::new();
        for entry in implemented_classes() {
            values.insert(
                entry.id.to_string(),
                vec![0.0; entry.layout.width(atom_count, shells_per_atom)],
            );
        }
        Self {
            values,
            atom_count,
            shells_per_atom,
            density: None,
            path: None,
        }
    }

    /// The shifts `model` predicts for `molecule`, tied to it: with these on
    /// the SCF options, the energy is the NN-xTB energy as a function of the
    /// structure, and its derivatives carry the network's own
    /// ([`super::path`]). Shifts without that tie are constants.
    ///
    /// # Errors
    /// Whatever the network refuses.
    pub fn following(
        model: Arc<super::NnModel>,
        molecule: &crate::molecule::Molecule,
    ) -> Result<Self> {
        let mut shifts = model.predict(molecule)?;
        shifts.path = Some(Arc::new(super::path::NnPath::new(model, molecule)?));
        Ok(shifts)
    }

    /// How the shifts move with the structure, when they do.
    pub fn path(&self) -> Option<&Arc<super::path::NnPath>> {
        self.path.as_ref()
    }

    /// The same values as constants.
    pub fn held_fixed(&self) -> Self {
        Self {
            path: None,
            ..self.clone()
        }
    }

    /// Number of atoms this shift set is sized for.
    pub fn atom_count(&self) -> usize {
        self.atom_count
    }

    /// Shells per atom in the `AtomShell` layout.
    pub fn shells_per_atom(&self) -> usize {
        self.shells_per_atom
    }

    /// Install a class's raw outputs, checking the length against its layout.
    pub fn set(&mut self, id: &str, values: Vec<f64>) -> Result<()> {
        let entry = class(id)?;
        if !entry.implemented {
            return Err(GxtbError::InvalidInput(format!(
                "NN parameter class '{id}' is mechanism {:?}, which v0.4.0 does not implement: \
                 its training gradient needs parameter-differentiated integral buffers that do \
                 not exist yet. Applying it as if it were Fock-level would train on an \
                 incomplete gradient",
                entry.mechanism
            )));
        }
        let expected = entry.layout.width(self.atom_count, self.shells_per_atom);
        if values.len() != expected {
            return Err(GxtbError::DimensionMismatch {
                context: format!("NN shifts for class '{id}'"),
                expected: format!("{expected} values ({:?} layout)", entry.layout),
                actual: format!("{} values", values.len()),
            });
        }
        self.values.insert(id.to_string(), values);
        Ok(())
    }

    /// Raw outputs for a class, or `None` if it carries none.
    pub fn raw(&self, id: &str) -> Option<&[f64]> {
        self.values.get(id).map(|v| v.as_slice())
    }

    /// Mutable raw outputs, for the training loop's optimizer step.
    pub fn raw_mut(&mut self, id: &str) -> Option<&mut [f64]> {
        self.values.get_mut(id).map(|v| v.as_mut_slice())
    }

    /// Class ids present, in registry order.
    pub fn class_ids(&self) -> impl Iterator<Item = &str> {
        self.values.keys().map(|s| s.as_str())
    }

    /// Total number of raw outputs across all classes — the network head width.
    pub fn len(&self) -> usize {
        self.values.values().map(|v| v.len()).sum()
    }

    /// Whether no class carries any raw outputs.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Zero every value for the given atoms.
    ///
    /// Used for elements the checkpoint was never trained on: the model falls
    /// back to baseline g-xTB there rather than extrapolating a descriptor it
    /// has no basis for. Zeroing is exact, so those atoms get the shipped
    /// parameters bit for bit. A GLOBAL class is not indexed by atom and is
    /// left alone here; the network decides it as a whole
    /// ([`super::model::NnModel::forward`] leaves it at zero when any atom is
    /// uncovered).
    pub fn zero_atoms(&mut self, atoms: &[usize]) {
        for (id, values) in self.values.iter_mut() {
            let Ok(entry) = class(id) else { continue };
            for &atom in atoms {
                match entry.layout {
                    Layout::Atom => {
                        if let Some(slot) = values.get_mut(atom) {
                            *slot = 0.0;
                        }
                    }
                    Layout::AtomShell => {
                        let start = atom * self.shells_per_atom;
                        for offset in 0..self.shells_per_atom {
                            if let Some(slot) = values.get_mut(start + offset) {
                                *slot = 0.0;
                            }
                        }
                    }
                    Layout::Global(_) => {}
                }
            }
        }
    }

    /// Largest absolute raw output, for diagnostics: a well-initialized model
    /// starts near zero and a saturated one sits far out on the `tanh` plateau
    /// where gradients vanish.
    pub fn max_abs(&self) -> f64 {
        self.values
            .values()
            .flat_map(|v| v.iter())
            .fold(0.0f64, |acc, value| acc.max(value.abs()))
    }
}

/// A borrowed view used at parameter-lookup sites.
///
/// `None` is the gas-phase-equivalent case: it resolves to the baseline with no
/// arithmetic at all.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShiftView<'a> {
    shifts: Option<&'a NnParameterShifts>,
}

impl<'a> ShiftView<'a> {
    /// The no-model view. Every lookup returns its baseline unchanged.
    pub const fn none() -> Self {
        Self { shifts: None }
    }

    /// A view over an installed shift table.
    pub fn new(shifts: &'a NnParameterShifts) -> Self {
        Self {
            shifts: Some(shifts),
        }
    }

    /// Whether a model's shifts are installed on this view.
    pub fn is_active(&self) -> bool {
        self.shifts.is_some()
    }

    /// Resolve a per-atom class.
    ///
    /// Returns `baseline` UNTOUCHED when no model is installed — the same f64,
    /// not the result of adding zero to it.
    pub fn atom(&self, entry: &NnParameterClass, baseline: f64, atom: usize) -> f64 {
        let Some(raw) = self.raw_for(entry, atom, None) else {
            return baseline;
        };
        apply(baseline, raw, entry.bound, entry.parameterization)
    }

    /// Resolve a per-(atom, shell) class.
    pub fn atom_shell(
        &self,
        entry: &NnParameterClass,
        baseline: f64,
        atom: usize,
        shell: usize,
    ) -> f64 {
        let Some(raw) = self.raw_for(entry, atom, Some(shell)) else {
            return baseline;
        };
        apply(baseline, raw, entry.bound, entry.parameterization)
    }

    /// Resolve slot `index` of a GLOBAL class (one value per structure).
    ///
    /// Returns `baseline` UNTOUCHED when no model is installed, like
    /// [`Self::atom`].
    pub fn global(&self, entry: &NnParameterClass, baseline: f64, index: usize) -> f64 {
        let Some(raw) = self.raw_for(entry, 0, Some(index)) else {
            return baseline;
        };
        apply(baseline, raw, entry.bound, entry.parameterization)
    }

    /// `dp/dx` at the same point, for the training adjoint.
    pub fn atom_derivative(&self, entry: &NnParameterClass, baseline: f64, atom: usize) -> f64 {
        let Some(raw) = self.raw_for(entry, atom, None) else {
            return 0.0;
        };
        apply_derivative(baseline, raw, entry.bound, entry.parameterization)
    }

    /// `dp/dx` for a per-(atom, shell) class.
    pub fn atom_shell_derivative(
        &self,
        entry: &NnParameterClass,
        baseline: f64,
        atom: usize,
        shell: usize,
    ) -> f64 {
        let Some(raw) = self.raw_for(entry, atom, Some(shell)) else {
            return 0.0;
        };
        apply_derivative(baseline, raw, entry.bound, entry.parameterization)
    }

    fn raw_for(&self, entry: &NnParameterClass, atom: usize, shell: Option<usize>) -> Option<f64> {
        let shifts = self.shifts?;
        let values = shifts.values.get(entry.id)?;
        let index = match (entry.layout, shell) {
            (Layout::Atom, _) => atom,
            (Layout::AtomShell, Some(shell)) => atom * shifts.shells_per_atom + shell,
            // A per-shell class asked for without a shell index is a caller
            // bug; returning the atom's first shell would be a plausible wrong
            // answer, so return nothing and keep the baseline.
            (Layout::AtomShell, None) => return None,
            // A global class is indexed by its slot alone; the atom is not
            // part of the address. Asked for without a slot: the same caller
            // bug as above.
            (Layout::Global(_), Some(slot)) => slot,
            (Layout::Global(_), None) => return None,
        };
        values.get(index).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::registry::class;

    /// A zero shift set reproduces the baseline BIT FOR BIT, and so does an
    /// absent one.
    ///
    /// The two paths are different — one applies `tanh(0)` and adds, the other
    /// short-circuits — and both have to land on the same bits, because the
    /// bit-parity fixtures compare byte patterns and a `--nn` build that moved
    /// the default path by one ulp would fail them.
    #[test]
    fn no_model_and_a_zero_model_both_reproduce_the_baseline_exactly() {
        let shifts = NnParameterShifts::zeros(3, 4);
        let zero = ShiftView::new(&shifts);
        let absent = ShiftView::none();

        for entry in implemented_classes() {
            for &baseline in &[-3.25, 0.0, 1.0e-9, 0.47259288, 88.125] {
                let (a, b) = match entry.layout {
                    Layout::Atom => (
                        zero.atom(entry, baseline, 1),
                        absent.atom(entry, baseline, 1),
                    ),
                    Layout::AtomShell => (
                        zero.atom_shell(entry, baseline, 1, 2),
                        absent.atom_shell(entry, baseline, 1, 2),
                    ),
                    Layout::Global(_) => (
                        zero.global(entry, baseline, 2),
                        absent.global(entry, baseline, 2),
                    ),
                };
                assert_eq!(
                    a.to_bits(),
                    baseline.to_bits(),
                    "class '{}': a zero shift changed the baseline {baseline}",
                    entry.id
                );
                assert_eq!(
                    b.to_bits(),
                    baseline.to_bits(),
                    "class '{}': an absent model changed the baseline {baseline}",
                    entry.id
                );
            }
        }
    }

    /// Two atoms of the SAME element get different parameters.
    ///
    /// This is the whole point of the model, and it is the property a design
    /// that "injects into the ParameterStore" cannot have — a store has one slot
    /// per element.
    #[test]
    fn two_atoms_of_one_element_can_take_different_parameters() {
        let mut shifts = NnParameterShifts::zeros(2, 4);
        shifts
            .set("hubbard", vec![1000.0, -1000.0])
            .expect("per-atom class");
        let view = ShiftView::new(&shifts);
        let entry = class("hubbard").expect("registered");
        let baseline = 0.47259288;

        let first = view.atom(entry, baseline, 0);
        let second = view.atom(entry, baseline, 1);
        assert!(
            first > baseline && second < baseline,
            "atom 0 got {first}, atom 1 got {second}; opposite raw outputs must move the \
             parameter in opposite directions"
        );
        assert!(
            (first - second).abs() > 1.0e-3,
            "the two atoms' parameters differ by only {:.3e}; the per-atom resolution is not \
             reaching the lookup",
            (first - second).abs()
        );
        assert!(first > 0.0 && second > 0.0, "hubbard must stay positive");
    }

    /// The per-shell layout indexes `atom * shells_per_atom + shell`.
    ///
    /// An off-by-one or a transposed index here reads another shell's parameter
    /// — a wrong but entirely plausible number, and one no energy check would
    /// isolate.
    #[test]
    fn the_atom_shell_layout_indexes_the_right_slot() {
        let mut shifts = NnParameterShifts::zeros(2, 4);
        // Atom 1, shell 2 is index 1*4 + 2 = 6.
        let mut raw = vec![0.0; 8];
        raw[6] = 5000.0;
        shifts.set("h0_selfenergy", raw).expect("per-shell class");
        let view = ShiftView::new(&shifts);
        let entry = class("h0_selfenergy").expect("registered");

        for atom in 0..2 {
            for shell in 0..4 {
                let value = view.atom_shell(entry, 1.0, atom, shell);
                let expected_moved = atom == 1 && shell == 2;
                assert_eq!(
                    value != 1.0,
                    expected_moved,
                    "atom {atom} shell {shell}: moved = {}, expected = {expected_moved}",
                    value != 1.0
                );
            }
        }
    }

    /// Zeroing an atom restores its baseline exactly, and leaves other atoms
    /// alone.
    ///
    /// This is the untrained-element fallback. It has to be exact — an atom the
    /// model has no basis for must get the shipped parameters, not something
    /// close to them — and it must not spill onto neighbours.
    #[test]
    fn zeroing_an_atom_is_exact_and_local() {
        let mut shifts = NnParameterShifts::zeros(3, 4);
        shifts
            .set("hubbard", vec![900.0, 900.0, 900.0])
            .expect("set");
        shifts.set("h0_selfenergy", vec![900.0; 12]).expect("set");
        shifts.zero_atoms(&[1]);

        let view = ShiftView::new(&shifts);
        let atom_class = class("hubbard").expect("registered");
        let shell_class = class("h0_selfenergy").expect("registered");
        let baseline = 0.47259288;

        assert_eq!(
            view.atom(atom_class, baseline, 1).to_bits(),
            baseline.to_bits(),
            "the zeroed atom must fall back to the baseline bit for bit"
        );
        for shell in 0..4 {
            assert_eq!(
                view.atom_shell(shell_class, baseline, 1, shell).to_bits(),
                baseline.to_bits(),
                "the zeroed atom's shell {shell} must fall back exactly"
            );
        }
        for atom in [0usize, 2] {
            assert_ne!(
                view.atom(atom_class, baseline, atom),
                baseline,
                "atom {atom} was not zeroed and must still carry its shift"
            );
        }
    }

    /// Every registered class is settable — the registry no longer carries
    /// unwired rows.
    ///
    /// The refusal branch in [`NnParameterShifts::set`] stays for the day a
    /// future row is declared before its injection is wired; this test is what
    /// notices if a row silently loses its wiring flag.
    #[test]
    fn every_registered_class_is_settable() {
        let mut shifts = NnParameterShifts::zeros(2, 4);
        for entry in crate::nn::registry::NN_PARAMETER_CLASSES {
            let width = entry.layout.width(2, 4);
            shifts
                .set(entry.id, vec![0.0; width])
                .unwrap_or_else(|e| panic!("class '{}' refused: {e}", entry.id));
        }
    }

    /// A global class is one value per structure: its width does not grow
    /// with the atom count, its slot `k` is read by every atom, and zeroing an
    /// atom leaves it alone.
    #[test]
    fn a_global_class_is_indexed_by_its_slot_alone() {
        let entry = class("h0_kshell").expect("registered");
        assert_eq!(entry.layout.width(3, 4), 4);
        assert_eq!(entry.layout.width(40, 4), 4);
        let mut shifts = NnParameterShifts::zeros(3, 4);
        shifts
            .set("h0_kshell", vec![0.0, 800.0, 0.0, 0.0])
            .expect("global class");
        shifts.zero_atoms(&[0, 1, 2]);
        let view = ShiftView::new(&shifts);
        let baseline = 0.7981384369;
        for slot in 0..4 {
            let moved = view.global(entry, baseline, slot) != baseline;
            assert_eq!(moved, slot == 1, "slot {slot}: moved = {moved}");
        }
        assert!(
            shifts.set("h0_kshell", vec![0.0; 3]).is_err(),
            "a global class of 4 slots must not accept 3 values"
        );
    }

    /// A wrong-length shift vector is refused.
    #[test]
    fn a_mislaid_out_shift_vector_is_refused() {
        let mut shifts = NnParameterShifts::zeros(3, 4);
        assert!(
            shifts.set("hubbard", vec![0.0; 4]).is_err(),
            "a per-atom class on 3 atoms must not accept 4 values"
        );
        assert!(
            shifts.set("h0_selfenergy", vec![0.0; 3]).is_err(),
            "a per-shell class on 3 atoms × 4 shells must not accept 3 values"
        );
    }
}
