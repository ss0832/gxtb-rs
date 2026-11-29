// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The observable catalogue of design §13 as DATA (design §5): one
//! [`ObservableSpec`] row per higher-order observable, naming its
//! perturbation tuple, its derivative order, which second-order pairs it
//! needs and which Hellmann–Feynman index policy the assembly follows. The
//! `2n+1` assembly ([`crate::response::assembly_2np1`]), the interchange
//! gate (design §15(c)) and the solve-count minimisation (design §5, §12 response caching and streaming)
//! are driven from these rows — a new observable is one more row.
//!
//! # Solve counting (design §5)
//!
//! A first-order perturbation kind costs one solve per direction: `3` for
//! the uniform field, `3N` for the nuclear displacements. A second-order
//! pair of kinds `(x, y)` costs one solve per unordered pair of directions
//! (`6` for `(F, F)`, `9N` for `(R, F)`, `3N(3N+1)/2` for `(R, R)`).
//!
//! - [`HfIndexPolicy::Symmetric2np1`] solves every first-order leg of the
//!   tuple and no second-order pair (theory §1, `2n+1` with `n = 1`).
//! - [`HfIndexPolicy::HellmannFeynman`] leaves the named tuple slot UNSOLVED
//!   (theory §1.1: `E^{(abc)} = ∂_c Ẽ^{(ab)}` at fixed `x, x^a, x^b, x^{(ab)}`),
//!   solves the remaining first-order legs and the listed second-order pairs.
//!
//! For Raman `(R, F, F)` with `R` as the Hellmann–Feynman index that is
//! `3 + 6 = 9` solves, independent of the atom count — NOT `3N + 3`.
//!
//! ```
//! use gxtb_rs::response::observables::{BETA, RAMAN_DALPHA_DR};
//! // β: three first-order field solves (the symmetric 2n+1 form).
//! assert_eq!(BETA.solve_count(3), 3);
//! // Raman: U^F (3) + U^{(FF)} (6) = 9, for any atom count.
//! assert_eq!(RAMAN_DALPHA_DR.solve_count(3), 9);
//! assert_eq!(RAMAN_DALPHA_DR.solve_count(50), 9);
//! assert_ne!(RAMAN_DALPHA_DR.solve_count(3), 3 * 3 + 3);
//! ```

use crate::response::perturbation::PerturbationId;

/// The perturbation FAMILY a tuple slot belongs to (the catalogue speaks in
/// families; a concrete [`PerturbationId`] adds the direction).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PerturbationKind {
    /// `R{κ,β}` — a nuclear displacement (`3N` directions).
    NuclearDisplacement,
    /// `F{α}` — the uniform electric field (`3` directions).
    ElectricField,
    /// `ε{I}` — a homogeneous strain, counted in the SIX Voigt amplitudes of
    /// `CONV-VOIGT` ([`crate::response::strain_frame::VOIGT_PAIRS`]), not in
    /// the nine tensor components: `ε` is symmetric, and the antisymmetric
    /// part is a rigid rotation the energy does not see.
    Strain,
    /// `λ{v}` — a FIXED potential on the atomic Mulliken charges, `λ Σ_A v_A
    /// q_A(P; R)`, one direction per potential vector. Its operator
    /// `h^v = Σ_A v_A ∂q_A/∂P` is `P`-independent, so the frozen energy is
    /// linear in `λ` and every kernel of the family vanishes; but `h^v` reads
    /// the overlap, so its mixed geometry derivatives (`F^{(Rλ)} = h^{v,R}`,
    /// `E^{(RRλ)} = Tr(P h^{v,RR})`) do not — which is what makes the mixed
    /// tuple `(R, R, λ)` the 2n+1 route to `Σ_A v_A d²q_A/dR²` (the post-SCF
    /// CPCM-X Hessian, `solvation::cpcmx_post`).
    ShellPotential,
}

impl PerturbationKind {
    /// The family of a concrete perturbation, or `None` for a family the
    /// catalogue does not carry yet (NN shifts, magnetic, spin).
    pub fn of(id: PerturbationId) -> Option<Self> {
        match id {
            PerturbationId::NuclearDisplacement { .. } | PerturbationId::NuclearPattern { .. } => {
                Some(Self::NuclearDisplacement)
            }
            PerturbationId::ElectricField { .. } => Some(Self::ElectricField),
            PerturbationId::Strain { .. } => Some(Self::Strain),
            PerturbationId::ShellPotential { .. } => Some(Self::ShellPotential),
            _ => None,
        }
    }

    /// The number of directions of this family for `n_atoms` atoms.
    pub const fn directions(self, n_atoms: usize) -> usize {
        match self {
            Self::NuclearDisplacement => 3 * n_atoms,
            Self::ElectricField => 3,
            Self::Strain => 6,
            // One direction: the potential VECTOR is the perturbation.
            Self::ShellPotential => 1,
        }
    }

    /// Whether the frozen (fixed-`P`) energy depends on this family beyond
    /// FIRST order: the uniform field enters `E(P; λ)` LINEARLY (`−F·μ(P;R)`)
    /// with a `P`-independent operator, so every second and higher frozen
    /// field derivative and the field's density partner `F^{(F)}_P` are
    /// identically zero; a nuclear displacement is nonlinear in every
    /// channel.
    pub const fn frozen_is_linear(self) -> bool {
        matches!(self, Self::ElectricField | Self::ShellPotential)
    }

    /// Whether the perturbation moves the AO metric (`S^{(a)} ≠ 0`).
    ///
    /// True for strain: an affine deformation moves every AO centre AND every
    /// image translation, so `S^{(ε)} ≠ 0`
    /// ([`crate::response::strain_response::strain_overlap_derivatives`]).
    pub const fn moves_metric(self) -> bool {
        matches!(self, Self::NuclearDisplacement | Self::Strain)
    }
}

/// Which `2n+1` form the assembly uses for an observable (design §5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HfIndexPolicy {
    /// The symmetric form `L_abc + Σ L_{ab,x}x^c + Σ L_{a,xx}x^bx^c + L_xxx x^ax^bx^c`
    /// (theory §1, §4): every tuple slot is a solved first-order leg.
    Symmetric2np1,
    /// The Hellmann–Feynman form `E^{(abc)} = ∂_c Ẽ^{(ab)}` (theory §1.1):
    /// slot `index` is NOT solved; the other two slots form the second-order
    /// pair `x^{(ab)}`.
    HellmannFeynman {
        /// The tuple slot evaluated by Hellmann–Feynman (never solved).
        index: usize,
    },
}

/// One row of the design §13 catalogue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObservableSpec {
    /// Catalogue id (`"beta"`, `"raman_dalpha_dr"`, …).
    pub id: &'static str,
    /// The perturbation tuple, slot by slot.
    pub tuple: &'static [PerturbationKind],
    /// The derivative order (`tuple.len()`).
    pub order: u8,
    /// The second-order pairs the assembly needs, as tuple-slot index pairs.
    pub second_order_pairs: &'static [(usize, usize)],
    /// Which `2n+1` form is used.
    pub hf_index_policy: HfIndexPolicy,
}

impl ObservableSpec {
    /// The tuple slots whose FIRST-order response must be solved.
    pub fn solved_slots(&self) -> Vec<usize> {
        (0..self.tuple.len())
            .filter(|&slot| match self.hf_index_policy {
                HfIndexPolicy::Symmetric2np1 => true,
                HfIndexPolicy::HellmannFeynman { index } => slot != index,
            })
            .collect()
    }

    /// The number of FIRST-order solves: one per direction of each DISTINCT
    /// solved family (three tuple slots of the same family share the same
    /// three directional solves).
    pub fn first_order_solve_count(&self, n_atoms: usize) -> usize {
        let mut families: Vec<PerturbationKind> = Vec::new();
        for slot in self.solved_slots() {
            let kind = self.tuple[slot];
            if !families.contains(&kind) {
                families.push(kind);
            }
        }
        families.iter().map(|kind| kind.directions(n_atoms)).sum()
    }

    /// The number of SECOND-order solves: one per unordered direction pair
    /// of each listed family pair (`(F,F)`: `3·4/2 = 6`; `(R,F)`: `9N`;
    /// `(R,R)`: `3N(3N+1)/2`). Distinct listed pairs of the same families
    /// are counted once.
    pub fn second_order_solve_count(&self, n_atoms: usize) -> usize {
        let mut families: Vec<(PerturbationKind, PerturbationKind)> = Vec::new();
        for &(i, j) in self.second_order_pairs {
            let (x, y) = (self.tuple[i], self.tuple[j]);
            let key = if x <= y { (x, y) } else { (y, x) };
            if !families.contains(&key) {
                families.push(key);
            }
        }
        families
            .iter()
            .map(|&(x, y)| {
                let (nx, ny) = (x.directions(n_atoms), y.directions(n_atoms));
                if x == y { nx * (nx + 1) / 2 } else { nx * ny }
            })
            .sum()
    }

    /// Total response solves for `n_atoms` atoms (module docs).
    pub fn solve_count(&self, n_atoms: usize) -> usize {
        self.first_order_solve_count(n_atoms) + self.second_order_solve_count(n_atoms)
    }

    /// Structural sanity of a row: order matches the tuple, pair indices are
    /// tuple slots, the Hellmann–Feynman slot is a tuple slot and is not
    /// part of a second-order pair.
    pub fn validate(&self) -> Result<(), String> {
        if self.order as usize != self.tuple.len() {
            return Err(format!(
                "{}: order {} does not match the tuple length {}",
                self.id,
                self.order,
                self.tuple.len()
            ));
        }
        for &(i, j) in self.second_order_pairs {
            if i >= self.tuple.len() || j >= self.tuple.len() {
                return Err(format!("{}: pair ({i}, {j}) is outside the tuple", self.id));
            }
        }
        if let HfIndexPolicy::HellmannFeynman { index } = self.hf_index_policy {
            if index >= self.tuple.len() {
                return Err(format!(
                    "{}: Hellmann–Feynman slot {index} is outside the tuple",
                    self.id
                ));
            }
            if self
                .second_order_pairs
                .iter()
                .any(|&(i, j)| i == index || j == index)
            {
                return Err(format!(
                    "{}: the Hellmann–Feynman slot {index} must not be part of a \
                     second-order pair (theory §1.1: it is never solved)",
                    self.id
                ));
            }
        }
        Ok(())
    }
}

impl PartialOrd for PerturbationKind {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PerturbationKind {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let rank = |kind: &Self| match kind {
            Self::NuclearDisplacement => 0u8,
            Self::ElectricField => 1u8,
            Self::Strain => 2u8,
            Self::ShellPotential => 3u8,
        };
        rank(self).cmp(&rank(other))
    }
}

/// `β = −∂³E/∂F³`: the symmetric `2n+1` form on three first-order field
/// legs (design §13 row 1; the second-order response non-stationary route `−Tr(P^{(FF)}h^F)` and
/// the Hellmann–Feynman form are its cross gates).
///
/// This is the PRODUCTION route since analytic production β
/// ([`crate::response::analytic_hyperpolarizability`]): three response
/// solves, against the six displaced SCF + 18 CPHF solves of the
/// field-difference route that is now the fallback.
pub const BETA: ObservableSpec = ObservableSpec {
    id: "beta",
    tuple: &[
        PerturbationKind::ElectricField,
        PerturbationKind::ElectricField,
        PerturbationKind::ElectricField,
    ],
    order: 3,
    second_order_pairs: &[],
    hf_index_policy: HfIndexPolicy::Symmetric2np1,
};

/// Raman `dα_αβ/dR_κγ = −∂³E/∂F_α∂F_β∂R_κγ` with `R` as the
/// Hellmann–Feynman index: `U^F` (3) + `U^{(FF)}` (6) = 9 solves and no
/// `U^R` (design §5, §13 row 3).
pub const RAMAN_DALPHA_DR: ObservableSpec = ObservableSpec {
    id: "raman_dalpha_dr",
    tuple: &[
        PerturbationKind::NuclearDisplacement,
        PerturbationKind::ElectricField,
        PerturbationKind::ElectricField,
    ],
    order: 3,
    second_order_pairs: &[(1, 2)],
    hf_index_policy: HfIndexPolicy::HellmannFeynman { index: 0 },
};

/// Raman `dα_αβ/dR_κγ` in the SYMMETRIC `2n+1` form: every slot a solved
/// first-order leg — `U^R` (3N) + `U^F` (3) = `3N + 3` solves and no
/// second-order pair. The OPEN-SHELL production row
/// ([`crate::response::raman`], the open-shell frozen-kernel engine): the Hellmann–Feynman form of
/// [`RAMAN_DALPHA_DR`] needs the open-shell field pairs `U^{(FF)}_σ` and an
/// unrestricted HF assembly, neither of which exists yet, while the
/// symmetric form needs only the per-spin legs and the open-shell
/// frozen-kernel engine. On a closed shell it is the strict interchange
/// gate of the 9-solve row (`the_two_index_assignments_agree`).
pub const RAMAN_DALPHA_DR_SYMMETRIC: ObservableSpec = ObservableSpec {
    id: "raman_dalpha_dr_symmetric",
    tuple: &[
        PerturbationKind::NuclearDisplacement,
        PerturbationKind::ElectricField,
        PerturbationKind::ElectricField,
    ],
    order: 3,
    second_order_pairs: &[],
    hf_index_policy: HfIndexPolicy::Symmetric2np1,
};

/// `γ = −∂⁴E/∂F⁴`: the `2n+2` assembly on four first-order field legs plus
/// the six second-order field pairs (design §13 row 2, theory §6).
///
/// [`HfIndexPolicy::Symmetric2np1`] because at fourth order there is no
/// Hellmann–Feynman index to choose: `2n+2` with `n = 1` is already the
/// minimum-solve form (`3 + 6 = 9` for the WHOLE `3⁴` tensor), and the
/// assembly is stationary in every slot. Implemented by
/// [`crate::response::second_hyperpolarizability`].
pub const GAMMA: ObservableSpec = ObservableSpec {
    id: "gamma",
    tuple: &[
        PerturbationKind::ElectricField,
        PerturbationKind::ElectricField,
        PerturbationKind::ElectricField,
        PerturbationKind::ElectricField,
    ],
    order: 4,
    second_order_pairs: &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
    hf_index_policy: HfIndexPolicy::Symmetric2np1,
};

/// Clamped-ion elastic constants `C_IJ = (1/V)∂²E/∂v_I∂v_J` (design §7 (strain response),
/// §13). The second derivative is `2n+1` with `n = 1`: ONE strain leg is
/// solved, the other is the Hellmann–Feynman index, so the whole 6×6 costs
/// **six** `U^ε` solves — never 36, and never a strain-pair solve.
///
/// NOT YET RUNNABLE: the row states the solve budget design §7 claims, and the
/// `solve_count` test pins it. `F^{(ε)}` IS available since the periodic Jet seed
/// ([`crate::response::strain_response::strain_fock_derivatives`], analytic
/// under default physics), and so are the six `U^ε` solves; what the assembly
/// still lacks is `E^{(εε)}_frozen`, which
/// [`crate::response::strain_response::strain_frozen_second_derivative`]
/// refuses with the stage of the missing per-sector blocks.
pub const ELASTIC_CLAMPED_ION: ObservableSpec = ObservableSpec {
    id: "elastic_clamped_ion",
    tuple: &[PerturbationKind::Strain, PerturbationKind::Strain],
    order: 2,
    second_order_pairs: &[],
    hf_index_policy: HfIndexPolicy::HellmannFeynman { index: 0 },
};

/// The internal-strain tensor `Λ_{κβ,I} = ∂²E/∂v_I∂R_κβ` (design §7 (strain response),
/// §13) with `R` as the Hellmann–Feynman index: `U^ε` only, **six** solves
/// for the whole `3N × 6` tensor — not `3N`. That asymmetry is the entire
/// point of choosing which slot is the HF index here, and it is what makes
/// the analytic route cheaper than the `3N`-solve Hessian one.
///
/// NOT YET RUNNABLE, same ledger as [`ELASTIC_CLAMPED_ION`]; the finite
/// difference stand-in is [`crate::elastic::internal_strain`].
pub const INTERNAL_STRAIN: ObservableSpec = ObservableSpec {
    id: "internal_strain",
    tuple: &[
        PerturbationKind::NuclearDisplacement,
        PerturbationKind::Strain,
    ],
    order: 2,
    second_order_pairs: &[],
    hf_index_policy: HfIndexPolicy::HellmannFeynman { index: 0 },
};

/// The catalogue rows implemented so far.
pub const CATALOG: &[ObservableSpec] = &[
    BETA,
    GAMMA,
    RAMAN_DALPHA_DR,
    RAMAN_DALPHA_DR_SYMMETRIC,
    ELASTIC_CLAMPED_ION,
    INTERNAL_STRAIN,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_validates() {
        for row in CATALOG {
            row.validate().unwrap_or_else(|error| panic!("{error}"));
        }
    }

    /// design §5: β needs three field solves; Raman needs 3 + 6 = 9 and
    /// never `3N + 3` — asserted for several atom counts, including one
    /// where `3N + 3 = 9` would coincide by accident (N = 2) and one where
    /// it does not.
    #[test]
    fn solve_counts_follow_the_hellmann_feynman_rule() {
        assert_eq!(BETA.first_order_solve_count(3), 3);
        assert_eq!(BETA.second_order_solve_count(3), 0);
        assert_eq!(BETA.solve_count(3), 3);
        // γ: `2n+2` with n = 1 — three `U^F` plus the six `U^{(FF)}` pairs
        // buy the WHOLE 3⁴ tensor, for any atom count (design §13 row 2).
        for n_atoms in [1usize, 2, 3, 7, 50] {
            assert_eq!(GAMMA.first_order_solve_count(n_atoms), 3);
            assert_eq!(GAMMA.second_order_solve_count(n_atoms), 6);
            assert_eq!(GAMMA.solve_count(n_atoms), 9);
        }
        assert_eq!(GAMMA.solved_slots(), vec![0, 1, 2, 3]);
        assert_eq!(GAMMA.second_order_pairs.len(), 6);
        for n_atoms in [1usize, 2, 3, 7, 50] {
            assert_eq!(RAMAN_DALPHA_DR.first_order_solve_count(n_atoms), 3);
            assert_eq!(RAMAN_DALPHA_DR.second_order_solve_count(n_atoms), 6);
            assert_eq!(RAMAN_DALPHA_DR.solve_count(n_atoms), 9);
        }
        assert_ne!(RAMAN_DALPHA_DR.solve_count(3), 3 * 3 + 3);
        // The Hellmann–Feynman slot is the R slot and is never solved.
        assert_eq!(RAMAN_DALPHA_DR.solved_slots(), vec![1, 2]);
        // The symmetric row solves every slot: 3N nuclear + 3 field legs.
        for n_atoms in [1usize, 2, 3, 7, 50] {
            assert_eq!(
                RAMAN_DALPHA_DR_SYMMETRIC.first_order_solve_count(n_atoms),
                3 * n_atoms + 3
            );
            assert_eq!(
                RAMAN_DALPHA_DR_SYMMETRIC.second_order_solve_count(n_atoms),
                0
            );
            assert_eq!(
                RAMAN_DALPHA_DR_SYMMETRIC.solve_count(n_atoms),
                3 * n_atoms + 3
            );
        }
        assert_eq!(RAMAN_DALPHA_DR_SYMMETRIC.solved_slots(), vec![0, 1, 2]);
        assert_eq!(BETA.solved_slots(), vec![0, 1, 2]);
    }

    #[test]
    fn a_pair_on_the_hellmann_feynman_slot_is_rejected() {
        let bad = ObservableSpec {
            id: "bad",
            tuple: RAMAN_DALPHA_DR.tuple,
            order: 3,
            second_order_pairs: &[(0, 1)],
            hf_index_policy: HfIndexPolicy::HellmannFeynman { index: 0 },
        };
        let error = bad.validate().expect_err("pair on the HF slot");
        assert!(error.contains("never solved"), "{error}");
    }

    #[test]
    fn kinds_map_from_perturbation_ids() {
        assert_eq!(
            PerturbationKind::of(PerturbationId::ElectricField { axis: 1 }),
            Some(PerturbationKind::ElectricField)
        );
        assert_eq!(
            PerturbationKind::of(PerturbationId::NuclearDisplacement {
                atom: 0,
                axis: 2,
                q: [0.0; 3]
            }),
            Some(PerturbationKind::NuclearDisplacement)
        );
        assert_eq!(
            PerturbationKind::of(PerturbationId::Strain { a: 0, b: 0 }),
            Some(PerturbationKind::Strain)
        );
        assert_eq!(
            PerturbationKind::of(PerturbationId::NnShift {
                class: "basis.exponent",
                index: 0
            }),
            None
        );
        assert!(PerturbationKind::ElectricField.frozen_is_linear());
        assert!(!PerturbationKind::NuclearDisplacement.frozen_is_linear());
        assert!(!PerturbationKind::Strain.frozen_is_linear());
        assert!(PerturbationKind::NuclearDisplacement.moves_metric());
        assert!(!PerturbationKind::ElectricField.moves_metric());
        assert!(PerturbationKind::Strain.moves_metric());
        // Strain is counted in the six VOIGT amplitudes, independent of the
        // atom count — a `3N` or a `9` here would silently multiply every
        // Strain response solve budget.
        for n_atoms in [1usize, 2, 3, 50] {
            assert_eq!(PerturbationKind::Strain.directions(n_atoms), 6);
        }
        assert_eq!(
            PerturbationKind::Strain.directions(1),
            crate::response::strain_frame::VOIGT_PAIRS.len()
        );
    }

    /// design §7: the whole clamped-ion 6×6 costs SIX `U^ε` solves, and the
    /// whole `3N × 6` internal-strain tensor costs six as well — `R` is the
    /// Hellmann–Feynman index there, so the count does NOT scale with the
    /// atom count. A row that solved both legs would cost 12 / 3N + 6.
    #[test]
    fn strain_rows_cost_six_solves_for_any_atom_count() {
        for n_atoms in [1usize, 2, 3, 7, 50] {
            assert_eq!(ELASTIC_CLAMPED_ION.solve_count(n_atoms), 6);
            assert_eq!(ELASTIC_CLAMPED_ION.second_order_solve_count(n_atoms), 0);
            assert_eq!(INTERNAL_STRAIN.solve_count(n_atoms), 6);
            assert_eq!(INTERNAL_STRAIN.second_order_solve_count(n_atoms), 0);
            assert_ne!(
                INTERNAL_STRAIN.solve_count(n_atoms),
                3 * n_atoms + 6,
                "the R slot must be the Hellmann-Feynman index, not a solved leg"
            );
        }
        assert_eq!(ELASTIC_CLAMPED_ION.solved_slots(), vec![1]);
        assert_eq!(INTERNAL_STRAIN.solved_slots(), vec![1]);
        assert_eq!(INTERNAL_STRAIN.tuple[1], PerturbationKind::Strain);
    }
}
