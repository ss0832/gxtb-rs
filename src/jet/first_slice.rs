// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the first Jet slice (design §1.3 (the first Jet slice); gates §1.6(c)/(d)):
//! the frozen-charge repulsion energy
//!
//! ```text
//! E_rep = ½ Σ_{i,j} Σ_T' z_i z_j K(|r_i − r_j + T|, α_i(CN_i), α_j(CN_j)),
//! CN_i = Σ_j Σ_T' g(|r_i − r_j + T|)          (T' skips the home i = j term)
//! ```
//!
//! evaluated ONCE on a `Jet4x4` whose four variables are seeded through
//! [`super::seed`], with every one of the 70 coefficients gated against the
//! hand-written production routes:
//!
//! 1. degree 1 vs `repulsion_energy_potential_gradient` /
//!    `repulsion_gradient_images` (1e-12 rel);
//! 2. degree 2 vs the analytic frozen-density Hessian route
//!    (`repulsion_pair_energy_second_derivatives` through
//!    `accumulate_pair_rqcn_hessian(_image)`, CN Hessians from
//!    `coordination_number_atom_hessian` / `pair_hessian_block`) (1e-12 rel);
//! 3. degrees 3 and 4 vs Richardson-arbitrated central differences of the
//!    analytic degree-2 route along the seeded directions (nested for degree
//!    4; each level a second Richardson step over two arbitrated first-level
//!    estimates, see [`nested_richardson`]), accepted only with every
//!    convergence ratio in `[3.5, 4.5]` (1e-7 / 1e-5 rel);
//! 4. the `(1,1,1,1)` coefficient (and all 16 subsets) vs the nested-Dual
//!    cross engine on the SAME generic function (1e-13 rel);
//! 5. the strain direction: degree 1 vs `repulsion_stress_images` (1e-12),
//!    degree 2 vs Richardson of the analytic stress along `ε_xx` (1e-7),
//!    mixed `(R, ε)` vs Richardson of the analytic gradient (1e-7);
//! 6. the radial closed form `ρ_αβγδ` of design §1.4(a) (15-partition Faà di
//!    Bruno, [`radial_pair_tensor`]) vs a `Jet3x4` of `exp(−ρ)/ρ` (1e-13);
//! 7. non-vacuity: every compared reference has magnitude above
//!    [`NON_VACUITY_FLOOR`].
//!
//! # Fixtures (and why they are displaced)
//! * the bit-parity `water()` geometry, ROTATED by a fixed generic rotation
//!   (the planar molecule in the `yz` plane makes every coefficient with an
//!   odd number of `H1·x` indices — `(1,1,1,1)` included — vanish by
//!   symmetry, which gate 7 forbids);
//! * the 2-atom CsCl-structure NaCl cell (`a = 6.2` bohr) with the Cl atom
//!   DISPLACED off the body centre (at the ideal positions every atom is an
//!   inversion centre: forces and all odd coefficients vanish identically).
//!
//! # Precondition of every finite-difference reference here
//! The periodic image set is FROZEN at the base geometry and reused unchanged
//! by the displaced evaluations, while the finite-difference references
//! recompute their own image sets, so no stencil point may push a pair across
//! an image cutoff: the largest stencil reach must stay small enough that no
//! image enters or leaves between the base geometry and any displaced sample,
//! or the two sides would be differentiating different sums.
//!
//! Each fixture runs with both coordination models: the production
//! repulsion CN (g-xTB erf count, `gxtb_erf_coordination_numbers`, whose
//! Hessian is `coordination_number_atom_hessian`) and the logistic count of
//! the first Jet slice brief (`coordination_numbers_with_cutoff`, steepness 16). Both
//! genericized CN kernels are therefore exercised end to end.
//!
//! Every comparison is `assert!(err <= tol·scale)` (NaN fails); each test
//! prints `WORST[...]` lines and the observed Richardson ratio range.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

use super::dual::{Dual4, Nested};
use super::seed::{self, Direction, SeededPositions, Tangent};
use super::{Jet3x4, Jet4x4, LhsOps, Scalar, richardson_arbitrated};
use crate::coordination::{
    CoordinationResult, GXTB_ERF_CN_CUTOFF, GXTB_ERF_CN_KCN, coordination_numbers_with_cutoff,
    coordination_threshold, d4_erf_count, d4_erf_count_radial_derivative,
    d4_erf_count_radial_second_derivative, gxtb_erf_coordination_numbers, logistic_coordination,
    logistic_coordination_radial_derivative, logistic_coordination_radial_second_derivative,
    periodic_coordination_atom_hessian_sum, periodic_coordination_strain_derivatives,
};
use crate::formula::repulsion::{
    RepulsionElement, RepulsionPair, RepulsionScaledAlpha, alpha_pair, pair_kernel_value,
    repulsion_energy_potential_gradient, repulsion_gradient_images,
    repulsion_matrix_energy_potential, repulsion_matrix_images, repulsion_scaled_alpha,
    repulsion_scaled_zeff, repulsion_stress_images,
};
use crate::hessian::analytic::{
    add_pair_hessian, coordination_number_atom_hessian, pair_hessian_block,
};
use crate::hessian::frozen::repulsion_frozen_density_hessian;
use crate::hessian::periodic::frozen_pair::repulsion_periodic_frozen_density_hessian;
use crate::matrix::Matrix;
use crate::molecule::{Atom, Molecule};
use crate::parameters::ParameterStore;
use crate::periodic::{Lattice, LatticeImage, lattice_translations_within, pair_margin};

/// Production repulsion image cutoff (`CalculationOptions::repulsion_cutoff_bohr`).
const REPULSION_CUTOFF: f64 = 50.0;
/// Production logistic CN steepness (`CalculationOptions::coordination_steepness`).
const LOGISTIC_STEEPNESS: f64 = 16.0;
/// Image cutoff for the logistic CN (the periodic walker needs a finite one;
/// the count is `< 1e-100` there).
const LOGISTIC_CN_CUTOFF: f64 = 25.0;
/// Gate 7: every compared reference must exceed this magnitude (a.u.).
const NON_VACUITY_FLOOR: f64 = 1.0e-6;
/// Richardson steps (bohr or strain units) tried in order for the erf-CN
/// fixtures. Each level is a second-order Richardson of two arbitrated
/// first-level estimates (see [`nested_richardson`]), so the step can stay
/// large enough for the `h²` term to sit above the round-off floor of the
/// nested differences while the `O(h⁶)` truncation stays far below the gate.
const STEPS_SMOOTH: &[f64] = &[1.0e-2, 5.0e-3, 2.0e-2, 2.5e-3];
/// Steps for the logistic-CN fixtures (the count varies on a `1/16` bohr
/// scale): the same list, extended downwards.
const STEPS_STIFF: &[f64] = &[1.0e-2, 5.0e-3, 2.0e-3, 1.0e-3];

// ------------------------------------------------------------ CN models

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CnModel {
    /// Production repulsion CN: `gxtb_erf_coordination_numbers`.
    GxtbErf,
    /// The logistic count of the first Jet slice brief.
    Logistic,
}

impl CnModel {
    fn label(self) -> &'static str {
        match self {
            Self::GxtbErf => "gxtb-erf-cn",
            Self::Logistic => "logistic-cn",
        }
    }

    fn cutoff(self) -> f64 {
        match self {
            Self::GxtbErf => GXTB_ERF_CN_CUTOFF,
            Self::Logistic => LOGISTIC_CN_CUTOFF,
        }
    }

    /// The genericized pair count (value path). The radii sum is formed by
    /// the non-generic `rcov_sum` (an `f64 + f64` inside a body carrying
    /// `where f64: LhsOps<T>` would be resolved against `f64: Add<T>`).
    fn count<T: Scalar>(self, r: T, rcov_i: f64, rcov_j: f64) -> T
    where
        f64: LhsOps<T>,
    {
        match self {
            Self::GxtbErf => d4_erf_count(r, rcov_sum(rcov_i, rcov_j), GXTB_ERF_CN_KCN, 1.0),
            Self::Logistic => logistic_coordination(
                r,
                coordination_threshold(rcov_i, rcov_j),
                LOGISTIC_STEEPNESS,
            ),
        }
    }

    /// Hand-written `(g′, g″)` of the same count (gate references).
    fn radial(self, r: f64, rcov_i: f64, rcov_j: f64) -> (f64, f64) {
        match self {
            Self::GxtbErf => {
                let sum = rcov_sum(rcov_i, rcov_j);
                (
                    d4_erf_count_radial_derivative(r, sum, GXTB_ERF_CN_KCN, 1.0),
                    d4_erf_count_radial_second_derivative(r, sum, GXTB_ERF_CN_KCN, 1.0),
                )
            }
            Self::Logistic => {
                let threshold = coordination_threshold(rcov_i, rcov_j);
                (
                    logistic_coordination_radial_derivative(r, threshold, LOGISTIC_STEEPNESS),
                    logistic_coordination_radial_second_derivative(
                        r,
                        threshold,
                        LOGISTIC_STEEPNESS,
                    ),
                )
            }
        }
    }

    /// The production CN builder (values + `dCN/dR`).
    fn production(self, parameters: &ParameterStore, molecule: &Molecule) -> CoordinationResult {
        match self {
            Self::GxtbErf => gxtb_erf_coordination_numbers(parameters, molecule),
            Self::Logistic => coordination_numbers_with_cutoff(
                parameters,
                molecule,
                LOGISTIC_STEEPNESS,
                LOGISTIC_CN_CUTOFF,
            ),
        }
        .expect("production coordination numbers")
    }

    /// `d²CN_atom/dR dR` added to `hessian`: the production
    /// `coordination_number_atom_hessian` for the erf count; for the logistic
    /// count the same pair-block assembly (`pair_hessian_block` /
    /// `periodic_coordination_atom_hessian_sum`) with the logistic radial
    /// derivatives.
    fn atom_hessian(
        self,
        molecule: &Molecule,
        parameters: &ParameterStore,
        rcov: &[f64],
        atom: usize,
        hessian: &mut Matrix,
    ) {
        match self {
            Self::GxtbErf => coordination_number_atom_hessian(molecule, parameters, atom, hessian)
                .expect("erf CN atom Hessian"),
            Self::Logistic => {
                if let Some(cell) = molecule.cell() {
                    periodic_coordination_atom_hessian_sum(
                        cell,
                        molecule,
                        LOGISTIC_CN_CUTOFF,
                        atom,
                        |j, r| self.radial(r, rcov[atom], rcov[j]),
                        hessian,
                    )
                    .expect("logistic periodic CN atom Hessian");
                } else {
                    for j in 0..molecule.len() {
                        if j == atom {
                            continue;
                        }
                        let delta = molecule.displacement(atom, j);
                        let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
                            .sqrt();
                        if r <= 1.0e-12 || r > LOGISTIC_CN_CUTOFF {
                            continue;
                        }
                        let (d1, d2) = self.radial(r, rcov[atom], rcov[j]);
                        add_pair_hessian(hessian, atom, j, pair_hessian_block(delta, d1, d2));
                    }
                }
            }
        }
    }

    /// `dCN_i/dε_αβ` per atom (production walker, this model's kernel).
    fn strain_derivatives(
        self,
        cell: &Lattice,
        molecule: &Molecule,
        rcov: &[f64],
    ) -> Vec<[[f64; 3]; 3]> {
        periodic_coordination_strain_derivatives(cell, molecule, self.cutoff(), |i, j, r| {
            let value: f64 = self.count(r, rcov[i], rcov[j]);
            (value, self.radial(r, rcov[i], rcov[j]).0)
        })
        .expect("CN strain derivatives")
    }
}

/// `rcov_i + rcov_j` (non-generic on purpose, see [`CnModel::count`]).
fn rcov_sum(rcov_i: f64, rcov_j: f64) -> f64 {
    rcov_i + rcov_j
}

/// The ordered-pair weight `½ z_i z_j` of the periodic walk (non-generic on
/// purpose, see [`CnModel::count`]).
fn pair_weight(zeff_i: f64, zeff_j: f64) -> f64 {
    0.5 * zeff_i * zeff_j
}

// ------------------------------------------------------------ the generic pipeline

/// Everything held fixed while the geometry is a Jet: parameters, frozen
/// `z_i = Z_i(q_i)`, covalent radii and the CN model.
struct Frozen<'a> {
    elements: &'a [RepulsionElement],
    zeff: &'a [f64],
    rcov: &'a [f64],
    pair: &'a RepulsionPair,
    cn_model: CnModel,
}

/// `E_rep` of the module documentation on a seeded geometry, written ONCE for
/// every [`Scalar`]: `f64` (value check), `Jet4x4` (the slice) and the nested
/// dual (cross engine). Image sets are fixed (design §1.4(f)); translations are
/// Jet-valued under a strain seed; every distance guard compares the value.
fn repulsion_energy<T: Scalar>(
    seeded: &SeededPositions<T>,
    cn_images: &[LatticeImage],
    rep_images: &[LatticeImage],
    frozen: &Frozen<'_>,
) -> T
where
    f64: LhsOps<T>,
{
    let nat = seeded.len();
    let cn_cutoff = frozen.cn_model.cutoff();
    let translations = |images: &[LatticeImage]| -> Vec<[T; 3]> {
        images
            .iter()
            .map(|image| seeded.translation(image.n).expect("seeded translation"))
            .collect()
    };

    // CN_i = Σ_j Σ_T' g(|r_i − r_j + T|), the periodic_coordination_sum walk.
    let cn_translations = translations(cn_images);
    let mut cn = vec![T::from_f64(0.0); nat];
    for (image, t) in cn_images.iter().zip(cn_translations.iter()) {
        for i in 0..nat {
            for j in 0..nat {
                if image.is_home() && i == j {
                    continue;
                }
                let r = seed::pair_distance(&seeded.positions[i], &seeded.positions[j], t);
                if r.value() <= 1.0e-12 || r.value() > cn_cutoff {
                    continue;
                }
                cn[i] += frozen.cn_model.count(r, frozen.rcov[i], frozen.rcov[j]);
            }
        }
    }
    let alpha: Vec<T> = (0..nat)
        .map(|i| repulsion_scaled_alpha(frozen.elements[i], cn[i]).alpha)
        .collect();

    // ½ Σ_{i,j} Σ_T' z_i z_j K — the repulsion_gradient_images walk.
    let rep_translations = translations(rep_images);
    let mut energy = T::from_f64(0.0);
    for i in 0..nat {
        for j in 0..nat {
            for (image, t) in rep_images.iter().zip(rep_translations.iter()) {
                if i == j && image.is_home() {
                    continue;
                }
                let r = seed::pair_distance(&seeded.positions[i], &seeded.positions[j], t);
                if r.value() <= 1.0e-14 || r.value() > REPULSION_CUTOFF {
                    continue;
                }
                let kernel = pair_kernel_value(
                    r,
                    alpha_pair(alpha[i], alpha[j]),
                    frozen.elements[i],
                    frozen.elements[j],
                    frozen.pair,
                );
                energy += pair_weight(frozen.zeff[i], frozen.zeff[j]) * kernel;
            }
        }
    }
    energy
}

// ------------------------------------------------------------ fixtures

/// The bit-parity `water()` geometry (tests/bitparity_snapshots.rs), rotated
/// by a fixed generic rotation (axis `(1,2,3)/√14`, angle 0.7 rad) so that no
/// Cartesian direction is a symmetry direction.
fn water_rotated() -> Molecule {
    let base = [
        (8u8, [0.0, 0.0, -0.143225]),
        (1u8, [0.0, 1.489554, 1.136548]),
        (1u8, [0.0, -1.489554, 1.136548]),
    ];
    let norm = 14.0_f64.sqrt();
    let k = [1.0 / norm, 2.0 / norm, 3.0 / norm];
    let (s, c) = 0.7_f64.sin_cos();
    let rotate = |v: [f64; 3]| -> [f64; 3] {
        let kv = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
        let kxv = [
            k[1] * v[2] - k[2] * v[1],
            k[2] * v[0] - k[0] * v[2],
            k[0] * v[1] - k[1] * v[0],
        ];
        std::array::from_fn(|a| v[a] * c + kxv[a] * s + k[a] * kv * (1.0 - c))
    };
    Molecule::new(
        base.iter()
            .map(|&(atomic_number, position)| Atom {
                atomic_number,
                position: rotate(position),
            })
            .collect(),
        0,
    )
    .expect("water")
}

/// The `nacl_cscl_cell` fixture of `coordination.rs` (CsCl structure, `a =
/// 6.2` bohr) with the Cl atom displaced off the body centre by a generic
/// vector so that forces and odd coefficients do not vanish by symmetry.
fn nacl_displaced() -> Molecule {
    let a = 6.2;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [0.5 * a + 0.31, 0.5 * a - 0.22, 0.5 * a + 0.17],
            },
        ],
        0,
    )
    .expect("cell atoms")
    .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("lattice"))
}

/// One atom moved along one axis.
fn single(nat: usize, atom: usize, axis: usize) -> Direction {
    let mut pattern = vec![[0.0; 3]; nat];
    pattern[atom][axis] = 1.0;
    Direction::Cartesian(pattern)
}

struct Fixture<'p> {
    name: String,
    molecule: Molecule,
    charges: Vec<f64>,
    dirs: Vec<Direction>,
    cn_model: CnModel,
    steps: &'static [f64],
    parameters: &'p ParameterStore,
    elements: Vec<RepulsionElement>,
    pair: RepulsionPair,
    rcov: Vec<f64>,
    zeff: Vec<f64>,
    tangents: Vec<Tangent>,
}

impl<'p> Fixture<'p> {
    fn new(
        name: &str,
        molecule: Molecule,
        charges: Vec<f64>,
        dirs: Vec<Direction>,
        cn_model: CnModel,
        parameters: &'p ParameterStore,
    ) -> Self {
        assert_eq!(dirs.len(), 4, "the slice is a Jet4x4: four directions");
        let view = parameters.gxtb();
        let elements: Vec<RepulsionElement> = molecule
            .atoms()
            .iter()
            .map(|atom| {
                RepulsionElement::from_store(parameters, atom.atomic_number).expect("element")
            })
            .collect();
        let rcov: Vec<f64> = molecule
            .atoms()
            .iter()
            .map(|atom| view.cn_rcov(atom.atomic_number).expect("rcov"))
            .collect();
        let zeff: Vec<f64> = elements
            .iter()
            .zip(charges.iter())
            .map(|(&element, &q)| repulsion_scaled_zeff(element, q).zeff)
            .collect();
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        let rows = molecule.cell().map(|cell| *cell.vectors());
        let tangents = dirs
            .iter()
            .map(|dir| dir.tangent(&positions, rows.as_ref()).expect("tangent"))
            .collect();
        let steps = match cn_model {
            CnModel::GxtbErf => STEPS_SMOOTH,
            CnModel::Logistic => STEPS_STIFF,
        };
        Self {
            name: format!("{name}/{}", cn_model.label()),
            molecule,
            charges,
            dirs,
            cn_model,
            steps,
            parameters,
            elements,
            pair: RepulsionPair::from_store_required(parameters).expect("repulsion pair"),
            rcov,
            zeff,
            tangents,
        }
    }

    fn is_cartesian(&self, d: usize) -> bool {
        matches!(self.dirs[d], Direction::Cartesian(_))
    }

    fn strain_tensor(&self, d: usize) -> [[f64; 3]; 3] {
        match self.dirs[d] {
            Direction::Strain(strain) => strain,
            ref other => panic!("direction {d} is {other:?}, not a strain"),
        }
    }

    fn positions_of(molecule: &Molecule) -> Vec<[f64; 3]> {
        molecule.atoms().iter().map(|atom| atom.position).collect()
    }

    /// The geometry at Jet-variable values `t`: `r⁰ + Σ_d t_d s_d`,
    /// `A⁰ + Σ_d t_d S_d` — the same affine map the seed encodes.
    fn configure(&self, t: &[f64; 4]) -> Molecule {
        let mut positions = Self::positions_of(&self.molecule);
        for (td, tangent) in t.iter().zip(self.tangents.iter()) {
            for (position, s) in positions.iter_mut().zip(tangent.positions.iter()) {
                for axis in 0..3 {
                    position[axis] += td * s[axis];
                }
            }
        }
        let atoms = self
            .molecule
            .atoms()
            .iter()
            .zip(positions)
            .map(|(atom, position)| Atom {
                atomic_number: atom.atomic_number,
                position,
            })
            .collect();
        let molecule = Molecule::new(atoms, 0).expect("configured molecule");
        match self.molecule.cell() {
            None => molecule,
            Some(cell) => {
                let mut rows = *cell.vectors();
                for (td, tangent) in t.iter().zip(self.tangents.iter()) {
                    for (row, s) in rows.iter_mut().zip(tangent.lattice.iter()) {
                        for axis in 0..3 {
                            row[axis] += td * s[axis];
                        }
                    }
                }
                molecule.with_cell(Lattice::new(rows).expect("configured lattice"))
            }
        }
    }

    fn images(molecule: &Molecule, cutoff: f64) -> Vec<LatticeImage> {
        match molecule.cell() {
            Some(cell) => {
                lattice_translations_within(cell, cutoff, pair_margin(cell, molecule.atoms()))
                    .expect("images")
            }
            None => vec![LatticeImage {
                n: [0, 0, 0],
                translation: [0.0; 3],
            }],
        }
    }

    fn frozen(&self) -> Frozen<'_> {
        Frozen {
            elements: &self.elements,
            zeff: &self.zeff,
            rcov: &self.rcov,
            pair: &self.pair,
            cn_model: self.cn_model,
        }
    }

    /// The whole slice on one `Jet4x4`.
    fn jet_energy(&self) -> Jet4x4 {
        let positions = Self::positions_of(&self.molecule);
        let rows = self.molecule.cell().map(|cell| *cell.vectors());
        let seeded = seed::seed::<4, 4, 70>(&positions, rows, &self.dirs).expect("seed");
        repulsion_energy(
            &seeded,
            &Self::images(&self.molecule, self.cn_model.cutoff()),
            &Self::images(&self.molecule, REPULSION_CUTOFF),
            &self.frozen(),
        )
    }

    /// The same generic function at `T = f64` on the unseeded geometry.
    fn f64_energy(&self) -> f64 {
        let seeded = SeededPositions {
            positions: Self::positions_of(&self.molecule),
            lattice: self.molecule.cell().map(|cell| *cell.vectors()),
        };
        repulsion_energy(
            &seeded,
            &Self::images(&self.molecule, self.cn_model.cutoff()),
            &Self::images(&self.molecule, REPULSION_CUTOFF),
            &self.frozen(),
        )
    }

    /// The same generic function on the nested-dual cross engine, seeded with
    /// the same tangents (`r⁰ + Σ_d ε_d s_d`, one nesting level per direction).
    fn dual_energy(&self) -> Dual4 {
        let positions = Self::positions_of(&self.molecule);
        let seeded_positions = positions
            .iter()
            .enumerate()
            .map(|(i, r)| {
                std::array::from_fn(|axis| {
                    let mut value = <Dual4 as Scalar>::from_f64(r[axis]);
                    for (d, tangent) in self.tangents.iter().enumerate() {
                        value += Dual4::seed(0.0, d) * tangent.positions[i][axis];
                    }
                    value
                })
            })
            .collect();
        let lattice = self.molecule.cell().map(|cell| {
            let rows = cell.vectors();
            std::array::from_fn(|k| {
                std::array::from_fn(|axis| {
                    let mut value = <Dual4 as Scalar>::from_f64(rows[k][axis]);
                    for (d, tangent) in self.tangents.iter().enumerate() {
                        value += Dual4::seed(0.0, d) * tangent.lattice[k][axis];
                    }
                    value
                })
            })
        });
        let seeded = SeededPositions {
            positions: seeded_positions,
            lattice,
        };
        repulsion_energy(
            &seeded,
            &Self::images(&self.molecule, self.cn_model.cutoff()),
            &Self::images(&self.molecule, REPULSION_CUTOFF),
            &self.frozen(),
        )
    }

    // ---------------------------------------------- hand-written references

    fn scaled_alpha(&self, cn: &[f64]) -> Vec<RepulsionScaledAlpha> {
        self.elements
            .iter()
            .zip(cn.iter())
            .map(|(&element, &value)| repulsion_scaled_alpha(element, value))
            .collect()
    }

    /// Production energy at a configuration.
    fn energy_at(&self, molecule: &Molecule) -> f64 {
        let positions = Self::positions_of(molecule);
        let cn = self.cn_model.production(self.parameters, molecule);
        match molecule.cell() {
            None => {
                repulsion_energy_potential_gradient(
                    &positions,
                    &self.elements,
                    &self.charges,
                    &cn.values,
                    &cn.derivatives,
                    &self.pair,
                    REPULSION_CUTOFF,
                )
                .expect("molecular repulsion energy")
                .energy
            }
            Some(_) => {
                let alpha: Vec<f64> = self
                    .scaled_alpha(&cn.values)
                    .iter()
                    .map(|a| a.alpha)
                    .collect();
                let dzeff: Vec<f64> = self
                    .elements
                    .iter()
                    .zip(self.charges.iter())
                    .map(|(&element, &q)| repulsion_scaled_zeff(element, q).dzeff_dq)
                    .collect();
                let matrix = repulsion_matrix_images(
                    &positions,
                    &self.elements,
                    &alpha,
                    &self.pair,
                    REPULSION_CUTOFF,
                    &Self::images(molecule, REPULSION_CUTOFF),
                )
                .expect("periodic repulsion matrix");
                repulsion_matrix_energy_potential(&self.zeff, &dzeff, &matrix)
                    .expect("periodic repulsion energy")
                    .energy
            }
        }
    }

    /// Production gradient (with the `α(CN)` chain) at a configuration.
    fn gradient_at(&self, molecule: &Molecule) -> Vec<[f64; 3]> {
        let positions = Self::positions_of(molecule);
        let cn = self.cn_model.production(self.parameters, molecule);
        match molecule.cell() {
            None => {
                repulsion_energy_potential_gradient(
                    &positions,
                    &self.elements,
                    &self.charges,
                    &cn.values,
                    &cn.derivatives,
                    &self.pair,
                    REPULSION_CUTOFF,
                )
                .expect("molecular repulsion gradient")
                .gradient
            }
            Some(_) => repulsion_gradient_images(
                &positions,
                &self.elements,
                &self.scaled_alpha(&cn.values),
                &self.zeff,
                &cn.derivatives,
                &self.pair,
                REPULSION_CUTOFF,
                &Self::images(molecule, REPULSION_CUTOFF),
            )
            .expect("periodic repulsion gradient"),
        }
    }

    /// The analytic frozen-density Hessian route at a configuration: the
    /// production assemblers (`repulsion_frozen_density_hessian` /
    /// `repulsion_periodic_frozen_density_hessian`, i.e.
    /// `repulsion_pair_energy_second_derivatives` through
    /// `accumulate_pair_rqcn_hessian(_image)`) fed with frozen charges
    /// (`dq/dR = d²q/dR² = 0`) and the CN model's `dCN/dR`, `d²CN/dR²`.
    fn hessian_at(&self, molecule: &Molecule) -> Matrix {
        let nat = molecule.len();
        let ndof = 3 * nat;
        let positions = Self::positions_of(molecule);
        let cn = self.cn_model.production(self.parameters, molecule);
        let dq_dr = vec![vec![0.0; ndof]; nat];
        let d2q_dr = vec![Matrix::zeros(ndof, ndof); nat];
        let dcn_dr: Vec<Vec<f64>> = cn
            .derivatives
            .iter()
            .map(|row| row.iter().flatten().copied().collect())
            .collect();
        let d2cn_dr: Vec<Matrix> = (0..nat)
            .map(|atom| {
                let mut hessian = Matrix::zeros(ndof, ndof);
                self.cn_model.atom_hessian(
                    molecule,
                    self.parameters,
                    &self.rcov,
                    atom,
                    &mut hessian,
                );
                hessian
            })
            .collect();
        match molecule.cell() {
            None => repulsion_frozen_density_hessian(
                &positions,
                &self.elements,
                &self.charges,
                &cn.values,
                &dq_dr,
                &d2q_dr,
                &dcn_dr,
                &d2cn_dr,
                &self.pair,
                REPULSION_CUTOFF,
            ),
            Some(cell) => repulsion_periodic_frozen_density_hessian(
                molecule,
                cell,
                &self.elements,
                &self.charges,
                &cn.values,
                &dq_dr,
                crate::hessian::terms::SiteCurvature::Dense(&d2q_dr),
                &dcn_dr,
                &d2cn_dr,
                &self.pair,
                REPULSION_CUTOFF,
            ),
        }
        .expect("analytic repulsion Hessian")
    }

    /// The full analytic virial `W_αβ = ∂E/∂ε_αβ` (direct + `α(CN)` strain
    /// chain, `repulsion_stress_images`) at a periodic configuration.
    fn virial_at(&self, molecule: &Molecule) -> [[f64; 3]; 3] {
        let cell = molecule.cell().expect("periodic fixture");
        let positions = Self::positions_of(molecule);
        let cn = self.cn_model.production(self.parameters, molecule);
        let cn_strain = self.cn_model.strain_derivatives(cell, molecule, &self.rcov);
        repulsion_stress_images(
            &positions,
            &self.elements,
            &self.scaled_alpha(&cn.values),
            &self.zeff,
            &cn_strain,
            &self.pair,
            REPULSION_CUTOFF,
            &Self::images(molecule, REPULSION_CUTOFF),
        )
        .expect("periodic repulsion stress")
    }

    /// `dE/dt_s` at a configuration reached along the strain direction only:
    /// with `s(t) = (1 + t ε) s⁰` for every pair vector, `ds/dt = ε s⁰ =
    /// ε (1 + t ε)⁻¹ s(t)`, so `dE/dt = Σ_αβ M_αβ W_αβ(t)` with
    /// `M = ε (1 + t ε)⁻¹` (`= ε/(1 + t)` for `ε = e_x e_xᵀ`).
    fn strain_rate(&self, t: &[f64; 4]) -> f64 {
        let strain_index = (0..4)
            .find(|&d| !self.is_cartesian(d))
            .expect("a strain direction");
        for d in 0..4 {
            assert!(
                self.is_cartesian(d) == (d != strain_index),
                "the strain base assumes exactly one strain direction"
            );
            assert!(
                d == strain_index || t[d] == 0.0,
                "strain base evaluated off the strain axis: t = {t:?}"
            );
        }
        let strain = self.strain_tensor(strain_index);
        let ts = t[strain_index];
        let mut deformation = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                deformation[a][b] = (if a == b { 1.0 } else { 0.0 }) + ts * strain[a][b];
            }
        }
        let inverse = inverse3(&deformation);
        let mut m = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    m[a][b] += strain[a][c] * inverse[c][b];
                }
            }
        }
        let virial = self.virial_at(&self.configure(t));
        let mut rate = 0.0;
        for a in 0..3 {
            for b in 0..3 {
                rate += m[a][b] * virial[a][b];
            }
        }
        rate
    }
}

/// Inverse of a 3×3 matrix by cofactors.
fn inverse3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let cof =
        |r0: usize, r1: usize, c0: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    let det = m[0][0] * cof(1, 2, 1, 2) - m[0][1] * cof(1, 2, 0, 2) + m[0][2] * cof(1, 2, 0, 1);
    assert!(det.abs() > 1.0e-12, "singular deformation");
    let mut inv = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            // inv[i][j] = cofactor(j, i) / det
            let (r0, r1) = match j {
                0 => (1, 2),
                1 => (0, 2),
                _ => (0, 1),
            };
            let (c0, c1) = match i {
                0 => (1, 2),
                1 => (0, 2),
                _ => (0, 1),
            };
            let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            inv[i][j] = sign * cof(r0, r1, c0, c1) / det;
        }
    }
    inv
}

// ------------------------------------------------------------ references per coefficient

/// The hand-written quantity a coefficient is differentiated from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Base {
    /// `s_aᵀ H(t) s_b` (analytic Hessian route).
    Hessian(usize, usize),
    /// `Σ_i s_{a,i} · ∇_i E(t)` (analytic gradient).
    Gradient(usize),
    /// `dE/dt_s` from the analytic virial.
    Strain,
}

/// Memoized base quantities keyed by the exact configuration.
#[derive(Default)]
struct Cache {
    hessian: RefCell<HashMap<[u64; 4], Matrix>>,
    gradient: RefCell<HashMap<[u64; 4], Vec<[f64; 3]>>>,
    strain: RefCell<HashMap<[u64; 4], f64>>,
}

fn key(t: &[f64; 4]) -> [u64; 4] {
    t.map(f64::to_bits)
}

impl Fixture<'_> {
    /// Split a multi-index into the analytic base (two Cartesian indices if
    /// possible, else one, else the strain rate) and the directions left for
    /// finite differences. With two or more Cartesian indices every distinct
    /// choice of the Hessian pair is listed (canonical first): the splits are
    /// mathematically identical but their finite-difference paths differ, and
    /// a path whose `h²` term happens to be tiny is refused by the
    /// arbitration while another resolves.
    fn decompositions(&self, alpha: &[u8; 4]) -> Vec<(Base, Vec<usize>)> {
        let mut cartesian = Vec::new();
        let mut strain = Vec::new();
        for (d, &count) in alpha.iter().enumerate() {
            for _ in 0..count {
                if self.is_cartesian(d) {
                    cartesian.push(d);
                } else {
                    strain.push(d);
                }
            }
        }
        match cartesian.len() {
            0 => {
                assert!(!strain.is_empty(), "degree-0 coefficient has no base");
                vec![(Base::Strain, strain[1..].to_vec())]
            }
            1 => vec![(Base::Gradient(cartesian[0]), strain)],
            n => {
                let mut splits: Vec<(Base, Vec<usize>)> = Vec::new();
                for i in 0..n {
                    for j in (i + 1)..n {
                        let base = Base::Hessian(cartesian[i], cartesian[j]);
                        if splits.iter().any(|(b, _)| *b == base) {
                            continue;
                        }
                        let fd: Vec<usize> = cartesian
                            .iter()
                            .enumerate()
                            .filter(|&(k, _)| k != i && k != j)
                            .map(|(_, &d)| d)
                            .chain(strain.iter().copied())
                            .collect();
                        splits.push((base, fd));
                    }
                }
                splits
            }
        }
    }

    fn base_value(&self, base: Base, t: &[f64; 4], cache: &Cache) -> f64 {
        let k = key(t);
        match base {
            Base::Hessian(a, b) => {
                let mut map = cache.hessian.borrow_mut();
                let hessian = map
                    .entry(k)
                    .or_insert_with(|| self.hessian_at(&self.configure(t)));
                let sa = &self.tangents[a].positions;
                let sb = &self.tangents[b].positions;
                let mut value = 0.0;
                for (i, si) in sa.iter().enumerate() {
                    for (j, sj) in sb.iter().enumerate() {
                        for x in 0..3 {
                            for y in 0..3 {
                                value += si[x] * hessian[(3 * i + x, 3 * j + y)] * sj[y];
                            }
                        }
                    }
                }
                value
            }
            Base::Gradient(a) => {
                let mut map = cache.gradient.borrow_mut();
                let gradient = map
                    .entry(k)
                    .or_insert_with(|| self.gradient_at(&self.configure(t)));
                self.tangents[a]
                    .positions
                    .iter()
                    .zip(gradient.iter())
                    .map(|(s, g)| s[0] * g[0] + s[1] * g[1] + s[2] * g[2])
                    .sum()
            }
            Base::Strain => *cache
                .strain
                .borrow_mut()
                .entry(k)
                .or_insert_with(|| self.strain_rate(t)),
        }
    }

    /// The reference value of a coefficient: the base at `t = 0` when nothing
    /// is left to differentiate, else nested arbitrated Richardson over the
    /// first split of [`Fixture::decompositions`] that arbitrates.
    fn reference(
        &self,
        alpha: &[u8; 4],
        cache: &Cache,
        ratios: &RefCell<Vec<f64>>,
    ) -> (f64, Base, usize) {
        let mut refusals = Vec::new();
        for (base, fd) in self.decompositions(alpha) {
            let f = |t: &[f64; 4]| self.base_value(base, t, cache);
            match nested_richardson(&f, [0.0; 4], &fd, self.steps, ratios) {
                Ok(value) => return (value, base, fd.len()),
                Err(errors) => refusals.push(format!("{base:?} fd {fd:?}: {errors:?}")),
            }
        }
        panic!(
            "[{}] no arbitrated Richardson split for alpha = {alpha:?}: {refusals:#?}",
            self.name
        );
    }
}

/// `∂^n f/∂t_{d_1}…∂t_{d_n}` at `t0` by nesting one Richardson level per
/// remaining direction. Each level takes TWO [`richardson_arbitrated`]
/// estimates, at `h` and `h/2` — both must have their convergence ratio in
/// `[3.5, 4.5]`, and both ratios are recorded — and combines them by the
/// second Richardson step `(16 R(h/2) − R(h))/15`, whose truncation is
/// `h⁶ f⁽⁷⁾/322560`: at `h = 1e-2` that is `< 1e-10` relative even for the
/// steepness-16 logistic count (`f⁽⁷⁾/f′ ~ 16⁶`) and for the strain direction
/// (far images move by `h·r`, `f⁽⁷⁾/f′ ~ r⁶`), while the step is large enough
/// for the first-level `h²` terms to stay above the round-off floor of the
/// nested differences. Steps are tried in the order of `steps`; the first
/// arbitrated pair wins. `Err` carries every refusal (an inner level's
/// refusal surfaces through a NaN sample, which the outer arbitration also
/// refuses).
fn nested_richardson(
    f: &dyn Fn(&[f64; 4]) -> f64,
    t0: [f64; 4],
    fd_dirs: &[usize],
    steps: &[f64],
    ratios: &RefCell<Vec<f64>>,
) -> Result<f64, Vec<String>> {
    let Some((&last, rest)) = fd_dirs.split_last() else {
        return Ok(f(&t0));
    };
    let inner_refusals: RefCell<Vec<String>> = RefCell::new(Vec::new());
    let g = |s: f64| {
        let mut t = t0;
        t[last] += s;
        match nested_richardson(f, t, rest, steps, ratios) {
            Ok(value) => value,
            Err(errors) => {
                inner_refusals.borrow_mut().extend(errors);
                f64::NAN
            }
        }
    };
    let mut refusals = Vec::new();
    for &h in steps {
        let coarse = richardson_arbitrated(g, h);
        let fine = richardson_arbitrated(g, 0.5 * h);
        if !inner_refusals.borrow().is_empty() {
            return Err(inner_refusals.borrow().clone());
        }
        match (coarse, fine) {
            (Ok(a), Ok(b)) => {
                ratios.borrow_mut().push(a.ratio);
                ratios.borrow_mut().push(b.ratio);
                return Ok((16.0 * b.richardson - a.richardson) / 15.0);
            }
            (a, b) => {
                for refused in [a, b].into_iter().filter_map(Result::err) {
                    refusals.push(format!("along {fd_dirs:?} at t0 = {t0:?}: {refused}"));
                }
            }
        }
    }
    Err(refusals)
}

// ------------------------------------------------------------ report

#[derive(Default)]
struct GateStat {
    worst: f64,
    count: usize,
    min_magnitude: f64,
}

struct Report {
    name: String,
    gates: BTreeMap<&'static str, GateStat>,
}

impl Report {
    fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            gates: BTreeMap::new(),
        }
    }

    /// `assert!(err <= tol·|reference|)` with the non-vacuity floor on the
    /// reference (gate 7); records the normalized error.
    fn check(&mut self, gate: &'static str, what: &str, got: f64, reference: f64, tol: f64) {
        assert!(
            reference.abs() > NON_VACUITY_FLOOR,
            "[{}] {gate} {what}: reference {reference:e} is below the non-vacuity floor {NON_VACUITY_FLOOR:e}",
            self.name
        );
        let err = (got - reference).abs();
        let scale = reference.abs();
        assert!(
            err <= tol * scale,
            "[{}] {gate} {what}: jet {got:e} vs reference {reference:e}, err {err:e} exceeds tol {tol:e} x scale {scale:e}",
            self.name
        );
        let stat = self.gates.entry(gate).or_insert(GateStat {
            worst: 0.0,
            count: 0,
            min_magnitude: f64::INFINITY,
        });
        stat.worst = stat.worst.max(err / scale);
        stat.count += 1;
        stat.min_magnitude = stat.min_magnitude.min(scale);
    }

    fn print(&self, ratios: &[f64], cache: &Cache) {
        for (gate, stat) in &self.gates {
            println!(
                "WORST[{}][{gate}] = {:e} rel (n = {}, min |ref| = {:e})",
                self.name, stat.worst, stat.count, stat.min_magnitude
            );
        }
        let (lo, hi) = ratios
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &r| {
                (lo.min(r), hi.max(r))
            });
        println!(
            "RATIO[{}] Richardson convergence ratios in [{lo:.4}, {hi:.4}] over {} arbitrations; \
             {} Hessian, {} gradient, {} virial evaluations",
            self.name,
            ratios.len(),
            cache.hessian.borrow().len(),
            cache.gradient.borrow().len(),
            cache.strain.borrow().len()
        );
    }
}

fn degree(alpha: &[u8; 4]) -> usize {
    alpha.iter().map(|&a| usize::from(a)).sum()
}

fn run(fixture: &Fixture<'_>) {
    let mut report = Report::new(&fixture.name);
    let cache = Cache::default();
    let ratios = RefCell::new(Vec::new());

    let jet = fixture.jet_energy();
    let dual = fixture.dual_energy();
    let production = fixture.energy_at(&fixture.molecule);
    report.check(
        "gate0 value vs production energy",
        "E",
        jet.value(),
        production,
        1e-13,
    );
    report.check(
        "gate0 generic f64 vs production energy",
        "E",
        fixture.f64_energy(),
        production,
        1e-13,
    );
    assert!(
        jet.taylor_coefficients().iter().all(|c| c.is_finite()),
        "[{}] non-finite Jet coefficient",
        fixture.name
    );

    for alpha in Jet4x4::MULTI_INDEX {
        let deg = degree(&alpha);
        if deg == 0 {
            continue;
        }
        let got = jet.derivative(&alpha).expect("|alpha| <= 4");
        let (reference, base, depth) = fixture.reference(&alpha, &cache, &ratios);
        let (gate, tol) = match (deg, base, depth) {
            (1, Base::Gradient(_), 0) => ("gate1 degree-1 vs analytic gradient", 1e-12),
            (1, Base::Strain, 0) => ("gate5 degree-1 vs repulsion_stress_images", 1e-12),
            (2, Base::Hessian(..), 0) => ("gate2 degree-2 vs analytic Hessian route", 1e-12),
            (2, Base::Gradient(_), 1) => (
                "gate5 mixed (R,eps) vs Richardson of analytic gradient",
                1e-7,
            ),
            (2, Base::Strain, 1) => ("gate5 (eps,eps) vs Richardson of analytic stress", 1e-7),
            (3, _, _) => ("gate3 degree-3 vs nested Richardson of degree-2", 1e-7),
            (4, _, _) => ("gate3 degree-4 vs nested Richardson of degree-2", 1e-5),
            other => panic!("unexpected coefficient class {other:?}"),
        };
        report.check(gate, &format!("alpha = {alpha:?}"), got, reference, tol);
    }

    // Gate 4: every subset of the four directions against the nested dual.
    for mask in 1..16u32 {
        let alpha: [u8; 4] = std::array::from_fn(|d| ((mask >> d) & 1) as u8);
        let got = jet.derivative(&alpha).expect("subset");
        let gate = if mask == 0b1111 {
            "gate4 (1,1,1,1) vs nested Dual cross engine"
        } else {
            "gate4 subsets vs nested Dual cross engine"
        };
        report.check(
            gate,
            &format!("alpha = {alpha:?}"),
            got,
            dual.component(mask),
            1e-13,
        );
    }

    let ratios = ratios.borrow();
    assert!(
        ratios.iter().all(|r| (3.5..=4.5).contains(r)),
        "an accepted ratio left the window"
    );
    report.print(&ratios, &cache);
}

fn parameters() -> ParameterStore {
    ParameterStore::from_path("data/parameters").expect("parameters")
}

fn water_fixture(cn_model: CnModel, parameters: &ParameterStore) -> Fixture<'_> {
    // v1 = H1·x, v2 = O·y, v3 = H2·z, v4 = H1·y (atoms: O, H1, H2).
    Fixture::new(
        "water-rotated",
        water_rotated(),
        vec![-0.62, 0.31, 0.31],
        vec![
            single(3, 1, 0),
            single(3, 0, 1),
            single(3, 2, 2),
            single(3, 1, 1),
        ],
        cn_model,
        parameters,
    )
}

fn nacl_fixture(cn_model: CnModel, parameters: &ParameterStore) -> Fixture<'_> {
    // v1 = Na·x, v2 = Cl·y, v3 = Cl·z, v4 = ε_xx.
    Fixture::new(
        "nacl-displaced",
        nacl_displaced(),
        vec![0.55, -0.55],
        vec![
            single(2, 0, 0),
            single(2, 1, 1),
            single(2, 1, 2),
            Direction::Strain([[1.0, 0.0, 0.0], [0.0; 3], [0.0; 3]]),
        ],
        cn_model,
        parameters,
    )
}

#[test]
fn first_slice_water_rotated_gxtb_erf_cn() {
    let parameters = parameters();
    run(&water_fixture(CnModel::GxtbErf, &parameters));
}

#[test]
fn first_slice_water_rotated_logistic_cn() {
    let parameters = parameters();
    run(&water_fixture(CnModel::Logistic, &parameters));
}

#[test]
fn first_slice_nacl_displaced_gxtb_erf_cn() {
    let parameters = parameters();
    run(&nacl_fixture(CnModel::GxtbErf, &parameters));
}

#[test]
fn first_slice_nacl_displaced_logistic_cn() {
    let parameters = parameters();
    run(&nacl_fixture(CnModel::Logistic, &parameters));
}

// ------------------------------------------------------------ gate 6: radial closed form

/// The derivative tensors of `ρ = |r|` up to fourth order (design §1.4(a)),
/// with `u = r/ρ`, `P = I − u⊗u`:
/// `ρ_α = u_α`, `ρ_αβ = P_αβ/ρ`,
/// `ρ_αβγ = −(P_αβ u_γ + P_αγ u_β + P_βγ u_α)/ρ²`,
/// `ρ_αβγδ = [2 Σ_6 P_αβ u_γ u_δ − (P_αβ P_γδ + P_αγ P_βδ + P_αδ P_βγ)]/ρ³`
/// (the six `P u u` terms run over the six index pairs).
struct RhoTensors {
    d1: [f64; 3],
    d2: [[f64; 3]; 3],
    d3: [[[f64; 3]; 3]; 3],
    d4: [[[[f64; 3]; 3]; 3]; 3],
}

fn rho_tensors(r: [f64; 3]) -> RhoTensors {
    let rho = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    let u: [f64; 3] = std::array::from_fn(|a| r[a] / rho);
    let p: [[f64; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| (if a == b { 1.0 } else { 0.0 }) - u[a] * u[b])
    });
    let d1 = u;
    let d2: [[f64; 3]; 3] = std::array::from_fn(|a| std::array::from_fn(|b| p[a][b] / rho));
    let d3: [[[f64; 3]; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            std::array::from_fn(|c| {
                -(p[a][b] * u[c] + p[a][c] * u[b] + p[b][c] * u[a]) / (rho * rho)
            })
        })
    });
    let d4: [[[[f64; 3]; 3]; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            std::array::from_fn(|c| {
                std::array::from_fn(|d| {
                    let puu = p[a][b] * u[c] * u[d]
                        + p[a][c] * u[b] * u[d]
                        + p[a][d] * u[b] * u[c]
                        + p[b][c] * u[a] * u[d]
                        + p[b][d] * u[a] * u[c]
                        + p[c][d] * u[a] * u[b];
                    let pp = p[a][b] * p[c][d] + p[a][c] * p[b][d] + p[a][d] * p[b][c];
                    (2.0 * puu - pp) / (rho * rho * rho)
                })
            })
        })
    });
    RhoTensors { d1, d2, d3, d4 }
}

/// Faà di Bruno for `f(ρ(r))` with the 15 set partitions of four indices:
/// `f_αβγδ = f⁗ ρ_α ρ_β ρ_γ ρ_δ + f‴ Σ_6 ρ_αβ ρ_γ ρ_δ + f″ (Σ_3 ρ_αβ ρ_γδ +
/// Σ_4 ρ_αβγ ρ_δ) + f′ ρ_αβγδ`, and the lower orders likewise
/// (`f_αβγ = f‴ρρρ + f″ Σ_3 ρ_αβ ρ_γ + f′ ρ_αβγ`, `f_αβ = f″ρρ + f′ρ_αβ`).
/// `f` holds `[f, f′, f″, f‴, f⁗]` at `ρ`.
fn radial_pair_tensor(r: [f64; 3], f: &[f64; 5]) -> RhoTensors {
    let t = rho_tensors(r);
    let (u, p2, p3, p4) = (&t.d1, &t.d2, &t.d3, &t.d4);
    let d1: [f64; 3] = std::array::from_fn(|a| f[1] * u[a]);
    let d2: [[f64; 3]; 3] =
        std::array::from_fn(|a| std::array::from_fn(|b| f[2] * u[a] * u[b] + f[1] * p2[a][b]));
    let d3: [[[f64; 3]; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            std::array::from_fn(|c| {
                f[3] * u[a] * u[b] * u[c]
                    + f[2] * (p2[a][b] * u[c] + p2[a][c] * u[b] + p2[b][c] * u[a])
                    + f[1] * p3[a][b][c]
            })
        })
    });
    let d4: [[[[f64; 3]; 3]; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            std::array::from_fn(|c| {
                std::array::from_fn(|d| {
                    let six = p2[a][b] * u[c] * u[d]
                        + p2[a][c] * u[b] * u[d]
                        + p2[a][d] * u[b] * u[c]
                        + p2[b][c] * u[a] * u[d]
                        + p2[b][d] * u[a] * u[c]
                        + p2[c][d] * u[a] * u[b];
                    let three = p2[a][b] * p2[c][d] + p2[a][c] * p2[b][d] + p2[a][d] * p2[b][c];
                    let four = p3[a][b][c] * u[d]
                        + p3[a][b][d] * u[c]
                        + p3[a][c][d] * u[b]
                        + p3[b][c][d] * u[a];
                    f[4] * u[a] * u[b] * u[c] * u[d]
                        + f[3] * six
                        + f[2] * (three + four)
                        + f[1] * p4[a][b][c][d]
                })
            })
        })
    });
    RhoTensors { d1, d2, d3, d4 }
}

/// `d^n/dρ^n [e^{−ρ}/ρ] = (−1)^n e^{−ρ} Σ_{k=0}^{n} n!/(n−k)! ρ^{−(k+1)}`.
fn exp_over_r_derivatives(rho: f64) -> [f64; 5] {
    let e = (-rho).exp();
    std::array::from_fn(|n| {
        let mut sum = 0.0;
        let mut falling = 1.0; // n!/(n−k)!
        for k in 0..=n {
            if k > 0 {
                falling *= (n - k + 1) as f64;
            }
            sum += falling * rho.powi(-(k as i32 + 1));
        }
        (if n % 2 == 0 { 1.0 } else { -1.0 }) * e * sum
    })
}

/// Deterministic xorshift for the radial gate points.
fn lcg(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
}

#[test]
fn radial_closed_form_matches_jet3x4() {
    let mut state = 0x5EED_0052_u64;
    let mut worst = 0.0_f64;
    let mut points = 0;
    while points < 25 {
        let r: [f64; 3] = std::array::from_fn(|_| -2.5 + 5.0 * lcg(&mut state));
        let rho = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        if !(0.6..=3.5).contains(&rho) {
            continue;
        }
        points += 1;
        let f = exp_over_r_derivatives(rho);
        let closed = radial_pair_tensor(r, &f);
        let x = Jet3x4::variable(r[0], 0);
        let y = Jet3x4::variable(r[1], 1);
        let z = Jet3x4::variable(r[2], 2);
        let jet_rho = (x * x + y * y + z * z).sqrt();
        let g = (-jet_rho).exp() / jet_rho;
        assert!(
            (g.value() - f[0]).abs() <= 1e-15 * f[0].abs(),
            "value: {} vs {}",
            g.value(),
            f[0]
        );
        for alpha in Jet3x4::MULTI_INDEX {
            let deg: usize = alpha.iter().map(|&a| usize::from(a)).sum();
            if deg == 0 {
                continue;
            }
            let mut idx = Vec::new();
            for (d, &count) in alpha.iter().enumerate() {
                for _ in 0..count {
                    idx.push(d);
                }
            }
            let (expected, scale) = match deg {
                1 => (closed.d1[idx[0]], inf1(&closed.d1)),
                2 => (closed.d2[idx[0]][idx[1]], inf2(&closed.d2)),
                3 => (closed.d3[idx[0]][idx[1]][idx[2]], inf3(&closed.d3)),
                _ => (closed.d4[idx[0]][idx[1]][idx[2]][idx[3]], inf4(&closed.d4)),
            };
            assert!(scale > NON_VACUITY_FLOOR, "vacuous radial degree {deg}");
            let got = g.derivative(&alpha).expect("|alpha| <= 4");
            let err = (got - expected).abs();
            assert!(
                err <= 1e-13 * scale,
                "radial closed form alpha = {alpha:?} at r = {r:?}: jet {got:e} vs closed {expected:e}, \
                 err {err:e} exceeds 1e-13 x scale {scale:e}"
            );
            worst = worst.max(err / scale);
        }
    }
    println!("WORST[gate6 radial closed form vs Jet3x4] = {worst:e} rel over {points} points");
}

fn inf1(t: &[f64; 3]) -> f64 {
    t.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}
fn inf2(t: &[[f64; 3]; 3]) -> f64 {
    t.iter().map(inf1).fold(0.0_f64, f64::max)
}
fn inf3(t: &[[[f64; 3]; 3]; 3]) -> f64 {
    t.iter().map(inf2).fold(0.0_f64, f64::max)
}
fn inf4(t: &[[[[f64; 3]; 3]; 3]; 3]) -> f64 {
    t.iter().map(inf3).fold(0.0_f64, f64::max)
}
