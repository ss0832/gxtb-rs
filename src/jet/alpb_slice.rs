// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the generic solvation value paths verification slice: the ALPB implicit-solvation chain read
//! through `Jet`s (design §1.3 (the generic solvation value paths), §1.6, §11b).
//!
//! The chain under test is the whole geometry dependence of the solvation
//! free energy at fixed charges: seed four Cartesian directions into the
//! positions, run the genericized descreening integral, GBOBC-II rescaling,
//! smoothed Lebedev quadrature, shape descriptor and P16 operator
//! (`solvation::{born, sasa, model, gb}`) at `T = Jet4x4`, and read
//! `G_solv(R; q) = ½qᵀA(R)q + Σγ_iS_i(R)` and `A(R)q` off the result.
//!
//! Gate families, all in the `assert!(err <= tol)` form (NaN fails), each
//! with an explicit error scale and a non-vacuity floor:
//!
//! 1. **order 1 vs the hand-written first derivatives** (`≤ 1e-12`
//!    relative to the family maximum): `∂ψ/∂R` (`BornPsi::dpsi`),
//!    `∂R^B/∂R` (`BornRadii::dradii`), `∂S/∂R` (`SurfaceAreas::darea`), the
//!    `shape_descriptor_gradient`, the P16 `∂f/∂r`, `∂f/∂ab`, and the
//!    production fixed-charge `gb::gradient` for the energy;
//! 2. **order 2** vs Richardson-arbitrated central differences of those
//!    hand-written FIRST derivatives (`≤ 1e-7`; design §1.6(d): ratio in
//!    `[3.5, 4.5]`) — there is no hand-written second derivative of the
//!    solvation model, which is precisely the gap the generic solvation value paths closes;
//! 3. **order 3** vs Richardson-arbitrated central differences of the Jet's
//!    own analytic SECOND order (`Jet4x2` at displaced geometries, `≤ 1e-7`);
//! 4. **order 4** vs Richardson-arbitrated central differences of the Jet's
//!    analytic THIRD order (`Jet4x3`, `≤ 1e-5`);
//! 5. **the analytic `charge.alpb` `F_R` row** (the ALPB analytic row retirement) vs the
//!    per-channel finite-difference row it replaces, on converged SCF states
//!    (`≤ 1e-5` Eh/bohr², the SASA `C¹` floor of design §1.3 (the generic solvation value paths));
//! 6. **value coefficients** of the Jet chain vs the `f64` chain (a few ulp:
//!    Jet division is `a·b⁻¹`, so bit identity is claimed only for the `f64`
//!    instantiation, which the module-local `legacy`/`twin_gates` modules
//!    pin with `to_bits`).
//!
//! # Fixtures and the END-MARGIN rule (design §1.2, §1.3 (the generic solvation value paths))
//! The model has `C¹` kinks — the Born region edge `r = R_i + ρ_j` (the
//! second derivative of the integrand jumps there; measured 2.8e-3 vs 2.2e-4
//! across the edge for `R = 3.0, ρ = 2.4`) and the two SASA shell edges
//! `u_j = ±w` (`s(±w) ∈ {1, 0}`, `s'(±w) = 0`, `s''` jumps) — plus the `C²`
//! engulf edge `r + ρ_j = R_i` and the `C⁰` `tolsesp` truncation. A central
//! difference whose stencil straddles any of them is not the derivative of
//! the smooth branch, so every finite-difference reference here runs on a
//! fixture whose every Born pair and every (owner, grid point, neighbour)
//! triple sits at least `5h` from the nearest edge, `h` being the LARGEST
//! displacement any stencil takes. [`margins`] measures the distance to every
//! edge; [`end_margin_orientation`] rotates the base geometry (the Lebedev
//! grid is fixed in the lab frame, so a rotation re-deals the `u_j`) until
//! the margin clears the requested `5h`, and the step is then CHOSEN from the
//! measured margin (`h = min(margin/5, 1e-2)`) rather than assumed. The
//! measured margins and steps are printed by every gate.
//!
//! Two solutes (a symmetry-broken water, neutral; a distorted hydronium,
//! `+1`, which is what makes the `αβ/A_det` shape term and its chain
//! non-vacuous) in two solvents (water: hydrogen-bond table ON; hexane: OFF).

use std::cell::RefCell;
use std::path::PathBuf;

use crate::hessian::fock_geometry::{
    FOCK_GEOMETRY_FALLBACK_FD_STEP, analytic_fock_geometry_terms,
    fallback_channel_fock_geometry_term,
};
use crate::solvation::born::{
    BORN_INTEGRAL_CUTOFF, born_radii, born_radii_value, descreening_integral,
    descreening_integral_value,
};
use crate::solvation::gb::{AlpbStateT, DEFAULT_SASA_GRID, build_state, gradient};
use crate::solvation::lebedev::lebedev_grid;
use crate::solvation::model::{
    AlpbModel, p16_kernel, p16_kernel_value, shape_descriptor, shape_descriptor_gradient,
};
use crate::solvation::parameters::{RawAlpbParameters, VdwRadii, resolve_solvent_path};
use crate::solvation::sasa::{
    ACCESSIBILITY_TOLERANCE, SHELL_WIDTH, surface_areas, surface_areas_value,
};

use super::seed::{Direction, seed};
use super::{Jet, Jet2x4, richardson_arbitrated};

/// Jet variables (Cartesian direction patterns). The chains run at
/// `Jet<4, 4, 70>` (the gated object), `Jet<4, 2, 15>` (the analytic base of
/// the order-3 finite differences) and `Jet<4, 3, 35>` (the base of the
/// order-4 ones); [`chain`] takes the order and coefficient count directly.
const DIRS: usize = 4;

/// Floor below which a comparison scale is treated as vacuous.
const NON_VACUITY_FLOOR: f64 = 1.0e-11;
/// Largest step any Jet-level stencil takes (the margin search asks for
/// `5×` this; the step actually used is `min(margin/5, STEP_CAP)`).
const STEP_CAP: f64 = 1.0e-2;
/// Smallest step the gates accept before declaring the fixture unusable (a
/// central difference below this is round-off dominated).
const STEP_FLOOR: f64 = 2.0e-5;

/// The four Cartesian direction patterns, one row per atom (the fixtures have
/// three or four atoms; a fixture uses the first `nat` rows). Direction 0 is
/// a bare single-atom axis move — so the gates also pin a plain `∂/∂R`
/// column — and the other three are dense, deliberately non-symmetric
/// patterns that touch every atom and every axis.
const PATTERNS: [[[f64; 3]; 4]; DIRS] = [
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ],
    [
        [0.0, 0.3, -0.2],
        [0.7, 0.0, 0.1],
        [-0.4, 0.2, 0.0],
        [0.15, -0.35, 0.25],
    ],
    [
        [0.2, -0.5, 0.4],
        [0.0, 0.6, -0.3],
        [0.1, 0.0, 0.5],
        [-0.3, 0.2, 0.1],
    ],
    [
        [-0.3, 0.1, 0.6],
        [0.25, -0.4, 0.0],
        [0.5, 0.15, -0.2],
        [0.05, 0.45, -0.35],
    ],
];

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// One solute in one solvent, at fixed charges.
struct Fixture {
    label: String,
    positions: Vec<[f64; 3]>,
    atomic_numbers: Vec<u8>,
    charges: Vec<f64>,
    model: AlpbModel,
    solvent: &'static str,
}

fn model(solvent: &str) -> AlpbModel {
    let directory = PathBuf::from("data/parameters/solvation");
    let path = resolve_solvent_path(&directory, solvent).expect("solvent path");
    let raw = RawAlpbParameters::from_tsv(path).expect("solvent parameters");
    let radii = VdwRadii::from_directory(&directory).expect("vdW radii");
    raw.to_model(&radii, solvent).expect("model")
}

/// The C2v water of `solvation::gb`'s tests with one O–H bond stretched and
/// bent out of the mirror plane: on the symmetric geometry whole families of
/// odd mixed derivatives vanish identically and a Richardson stencil cannot
/// arbitrate an identically-zero function.
fn water_positions() -> Vec<[f64; 3]> {
    vec![
        [0.0, 0.0, -0.143225],
        [0.21, 1.489554 - 0.13, 1.136548],
        [0.0, -1.489554, 1.136548 + 0.17],
    ]
}

/// A distorted hydronium (`+1`): pyramidal, three unequal O–H bonds.
fn hydronium_positions() -> Vec<[f64; 3]> {
    vec![
        [0.0, 0.0, 0.0],
        [1.75, 0.0, 0.55],
        [-0.85, 1.55, 0.6],
        [-0.95, -1.45, 0.62],
    ]
}

fn water(solvent: &'static str) -> Fixture {
    Fixture {
        label: format!("water/{solvent}"),
        positions: water_positions(),
        atomic_numbers: vec![8, 1, 1],
        charges: vec![-0.62, 0.31, 0.31],
        model: model(solvent),
        solvent,
    }
}

fn hydronium(solvent: &'static str) -> Fixture {
    Fixture {
        label: format!("hydronium/{solvent}"),
        positions: hydronium_positions(),
        atomic_numbers: vec![8, 1, 1, 1],
        charges: vec![-0.35, 0.45, 0.45, 0.45],
        model: model(solvent),
        solvent,
    }
}

impl Fixture {
    fn nat(&self) -> usize {
        self.positions.len()
    }

    /// Per-atom radius tables the model resolves from the element.
    fn radii(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let vdw = self
            .atomic_numbers
            .iter()
            .map(|&z| self.model.vdw_radius_of(z).expect("vdw"))
            .collect();
        let descreening = self
            .atomic_numbers
            .iter()
            .map(|&z| self.model.descreening_radius_of(z).expect("descreening"))
            .collect();
        let sasa = self
            .atomic_numbers
            .iter()
            .map(|&z| self.model.sasa_radius_of(z).expect("sasa"))
            .collect();
        (vdw, descreening, sasa)
    }

    fn directions(&self) -> Vec<Direction> {
        PATTERNS
            .iter()
            .map(|pattern| Direction::Cartesian(pattern[..self.nat()].to_vec()))
            .collect()
    }

    /// `R + t·v_d`.
    fn displaced(&self, positions: &[[f64; 3]], d: usize, t: f64) -> Vec<[f64; 3]> {
        positions
            .iter()
            .zip(PATTERNS[d].iter())
            .map(|(r, v)| [r[0] + t * v[0], r[1] + t * v[1], r[2] + t * v[2]])
            .collect()
    }
}

/// `Σ_{moved, axis} field[moved][axis] · v_d[moved][axis]` for a
/// `[moved][axis]` first-derivative row.
fn contract_row(row: &[[f64; 3]], d: usize) -> f64 {
    row.iter()
        .zip(PATTERNS[d].iter())
        .map(|(g, v)| g[0] * v[0] + g[1] * v[1] + g[2] * v[2])
        .sum()
}

/// The multi-index with one unit per listed direction (repeats accumulate).
fn alpha(directions: &[usize]) -> [u8; DIRS] {
    let mut out = [0u8; DIRS];
    for &d in directions {
        out[d] += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Margins (the end-margin rule)
// ---------------------------------------------------------------------------

/// Distance of a geometry from every kink of the model, in bohr, plus the
/// accessibility statistics of the `tolsesp` truncation.
#[derive(Clone, Copy, Debug)]
struct Margins {
    /// `min |r_ij − (R_i + ρ_j)|` over both orderings of every pair (the
    /// `C¹` Born region edge).
    born_region: f64,
    /// `min |r_ij + ρ_j − R_i|` (the `C²` engulf edge).
    born_engulf: f64,
    /// `BORN_INTEGRAL_CUTOFF − max r_ij`.
    born_cutoff: f64,
    /// `min(|u_j − w|, |u_j + w|)` over every (owner, grid point, neighbour).
    sasa_shell: f64,
    /// Smallest accessibility of a RETAINED grid point (must sit well above
    /// `ACCESSIBILITY_TOLERANCE`).
    retained_min_accessibility: f64,
    /// Largest accessibility of a DROPPED, non-occluded grid point (`0` when
    /// no point is dropped by the tolerance alone).
    dropped_max_accessibility: f64,
}

impl Margins {
    /// The smallest geometric margin — what the step is chosen from.
    fn min(&self) -> f64 {
        self.born_region
            .min(self.born_engulf)
            .min(self.born_cutoff)
            .min(self.sasa_shell)
    }
}

/// Measure [`Margins`] on a geometry.
fn margins(fixture: &Fixture, positions: &[[f64; 3]], grid_size: usize) -> Margins {
    let (vdw, descreening, sasa) = fixture.radii();
    let nat = positions.len();
    let mut born_region = f64::INFINITY;
    let mut born_engulf = f64::INFINITY;
    let mut max_r = 0.0f64;
    for i in 0..nat {
        for j in 0..i {
            let r = distance(&positions[i], &positions[j]);
            max_r = max_r.max(r);
            for (own, other) in [(i, j), (j, i)] {
                born_region = born_region.min((r - (vdw[own] + descreening[other])).abs());
                born_engulf = born_engulf.min((r + descreening[other] - vdw[own]).abs());
            }
        }
    }
    let (points, _) = lebedev_grid(grid_size).expect("grid");
    let mut sasa_shell = f64::INFINITY;
    let mut retained_min = f64::INFINITY;
    let mut dropped_max = 0.0f64;
    for owner in 0..nat {
        for direction in &points {
            let probe = [
                positions[owner][0] + sasa[owner] * direction[0],
                positions[owner][1] + sasa[owner] * direction[1],
                positions[owner][2] + sasa[owner] * direction[2],
            ];
            let mut accessibility = 1.0f64;
            let mut occluded = false;
            for other in 0..nat {
                if other == owner {
                    continue;
                }
                let u = distance(&probe, &positions[other]) - sasa[other];
                sasa_shell = sasa_shell.min((u - SHELL_WIDTH).abs().min((u + SHELL_WIDTH).abs()));
                if u >= SHELL_WIDTH {
                    continue;
                }
                if u <= -SHELL_WIDTH {
                    occluded = true;
                    break;
                }
                let a1 = 3.0 / (4.0 * SHELL_WIDTH);
                let a3 = -1.0 / (4.0 * SHELL_WIDTH * SHELL_WIDTH * SHELL_WIDTH);
                accessibility *= (0.5 + (a1 + a3 * u * u) * u).clamp(0.0, 1.0);
            }
            if occluded {
                continue;
            }
            if accessibility <= ACCESSIBILITY_TOLERANCE {
                dropped_max = dropped_max.max(accessibility);
            } else {
                retained_min = retained_min.min(accessibility);
            }
        }
    }
    Margins {
        born_region,
        born_engulf,
        born_cutoff: BORN_INTEGRAL_CUTOFF - max_r,
        sasa_shell,
        retained_min_accessibility: retained_min,
        dropped_max_accessibility: dropped_max,
    }
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// Rodrigues rotation of every position about the unit `axis` by `angle`.
fn rotated(positions: &[[f64; 3]], axis: [f64; 3], angle: f64) -> Vec<[f64; 3]> {
    let (s, c) = angle.sin_cos();
    positions
        .iter()
        .map(|r| {
            let dot = axis[0] * r[0] + axis[1] * r[1] + axis[2] * r[2];
            let cross = [
                axis[1] * r[2] - axis[2] * r[1],
                axis[2] * r[0] - axis[0] * r[2],
                axis[0] * r[1] - axis[1] * r[0],
            ];
            std::array::from_fn(|k| r[k] * c + cross[k] * s + axis[k] * dot * (1.0 - c))
        })
        .collect()
}

/// The orientation of `base` with the LARGEST [`Margins::min`] over a fixed
/// set of rotations (two axes × 32 angles); refuses — naming the best margin
/// found — when none clears `needed`.
///
/// Why a search is needed at all: the 230-point grid puts ~60 points per
/// bohr of neighbour distance on every sphere, so on a random orientation the
/// closest point to one of the ~8 shell edges of a 3-atom molecule sits
/// ~5e-4 bohr from it. The margin is a property of the ORIENTATION, and the
/// gate must know it rather than assume it.
fn end_margin_orientation(
    fixture: &Fixture,
    grid_size: usize,
    needed: f64,
) -> (Vec<[f64; 3]>, Margins) {
    let axes = [normalized([1.0, 2.0, 3.0]), normalized([-2.0, 1.0, 0.5])];
    let mut best: Option<(Vec<[f64; 3]>, Margins)> = None;
    for axis in axes {
        for k in 0..32 {
            let angle = k as f64 * std::f64::consts::PI / 16.0 + 0.07;
            let candidate = rotated(&fixture.positions, axis, angle);
            let m = margins(fixture, &candidate, grid_size);
            if best.as_ref().is_none_or(|(_, b)| m.min() > b.min()) {
                best = Some((candidate, m));
            }
        }
    }
    let (positions, m) = best.expect("at least one orientation");
    assert!(
        m.min() > needed,
        "[{}] no orientation clears the end margin {needed:e}: best {m:?}",
        fixture.label
    );
    (positions, m)
}

fn normalized(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

// ---------------------------------------------------------------------------
// Error accounting
// ---------------------------------------------------------------------------

/// Worst absolute error of a gate family together with the reference range,
/// asserted relative to the family's LARGEST reference (a near-cancelling
/// mixed coefficient is then compared on the scale of the family, not of
/// itself, while the entries carrying the physics see an ordinary relative
/// tolerance).
struct GateStats {
    worst_abs: f64,
    worst_at: String,
    min_reference: f64,
    max_reference: f64,
    comparisons: usize,
    /// Structural zeros (an identically-vanishing reference): their count and
    /// the largest Jet coefficient recorded as one.
    zeros: usize,
    worst_zero: f64,
    worst_zero_at: String,
}

impl GateStats {
    fn new() -> Self {
        Self {
            worst_abs: 0.0,
            worst_at: String::new(),
            min_reference: f64::INFINITY,
            max_reference: 0.0,
            comparisons: 0,
            zeros: 0,
            worst_zero: 0.0,
            worst_zero_at: String::new(),
        }
    }

    fn record(&mut self, actual: f64, reference: f64, what: &str) {
        assert!(
            actual.is_finite() && reference.is_finite(),
            "{what}: non-finite ({actual:e} vs reference {reference:e})"
        );
        let error = (actual - reference).abs();
        if error > self.worst_abs {
            self.worst_abs = error;
            self.worst_at = what.to_string();
        }
        self.min_reference = self.min_reference.min(reference.abs());
        self.max_reference = self.max_reference.max(reference.abs());
        self.comparisons += 1;
    }

    /// A coefficient whose reference vanishes IDENTICALLY (see
    /// [`richardson`]): asserted at `finish` to be zero on the family scale.
    fn zero(&mut self, actual: f64, what: &str) {
        assert!(actual.is_finite(), "{what}: non-finite {actual:e}");
        if actual.abs() > self.worst_zero {
            self.worst_zero = actual.abs();
            self.worst_zero_at = what.to_string();
        }
        self.zeros += 1;
    }

    fn finish(&self, gate: &str, tolerance: f64) {
        assert!(
            self.comparisons > 0,
            "{gate}: no comparisons were made at all"
        );
        assert!(
            self.max_reference >= NON_VACUITY_FLOOR,
            "{gate}: largest reference {:e} is below the non-vacuity floor",
            self.max_reference
        );
        let scaled = self.worst_abs / self.max_reference;
        assert!(
            scaled <= tolerance,
            "{gate}: worst error {:e} (scaled {scaled:e}) exceeds {tolerance:e} at [{}] \
             ({} comparisons, |ref| in [{:e}, {:e}])",
            self.worst_abs,
            self.worst_at,
            self.comparisons,
            self.min_reference,
            self.max_reference
        );
        assert!(
            self.worst_zero <= 1.0e-13 * self.max_reference,
            "{gate}: structural zero at [{}] is {:e}, not zero to 1e-13 x the family scale {:e}",
            self.worst_zero_at,
            self.worst_zero,
            self.max_reference
        );
        println!(
            "{gate}: worst scaled error {scaled:e} (abs {:e} at [{}], scale {:e}, tol \
             {tolerance:e}), {} comparisons, |ref| in [{:e}, {:e}]; {} structural zeros \
             (largest {:e})",
            self.worst_abs,
            self.worst_at,
            self.max_reference,
            self.comparisons,
            self.min_reference,
            self.max_reference,
            self.zeros,
            self.worst_zero
        );
    }
}

/// Every accepted Richardson ratio must be inside the arbitration window (the
/// helper enforces it; re-asserted at the call site as design §1.6(d) asks) and
/// the range is printed, together with the number of flat acceptances (see
/// [`richardson`]), which must stay a small minority of the arbitrations.
fn report_ratios(gate: &str, ratios: &[f64], flat: usize) {
    assert!(!ratios.is_empty(), "{gate}: no Richardson arbitration ran");
    let (lo, hi) = ratios
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &r| {
            (lo.min(r), hi.max(r))
        });
    assert!(
        (3.5..=4.5).contains(&lo) && (3.5..=4.5).contains(&hi),
        "{gate}: an accepted ratio left [3.5, 4.5]: range [{lo}, {hi}]"
    );
    assert!(
        flat * 10 <= ratios.len(),
        "{gate}: {flat} flat acceptances against {} arbitrated ratios — the step is too small \
         for this fixture, not merely for a few nearly-linear quantities",
        ratios.len()
    );
    println!(
        "{gate}: Richardson convergence ratios in [{lo:.4}, {hi:.4}] over {} arbitrations \
         ({flat} flat acceptances at {FLAT_AGREEMENT:e} relative agreement)",
        ratios.len()
    );
}

/// Relative agreement of the three central differences below which an
/// arbitration refusal is a ROUND-OFF verdict, not a kink verdict (see
/// [`richardson`]).
const FLAT_AGREEMENT: f64 = 1.0e-9;

/// The arbitrated Richardson derivative of `f` at `0` with step `h`, pushing
/// the accepted ratio; `None` for a STRUCTURAL ZERO (all three central
/// differences exactly `0.0`, so the ratio is `0/0` and the arbitration
/// refuses — the caller asserts the Jet coefficient is zero instead); panics
/// with the refusal text for any other refusal, with ONE measured exception:
///
/// * **flat**: the three central differences agree to [`FLAT_AGREEMENT`]
///   relative. The `O(h²)` term is then below round-off (the step is capped
///   by the end margin at `~5e-4` bohr, and a quantity that is nearly linear
///   along the direction — `ψ_H` under the O move of the hydronium fixture,
///   whose differences agreed to 6e-10 while the ratio read 2.1 — never
///   resolves it), so the ratio is noise. The agreement itself is a STRONGER
///   kink exclusion than the ratio: a kink inside the stencil moves the
///   differences by `O(1)` of their value, not by 1e-9. The Richardson value
///   is accepted, the case is counted in `flat`, and the count is printed.
///
/// Structural zeros are real here: in the hydronium fixture the three H
/// descreening spheres lie entirely inside O's vdW sphere (`r + ρ_H < R_O`,
/// the engulf branch), so `ψ_O ≡ 0` and `R^B_O` is the constant `c₁R_O` —
/// every derivative vanishes identically, exactly as the model says.
fn richardson(
    f: impl Fn(f64) -> f64,
    h: f64,
    ratios: &RefCell<Vec<f64>>,
    flat: &RefCell<usize>,
    what: &str,
) -> Option<f64> {
    match richardson_arbitrated(f, h) {
        Ok(estimate) => {
            ratios.borrow_mut().push(estimate.ratio);
            Some(estimate.richardson)
        }
        Err(super::RichardsonError::RatioOutOfRange {
            d_h, d_h2, d_h4, ..
        }) if d_h == 0.0 && d_h2 == 0.0 && d_h4 == 0.0 => None,
        Err(super::RichardsonError::RatioOutOfRange {
            d_h, d_h2, d_h4, ..
        }) if (d_h - d_h4).abs() <= FLAT_AGREEMENT * d_h4.abs()
            && (d_h2 - d_h4).abs() <= FLAT_AGREEMENT * d_h4.abs() =>
        {
            *flat.borrow_mut() += 1;
            Some((4.0 * d_h2 - d_h) / 3.0)
        }
        Err(refusal) => panic!("{what}: {refusal}"),
    }
}

// ---------------------------------------------------------------------------
// The chain under test
// ---------------------------------------------------------------------------

/// Every Jet-valued quantity of one seeded geometry.
struct Chain<J> {
    psi: Vec<J>,
    radii: Vec<J>,
    areas: Vec<J>,
    shape: J,
    energy: J,
    potential: Vec<J>,
}

fn chain<const ORDER: usize, const N: usize>(
    fixture: &Fixture,
    positions: &[[f64; 3]],
    grid_size: usize,
) -> Chain<Jet<DIRS, ORDER, N>> {
    let seeded = seed::<DIRS, ORDER, N>(positions, None, &fixture.directions())
        .expect("Cartesian direction seed")
        .positions;
    let (vdw, descreening, sasa) = fixture.radii();
    let psi = descreening_integral_value(&seeded, &vdw, &descreening);
    let radii = born_radii_value(
        &psi,
        &vdw,
        fixture.model.born_offset,
        fixture.model.born_scale,
    );
    let areas = surface_areas_value(&seeded, &sasa, grid_size).expect("areas");
    let shape = shape_descriptor(&seeded, &vdw).expect("shape");
    let state: AlpbStateT<Jet<DIRS, ORDER, N>> =
        build_state(&fixture.model, &seeded, &fixture.atomic_numbers, grid_size).expect("state");
    let energy = state.energy(&fixture.charges);
    let potential = state.charge_potential(&fixture.charges);
    Chain {
        psi,
        radii,
        areas,
        shape,
        energy,
        potential,
    }
}

/// The hand-written first derivatives at a geometry, contracted on direction
/// `d`: one entry per quantity in the order [`Quantity::all`] lists them.
fn hand_first(fixture: &Fixture, positions: &[[f64; 3]], grid_size: usize, d: usize) -> Vec<f64> {
    let (vdw, descreening, sasa) = fixture.radii();
    let psi = descreening_integral(positions, &vdw, &descreening);
    let radii = born_radii(
        &psi,
        &vdw,
        fixture.model.born_offset,
        fixture.model.born_scale,
    );
    let areas = surface_areas(positions, &sasa, grid_size).expect("areas");
    let shape = shape_descriptor_gradient(positions, &vdw).expect("shape gradient");
    let energy = gradient(
        &fixture.model,
        positions,
        &fixture.atomic_numbers,
        &fixture.charges,
        grid_size,
    )
    .expect("fixed-charge gradient");
    let nat = positions.len();
    let mut out = Vec::new();
    for i in 0..nat {
        out.push(contract_row(&psi.dpsi[i], d));
    }
    for i in 0..nat {
        out.push(contract_row(&radii.dradii[i], d));
    }
    for i in 0..nat {
        let row: Vec<_> = (0..nat).map(|j| areas.derivative(i, j)).collect();
        out.push(contract_row(&row, d));
    }
    out.push(contract_row(&shape, d));
    out.push(contract_row(&energy, d));
    out
}

/// The quantities gated at orders 1–2 (those with a hand-written first
/// derivative), in the order [`hand_first`] emits them.
#[derive(Clone, Copy, Debug)]
enum Quantity {
    Psi(usize),
    Radius(usize),
    Area(usize),
    Shape,
    Energy,
}

impl Quantity {
    fn all(nat: usize) -> Vec<Quantity> {
        let mut out = Vec::new();
        out.extend((0..nat).map(Quantity::Psi));
        out.extend((0..nat).map(Quantity::Radius));
        out.extend((0..nat).map(Quantity::Area));
        out.push(Quantity::Shape);
        out.push(Quantity::Energy);
        out
    }

    fn jet<J: Copy>(self, chain: &Chain<J>) -> J {
        match self {
            Quantity::Psi(i) => chain.psi[i],
            Quantity::Radius(i) => chain.radii[i],
            Quantity::Area(i) => chain.areas[i],
            Quantity::Shape => chain.shape,
            Quantity::Energy => chain.energy,
        }
    }
}

/// The quantities gated at orders 3–4 (read from the second/third-order
/// Jet chains): the energy, the potential on atom 0, and the three
/// intermediates that localize a failure.
#[derive(Clone, Copy, Debug)]
enum HighQuantity {
    Energy,
    Potential(usize),
    Radius(usize),
    Area(usize),
    Shape,
}

impl HighQuantity {
    const ALL: [HighQuantity; 5] = [
        HighQuantity::Energy,
        HighQuantity::Potential(0),
        HighQuantity::Radius(0),
        HighQuantity::Area(0),
        HighQuantity::Shape,
    ];

    fn jet<J: Copy>(self, chain: &Chain<J>) -> J {
        match self {
            HighQuantity::Energy => chain.energy,
            HighQuantity::Potential(i) => chain.potential[i],
            HighQuantity::Radius(i) => chain.radii[i],
            HighQuantity::Area(i) => chain.areas[i],
            HighQuantity::Shape => chain.shape,
        }
    }
}

/// The step the Jet-level gates use on a fixture: chosen from the measured
/// margin, capped, and refused below the round-off floor.
fn step_from(margins: &Margins, label: &str) -> f64 {
    let h = (margins.min() / 5.0).min(STEP_CAP);
    assert!(
        h >= STEP_FLOOR,
        "[{label}] the end margin {:e} leaves a step {h:e} below the round-off floor",
        margins.min()
    );
    println!(
        "[{label}] margins: Born region {:.3e}, engulf {:.3e}, cutoff {:.3e}, SASA shell \
         {:.3e} bohr; retained accessibility >= {:.3e}, dropped <= {:.3e}; step h = {h:.3e} \
         (5h = {:.3e} < margin {:.3e})",
        margins.born_region,
        margins.born_engulf,
        margins.born_cutoff,
        margins.sasa_shell,
        margins.retained_min_accessibility,
        margins.dropped_max_accessibility,
        5.0 * h,
        margins.min()
    );
    assert!(
        margins.retained_min_accessibility > 10.0 * ACCESSIBILITY_TOLERANCE,
        "[{label}] a retained grid point sits within a factor 10 of the tolsesp truncation \
         ({:e})",
        margins.retained_min_accessibility
    );
    h
}

/// The fixtures every Jet-level gate runs on.
fn fixtures() -> Vec<Fixture> {
    vec![water("water"), hydronium("water"), hydronium("hexane")]
}

// ---------------------------------------------------------------------------
// Gate 6 — value coefficients vs the f64 chain
// ---------------------------------------------------------------------------

#[test]
fn gate6_jet_value_coefficients_agree_with_the_f64_chain() {
    let grid = DEFAULT_SASA_GRID;
    for fixture in fixtures() {
        let jet = chain::<4, 70>(&fixture, &fixture.positions, grid);
        let f64_state: AlpbStateT<f64> = build_state(
            &fixture.model,
            &fixture.positions,
            &fixture.atomic_numbers,
            grid,
        )
        .expect("f64 state");
        let mut worst_ulps = 0.0f64;
        let mut differing = 0usize;
        let mut check = |what: &str, jet_value: f64, reference: f64| {
            let ulp = if reference == 0.0 {
                f64::MIN_POSITIVE
            } else {
                f64::EPSILON * reference.abs()
            };
            let ulps = (jet_value - reference).abs() / ulp;
            // MEASURED 28 ulp on the water/water energy: every Jet division
            // (`a·b⁻¹`, at most one rounding each) in the Born, P16 and
            // operator chains lands in the value coefficient, and the energy
            // sums nine such operator elements. Bound at 2× the measurement.
            assert!(
                ulps <= 64.0,
                "[{}] {what}: Jet value coefficient {jet_value:e} is {ulps} ulp from the f64 \
                 chain {reference:e}",
                fixture.label
            );
            worst_ulps = worst_ulps.max(ulps);
            if ulps > 0.0 {
                differing += 1;
            }
        };
        for i in 0..fixture.nat() {
            check(
                &format!("born_radii[{i}]"),
                jet.radii[i].value(),
                f64_state.born_radii[i],
            );
            check(
                &format!("area[{i}]"),
                jet.areas[i].value(),
                f64_state.surface_area[i],
            );
        }
        check("shape", jet.shape.value(), f64_state.shape);
        check(
            "energy",
            jet.energy.value(),
            f64_state.energy(&fixture.charges),
        );
        println!(
            "[{}] gate 6: Jet value coefficients within {worst_ulps} ulp of the f64 chain \
             ({differing} entries differ at all)",
            fixture.label
        );
    }
}

// ---------------------------------------------------------------------------
// Gate 1 — order 1 vs the hand-written first derivatives
// ---------------------------------------------------------------------------

#[test]
fn gate1_first_order_matches_the_hand_written_derivatives() {
    let grid = DEFAULT_SASA_GRID;
    for fixture in fixtures() {
        let nat = fixture.nat();
        let jet = chain::<4, 70>(&fixture, &fixture.positions, grid);
        let mut stats = GateStats::new();
        for d in 0..DIRS {
            let hand = hand_first(&fixture, &fixture.positions, grid, d);
            for (k, quantity) in Quantity::all(nat).into_iter().enumerate() {
                stats.record(
                    quantity.jet(&jet).gradient()[d],
                    hand[k],
                    &format!("{} {quantity:?} d{d}", fixture.label),
                );
            }
        }
        stats.finish(&format!("[{}] gate 1 (order 1)", fixture.label), 1.0e-12);
    }

    // The P16 pair kernel on its own, seeded in `(r, ab)`.
    let mut stats = GateStats::new();
    for &(r, ab) in &[(1.5, 2.0), (4.0, 3.1), (0.2, 2.5), (12.0, 1.8)] {
        let jet = p16_kernel_value(Jet2x4::variable(r, 0), Jet2x4::variable(ab, 1));
        let (_, d_r, d_ab) = p16_kernel(r, ab);
        stats.record(jet.gradient()[0], d_r, &format!("p16 dr at ({r}, {ab})"));
        stats.record(jet.gradient()[1], d_ab, &format!("p16 dab at ({r}, {ab})"));
    }
    stats.finish("[p16] gate 1 (order 1)", 1.0e-12);
}

// ---------------------------------------------------------------------------
// Gate 2 — order 2 vs Richardson of the hand-written first derivatives
// ---------------------------------------------------------------------------

#[test]
fn gate2_second_order_matches_richardson_of_the_hand_written_first() {
    let grid = DEFAULT_SASA_GRID;
    for fixture in fixtures() {
        let nat = fixture.nat();
        let (positions, margins) = end_margin_orientation(&fixture, grid, 5.0 * STEP_FLOOR);
        let h = step_from(&margins, &fixture.label);
        let jet = chain::<4, 70>(&fixture, &positions, grid);
        let ratios = RefCell::new(Vec::new());
        let flat = RefCell::new(0usize);
        let mut stats = GateStats::new();
        for e in 0..DIRS {
            for d in 0..DIRS {
                for (k, quantity) in Quantity::all(nat).into_iter().enumerate() {
                    let what = format!("{} {quantity:?} d{d} e{e}", fixture.label);
                    let actual = quantity.jet(&jet).hessian()[d][e];
                    match richardson(
                        |t| hand_first(&fixture, &fixture.displaced(&positions, e, t), grid, d)[k],
                        h,
                        &ratios,
                        &flat,
                        &what,
                    ) {
                        Some(reference) => stats.record(actual, reference, &what),
                        None => stats.zero(actual, &what),
                    }
                }
            }
        }
        stats.finish(&format!("[{}] gate 2 (order 2)", fixture.label), 1.0e-7);
        report_ratios(
            &format!("[{}] gate 2", fixture.label),
            &ratios.borrow(),
            *flat.borrow(),
        );
    }

    // P16 second order against Richardson of its hand-written first
    // derivatives (`∂²f/∂r²`, `∂²f/∂r∂ab`, `∂²f/∂ab²`).
    let ratios = RefCell::new(Vec::new());
    let flat = RefCell::new(0usize);
    let mut stats = GateStats::new();
    for &(r, ab) in &[(1.5, 2.0), (4.0, 3.1), (0.2, 2.5), (12.0, 1.8)] {
        let jet = p16_kernel_value(Jet2x4::variable(r, 0), Jet2x4::variable(ab, 1));
        let hessian = jet.hessian();
        let d_rr = richardson(
            |t| p16_kernel(r + t, ab).1,
            1.0e-2,
            &ratios,
            &flat,
            "p16 rr",
        )
        .expect("p16 rr is not a structural zero");
        let d_rab = richardson(
            |t| p16_kernel(r, ab + t).1,
            1.0e-2,
            &ratios,
            &flat,
            "p16 r,ab",
        )
        .expect("p16 r,ab is not a structural zero");
        let d_abab = richardson(
            |t| p16_kernel(r, ab + t).2,
            1.0e-2,
            &ratios,
            &flat,
            "p16 ab,ab",
        )
        .expect("p16 ab,ab is not a structural zero");
        stats.record(hessian[0][0], d_rr, &format!("p16 rr at ({r}, {ab})"));
        stats.record(hessian[0][1], d_rab, &format!("p16 r,ab at ({r}, {ab})"));
        stats.record(hessian[1][1], d_abab, &format!("p16 ab,ab at ({r}, {ab})"));
    }
    stats.finish("[p16] gate 2 (order 2)", 1.0e-7);
    report_ratios("[p16] gate 2", &ratios.borrow(), *flat.borrow());
}

// ---------------------------------------------------------------------------
// Gate 3 — order 3 vs Richardson of the Jet's analytic second order
// ---------------------------------------------------------------------------

#[test]
fn gate3_third_order_matches_richardson_of_the_analytic_second() {
    let grid = DEFAULT_SASA_GRID;
    for fixture in fixtures() {
        let (positions, margins) = end_margin_orientation(&fixture, grid, 5.0 * STEP_FLOOR);
        let h = step_from(&margins, &fixture.label);
        let jet = chain::<4, 70>(&fixture, &positions, grid);
        let ratios = RefCell::new(Vec::new());
        let flat = RefCell::new(0usize);
        let mut stats = GateStats::new();
        for quantity in HighQuantity::ALL {
            for d in 0..DIRS {
                for e in d..DIRS {
                    for f in e..DIRS {
                        let what = format!("{} {quantity:?} ({d},{e},{f})", fixture.label);
                        let actual = quantity
                            .jet(&jet)
                            .derivative(&alpha(&[d, e, f]))
                            .expect("order 3 coefficient");
                        match richardson(
                            |t| {
                                let displaced = chain::<2, 15>(
                                    &fixture,
                                    &fixture.displaced(&positions, f, t),
                                    grid,
                                );
                                quantity.jet(&displaced).hessian()[d][e]
                            },
                            h,
                            &ratios,
                            &flat,
                            &what,
                        ) {
                            Some(reference) => stats.record(actual, reference, &what),
                            None => stats.zero(actual, &what),
                        }
                    }
                }
            }
        }
        stats.finish(&format!("[{}] gate 3 (order 3)", fixture.label), 1.0e-7);
        report_ratios(
            &format!("[{}] gate 3", fixture.label),
            &ratios.borrow(),
            *flat.borrow(),
        );
    }
}

// ---------------------------------------------------------------------------
// Gate 4 — order 4 vs Richardson of the Jet's analytic third order
// ---------------------------------------------------------------------------

#[test]
fn gate4_fourth_order_matches_richardson_of_the_analytic_third() {
    let grid = DEFAULT_SASA_GRID;
    for fixture in fixtures() {
        let (positions, margins) = end_margin_orientation(&fixture, grid, 5.0 * STEP_FLOOR);
        let h = step_from(&margins, &fixture.label);
        let jet = chain::<4, 70>(&fixture, &positions, grid);
        let ratios = RefCell::new(Vec::new());
        let flat = RefCell::new(0usize);
        let mut stats = GateStats::new();
        for quantity in HighQuantity::ALL {
            for d in 0..DIRS {
                for e in d..DIRS {
                    for f in e..DIRS {
                        for g in f..DIRS {
                            let what = format!("{} {quantity:?} ({d},{e},{f},{g})", fixture.label);
                            let actual = quantity
                                .jet(&jet)
                                .derivative(&alpha(&[d, e, f, g]))
                                .expect("order 4 coefficient");
                            match richardson(
                                |t| {
                                    let displaced = chain::<3, 35>(
                                        &fixture,
                                        &fixture.displaced(&positions, g, t),
                                        grid,
                                    );
                                    quantity
                                        .jet(&displaced)
                                        .derivative(&alpha(&[d, e, f]))
                                        .expect("order 3 coefficient")
                                },
                                h,
                                &ratios,
                                &flat,
                                &what,
                            ) {
                                Some(reference) => stats.record(actual, reference, &what),
                                None => stats.zero(actual, &what),
                            }
                        }
                    }
                }
            }
        }
        stats.finish(&format!("[{}] gate 4 (order 4)", fixture.label), 1.0e-5);
        report_ratios(
            &format!("[{}] gate 4", fixture.label),
            &ratios.borrow(),
            *flat.borrow(),
        );
    }
}

// ---------------------------------------------------------------------------
// Gate 5 — the analytic `charge.alpb` F_R row vs the FD row it replaces (the ALPB analytic row)
// ---------------------------------------------------------------------------

/// The converged solvated SCF state of a fixture at `positions`, with the
/// derivative buffers the analytic `F_R` needs.
fn solvated_state(
    fixture: &Fixture,
    positions: &[[f64; 3]],
    total_charge: i32,
) -> (
    crate::calculator::GxtbCalculator,
    crate::molecule::Molecule,
    crate::integrals::GeneratedScfOptions,
    crate::integrals::GeneratedScfState,
) {
    use crate::molecule::{Atom, Molecule};
    let calculator = crate::calculator::GxtbCalculator::new(
        crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters"),
    );
    let atoms = fixture
        .atomic_numbers
        .iter()
        .zip(positions.iter())
        .map(|(&atomic_number, &position)| Atom {
            atomic_number,
            position,
        })
        .collect();
    let molecule = Molecule::new(atoms, total_charge).expect("molecule");
    let mut options = crate::integrals::GeneratedScfOptions::default();
    options.solvation = Some(
        crate::solvation::SolvationRequest::from_solvent_name("data/parameters", fixture.solvent)
            .expect("solvation request"),
    );
    options.include_derivative_buffers = true;
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    let generated = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("solvated SCF state");
    (calculator, molecule, options, generated)
}

/// The FD row's step for gate 5. The production `charge.alpb` FD row ran at
/// `FOCK_GEOMETRY_FALLBACK_FD_STEP = 1e-3`; on a real molecule no orientation
/// clears a `5e-3` margin from ~1400 grid-point/neighbour edges, and that is
/// exactly the "SASA `C¹` floor" the row carried. The gate therefore
/// references an FD row at `1e-4` on an orientation that DOES clear `5e-4`,
/// and prints the production-step comparison alongside for the record.
const GATE5_FD_STEP: f64 = 1.0e-4;

#[test]
fn gate5_analytic_alpb_fock_geometry_row_matches_the_fd_row() {
    let grid = DEFAULT_SASA_GRID;
    for (fixture, total_charge) in [
        (water("water"), 0),
        (hydronium("water"), 1),
        (hydronium("hexane"), 1),
    ] {
        let (positions, margins) = end_margin_orientation(&fixture, grid, 5.0 * GATE5_FD_STEP);
        println!(
            "[{}] gate 5 margins: Born region {:.3e}, engulf {:.3e}, SASA shell {:.3e} bohr \
             (5h = {:.1e})",
            fixture.label,
            margins.born_region,
            margins.born_engulf,
            margins.sasa_shell,
            5.0 * GATE5_FD_STEP
        );
        let (calculator, molecule, options, generated) =
            solvated_state(&fixture, &positions, total_charge);
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let ndof = 3 * molecule.len();
        let mut worst = 0.0f64;
        let mut worst_production_step = 0.0f64;
        let mut scale = 0.0f64;
        for coordinate in 0..ndof {
            let terms = analytic_fock_geometry_terms(
                &calculator,
                &molecule,
                &options,
                &generated,
                &density,
                coordinate,
                None,
            )
            .expect("analytic F_R terms");
            let analytic = &terms
                .iter()
                .find(|(name, _)| *name == "charge.alpb")
                .expect("the analytic charge.alpb row")
                .1;
            let reference = fallback_channel_fock_geometry_term(
                &calculator,
                &molecule,
                &options,
                &density,
                coordinate,
                GATE5_FD_STEP,
                "charge.alpb",
            )
            .expect("FD charge.alpb row");
            let production = fallback_channel_fock_geometry_term(
                &calculator,
                &molecule,
                &options,
                &density,
                coordinate,
                FOCK_GEOMETRY_FALLBACK_FD_STEP,
                "charge.alpb",
            )
            .expect("FD charge.alpb row at the production step");
            for i in 0..analytic.nrows() {
                for j in 0..analytic.ncols() {
                    worst = worst.max((analytic[(i, j)] - reference[(i, j)]).abs());
                    worst_production_step =
                        worst_production_step.max((analytic[(i, j)] - production[(i, j)]).abs());
                    scale = scale.max(reference[(i, j)].abs());
                }
            }
        }
        println!(
            "[{}] gate 5: analytic charge.alpb F_R vs FD row at 1e-4: {worst:.3e} Eh/bohr^2 \
             (max |row| {scale:.3e}); vs the production-step FD row at 1e-3: \
             {worst_production_step:.3e}",
            fixture.label
        );
        assert!(
            scale > 1.0e-4,
            "[{}] gate 5 is vacuous: max |F_R| = {scale:.3e}",
            fixture.label
        );
        assert!(
            worst <= 1.0e-5,
            "[{}] analytic charge.alpb F_R row vs the FD row: {worst:.3e} Eh/bohr^2 exceeds \
             the 1e-5 SASA C1 floor",
            fixture.label
        );
    }
}

// ---------------------------------------------------------------------------
// Gate 7 — the analytic frozen-P ALPB Hessian block vs the FD row it
// replaces (development record §4 class B, "ALPB/CPCM Hessian rows")
// ---------------------------------------------------------------------------

#[test]
fn gate7_analytic_frozen_alpb_block_matches_the_fd_row() {
    use crate::hessian::frozen_alpb_molecular::{
        alpb_frozen_density_hessian_analytic, alpb_frozen_density_hessian_fd,
    };
    use crate::hessian::overlap::RawOverlapHessianContext;

    let grid = DEFAULT_SASA_GRID;
    for (fixture, total_charge) in [(water("water"), 0), (hydronium("hexane"), 1)] {
        let (positions, margins) = end_margin_orientation(&fixture, grid, 5.0 * GATE5_FD_STEP);
        let (calculator, molecule, options, generated) =
            solvated_state(&fixture, &positions, total_charge);
        let request = options.solvation.clone().expect("request");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let context = RawOverlapHessianContext::build(
            calculator.parameters(),
            &molecule,
            &options,
            GATE5_FD_STEP,
        )
        .expect("overlap Hessian context");
        let analytic = alpb_frozen_density_hessian_analytic(
            &molecule, &generated, &context, &density, &request,
        )
        .expect("analytic frozen ALPB block");
        let reference = alpb_frozen_density_hessian_fd(
            &calculator,
            &molecule,
            &options,
            &density,
            GATE5_FD_STEP,
        )
        .expect("FD frozen ALPB block");
        let production_step = alpb_frozen_density_hessian_fd(
            &calculator,
            &molecule,
            &options,
            &density,
            crate::hessian::fock_geometry::FOCK_GEOMETRY_FALLBACK_FD_STEP,
        )
        .expect("FD frozen ALPB block at the production step");
        let n = analytic.nrows();
        let mut worst = 0.0f64;
        let mut worst_production_step = 0.0f64;
        let mut scale = 0.0f64;
        let mut antisymmetry = 0.0f64;
        for a in 0..n {
            for b in 0..n {
                worst = worst.max((analytic[(a, b)] - reference[(a, b)]).abs());
                worst_production_step =
                    worst_production_step.max((analytic[(a, b)] - production_step[(a, b)]).abs());
                scale = scale.max(reference[(a, b)].abs());
                antisymmetry = antisymmetry.max((analytic[(a, b)] - analytic[(b, a)]).abs());
            }
        }
        println!(
            "[{}] gate 7: analytic frozen ALPB block vs FD row at 1e-4: {worst:.3e} Eh/bohr^2 \
             (max |block| {scale:.3e}, antisymmetry {antisymmetry:.3e}, SASA shell margin \
             {:.3e}); vs the production-step FD row at 1e-3: {worst_production_step:.3e}",
            fixture.label, margins.sasa_shell
        );
        assert!(
            scale > 1.0e-4,
            "[{}] gate 7 is vacuous: max |block| = {scale:.3e}",
            fixture.label
        );
        assert!(
            antisymmetry <= 1.0e-10,
            "[{}] the analytic block is not symmetric to rounding: {antisymmetry:.3e}",
            fixture.label
        );
        assert!(
            worst <= 1.0e-5,
            "[{}] analytic frozen ALPB block vs the FD row: {worst:.3e} Eh/bohr^2 exceeds the \
             1e-5 SASA C1 floor",
            fixture.label
        );
    }
}

// ---------------------------------------------------------------------------
// Gate 8 — solvated analytic Raman (the lifted §11b (ii) refusal) vs the
// geometry-difference route it used to fall back to
// ---------------------------------------------------------------------------

/// `dα/dR` in ALPB water (analytic: the `charge.alpb` `F_R` column plus the
/// ALPB kernel-geometry channel) vs the FD-α route at `1e-4` and `5e-5` on an
/// end-margin orientation, element-wise Richardson, `1e-4` relative on
/// `|dα/dR| > 1e-3` — the gas-phase gate (d) of `response::raman` transposed
/// to solution, with the step shrunk so the stencil clears the SASA edges.
#[test]
fn gate8_solvated_analytic_raman_matches_the_geometry_difference_route() {
    use crate::response::raman::analytic_raman_tensor;
    use crate::vibrational::dalpha_from_displaced_polarizabilities;

    let grid = DEFAULT_SASA_GRID;
    let fixture = water("water");
    let step = 1.0e-4;
    let (positions, margins) = end_margin_orientation(&fixture, grid, 5.0 * step);
    let (calculator, molecule, options, _) = solvated_state(&fixture, &positions, 0);
    let analytic = analytic_raman_tensor(&calculator, &molecule, &options)
        .expect("analytic Raman in ALPB water (lifted by the generic solvation value paths)");
    assert!(analytic.converged, "every solve converged");
    let ndof = 3 * molecule.len();
    let fd_h = dalpha_from_displaced_polarizabilities(&calculator, &molecule, &options, step)
        .expect("FD dα/dR at h");
    let fd_h2 =
        dalpha_from_displaced_polarizabilities(&calculator, &molecule, &options, 0.5 * step)
            .expect("FD dα/dR at h/2");
    let mut scale = 0.0f64;
    let mut worst_rel = 0.0f64;
    let mut worst_abs = 0.0f64;
    let mut sum_rule = 0.0f64;
    for coordinate in 0..ndof {
        for a in 0..3 {
            for b in 0..3 {
                let reference = (4.0 * fd_h2[coordinate][a][b] - fd_h[coordinate][a][b]) / 3.0;
                let actual = analytic.dalpha_dr[coordinate][a][b];
                assert!(actual.is_finite() && reference.is_finite());
                scale = scale.max(reference.abs());
                let delta = (actual - reference).abs();
                worst_abs = worst_abs.max(delta);
                if reference.abs() > 1.0e-3 {
                    worst_rel = worst_rel.max(delta / reference.abs());
                }
            }
        }
    }
    for gamma in 0..3 {
        for a in 0..3 {
            for b in 0..3 {
                let sum: f64 = (0..molecule.len())
                    .map(|atom| analytic.dalpha_dr[3 * atom + gamma][a][b])
                    .sum();
                sum_rule = sum_rule.max(sum.abs());
            }
        }
    }
    println!(
        "[{}] gate 8: solvated analytic dα/dR vs Richardson FD (1e-4, 5e-5): worst relative \
         {worst_rel:.3e} on |dα/dR| > 1e-3, worst absolute {worst_abs:.3e} (max |dα/dR| \
         {scale:.3e}); translational sum rule {sum_rule:.3e}; SASA shell margin {:.3e}",
        fixture.label, margins.sasa_shell
    );
    assert!(
        scale > 1.0e-2,
        "gate 8 is vacuous: max |dα/dR| = {scale:.3e}"
    );
    assert!(
        worst_rel <= 1.0e-4,
        "solvated analytic Raman vs the geometry-difference route: {worst_rel:.3e} relative"
    );
    assert!(
        sum_rule <= 1.0e-6,
        "solvated dα/dR violates the translational sum rule by {sum_rule:.3e}"
    );
}
