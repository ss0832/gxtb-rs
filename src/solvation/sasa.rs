// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Solvent-accessible surface area by smoothed Lebedev quadrature.
//!
//! Each atom carries a sphere of radius `R_vdw + R_probe`. A grid point on that
//! sphere is "accessible" to the extent that it lies outside every neighbour's
//! sphere, and the indicator is SMOOTHED over a shell of width `w = 0.3 Å`
//! (Im, Lee and Brooks, *J. Comput. Chem.* **2003**, 24, 1691) so the area and
//! its gradient are continuous as atoms move:
//!
//! ```text
//!   u_j    = |x_p − r_j| − R^sasa_j                    (∈ (−w, w) in the shell)
//!   s_j    = ½ + (3/(4w))·u_j − u_j³/(4w³)             clamped to [0,1]
//!   A_p    = Π_j s_j                                   (0 well inside, 1 well outside)
//! ```
//!
//! # What this returns, and the 4π that is NOT here
//!
//! The Lebedev weights are normalized to 1, so the quadrature returns the
//! sphere AVERAGE — i.e. area/4π, in bohr². The `4π` lives in the surface
//! tension parameter instead (`gamscale · 4π · 1e-5`). Both ends say so,
//! because applying it twice is the obvious bug and produces an energy wrong by
//! a factor of ~12 with no other symptom.
//!
//! # Generic value path (the generic solvation value paths, design §1.3)
//! `surface_areas` returns the areas together with the hand-written
//! `darea`, so under the value-path twin rule the generic
//! quadrature is the twin `surface_areas_value` (`<T: Scalar>`; both are
//! crate-private, so named rather than linked), bit-identical
//! to `surface_areas(..).area` at `T = f64` on a 1000-geometry grid
//! (`twin_gates`). Its guards, in the order the point loop meets them
//! (design §1.2; audited in `crate::jet::kink_audit`):
//!
//! * the neighbour list `|r_i − r_j| < 2(w + R_max) + 2 Å` is a fixed SET
//!   decided at the base point, and it is EXACT: a probe point interacts with
//!   a neighbour only inside `R_i + R_j + w`, which the cutoff exceeds by the
//!   2 Å margin plus `w`, so no interacting pair is ever dropped;
//! * `|x_p − r_j| ≥ R_j + w` (factor exactly 1) and `≤ R_j − w` (point fully
//!   occluded) are the two edges of the smoothing shell — MODEL kinks, `C¹`:
//!   `s(±w) ∈ {1, 0}` with `s'(±w) = 0`, so the area is `C¹` there and its
//!   second derivative jumps. Gate fixtures keep every `|u_j ∓ w| > 5h`;
//! * the `[0, 1]` clamp of `s_j` is a no-op inside the shell (the cubic is
//!   monotone on `(−w, w)`) and is kept for bit-identity only;
//! * `s_j < f64::MIN_POSITIVE` is a numerical guard (constant branch);
//! * Positive accessibility products are retained, including values below
//!   `1e-6`. A hard cutoff there would introduce a discontinuity in both the
//!   area and its gradient. Fully occluded points contribute zero.

use crate::jet::{LhsOps, Scalar};
use crate::solvation::lebedev::lebedev_grid;

/// Smoothing shell half-width (0.3 Å in bohr). `pub(crate)` so the generic solvation value paths gate
/// slice can measure its fixtures' distance from the shell edges.
pub(crate) const SHELL_WIDTH: f64 = 0.3 * crate::solvation::model::ANGSTROM_TO_BOHR;
/// Historical accessibility cutoff, retained for diagnostic fixture statistics.
/// Production area and derivative paths no longer discard positive products.
#[cfg(test)]
pub(crate) const ACCESSIBILITY_TOLERANCE: f64 = 1.0e-6;
/// Extra margin on the neighbour cutoff (2 Å in bohr).
const NEIGHBOUR_MARGIN: f64 = 2.0 * crate::solvation::model::ANGSTROM_TO_BOHR;

/// The switching-cubic coefficients `a₁ = 3/(4w)` and `a₃ = −1/(4w³)` of the
/// production loop, as `const`s so the generic twin can use them without an
/// `f64 * f64` product inside the `LhsOps` scope (design §1.2). Const
/// evaluation is the same correctly-rounded IEEE arithmetic as the run-time
/// `let a1 = …` of [`surface_areas`], in the same operation order.
const A1: f64 = 3.0 / (4.0 * SHELL_WIDTH);
/// See [`A1`].
const A3: f64 = -1.0 / (4.0 * SHELL_WIDTH * SHELL_WIDTH * SHELL_WIDTH);

// ---------------------------------------------------------------------------
// `f64`-only pieces of the generic twin (design §1.2 `LhsOps` trap): NON-generic
// `#[inline(always)]` helpers in the EXACT operation order of `surface_areas`.
// ---------------------------------------------------------------------------

/// `(2(w + R_max) + margin)²` — the neighbour-list cutoff, squared.
#[inline(always)]
fn neighbour_cutoff_squared(widest: f64) -> f64 {
    let neighbour_cutoff = 2.0 * (SHELL_WIDTH + widest) + NEIGHBOUR_MARGIN;
    neighbour_cutoff * neighbour_cutoff
}

/// `radius * direction[axis]` — the probe point's offset from its owner.
#[inline(always)]
fn probe_offset(radius: f64, direction: f64) -> f64 {
    radius * direction
}

/// `(R_j + w)²` — the outer shell edge, squared.
#[inline(always)]
fn outer_squared(other_radius: f64) -> f64 {
    let outer = other_radius + SHELL_WIDTH;
    outer * outer
}

/// `(R_j − w)²` — the inner shell edge, squared.
#[inline(always)]
fn inner_squared(other_radius: f64) -> f64 {
    let inner = other_radius - SHELL_WIDTH;
    inner * inner
}

/// `grid_weight * weight_scale` — the point's quadrature weight before the
/// accessibility factor.
#[inline(always)]
fn point_weight(grid_weight: f64, weight_scale: f64) -> f64 {
    grid_weight * weight_scale
}

/// Per-atom surface areas and their geometry derivatives.
pub(crate) struct SurfaceAreas {
    /// `area[i]` = surface area / 4π (bohr²).
    ///
    /// Since the generic solvation value paths the SCF-path VALUE comes from the generic twin
    /// [`surface_areas_value`] (which `gb::build_state` calls) and the twin gate
    /// pins the two bit for bit. This field is NOT test-only for all that: the
    /// non-variational ALPB/CDS surface energy in `gb` reads it directly
    /// (`hbond`, `tension * area`, and the reported `surface_area`), so it needs
    /// no `dead_code` exemption — an earlier one here claimed the opposite.
    pub area: Vec<f64>,
    rows: Vec<AreaGradient>,
}

/// Cartesian derivatives of one surface area (bohr). The diagonal term
/// follows the motion of the grid centre; each other entry belongs to an
/// atom that intersects its smoothing shell.
/// See [axtb SurfaceDeriv](https://github.com/atomsforhumanity/axtb/blob/65d0f64a9a8211f73b0738ff908b7a414975f50b/crates/solvation/src/sasa.rs).
struct AreaGradient {
    centre: [f64; 3],
    neighbours: Vec<(usize, [f64; 3])>,
}

impl SurfaceAreas {
    pub(crate) fn add_area_gradient(&self, owner: usize, factor: f64, gradient: &mut [[f64; 3]]) {
        let row = &self.rows[owner];
        for (entry, value) in gradient[owner].iter_mut().zip(row.centre) { *entry += factor * value; }
        for &(other, derivative) in &row.neighbours {
            for (entry, value) in gradient[other].iter_mut().zip(derivative) { *entry += factor * value; }
        }
    }

    #[cfg(test)]
    pub(crate) fn derivative(&self, owner: usize, other: usize) -> [f64; 3] {
        let row = &self.rows[owner];
        if owner == other { return row.centre; }
        row.neighbours.binary_search_by_key(&other, |&(index, _)| index)
            .map_or([0.0; 3], |slot| row.neighbours[slot].1)
    }
}

/// The exposed-sphere weight `∫_{R−w}^{R+w} r²(a₁ + 3a₃(r−R)²) dr`.
///
/// Analytically this is `R² + w²/5`, but the literal antiderivative form is
/// kept so the code can be read against the Fortran line by line — the two
/// differ only in rounding, and the closed form is stated here so a reader does
/// not have to derive it to sanity-check a value.
fn exposed_weight(radius: f64) -> f64 {
    let a3 = -1.0 / (4.0 * SHELL_WIDTH * SHELL_WIDTH * SHELL_WIDTH);
    let antiderivative = |r: f64| {
        (0.25 / SHELL_WIDTH + 3.0 * a3 * (0.2 * r * r - 0.5 * r * radius + radius * radius / 3.0))
            * r
            * r
            * r
    };
    antiderivative(radius + SHELL_WIDTH) - antiderivative(radius - SHELL_WIDTH)
}

// Keep the accessibility mantissa normal during accumulation. Restoring
// powers of two after multiplying the area or derivative preserves each
// representable contribution, even when the bare product rounds to zero.
const ACCESSIBILITY_SHIFT_UP: f64 = f64::from_bits(0x4ff0_0000_0000_0000); // 2^256
const ACCESSIBILITY_SHIFT_DOWN: f64 = f64::from_bits(0x2ff0_0000_0000_0000); // 2^-256

struct ScaledAccessibility<T> {
    mantissa: T,
    shifts: usize,
}

impl<T: Scalar> ScaledAccessibility<T>
where
    f64: LhsOps<T>,
{
    fn new() -> Self {
        Self { mantissa: T::from_f64(1.0), shifts: 0 }
    }

    fn multiply(&mut self, mut factor: T) {
        while factor.value() < ACCESSIBILITY_SHIFT_DOWN {
            factor *= ACCESSIBILITY_SHIFT_UP;
            self.shifts += 1;
        }
        self.mantissa *= factor;
        if self.mantissa.value() < ACCESSIBILITY_SHIFT_DOWN {
            self.mantissa *= ACCESSIBILITY_SHIFT_UP;
            self.shifts += 1;
        }
    }

    fn restore(&self, mut weighted: T) -> T {
        for _ in 0..self.shifts {
            weighted *= ACCESSIBILITY_SHIFT_DOWN;
        }
        weighted
    }
}

/// One quadrature probe of the analytic area and Cartesian gradient.
fn surface_probe(
    probe: [f64; 3],
    positions: &[[f64; 3]],
    sasa_radii: &[f64],
    neighbours: &[usize],
    prefactor: f64,
    contributions: &mut Vec<(usize, [f64; 3])>,
) -> Option<f64> {
    let mut accessibility = ScaledAccessibility::new();
    contributions.clear();
    for (slot, &other) in neighbours.iter().enumerate() {
        let radius = sasa_radii[other];
        let offset = std::array::from_fn::<_, 3, _>(|axis| probe[axis] - positions[other][axis]);
        let distance2: f64 = offset.iter().map(|x| x * x).sum();
        if distance2 >= outer_squared(radius) {
            continue;
        }
        if distance2 <= inner_squared(radius) {
            return None;
        }
        let distance = distance2.sqrt();
        let u = distance - radius;
        let a3u2 = A3 * u * u;
        // Retain the reference's min/max convention at the shell boundaries.
        #[allow(clippy::manual_clamp)]
        let smooth = (0.5 + (A1 + a3u2) * u).min(1.0).max(0.0);
        if smooth < f64::MIN_POSITIVE {
            return None;
        }
        accessibility.multiply(smooth);
        let dsmooth = (A1 + 3.0 * a3u2) / (smooth * distance);
        contributions.push((slot, offset.map(|component| dsmooth * component)));
    }

    let weighted = prefactor * accessibility.mantissa;
    for (_, gradient) in contributions {
        *gradient = gradient.map(|component| accessibility.restore(weighted * component));
    }
    Some(accessibility.restore(weighted))
}

/// Solvent-accessible surface areas on a Lebedev grid of `grid_size` points.
///
/// `sasa_radii` are `R_vdw + R_probe` per atom (bohr).
pub(crate) fn surface_areas(
    positions: &[[f64; 3]],
    sasa_radii: &[f64],
    grid_size: usize,
) -> Option<SurfaceAreas> {
    let (grid_points, grid_weights) = lebedev_grid(grid_size)?;
    let count = positions.len();
    let mut area = vec![0.0f64; count];
    let mut rows = Vec::with_capacity(count);

    let widest = sasa_radii.iter().cloned().fold(0.0f64, f64::max);
    let neighbour_cutoff = 2.0 * (SHELL_WIDTH + widest) + NEIGHBOUR_MARGIN;
    let neighbour_cutoff2 = neighbour_cutoff * neighbour_cutoff;

    for owner in 0..count {
        let radius = sasa_radii[owner];
        let weight_scale = exposed_weight(radius);
        let neighbours: Vec<usize> = (0..count)
            .filter(|&other| {
                if other == owner {
                    return false;
                }
                let mut distance2 = 0.0;
                for axis in 0..3 {
                    let delta = positions[owner][axis] - positions[other][axis];
                    distance2 += delta * delta;
                }
                distance2 < neighbour_cutoff2
            })
            .collect();

        let mut row = AreaGradient {
            centre: [0.0; 3],
            neighbours: neighbours.iter().map(|&other| (other, [0.0; 3])).collect(),
        };
        let mut contributions = Vec::new();
        for (direction, grid_weight) in grid_points.iter().zip(grid_weights.iter()) {
            let mut probe = [0.0f64; 3];
            for axis in 0..3 {
                probe[axis] = positions[owner][axis] + radius * direction[axis];
            }
            let Some(weighted) = surface_probe(
                probe,
                positions,
                sasa_radii,
                &neighbours,
                grid_weight * weight_scale,
                &mut contributions,
            ) else {
                continue;
            };
            area[owner] += weighted;
            for (slot, gradient) in &contributions {
                for axis in 0..3 {
                    let term = gradient[axis];
                    row.centre[axis] += term;
                    row.neighbours[*slot].1[axis] -= term;
                }
            }
        }
        row.neighbours.retain(|(_, v)| *v != [0.0; 3]);
        rows.push(row);
    }
    Some(SurfaceAreas { area, rows })
}

fn scalar_probe_accessibility<T: Scalar>(
    probe: [T; 3],
    positions: &[[T; 3]],
    sasa_radii: &[f64],
    neighbours: &[usize],
) -> Option<ScaledAccessibility<T>>
where
    f64: LhsOps<T>,
{
    let mut accessibility = ScaledAccessibility::new();
    for &other in neighbours {
        let other_radius = sasa_radii[other];
        let mut offset = [T::from_f64(0.0); 3];
        let mut distance2 = T::from_f64(0.0);
        for axis in 0..3 {
            offset[axis] = probe[axis] - positions[other][axis];
            distance2 += offset[axis] * offset[axis];
        }
        if distance2.value() >= outer_squared(other_radius) {
            continue; // fully outside: factor 1
        }
        if distance2.value() <= inner_squared(other_radius) {
            return None;
        }
        let distance = distance2.sqrt();
        let u = distance - other_radius;
        let a3u2 = A3 * u * u;
        // `min_f64(1).max_f64(0)` is `f64::min(..).max(..)` at `f64`
        // (the production clamp, bit for bit); on a Jet it selects by
        // the value and is a no-op inside the shell.
        let smooth = (0.5 + (A1 + a3u2) * u).min_f64(1.0).max_f64(0.0);
        if smooth.value() < f64::MIN_POSITIVE {
            return None;
        }
        accessibility.multiply(smooth);
    }
    Some(accessibility)
}

/// VALUE-PATH TWIN of [`surface_areas`]: the smoothed
/// Lebedev quadrature alone, generic over [`Scalar`] in the positions, in the
/// production loop and operation order — bit-identical to
/// `surface_areas(..).area` at `T = f64` (`twin_gates`). The guard structure
/// is documented in the module header; every decision is taken on the
/// base-point value, so a Jet differentiates exactly the branch the `f64`
/// path evaluates.
pub(crate) fn surface_areas_value<T: Scalar>(
    positions: &[[T; 3]],
    sasa_radii: &[f64],
    grid_size: usize,
) -> Option<Vec<T>>
where
    f64: LhsOps<T>,
{
    let (grid_points, grid_weights) = lebedev_grid(grid_size)?;
    let count = positions.len();
    let mut area = vec![T::from_f64(0.0); count];

    let widest = sasa_radii.iter().cloned().fold(0.0f64, f64::max);
    let neighbour_cutoff2 = neighbour_cutoff_squared(widest);

    for owner in 0..count {
        let radius = sasa_radii[owner];
        let weight_scale = exposed_weight(radius);
        let neighbours: Vec<usize> = (0..count)
            .filter(|&other| {
                if other == owner {
                    return false;
                }
                let mut distance2 = T::from_f64(0.0);
                for axis in 0..3 {
                    let delta = positions[owner][axis] - positions[other][axis];
                    distance2 += delta * delta;
                }
                distance2.value() < neighbour_cutoff2
            })
            .collect();

        for (direction, grid_weight) in grid_points.iter().zip(grid_weights.iter()) {
            let mut probe = [T::from_f64(0.0); 3];
            for axis in 0..3 {
                probe[axis] = positions[owner][axis] + probe_offset(radius, direction[axis]);
            }
            if let Some(accessibility) =
                scalar_probe_accessibility(probe, positions, sasa_radii, &neighbours)
            {
                let weighted = point_weight(*grid_weight, weight_scale) * accessibility.mantissa;
                area[owner] += accessibility.restore(weighted);
            }
        }
    }
    Some(area)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_smoothing_shells_preserve_subnormal_cartesian_derivatives() {
        type J = crate::jet::Jet<1, 1, 2>;
        let slope = 3.0 / (4.0 * SHELL_WIDTH);
        for count in [8, 64, 512, 1075, 1100] {
            let radius = 2.0;
            let positions = vec![[-radius, 0.0, 0.0]; count];
            let radii = vec![radius; count];
            let (expected_area, expected_gradient, expected_directional) = match count {
                1075 => {
                    let units = slope.round_ties_even() as u64;
                    (
                        0.0,
                        f64::from_bits(units),
                        f64::from_bits((count as f64 * slope).round_ties_even() as u64),
                    )
                }
                1100 => (0.0, 0.0, 0.0),
                _ => {
                    let area = 2.0_f64.powi(-(count as i32));
                    (area, 2.0 * area * slope, count as f64 * 2.0 * area * slope)
                }
            };
            for reverse in [false, true] {
                let order: Vec<_> = if reverse {
                    (0..count).rev().collect()
                } else {
                    // Group the even and odd indices separately.
                    (0..count).step_by(2).chain((1..count).step_by(2)).collect()
                };
                let mut gradient = Vec::new();
                let actual =
                    surface_probe([0.0; 3], &positions, &radii, &order, 1.0, &mut gradient)
                        .unwrap();
                assert_eq!(actual, expected_area);
                assert_eq!(gradient.len(), count);
                let mut rounded_sum = 0.0;
                let mut independent_sum = 0.0;
                for (slot, derivative) in gradient {
                    assert!(slot < count);
                    assert_eq!(derivative[1..], [0.0, 0.0]);
                    assert_eq!(derivative[0], expected_gradient);
                    rounded_sum += derivative[0];
                    independent_sum += expected_gradient;
                }
                assert_eq!(rounded_sum, independent_sum);
                let probe = [J::constant(0.0); 3];
                let seed = |shared: bool| {
                    let coordinates: Vec<_> = positions
                        .iter()
                        .enumerate()
                        .map(|(i, point)| {
                            [
                                if shared || i == 0 {
                                    J::seeded(point[0], &[-1.0])
                                } else {
                                    J::constant(point[0])
                                },
                                J::constant(0.0),
                                J::constant(0.0),
                            ]
                        })
                        .collect();
                    let accessibility =
                        scalar_probe_accessibility(probe, &coordinates, &radii, &order).unwrap();
                    let result = accessibility.restore(accessibility.mantissa);
                    assert_eq!(result.value(), expected_area);
                    result.gradient()[0]
                };
                assert_eq!(seed(false), expected_gradient);
                let directional = seed(true);
                if expected_directional.is_normal() {
                    assert!((directional / expected_directional - 1.0).abs() < 1.0e-11);
                } else {
                    assert_eq!(directional, expected_directional);
                }
                if count == 1075 {
                    assert!(expected_gradient > 0.0 && rounded_sum != directional);
                    eprintln!(
                        "Buried point area 0, coordinate {} min-subnormal units, rounded sum {}, direct direction {}",
                        expected_gradient.to_bits(),
                        rounded_sum.to_bits(),
                        directional.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn small_positive_accessibility_retains_its_area_and_force() {
        let delta = SHELL_WIDTH * (4.0 * 0.5e-6_f64 / 3.0).sqrt();
        let separation = SHELL_WIDTH - delta;
        let (directions, weights) = lebedev_grid(110).unwrap();
        for radius in [2.0, 2.5, 3.0, 3.5, 4.0] {
            let exact = |d: f64| {
                let switch = |distance: f64| {
                    let u = (distance - radius) / SHELL_WIDTH;
                    (0.5 + 0.75 * u - 0.25 * u * u * u).clamp(0.0, 1.0)
                };
                exposed_weight(radius)
                    * directions
                        .iter()
                        .zip(&weights)
                        .map(|(point, weight)| {
                            let distance = ((radius * point[0] - d).powi(2)
                                + (radius * point[1]).powi(2)
                                + (radius * point[2]).powi(2))
                            .sqrt();
                            weight * switch(distance)
                        })
                        .sum::<f64>()
            };
            let positions = [[0.0; 3], [separation, 0.0, 0.0]];
            let actual = surface_areas(&positions, &[radius; 2], 110).unwrap();
            assert!(
                (actual.area[0] - exact(separation)).abs() < 1.0e-12,
                "radius {radius}: a positive quadrature contribution was truncated"
            );
            let h = 1.0e-6;
            let force = (exact(separation + h) - exact(separation - h)) / (2.0 * h);
            assert!(
                (actual.derivative(0, 1)[0] - force).abs() < 1.0e-8,
                "radius {radius}: area/force inconsistency"
            );
            use crate::jet::Jet1x4;
            let zero = Jet1x4::constant(0.0);
            let jet_positions = [[zero; 3], [Jet1x4::variable(separation, 0), zero, zero]];
            let jet = surface_areas_value(&jet_positions, &[radius; 2], 110).unwrap();
            assert_eq!(jet[0].value().to_bits(), actual.area[0].to_bits());
            assert!((jet[0].derivative(&[1]).unwrap() - actual.derivative(0, 1)[0]).abs() < 1.0e-12);
        }
    }

    /// An ISOLATED atom is fully exposed, so its quadrature returns the
    /// closed-form `R² + w²/5` — the sphere area `4πR²` divided by `4π`, plus
    /// the smoothing shell's own small contribution.
    ///
    /// This is the gate for the 4π convention: if the `4π` were applied here
    /// too, the number would be ~12× larger.
    #[test]
    fn an_isolated_atom_returns_the_closed_form_exposed_area() {
        for radius in [2.5f64, 3.0, 4.2] {
            let areas = surface_areas(&[[0.0, 0.0, 0.0]], &[radius], 230).expect("areas");
            let expected = radius * radius + SHELL_WIDTH * SHELL_WIDTH / 5.0;
            assert!(
                (areas.area[0] - expected).abs() < 1.0e-10,
                "radius {radius}: area/4pi = {} vs closed form {expected}",
                areas.area[0]
            );
            // Gradient of an isolated atom's area must vanish identically.
            for axis in 0..3 {
                assert!(
                    areas.derivative(0, 0)[axis].abs() < 1.0e-14,
                    "isolated atom has a non-zero area gradient"
                );
            }
        }
    }

    /// Two atoms shadow each other, so both areas must fall below the isolated
    /// value and fall further as they approach — and a completely engulfed
    /// atom must reach zero.
    #[test]
    fn overlapping_atoms_lose_surface_area_monotonically() {
        let radius = 3.0;
        let isolated = surface_areas(&[[0.0, 0.0, 0.0]], &[radius], 230)
            .expect("iso")
            .area[0];
        let mut previous = isolated;
        // Shadowing starts only once the spheres' SMOOTHING SHELLS meet, at
        // `R_i + R_j + w = 6.57` bohr for this fixture. At 8 bohr the two atoms
        // are genuinely independent and both areas equal the isolated value
        // exactly — so a sweep starting there would fail on correct physics.
        for separation in [6.4, 6.0, 5.0, 4.0, 3.0, 2.0] {
            let positions = [[0.0, 0.0, 0.0], [separation, 0.0, 0.0]];
            let areas = surface_areas(&positions, &[radius, radius], 230).expect("areas");
            assert!(
                areas.area[0] < previous,
                "separation {separation}: area {} did not fall below {previous}",
                areas.area[0]
            );
            assert!(
                (areas.area[0] - areas.area[1]).abs() < 1.0e-10,
                "identical atoms must have identical areas"
            );
            previous = areas.area[0];
        }
        assert!(
            previous < 0.75 * isolated,
            "heavily overlapping atoms should have lost a large fraction of their area: \
             {previous} vs {isolated}"
        );

        // A small atom entirely inside a large one has NO accessible surface.
        let engulfed =
            surface_areas(&[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], &[6.0, 1.0], 230).expect("engulfed");
        assert!(
            engulfed.area[1] < 1.0e-12,
            "an engulfed atom must have zero accessible area, got {}",
            engulfed.area[1]
        );
    }

    /// `∂area/∂R` against finite differences — the gate for the smoothing
    /// derivative, the `1/(s·|t|)` normalization and the scatter's sign.
    ///
    /// The fixture is chosen to sit in the SMOOTHING SHELL, where the
    /// derivative is non-trivial: far apart it is identically zero and the test
    /// would pass with the gradient code deleted.
    #[test]
    fn surface_area_derivatives_match_finite_differences() {
        let radii = [3.0, 2.6, 3.4];
        let positions = [[0.0, 0.0, 0.0], [4.6, 0.0, 0.0], [1.2, 4.1, 0.5]];
        let analytic = surface_areas(&positions, &radii, 230).expect("areas");

        let step = 1.0e-5;
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for moved in 0..positions.len() {
            for axis in 0..3 {
                let mut plus = positions;
                let mut minus = positions;
                plus[moved][axis] += step;
                minus[moved][axis] -= step;
                let area_plus = surface_areas(&plus, &radii, 230).expect("plus");
                let area_minus = surface_areas(&minus, &radii, 230).expect("minus");
                for owner in 0..positions.len() {
                    let reference = (area_plus.area[owner] - area_minus.area[owner]) / (2.0 * step);
                    worst = worst.max((analytic.derivative(owner, moved)[axis] - reference).abs());
                    scale = scale.max(reference.abs());
                }
            }
        }
        assert!(
            scale > 1.0e-2,
            "the fixture does not exercise the smoothing shell: max |dA/dr| = {scale:.3e}"
        );
        assert!(
            worst < 1.0e-6,
            "analytic dA/dR vs FD: max dev {worst:.3e} (max |dA/dr| = {scale:.3e})"
        );
    }

    /// Rigid translation cannot change any area, so every row of `∂area/∂R`
    /// sums to zero. Reference-free, and it catches an asymmetric scatter that
    /// an FD check against the same code cannot.
    #[test]
    fn surface_area_derivatives_are_translationally_invariant() {
        let radii = [3.0, 2.6, 3.4, 2.9];
        let positions = [
            [0.0, 0.0, 0.0],
            [4.6, 0.0, 0.0],
            [1.2, 4.1, 0.5],
            [-2.0, 1.5, 3.6],
        ];
        let areas = surface_areas(&positions, &radii, 230).expect("areas");
        let mut worst = 0.0f64;
        for owner in 0..positions.len() {
            for axis in 0..3 {
                let sum: f64 = (0..positions.len())
                    .map(|moved| areas.derivative(owner, moved)[axis])
                    .sum();
                worst = worst.max(sum.abs());
            }
        }
        assert!(
            worst < 1.0e-12,
            "translational invariance of dA/dR violated by {worst:.3e}"
        );
    }

    /// All three grids must agree to well within the model's own accuracy — the
    /// check that the quadrature is CONVERGED rather than merely
    /// self-consistent.
    ///
    /// Note what is deliberately NOT asserted: that a finer grid is always
    /// closer to the finest. Lebedev convergence is spectral only for smooth
    /// integrands, and the smoothed accessibility is `C¹` at best (the cubic
    /// switch has a discontinuous second derivative at both shell edges).
    /// The 230-point grid also carries a large NEGATIVE weight on its 6-point
    /// orbit. Both make non-monotone convergence normal, and measured here the
    /// 230-point grid sits slightly further from 302 than 110 does — with all
    /// three inside 1e-3 relative, which is what actually matters.
    #[test]
    fn every_grid_agrees_to_well_inside_the_model_accuracy() {
        let radii = [3.0, 2.6, 3.4];
        let positions = [[0.0, 0.0, 0.0], [4.6, 0.0, 0.0], [1.2, 4.1, 0.5]];
        let coarse = surface_areas(&positions, &radii, 110).expect("110");
        let default = surface_areas(&positions, &radii, 230).expect("230");
        let fine = surface_areas(&positions, &radii, 302).expect("302");
        for atom in 0..positions.len() {
            assert!(
                fine.area[atom] > 1.0,
                "atom {atom} has essentially no area, so this comparison is vacuous"
            );
            // Per-grid bounds, because the two grids are offered for different
            // reasons: 230 is the DEFAULT and must be tight, 110 is the cheap
            // option and this is what choosing it costs (measured ~1.4e-3).
            for (label, value, bound) in [
                ("110", coarse.area[atom], 5.0e-3),
                ("230", default.area[atom], 1.0e-3),
            ] {
                let relative = (value - fine.area[atom]).abs() / fine.area[atom];
                assert!(
                    relative < bound,
                    "atom {atom}: the {label}-point grid differs from 302 by {relative:.3e} \
                     relative (bound {bound:.0e})"
                );
            }
        }
    }
}

/// the generic solvation value paths twin gate (a compliance review, design §1.6(b)): the `f64`
/// instantiation of [`surface_areas_value`] against the LIVE [`surface_areas`]
/// on a fixed 1000-geometry grid, `to_bits` on every atom's area.
#[cfg(test)]
mod twin_gates {
    use super::*;

    const GRID: usize = 1000;

    fn unit(i: usize) -> (f64, f64, f64) {
        let u = i as f64 / (GRID - 1) as f64;
        let v = (u * 0.618_033_988_749_895 * 37.0).fract();
        let w = (u * 0.414_213_562_373_095 * 53.0).fract();
        (u, v, w)
    }

    /// 1000 three-atom geometries in a 7-bohr box with SASA radii in
    /// `[2.2, 5.2]` bohr — close enough that the smoothing shells overlap on
    /// most geometries (the switch, the clamp and the occlusion break are all
    /// exercised) and every 200th geometry engulfs one atom entirely (the
    /// `tolsesp` drop). Both grids production offers by default are gated.
    #[test]
    fn surface_areas_value_is_bit_identical_to_the_live_body() {
        let mut shadowed = 0usize;
        for i in 0..GRID {
            let (u, v, w) = unit(i);
            let mut positions = [[0.0f64; 3]; 3];
            for (atom, position) in positions.iter_mut().enumerate() {
                let (a, b, c) = unit((i * 11 + atom * 173) % GRID);
                *position = [7.0 * a - 3.5, 7.0 * b - 3.5, 7.0 * c - 3.5];
            }
            let mut radii = [2.2 + 3.0 * u, 2.2 + 3.0 * v, 2.2 + 3.0 * w];
            if i % 200 == 0 {
                positions[1] = [positions[0][0] + 0.1, positions[0][1], positions[0][2]];
                radii = [6.0, 1.0, radii[2]];
            }
            let grid_size = if i % 2 == 0 { 230 } else { 110 };
            let live = surface_areas(&positions, &radii, grid_size).expect("live areas");
            let twin =
                surface_areas_value::<f64>(&positions, &radii, grid_size).expect("twin areas");
            for atom in 0..3 {
                assert_eq!(
                    twin[atom].to_bits(),
                    live.area[atom].to_bits(),
                    "surface_areas_value[{atom}]: bit drift at grid point {i}: twin {:e} vs live \
                     {:e}",
                    twin[atom],
                    live.area[atom]
                );
                let isolated = radii[atom] * radii[atom] + SHELL_WIDTH * SHELL_WIDTH / 5.0;
                if live.area[atom] < 0.999 * isolated {
                    shadowed += 1;
                }
            }
        }
        assert!(
            shadowed > 500,
            "the grid barely exercised the smoothing shell ({shadowed} shadowed atom-areas)"
        );
        println!(
            "the generic solvation value paths surface_areas twin: 1000/1000 geometries bit-identical ({shadowed} shadowed \
             atom-areas)"
        );
    }
}
