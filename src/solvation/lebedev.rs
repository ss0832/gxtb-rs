// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Lebedev–Laikov quadrature grids on the unit sphere.
//!
//! Used by the ALPB solvent-accessible surface. Each grid is a union of
//! octahedral (`O_h`) symmetry ORBITS: take a point, apply every distinct
//! coordinate permutation and every sign flip of its non-zero components, and
//! give the whole orbit one weight. xtb spells the six orbit shapes out as six
//! subroutines with up to 48 hand-written coordinate lines each; generating
//! them from that one rule instead removes ~150 lines of transcription in which
//! a single transposed index would be invisible.
//!
//! # Weights sum to 1, not 4π
//!
//! These are NORMALIZED weights: `Σ w = 1`, so `Σ w f(x̂)` is the AVERAGE of `f`
//! over the sphere, not its integral. The ALPB surface term therefore returns
//! area/4π and carries the `4π` in its surface-tension parameter instead.
//! Applying `4π` in both places is a very plausible bug, so the convention is
//! stated at both ends.

/// One octahedral orbit: a representative point and its shared weight.
struct Orbit {
    point: [f64; 3],
    weight: f64,
}

/// Expand an orbit into its distinct points.
///
/// The orbit of `(a, b, c)` is every distinct permutation of the three
/// components, each with every sign choice on its NON-ZERO entries. Sizes come
/// out as xtb's six generators: `(1,0,0) → 6`, `(a,a,0) → 12`, `(a,a,a) → 8`,
/// `(a,a,b) → 24`, `(a,b,0) → 24`, `(a,b,c) → 48`.
fn expand(orbit: &Orbit) -> Vec<([f64; 3], f64)> {
    const PERMUTATIONS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut points: Vec<[f64; 3]> = Vec::new();
    for permutation in PERMUTATIONS {
        let permuted = [
            orbit.point[permutation[0]],
            orbit.point[permutation[1]],
            orbit.point[permutation[2]],
        ];
        for signs in 0..8u8 {
            let mut candidate = [0.0f64; 3];
            let mut skip = false;
            for axis in 0..3 {
                let negative = signs & (1 << axis) != 0;
                if permuted[axis] == 0.0 && negative {
                    // A zero component has no sign; enumerating it twice would
                    // duplicate the point rather than extend the orbit.
                    skip = true;
                    break;
                }
                candidate[axis] = if negative {
                    -permuted[axis]
                } else {
                    permuted[axis]
                };
            }
            if skip {
                continue;
            }
            // Duplicates arise whenever two components are equal, which is the
            // normal case for four of the six orbit shapes.
            let duplicate = points.iter().any(|existing| {
                (0..3).all(|axis| (existing[axis] - candidate[axis]).abs() < 1.0e-14)
            });
            if !duplicate {
                points.push(candidate);
            }
        }
    }
    points
        .into_iter()
        .map(|point| (point, orbit.weight))
        .collect()
}

/// Build a grid from its orbit table.
fn build(orbits: &[Orbit]) -> (Vec<[f64; 3]>, Vec<f64>) {
    let mut points = Vec::new();
    let mut weights = Vec::new();
    for orbit in orbits {
        for (point, weight) in expand(orbit) {
            points.push(point);
            weights.push(weight);
        }
    }
    (points, weights)
}

const THIRD: f64 = 0.577_350_269_189_625_8; // 1/sqrt(3)

/// The grid sizes this module provides, smallest first.
pub const AVAILABLE_GRID_SIZES: [usize; 3] = [110, 230, 302];

/// Lebedev grid of `size` points: unit vectors and normalized weights.
///
/// `size` must be one of [`AVAILABLE_GRID_SIZES`]. 230 is xtb's default for
/// ALPB; 110 is cheaper and 302 finer.
pub fn lebedev_grid(size: usize) -> Option<(Vec<[f64; 3]>, Vec<f64>)> {
    let orbits: Vec<Orbit> = match size {
        110 => {
            let mut table = vec![
                Orbit {
                    point: [1.0, 0.0, 0.0],
                    weight: 0.3828270494937162e-2,
                },
                Orbit {
                    point: [THIRD, THIRD, THIRD],
                    weight: 0.9793737512487512e-2,
                },
            ];
            for (a, weight) in [
                (0.1851156353447362e+0, 0.8211737283191111e-2),
                (0.6904210483822922e+0, 0.9942814891178103e-2),
                (0.3956894730559419e+0, 0.9595471336070963e-2),
            ] {
                table.push(Orbit {
                    point: [a, a, (1.0 - 2.0 * a * a).sqrt()],
                    weight,
                });
            }
            let a = 0.4783690288121502e+0;
            table.push(Orbit {
                point: [a, (1.0 - a * a).sqrt(), 0.0],
                weight: 0.9694996361663028e-2,
            });
            table
        }
        230 => {
            let mut table = vec![
                Orbit {
                    point: [1.0, 0.0, 0.0],
                    // NEGATIVE, and legitimately so: Lebedev weights of high
                    // order are not all positive. A sign-stripping "fix" here
                    // would break the exactness the grid is built for.
                    weight: -0.5522639919727325e-1,
                },
                Orbit {
                    point: [THIRD, THIRD, THIRD],
                    weight: 0.4450274607445226e-2,
                },
            ];
            for (a, weight) in [
                (0.4492044687397611e+0, 0.4496841067921404e-2),
                (0.2520419490210201e+0, 0.5049153450478750e-2),
                (0.6981906658447242e+0, 0.3976408018051883e-2),
                (0.6587405243460960e+0, 0.4401400650381014e-2),
                (0.4038544050097660e-1, 0.1724544350544401e-1),
            ] {
                table.push(Orbit {
                    point: [a, a, (1.0 - 2.0 * a * a).sqrt()],
                    weight,
                });
            }
            for (a, weight) in [
                (0.5823842309715585e+0, 0.4231083095357343e-2),
                (0.3545877390518688e+0, 0.5198069864064399e-2),
            ] {
                table.push(Orbit {
                    point: [a, (1.0 - a * a).sqrt(), 0.0],
                    weight,
                });
            }
            let (a, b) = (0.2272181808998187e+0, 0.4864661535886647e+0);
            table.push(Orbit {
                point: [a, b, (1.0 - a * a - b * b).sqrt()],
                weight: 0.4695720972568883e-2,
            });
            table
        }
        302 => {
            let mut table = vec![
                Orbit {
                    point: [1.0, 0.0, 0.0],
                    weight: 0.8545911725128148e-3,
                },
                Orbit {
                    point: [THIRD, THIRD, THIRD],
                    weight: 0.3599119285025571e-2,
                },
            ];
            for (a, weight) in [
                (0.3515640345570105e+0, 0.3449788424305883e-2),
                (0.6566329410219612e+0, 0.3604822601419882e-2),
                (0.4729054132581005e+0, 0.3576729661743367e-2),
                (0.9618308522614784e-1, 0.2352101413689164e-2),
                (0.2219645236294178e+0, 0.3108953122413675e-2),
                (0.7011766416089545e+0, 0.3650045807677255e-2),
            ] {
                table.push(Orbit {
                    point: [a, a, (1.0 - 2.0 * a * a).sqrt()],
                    weight,
                });
            }
            for (a, weight) in [
                (0.2644152887060663e+0, 0.2982344963171804e-2),
                (0.5718955891878961e+0, 0.3600820932216460e-2),
            ] {
                table.push(Orbit {
                    point: [a, (1.0 - a * a).sqrt(), 0.0],
                    weight,
                });
            }
            for (a, b, weight) in [
                (
                    0.2510034751770465e+0,
                    0.8000727494073952e+0,
                    0.3571540554273387e-2,
                ),
                (
                    0.1233548532583327e+0,
                    0.4127724083168531e+0,
                    0.3392312205006170e-2,
                ),
            ] {
                table.push(Orbit {
                    point: [a, b, (1.0 - a * a - b * b).sqrt()],
                    weight,
                });
            }
            table
        }
        _ => return None,
    };
    let (points, weights) = build(&orbits);
    debug_assert_eq!(
        points.len(),
        size,
        "Lebedev orbit expansion produced the wrong count"
    );
    Some((points, weights))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_mixed_monomial_matches_its_spherical_average_through_the_design_order() {
        let odd_double_factorial = |n: u32| (1..=n).step_by(2).map(u128::from).product::<u128>();
        for (size, order) in [(110, 17_u32), (230, 25), (302, 29)] {
            let (points, weights) = lebedev_grid(size).unwrap();
            assert_eq!(weights.iter().any(|&w| w < 0.0), size == 230);
            let mut error_per_degree = Vec::new();
            let mut count = 0;
            for degree in 0..=order {
                let mut largest = 0.0_f64;
                for a in 0..=degree {
                    for b in 0..=(degree - a) {
                        let c = degree - a - b;
                        let exact = if (a | b | c) % 2 == 1 {
                            0.0
                        } else {
                            let numerator = [a, b, c]
                                .into_iter()
                                .map(odd_double_factorial)
                                .product::<u128>();
                            numerator as f64 / odd_double_factorial(degree + 1) as f64
                        };
                        let mut sum = 0.0;
                        let mut magnitude = 0.0;
                        for (&[x, y, z], &weight) in points.iter().zip(&weights) {
                            let term =
                                weight * x.powi(a as i32) * y.powi(b as i32) * z.powi(c as i32);
                            sum += term;
                            magnitude += term.abs();
                        }
                        let error = (sum - exact).abs();
                        assert!(
                            error <= 2.0e-12 * magnitude + 2.0e-14,
                            "grid {size}, monomial {a}/{b}/{c}: {error}"
                        );
                        largest = largest.max(error);
                        count += 1;
                    }
                }
                error_per_degree.push(largest);
            }
            assert_eq!(count, (order + 1) * (order + 2) * (order + 3) / 6);
            eprintln!(
                "Lebedev {size}: {count} monomials, maximum errors by degree {error_per_degree:?}"
            );
        }
    }


    /// Point counts and the `Σw = 1` normalization.
    ///
    /// The count is the check that the orbit expansion — the part replacing
    /// xtb's hand-written coordinate lists — produced the right ORBIT SHAPES: a
    /// mis-classified orbit gives 12 points where 24 belong, and the total
    /// lands on the wrong number.
    #[test]
    fn grids_have_the_documented_size_and_are_normalized() {
        for size in AVAILABLE_GRID_SIZES {
            let (points, weights) = lebedev_grid(size).expect("grid");
            assert_eq!(
                points.len(),
                size,
                "grid {size} has {} points",
                points.len()
            );
            assert_eq!(weights.len(), size);
            let total: f64 = weights.iter().sum();
            assert!(
                (total - 1.0).abs() < 1.0e-12,
                "grid {size}: weights sum to {total}, not 1"
            );
        }
        assert!(
            lebedev_grid(7).is_none(),
            "unknown sizes must not be invented"
        );
    }

    /// Every point must be on the UNIT sphere, and no point may repeat.
    ///
    /// A duplicate is the specific failure mode of generating an orbit by sign
    /// enumeration — flipping the sign of a zero component, or of a repeated
    /// one, silently produces the same point twice, which would still
    /// integrate constants correctly while corrupting everything else.
    #[test]
    fn grid_points_are_distinct_unit_vectors() {
        for size in AVAILABLE_GRID_SIZES {
            let (points, _) = lebedev_grid(size).expect("grid");
            for point in &points {
                let norm2 = point[0] * point[0] + point[1] * point[1] + point[2] * point[2];
                assert!(
                    (norm2 - 1.0).abs() < 1.0e-12,
                    "grid {size}: |x|^2 = {norm2} is not on the unit sphere"
                );
            }
            for (index, first) in points.iter().enumerate() {
                for second in points.iter().skip(index + 1) {
                    let same = (0..3).all(|axis| (first[axis] - second[axis]).abs() < 1.0e-10);
                    assert!(!same, "grid {size}: duplicate point {first:?}");
                }
            }
        }
    }

    /// THE quadrature gate: each grid must integrate polynomials exactly to its
    /// design order.
    ///
    /// A Lebedev grid of `n` points is exact for spherical harmonics up to some
    /// order `L` (110 → 17, 230 → 25, 302 → 29). Every non-constant harmonic
    /// integrates to ZERO over the sphere, so `Σ w P(x̂) = 0` for any harmonic
    /// polynomial of degree `1..L`. This is reference-free and far stronger
    /// than the normalization check: it fails for a wrong weight, a wrong
    /// orbit parameter, a missing orbit, or a mis-signed point, none of which
    /// the count or the sum would notice.
    #[test]
    fn grids_integrate_spherical_harmonics_to_their_design_order() {
        // A few harmonic polynomials per degree, written directly so the test
        // depends on no library: each has zero average over the sphere.
        #[allow(clippy::type_complexity)]
        let harmonics: Vec<(usize, Box<dyn Fn([f64; 3]) -> f64>)> = vec![
            (1, Box::new(|p: [f64; 3]| p[2])),
            (1, Box::new(|p: [f64; 3]| p[0])),
            (2, Box::new(|p: [f64; 3]| 3.0 * p[2] * p[2] - 1.0)),
            (2, Box::new(|p: [f64; 3]| p[0] * p[1])),
            (3, Box::new(|p: [f64; 3]| p[2] * (5.0 * p[2] * p[2] - 3.0))),
            (3, Box::new(|p: [f64; 3]| p[0] * p[1] * p[2])),
            (
                4,
                Box::new(|p: [f64; 3]| 35.0 * p[2].powi(4) - 30.0 * p[2] * p[2] + 3.0),
            ),
            (
                6,
                Box::new(|p: [f64; 3]| {
                    231.0 * p[2].powi(6) - 315.0 * p[2].powi(4) + 105.0 * p[2] * p[2] - 5.0
                }),
            ),
            (
                8,
                Box::new(|p: [f64; 3]| {
                    6435.0 * p[2].powi(8) - 12012.0 * p[2].powi(6) + 6930.0 * p[2].powi(4)
                        - 1260.0 * p[2] * p[2]
                        + 35.0
                }),
            ),
        ];
        for size in AVAILABLE_GRID_SIZES {
            let (points, weights) = lebedev_grid(size).expect("grid");
            for (degree, harmonic) in &harmonics {
                let integral: f64 = points
                    .iter()
                    .zip(weights.iter())
                    .map(|(point, weight)| weight * harmonic(*point))
                    .sum();
                assert!(
                    integral.abs() < 1.0e-12,
                    "grid {size}: degree-{degree} harmonic integrates to {integral:.3e}, not 0"
                );
            }
            // And the constant integrates to exactly 1 (the normalization,
            // restated here so a grid that failed only the constant is caught
            // in the same place).
            let constant: f64 = weights.iter().sum();
            assert!((constant - 1.0).abs() < 1.0e-12);
        }
    }

    /// The grid must be invariant under the octahedral group it is built from —
    /// a sanity check on the permutation/sign expansion that does not depend on
    /// any tabulated value. Swapping two axes must map the weighted point set
    /// onto itself.
    #[test]
    fn grids_are_octahedrally_symmetric() {
        for size in AVAILABLE_GRID_SIZES {
            let (points, weights) = lebedev_grid(size).expect("grid");
            for swap in [[1, 0, 2], [0, 2, 1], [2, 1, 0]] {
                for (point, weight) in points.iter().zip(weights.iter()) {
                    let image = [point[swap[0]], point[swap[1]], point[swap[2]]];
                    let found = points
                        .iter()
                        .zip(weights.iter())
                        .any(|(other, other_weight)| {
                            (0..3).all(|axis| (other[axis] - image[axis]).abs() < 1.0e-10)
                                && (other_weight - weight).abs() < 1.0e-14
                        });
                    assert!(
                        found,
                        "grid {size}: the axis swap {swap:?} maps {point:?} outside the grid"
                    );
                }
            }
        }
    }
}
