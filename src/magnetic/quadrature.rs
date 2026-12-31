// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Becke-partitioned, atom-centred molecular quadrature (design §8.3) — for the
//! one-electron expectation values the McMurchie–Davidson family of
//! [`crate::formula::coulomb`] has no closed form for, above all the
//! TWO-CENTRE diamagnetic spin–orbit integral of `J_NN'`,
//! `⟨(r_N·r_N')/(r_N³ r_N'³)⟩`.
//!
//! # The grid
//!
//! Per atom, `radial` Gauss–Chebyshev (second kind) nodes on Becke's map
//! `r = r_m (1+x)/(1−x)` times a Gauss–Legendre(`cos θ`) × trapezoid(`φ`)
//! product sphere with `polar` × `2·polar` directions, then Becke's fuzzy-cell
//! partition of unity (three iterations of `s(μ) = ½(1 − p(p(p(μ))))`,
//! `p(μ) = (3μ − μ³)/2`, no atomic-size adjustment). The same construction the
//! Becke cross-checks of `tests/coulomb_integrals.rs` use, promoted to
//! production because the DSO channel of `J` has no analytic route.
//!
//! The product sphere is used instead of the crate's Lebedev table because the
//! latter stops at degree 29 (302 points), which floors the angular error; the
//! product rule has no such ceiling, so a grid-convergence report can actually
//! converge.
//!
//! `r_m` is `0.6614` bohr for hydrogen ([Becke 1988](https://doi.org/10.1063/1.454033)) and `1` bohr for every
//! other element. It changes how FAST a grid converges, never its limit — and
//! every quantity this module feeds reports its own convergence across
//! [`GridLevel`]s rather than trusting one.
//!
//! # Determinism
//!
//! Every reduction over points here is a FIXED partition (`par_chunks` with a
//! chunk count that does not depend on the machine) collected in order and
//! summed sequentially, so a grid integral is bit-reproducible at any thread
//! count. (A rayon `fold`/`reduce` is not: its grouping moves with work
//! stealing.)

use crate::error::{GxtbError, Result};
use crate::molecule::Molecule;
use rayon::prelude::*;

/// Number of fixed chunks a parallel point reduction is partitioned into.
pub(crate) const REDUCTION_CHUNKS: usize = 64;

/// One grid resolution: `radial` nodes per atom and a `polar × 2·polar`
/// product sphere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GridLevel {
    /// Radial nodes per atom.
    pub radial: usize,
    /// Gauss–Legendre polar nodes (the azimuthal count is twice this).
    pub polar: usize,
}

impl GridLevel {
    /// The levels a convergence report walks, coarse to fine.
    pub const LADDER: [GridLevel; 3] = [
        GridLevel {
            radial: 60,
            polar: 16,
        },
        GridLevel {
            radial: 90,
            polar: 24,
        },
        GridLevel {
            radial: 120,
            polar: 32,
        },
    ];

    /// Points per atom.
    pub fn points_per_atom(self) -> usize {
        self.radial * self.polar * 2 * self.polar
    }
}

/// A Becke-partitioned molecular grid.
#[derive(Clone, Debug)]
pub struct MolecularGrid {
    /// Point positions (bohr).
    pub points: Vec<[f64; 3]>,
    /// Weights, partition of unity included (bohr³). Zero-weight points are
    /// dropped.
    pub weights: Vec<f64>,
    /// The resolution this grid was built at.
    pub level: GridLevel,
}

/// Becke's radius parameter `r_m` (bohr).
fn becke_radius(atomic_number: u8) -> f64 {
    if atomic_number == 1 { 0.661_404_9 } else { 1.0 }
}

/// Becke's fuzzy-cell step, three iterations of `p(μ) = (3μ − μ³)/2`.
fn becke_step(mu: f64) -> f64 {
    let mut value = mu;
    for _ in 0..3 {
        value = 1.5 * value - 0.5 * value * value * value;
    }
    0.5 * (1.0 - value)
}

/// Gauss–Legendre nodes and weights on `[−1, 1]` by Newton iteration on the
/// three-term recurrence.
pub(crate) fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    for i in 0..n {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut derivative = 1.0;
        for _ in 0..100 {
            let mut p0 = 1.0;
            let mut p1 = 0.0;
            for k in 0..n {
                let p2 = p1;
                p1 = p0;
                p0 = ((2 * k + 1) as f64 * x * p1 - (k as f64) * p2) / ((k + 1) as f64);
            }
            derivative = (n as f64) * (x * p0 - p1) / (x * x - 1.0);
            let delta = -p0 / derivative;
            x += delta;
            if delta.abs() < 1.0e-16 {
                break;
            }
        }
        nodes[i] = x;
        weights[i] = 2.0 / ((1.0 - x * x) * derivative * derivative);
    }
    (nodes, weights)
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

impl MolecularGrid {
    /// Build the grid for `molecule` at `level`.
    ///
    /// # Errors
    ///
    /// [`GxtbError::InvalidInput`] for a periodic cell (an atom-centred
    /// molecular grid has no image sum), an empty molecule, a zero resolution,
    /// or two coincident atoms (the Becke partition divides by their distance).
    pub fn becke(molecule: &Molecule, level: GridLevel) -> Result<Self> {
        if molecule.cell().is_some() {
            return Err(GxtbError::InvalidInput(
                "the Becke molecular grid is molecular only (no periodic images)".to_string(),
            ));
        }
        if molecule.atoms().is_empty() {
            return Err(GxtbError::InvalidInput(
                "the Becke molecular grid needs at least one atom".to_string(),
            ));
        }
        if level.radial == 0 || level.polar == 0 {
            return Err(GxtbError::InvalidInput(format!(
                "a Becke grid needs at least one radial and one polar node, got {level:?}"
            )));
        }
        let atoms = molecule.atoms();
        let natoms = atoms.len();
        let mut separations = vec![0.0_f64; natoms * natoms];
        for i in 0..natoms {
            for j in 0..natoms {
                if i != j {
                    let d = distance(atoms[i].position, atoms[j].position);
                    if !(d > 1.0e-8) {
                        return Err(GxtbError::InvalidInput(format!(
                            "atoms {i} and {j} coincide (separation {d:e} bohr); the Becke \
                             partition is undefined"
                        )));
                    }
                    separations[i * natoms + j] = d;
                }
            }
        }

        // The unit-sphere product rule, weights normalized to Σ w = 1.
        let (cos_nodes, cos_weights) = gauss_legendre(level.polar);
        let azimuthal = 2 * level.polar;
        let mut directions = Vec::with_capacity(level.polar * azimuthal);
        let mut sphere_weights = Vec::with_capacity(level.polar * azimuthal);
        for (&cos_theta, &weight) in cos_nodes.iter().zip(cos_weights.iter()) {
            let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
            for k in 0..azimuthal {
                let phi = 2.0 * std::f64::consts::PI * (k as f64) / (azimuthal as f64);
                directions.push([sin_theta * phi.cos(), sin_theta * phi.sin(), cos_theta]);
                sphere_weights.push(0.5 * weight / (azimuthal as f64));
            }
        }

        // One (atom, radial node) shell at a time, in a fixed order.
        let shells: Vec<(usize, usize)> = (0..natoms)
            .flat_map(|atom| (1..=level.radial).map(move |i| (atom, i)))
            .collect();
        let per_shell: Vec<(Vec<[f64; 3]>, Vec<f64>)> = shells
            .par_iter()
            .map(|&(atom, i)| {
                let center = atoms[atom].position;
                let r_m = becke_radius(atoms[atom].atomic_number);
                let theta = (i as f64) * std::f64::consts::PI / ((level.radial + 1) as f64);
                let x = theta.cos();
                let radius = r_m * (1.0 + x) / (1.0 - x);
                // ∫₀^∞ f r² dr = ∫₋₁¹ f r² (dr/dx) dx with Gauss–Chebyshev (2nd
                // kind): ∫₋₁¹ g dx ≈ Σ [π/(n+1) sin θ_i] g(x_i).
                let chebyshev = std::f64::consts::PI / ((level.radial + 1) as f64) * theta.sin();
                let jacobian = 2.0 * r_m / ((1.0 - x) * (1.0 - x));
                let radial_weight =
                    chebyshev * radius * radius * jacobian * 4.0 * std::f64::consts::PI;
                let mut points = Vec::with_capacity(directions.len());
                let mut weights = Vec::with_capacity(directions.len());
                let mut distances = vec![0.0_f64; natoms];
                for (direction, &sphere_weight) in directions.iter().zip(sphere_weights.iter()) {
                    let position = [
                        center[0] + radius * direction[0],
                        center[1] + radius * direction[1],
                        center[2] + radius * direction[2],
                    ];
                    for (slot, other) in distances.iter_mut().zip(atoms.iter()) {
                        *slot = distance(position, other.position);
                    }
                    let mut total = 0.0;
                    let mut own = 0.0;
                    for a in 0..natoms {
                        let mut cell = 1.0;
                        for b in 0..natoms {
                            if a != b {
                                let mu =
                                    (distances[a] - distances[b]) / separations[a * natoms + b];
                                cell *= becke_step(mu);
                                if cell == 0.0 {
                                    break;
                                }
                            }
                        }
                        total += cell;
                        if a == atom {
                            own = cell;
                        }
                    }
                    if own == 0.0 || total == 0.0 {
                        continue;
                    }
                    let weight = radial_weight * sphere_weight * own / total;
                    if weight != 0.0 {
                        points.push(position);
                        weights.push(weight);
                    }
                }
                (points, weights)
            })
            .collect();
        let count: usize = per_shell.iter().map(|(p, _)| p.len()).sum();
        let mut points = Vec::with_capacity(count);
        let mut weights = Vec::with_capacity(count);
        for (p, w) in per_shell {
            points.extend(p);
            weights.extend(w);
        }
        Ok(Self {
            points,
            weights,
            level,
        })
    }

    /// Number of (non-zero-weight) points.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the grid is empty.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// `Σ_p w_p f(p)` for a vector-valued integrand of fixed length `width`,
    /// reduced over a FIXED partition (module docs) so the result is
    /// bit-reproducible at any thread count.
    pub fn integrate<F>(&self, width: usize, integrand: F) -> Vec<f64>
    where
        F: Fn([f64; 3], f64, &mut [f64]) + Sync,
    {
        let indices: Vec<usize> = (0..self.len()).collect();
        let chunk = indices.len().div_ceil(REDUCTION_CHUNKS).max(1);
        let partials: Vec<Vec<f64>> = indices
            .par_chunks(chunk)
            .map(|block| {
                let mut acc = vec![0.0; width];
                for &index in block {
                    integrand(self.points[index], self.weights[index], &mut acc);
                }
                acc
            })
            .collect();
        let mut out = vec![0.0; width];
        for partial in &partials {
            for (slot, value) in out.iter_mut().zip(partial.iter()) {
                *slot += value;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;

    fn water_like() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.40, 1.05],
                },
            ],
            0,
        )
        .expect("water")
    }

    /// A normalized Gaussian on each centre integrates to the atom count, and
    /// `∫ e^{−a r²}/r` to its closed form `2π/a` — at every ladder level, with
    /// the error falling from coarse to fine. This pins the radial map, the
    /// sphere weights and the partition of unity independently of any basis.
    ///
    /// Measured, worst of the two relative errors:
    ///
    /// ```text
    ///   radial  60, polar 16:  count 1.2e-8,  1/r 2.5e-8
    ///   radial  90, polar 24:  count 4.6e-11, 1/r 2.4e-9
    ///   radial 120, polar 32:  count 1.8e-13, 1/r 7.7e-10   (production level)
    ///   radial 200, polar 48:  count 3.4e-15, 1/r 1.0e-10   (probe)
    /// ```
    ///
    /// The `1/r` integrand dominates (its radial singularity is cancelled by
    /// `r²` only to first order). Gates: strictly decreasing along the ladder
    /// (the convergence, which is the claim), the coarsest level ≤ 1e-7 (4×
    /// its measurement) and the production level ≤ 1e-8 (13×).
    #[test]
    fn the_grid_integrates_closed_forms_and_converges() {
        let molecule = water_like();
        let exponent = 1.3_f64;
        let norm = (exponent / std::f64::consts::PI).powf(1.5);
        let mut errors = Vec::new();
        let probe = GridLevel {
            radial: 200,
            polar: 48,
        };
        for level in GridLevel::LADDER.into_iter().chain(std::iter::once(probe)) {
            let grid = MolecularGrid::becke(&molecule, level).expect("grid");
            let values = grid.integrate(2, |point, weight, acc| {
                for atom in molecule.atoms() {
                    let d = distance(point, atom.position);
                    let gaussian = (-exponent * d * d).exp();
                    acc[0] += weight * norm * gaussian;
                    if d > 0.0 {
                        acc[1] += weight * gaussian / d;
                    }
                }
            });
            let count_error = (values[0] - molecule.len() as f64).abs() / molecule.len() as f64;
            let expected = molecule.len() as f64 * 2.0 * std::f64::consts::PI / exponent;
            let coulomb_error = (values[1] - expected).abs() / expected;
            println!(
                "Becke grid {level:?} ({} points): count error {count_error:.3e}, 1/r error \
                 {coulomb_error:.3e}",
                grid.len()
            );
            errors.push((level, count_error.max(coulomb_error)));
        }
        for pair in errors.windows(2) {
            assert!(
                pair[1].1 < pair[0].1,
                "the grid error did not fall from {:?} ({:e}) to {:?} ({:e})",
                pair[0].0,
                pair[0].1,
                pair[1].0,
                pair[1].1
            );
        }
        assert!(
            errors[0].1 <= 1.0e-7,
            "coarsest level error {:e}",
            errors[0].1
        );
        assert!(
            errors[GridLevel::LADDER.len() - 1].1 <= 1.0e-8,
            "production level error {:e}",
            errors[GridLevel::LADDER.len() - 1].1
        );
    }

    /// The fixed-partition reduction is bit-identical at every pool size.
    #[test]
    fn grid_integrals_are_bit_identical_at_every_thread_count() {
        let molecule = water_like();
        let grid = MolecularGrid::becke(&molecule, GridLevel::LADDER[0]).expect("grid");
        let run = |threads: usize| -> Vec<f64> {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| {
                    grid.integrate(1, |point, weight, acc| {
                        acc[0] += weight
                            * (-0.7
                                * (point[0] * point[0]
                                    + point[1] * point[1]
                                    + point[2] * point[2]))
                                .exp();
                    })
                })
        };
        let reference = run(1);
        for threads in [2usize, 3, 7, 16] {
            let other = run(threads);
            assert_eq!(
                reference[0].to_bits(),
                other[0].to_bits(),
                "{threads} threads: {} vs {}",
                reference[0],
                other[0]
            );
        }
    }

    #[test]
    fn the_grid_refuses_coincident_atoms_and_zero_resolution() {
        let doubled = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0; 3],
                },
            ],
            0,
        );
        if let Ok(molecule) = doubled {
            assert!(MolecularGrid::becke(&molecule, GridLevel::LADDER[0]).is_err());
        }
        let error = MolecularGrid::becke(
            &water_like(),
            GridLevel {
                radial: 0,
                polar: 4,
            },
        )
        .unwrap_err();
        assert!(matches!(error, GxtbError::InvalidInput(_)));
    }
}
