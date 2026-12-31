// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! A commensurate field of any direction, through a change of lattice basis.
//!
//! The three face fluxes of a bulk cell, `f_k = B·(a_i × a_j)/Φ₀` with
//! `(i, j, k)` cyclic, fix the field as `B = (Φ₀/V) Σ_k f_k a_k`. All three
//! are rational exactly when `B` is parallel to a lattice vector: with
//! `f_k = g m_k / Q` and `m` coprime, `B ∥ m₁a₁ + m₂a₂ + m₃a₃`. A unimodular
//! change of basis that takes this vector as the third one leaves the crystal
//! unchanged and the flux `g/Q` through one plane only. The magnetic cell of
//! a general direction is then the same `Q × 1` supercell as before; two
//! independently commensurate plaquettes are not needed.
//! See [Zak (1964)](https://doi.org/10.1103/PhysRev.134.A1602).

use super::{CommensurateFlux, FLUX_QUANTUM_AU, cross_product, field_from_flux, gcd};
use crate::error::{GxtbError, Result};
use crate::molecule::{Molecule, dot, norm};
use crate::periodic::Lattice;

/// How the field lies relative to the lattice of a magnetic cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FluxOrientation {
    /// Normal to the plane of two lattice vectors; the first one carries the
    /// columns of the magnetic supercell.
    PlaneNormal((usize, usize)),
    /// Along the lattice vector `k` of a bulk cell. The flux passes through
    /// the plane of the vectors `k+1` (the columns) and `k+2`, cyclically.
    LatticeVector(usize),
}

impl From<(usize, usize)> for FluxOrientation {
    fn from(plane: (usize, usize)) -> Self {
        Self::PlaneNormal(plane)
    }
}

impl FluxOrientation {
    /// The two lattice axes that carry the flux.
    pub fn plane(self) -> (usize, usize) {
        match self {
            Self::PlaneNormal(plane) => plane,
            Self::LatticeVector(axis) => ((axis + 1) % 3, (axis + 2) % 3),
        }
    }
}

/// A field in an arbitrary commensurate direction and the lattice basis whose
/// third vector is parallel to it.
#[derive(Clone, Debug)]
pub struct CommensurateField {
    /// The unimodular transform, `a'_i = Σ_j transform[i][j] a_j`.
    pub transform: [[i64; 3]; 3],
    /// The same lattice in the transformed basis.
    pub lattice: Lattice,
    /// The flux through the first two transformed vectors.
    pub flux: CommensurateFlux,
    /// The face fluxes `B·(a_i × a_j)/Φ₀` of the original basis, face `k`
    /// opposite to `a_k`, over the common denominator `flux.denominator`.
    pub face_numerators: [i64; 3],
    /// The admissible Cartesian field in atomic units.
    pub field_au: [f64; 3],
}

fn bulk(lattice: &Lattice) -> Result<()> {
    if lattice.periodicity().axes() == [true; 3] {
        return Ok(());
    }
    Err(GxtbError::InvalidInput(
        "a field along a lattice vector needs three periodic lattice vectors".into(),
    ))
}

impl CommensurateField {
    /// The orientation of [`Self::flux`] in the transformed basis.
    pub const ORIENTATION: FluxOrientation = FluxOrientation::LatticeVector(2);

    /// Build from the rational face fluxes `numerators[k] / denominator`.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] for a zero denominator, a cell that is not
    /// bulk, or fluxes too large for integer arithmetic.
    pub fn from_face_fluxes(
        lattice: &Lattice,
        numerators: [i64; 3],
        denominator: usize,
    ) -> Result<Self> {
        bulk(lattice)?;
        const LIMIT: u64 = 1 << 30;
        if denominator == 0
            || denominator as u64 > LIMIT
            || numerators.iter().any(|value| value.unsigned_abs() > LIMIT)
        {
            return Err(GxtbError::InvalidInput(format!(
                "the face fluxes {numerators:?}/{denominator} need a positive denominator and \
                 terms of at most {LIMIT}"
            )));
        }
        let content = numerators
            .iter()
            .fold(0, |total, value| gcd(total, value.unsigned_abs()));
        let common = gcd(content, denominator as u64);
        let (content, denominator) = (content / common, denominator / common as usize);
        let face_numerators = numerators.map(|value| value / common as i64);
        let transform = if content == 0 {
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        } else {
            reduced_completion(
                lattice.vectors(),
                face_numerators.map(|value| value / content as i64),
            )
        };
        let vectors = transform.map(|row| combine(lattice.vectors(), row));
        let transformed = Lattice::new(vectors)?;
        // The area of the flux plane perpendicular to the field. Cells are
        // right-handed, so a positive flux points along `a'_3`.
        let area = transformed.volume() / norm(vectors[2]);
        let numerator = content as i64;
        let flux_quanta = numerator as f64 / denominator as f64;
        let magnitude = field_from_flux(flux_quanta, area);
        let direction = vectors[2].map(|x| x / norm(vectors[2]));
        Ok(Self {
            transform,
            lattice: transformed,
            flux: CommensurateFlux {
                numerator,
                denominator,
                flux_quanta,
                field_au: magnitude,
                field_tesla: magnitude * crate::magnetic::field::TESLA_PER_ATOMIC_UNIT,
                requested_field_au: magnitude,
                cell_area_bohr2: area,
            },
            face_numerators,
            field_au: direction.map(|x| x * magnitude),
        })
    }

    /// Accept a Cartesian field whose three face fluxes are all within
    /// `tolerance` quanta of fractions with one common denominator up to
    /// `max_denominator`; the smallest such denominator is used.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] for an incommensurate field, naming the
    /// nearest admissible one in the budget.
    pub fn from_field(
        lattice: &Lattice,
        field_au: [f64; 3],
        max_denominator: usize,
        tolerance: f64,
    ) -> Result<Self> {
        bulk(lattice)?;
        if field_au.iter().any(|value| !value.is_finite())
            || !(tolerance >= 0.0)
            || max_denominator == 0
        {
            return Err(GxtbError::InvalidInput(
                "a commensurate field needs finite components, a non-negative tolerance and a \
                 positive denominator budget"
                    .into(),
            ));
        }
        let vectors = lattice.vectors();
        let fluxes: [f64; 3] = std::array::from_fn(|k| {
            dot(
                field_au,
                cross_product(vectors[(k + 1) % 3], vectors[(k + 2) % 3]),
            ) / FLUX_QUANTUM_AU
        });
        let mut nearest = (f64::INFINITY, 1usize);
        for denominator in 1..=max_denominator {
            let q = denominator as f64;
            let error = fluxes
                .iter()
                .map(|flux| (flux - (flux * q).round() / q).abs())
                .fold(0.0, f64::max);
            if error < nearest.0 {
                nearest = (error, denominator);
            }
            if error <= tolerance {
                nearest = (error, denominator);
                break;
            }
        }
        let (error, denominator) = nearest;
        let q = denominator as f64;
        let mut result = Self::from_face_fluxes(
            lattice,
            fluxes.map(|flux| (flux * q).round() as i64),
            denominator,
        )?;
        if error > tolerance {
            return Err(GxtbError::InvalidInput(format!(
                "the field {field_au:?} a.u. threads {fluxes:?} flux quanta through the three \
                 cell faces, which have no common denominator up to {max_denominator} (nearest \
                 miss {error:.3e} quanta, tolerance {tolerance:.3e}). The nearest admissible \
                 field is {:?} a.u. with face fluxes {:?}/{}",
                result.field_au, result.face_numerators, result.flux.denominator
            )));
        }
        result.flux.requested_field_au = norm(field_au);
        Ok(result)
    }

    /// The same primitive crystal written in the transformed basis.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] when the cell of `primitive` is not the one
    /// this field was built for.
    pub fn primitive(&self, primitive: &Molecule) -> Result<Molecule> {
        let vectors = primitive.cell().map(|cell| *cell.vectors());
        let matches = vectors.is_some_and(|vectors| {
            self.transform
                .iter()
                .zip(self.lattice.vectors())
                .all(|(&row, target)| {
                    let own = combine(&vectors, row);
                    (0..3).all(|a| (own[a] - target[a]).abs() <= 1e-9 * norm(*target))
                })
        });
        if !matches {
            return Err(GxtbError::InvalidInput(
                "the commensurate field was built for another primitive cell".into(),
            ));
        }
        Ok(primitive.clone().with_cell(self.lattice.clone()))
    }
}

fn combine(vectors: &[[f64; 3]; 3], row: [i64; 3]) -> [f64; 3] {
    std::array::from_fn(|component| {
        (0..3)
            .map(|axis| row[axis] as f64 * vectors[axis][component])
            .sum()
    })
}

/// `(g, x, y)` with `x a + y b = g = gcd(|a|, |b|)`.
fn extended_gcd(a: i64, b: i64) -> (i64, i64, i64) {
    let (mut r, mut s, mut t) = ((a, b), (1, 0), (0, 1));
    while r.1 != 0 {
        let quotient = r.0 / r.1;
        r = (r.1, r.0 - quotient * r.1);
        s = (s.1, s.0 - quotient * s.1);
        t = (t.1, t.0 - quotient * t.1);
    }
    if r.0 < 0 {
        (-r.0, -s.0, -t.0)
    } else {
        (r.0, s.0, t.0)
    }
}

/// A unimodular matrix of determinant `+1` with the primitive row `m` last.
/// The first two rows are kept short, which keeps the image lists compact.
fn reduced_completion(vectors: &[[f64; 3]; 3], m: [i64; 3]) -> [[i64; 3]; 3] {
    // A field along one of the lattice vectors keeps the given basis, cyclically
    // relabelled, so that a mesh refers to the vectors the caller chose.
    if let Some(axis) =
        (0..3).find(|&axis| m[axis].abs() == 1 && m[(axis + 1) % 3] == 0 && m[(axis + 2) % 3] == 0)
    {
        let unit = |index: usize| {
            let mut row = [0; 3];
            row[index % 3] = 1;
            row
        };
        return if m[axis] > 0 {
            [unit(axis + 1), unit(axis + 2), m]
        } else {
            [unit(axis + 2), unit(axis + 1), m]
        };
    }
    let (d, x, y) = extended_gcd(m[0], m[1]);
    let (_, s, t) = extended_gcd(d, m[2]);
    // `w = (m₁, m₂, 0)/d` and `(−y, x, 0)` span the first two axes; `m` and
    // `(−t w, s)` span `w` and the third axis.
    let w = if d == 0 { [1, 0] } else { [m[0] / d, m[1] / d] };
    let first = if d == 0 { [0, 1, 0] } else { [-y, x, 0] };
    let mut rows = [first, [-t * w[0], -t * w[1], s], m];
    if determinant(&rows) < 0 {
        rows[0] = rows[0].map(|value| -value);
    }
    for _ in 0..64 {
        let mut changed = false;
        for (target, source) in [(0, 1), (1, 0), (0, 2), (1, 2)] {
            let (a, b) = (
                combine(vectors, rows[target]),
                combine(vectors, rows[source]),
            );
            // Half-way cases stay as they are.
            let ratio = dot(a, b) / dot(b, b);
            if ratio.abs() > 0.5 + 1e-9 {
                let multiple = ratio.round() as i64;
                for axis in 0..3 {
                    rows[target][axis] -= multiple * rows[source][axis];
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    rows
}

fn determinant(rows: &[[i64; 3]; 3]) -> i64 {
    let [a, b, c] = rows;
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lattices() -> [Lattice; 2] {
        [
            [[5.0, 0.0, 0.0], [0.7, 6.1, 0.0], [-0.4, 0.9, 7.3]],
            // Strongly sheared.
            [[5.0, 0.0, 0.0], [13.7, 6.1, 0.0], [-9.4, 16.9, 7.3]],
        ]
        .map(|vectors| Lattice::new(vectors).unwrap())
    }

    #[test]
    fn every_primitive_direction_completes_to_a_unimodular_basis() {
        for lattice in lattices() {
            for a in -4i64..=4 {
                for b in -4i64..=4 {
                    for c in -4i64..=4 {
                        let content =
                            gcd(gcd(a.unsigned_abs(), b.unsigned_abs()), c.unsigned_abs());
                        if content != 1 {
                            continue;
                        }
                        let rows = reduced_completion(lattice.vectors(), [a, b, c]);
                        assert_eq!(rows[2], [a, b, c]);
                        assert_eq!(determinant(&rows), 1, "{rows:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_transformed_plane_carries_the_whole_flux_of_the_field() {
        for lattice in lattices() {
            for (numerators, denominator) in [
                ([1, 2, 3], 5),
                ([2, -4, 6], 7),
                ([0, 3, 0], 6),
                ([-1, 0, 2], 4),
            ] {
                let result =
                    CommensurateField::from_face_fluxes(&lattice, numerators, denominator).unwrap();
                let flux = |vectors: &[[f64; 3]; 3], k: usize| {
                    dot(
                        result.field_au,
                        cross_product(vectors[(k + 1) % 3], vectors[(k + 2) % 3]),
                    ) / FLUX_QUANTUM_AU
                };
                for k in 0..3 {
                    let expected = numerators[k] as f64 / denominator as f64;
                    assert!((flux(lattice.vectors(), k) - expected).abs() < 1e-12);
                    let own = if k == 2 { result.flux.flux_quanta } else { 0.0 };
                    assert!((flux(result.lattice.vectors(), k) - own).abs() < 1e-12);
                }
                let back =
                    CommensurateField::from_field(&lattice, result.field_au, 16, 1e-10).unwrap();
                assert_eq!(back.face_numerators, result.face_numerators);
                assert_eq!(back.transform, result.transform);
                assert_eq!(back.flux.denominator, result.flux.denominator);
            }
        }
    }

    #[test]
    fn an_incommensurate_field_names_the_nearest_one() {
        let [lattice, _] = lattices();
        let error = CommensurateField::from_field(&lattice, [1e-3, 2e-3, 3e-3], 8, 1e-9)
            .unwrap_err()
            .to_string();
        assert!(error.contains("nearest admissible field"), "{error}");
    }
}
