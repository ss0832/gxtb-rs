// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic centre and contraction derivatives of the physical Gaussian basis.
//! Angular shifts give derivatives before contraction, so the ordinary Hermite
//! kernels also evaluate derivative integrals. See McMurchie and Davidson,
//! <https://doi.org/10.1016/0021-9991(78)90092-X>, and Pulay's moving-basis
//! treatment, <https://doi.org/10.1080/00268976900100941>.

use crate::Result;
use crate::formula::{CoulombShell, coulomb::primitive_nuclear_attraction_raw};
use crate::matrix::Matrix;
use crate::virtual_orbitals::{
    gaussians::{Pair, Term, eri, functions, kinetic, overlap},
    invalid,
};

/// Motion of a contracted shell under one nuclear displacement. The physical
/// Gaussian exponents are fixed. The coefficients carry charge and coordination
/// response of the normalized q-vSZP contraction.
pub(in crate::virtual_orbitals) struct ShellResponse {
    pub center: [f64; 3],
    pub coefficients: Vec<f64>,
}

/// Raw Cartesian expansions of an orbital and its derivatives with respect
/// to two Cartesian coordinates. Empty derivative slices represent zeros.
#[derive(Clone, Copy)]
pub(super) struct OrbitalTerms<'a> {
    pub value: &'a [Term],
    pub x: &'a [Term],
    pub y: &'a [Term],
    pub xy: &'a [Term],
}

fn append_translation(terms: &[Term], velocity: [f64; 3], output: &mut Vec<Term>) {
    for t in terms {
        if t.weight == 0.0 {
            continue;
        }
        for (axis, &v) in velocity.iter().enumerate() {
            if v == 0.0 {
                continue;
            }
            let mut upper = *t;
            upper.angular[axis] += 1;
            upper.weight *= 2.0 * t.exponent * v;
            output.push(upper);
            let l = t.angular[axis];
            if l > 0 {
                let mut lower = *t;
                lower.angular[axis] -= 1;
                lower.weight *= -(l as f64) * v;
                output.push(lower);
            }
        }
    }
}

/// All differentiated orbital functions in physical real-spherical AO order.
/// For an operator anchored at a moving centre, subtract its velocity from
/// both orbital centres. Translation invariance gives the exact derivative
/// with the operator held at its reference coordinates.
pub(super) fn basis_response(
    shells: &[CoulombShell],
    values: &[Vec<Term>],
    response: &[ShellResponse],
    operator_velocity: [f64; 3],
) -> Result<Vec<Vec<Term>>> {
    if response.len() != shells.len()
        || response
            .iter()
            .zip(shells)
            .any(|(d, s)| d.coefficients.len() != s.coefficients.len())
        || values.len()
            != shells
                .iter()
                .map(|s| 2 * s.angular_momentum + 1)
                .sum::<usize>()
    {
        return Err(invalid(
            "Gaussian shell response dimensions do not match the basis",
        ));
    }
    let coefficient_shells: Vec<_> = shells
        .iter()
        .zip(response)
        .map(|(s, d)| CoulombShell {
            coefficients: d.coefficients.clone(),
            ..s.clone()
        })
        .collect();
    let mut derivatives = functions(&coefficient_shells)?;
    let mut ao = 0;
    for (s, d) in shells.iter().zip(response) {
        let velocity = std::array::from_fn(|k| d.center[k] - operator_velocity[k]);
        let next = ao + 2 * s.angular_momentum + 1;
        for (value, derivative) in values[ao..next].iter().zip(&mut derivatives[ao..next]) {
            derivative.retain(|t| t.weight != 0.0);
            append_translation(value, velocity, derivative);
        }
        ao = next;
    }
    Ok(derivatives)
}

/// For `cG`, use `c_xy G + c_x G_y + c_y G_x + c G_xy`. Cartesian nuclear
/// displacements are affine, so the shell and operator accelerations vanish.
pub(super) fn mixed_basis_response(
    shells: &[CoulombShell],
    values: &[Vec<Term>],
    x: &[ShellResponse],
    y: &[ShellResponse],
    mixed_coefficients: &[Vec<f64>],
    operator_x: [f64; 3],
    operator_y: [f64; 3],
) -> Result<Vec<Vec<Term>>> {
    let coefficient_shells = |responses: &[ShellResponse]| {
        if responses.len() != shells.len()
            || responses
                .iter()
                .zip(shells)
                .any(|(d, s)| d.coefficients.len() != s.coefficients.len())
        {
            return Err(invalid(
                "mixed Gaussian shell response dimensions do not match the basis",
            ));
        }
        Ok(shells
            .iter()
            .zip(responses)
            .map(|(s, d)| CoulombShell {
                coefficients: d.coefficients.clone(),
                ..s.clone()
            })
            .collect::<Vec<_>>())
    };
    let cx = functions(&coefficient_shells(x)?)?;
    let cy = functions(&coefficient_shells(y)?)?;
    if mixed_coefficients.len() != shells.len()
        || mixed_coefficients
            .iter()
            .zip(shells)
            .any(|(d, s)| d.len() != s.coefficients.len())
        || values.len() != cx.len()
        || values.len() != cy.len()
    {
        return Err(invalid(
            "mixed Gaussian shell response dimensions do not match the basis",
        ));
    }
    let cxy: Vec<_> = shells
        .iter()
        .zip(mixed_coefficients)
        .map(|(s, d)| CoulombShell {
            coefficients: d.clone(),
            ..s.clone()
        })
        .collect();
    let mut derivatives = functions(&cxy)?;
    let mut ao = 0;
    for (s, (x, y)) in shells.iter().zip(x.iter().zip(y)) {
        let vx = std::array::from_fn(|k| x.center[k] - operator_x[k]);
        let vy = std::array::from_fn(|k| y.center[k] - operator_y[k]);
        for _ in 0..2 * s.angular_momentum + 1 {
            let d = &mut derivatives[ao];
            d.retain(|t| t.weight != 0.0);
            append_translation(&cx[ao], vy, d);
            append_translation(&cy[ao], vx, d);
            let mut translated = Vec::new();
            append_translation(&values[ao], vx, &mut translated);
            append_translation(&translated, vy, d);
            ao += 1;
        }
    }
    Ok(derivatives)
}

pub(super) fn overlap_integral(a: &Term, b: &Term) -> Result<f64> {
    Ok(overlap(a, b, b.angular))
}

pub(super) fn kinetic_integral(a: &Term, b: &Term) -> Result<f64> {
    Ok(kinetic(a, b, overlap(a, b, b.angular)))
}

pub(super) fn attraction_integral(a: &Term, b: &Term, nucleus: [f64; 3]) -> Result<f64> {
    primitive_nuclear_attraction_raw(
        a.exponent, a.angular, a.center, b.exponent, b.angular, b.center, nucleus,
    )
}

fn contracted_integral<const N: usize>(
    terms: [(&[Term], &[Term]); N],
    kernel: &impl Fn(&Term, &Term) -> Result<f64>,
) -> Result<f64> {
    let mut value = 0.0;
    for (bra, ket) in terms {
        for a in bra.iter().filter(|t| t.weight != 0.0) {
            for b in ket.iter().filter(|t| t.weight != 0.0) {
                value += a.weight * b.weight * kernel(a, b)?;
            }
        }
    }
    Ok(value)
}

pub(super) fn two_center_derivative(
    left: &[Vec<Term>],
    right: &[Vec<Term>],
    dleft: &[Vec<Term>],
    dright: &[Vec<Term>],
    kernel: impl Fn(&Term, &Term) -> Result<f64>,
) -> Result<Matrix> {
    let mut matrix = Matrix::zeros(left.len(), right.len());
    for i in 0..left.len() {
        for j in 0..right.len() {
            matrix[(i, j)] =
                contracted_integral([(&dleft[i], &right[j]), (&left[i], &dright[j])], &kernel)?;
        }
    }
    Ok(matrix)
}

pub(super) fn two_center_mixed_derivative(
    left: &[OrbitalTerms<'_>],
    right: &[OrbitalTerms<'_>],
    kernel: impl Fn(&Term, &Term) -> Result<f64>,
) -> Result<Matrix> {
    let mut matrix = Matrix::zeros(left.len(), right.len());
    for (i, a) in left.iter().enumerate() {
        for (j, b) in right.iter().enumerate() {
            matrix[(i, j)] = contracted_integral(
                [(a.xy, b.value), (a.x, b.y), (a.y, b.x), (a.value, b.xy)],
                &kernel,
            )?;
        }
    }
    Ok(matrix)
}

fn append_products(pairs: &mut Vec<Pair>, lhs: &[Term], rhs: &[Term]) -> Result<()> {
    for x in lhs.iter().filter(|t| t.weight != 0.0) {
        for y in rhs.iter().filter(|t| t.weight != 0.0) {
            pairs.push(Pair::new(x, y)?);
        }
    }
    Ok(())
}

/// Hermite expansions of a pair density and its analytic coordinate
/// derivatives. The product rule is applied before the Coulomb contraction.
pub(super) struct PairResponse {
    value: Vec<Pair>,
    x: Vec<Pair>,
    y: Vec<Pair>,
    xy: Vec<Pair>,
}

impl PairResponse {
    pub fn new(a: OrbitalTerms<'_>, b: OrbitalTerms<'_>) -> Result<Self> {
        let mut out = Self {
            value: Vec::new(),
            x: Vec::new(),
            y: Vec::new(),
            xy: Vec::new(),
        };
        append_products(&mut out.value, a.value, b.value)?;
        for (dst, products) in [
            (&mut out.x, [(a.x, b.value), (a.value, b.x)]),
            (&mut out.y, [(a.y, b.value), (a.value, b.y)]),
        ] {
            for (left, right) in products {
                append_products(dst, left, right)?;
            }
        }
        for (left, right) in [(a.xy, b.value), (a.x, b.y), (a.y, b.x), (a.value, b.xy)] {
            append_products(&mut out.xy, left, right)?;
        }
        Ok(Self {
            value: Pair::combine_products(out.value),
            x: Pair::combine_products(out.x),
            y: Pair::combine_products(out.y),
            xy: Pair::combine_products(out.xy),
        })
    }

    pub fn repulsion_derivative(&self, other: &Self) -> Result<f64> {
        Ok(eri(&self.x, &other.value)? + eri(&self.value, &other.x)?)
    }

    /// Contract the AO pair-density and its integral derivatives with
    /// fixed matrix weights before Coulomb integration.
    pub fn contracted<'a>(pairs: impl Iterator<Item = (&'a Self, f64)>) -> Self {
        let mut result = Self {
            value: Vec::new(),
            x: Vec::new(),
            y: Vec::new(),
            xy: Vec::new(),
        };
        for (pair, scale) in pairs.filter(|(_, scale)| *scale != 0.0) {
            for (target, source) in [
                (&mut result.value, &pair.value),
                (&mut result.x, &pair.x),
                (&mut result.y, &pair.y),
                (&mut result.xy, &pair.xy),
            ] {
                target.extend(source.iter().map(|p| p.scaled(scale)));
            }
        }
        Self {
            value: Pair::combine_products(result.value),
            x: Pair::combine_products(result.x),
            y: Pair::combine_products(result.y),
            xy: Pair::combine_products(result.xy),
        }
    }

    pub fn repulsion(&self, other: &Self) -> Result<f64> {
        eri(&self.value, &other.value)
    }

    pub fn repulsion_mixed_derivative(&self, other: &Self) -> Result<f64> {
        Ok(eri(&self.xy, &other.value)?
            + eri(&self.x, &other.y)?
            + eri(&self.y, &other.x)?
            + eri(&self.value, &other.xy)?)
    }
}

#[cfg(test)]
#[test]
fn shifted_f_quartets_match_independent_cartesian_differences() {
    let centers = [
        [0.0, 0.0, 0.0],
        [0.4, 0.2, -0.6],
        [0.2, -0.7, 0.3],
        [-0.5, 0.1, 0.8],
    ];
    let x = [
        [0.2, -0.4, 0.1],
        [-0.1, 0.1, 0.3],
        [0.4, 0.2, -0.1],
        [0.1, -0.2, -0.4],
    ];
    let y = [
        [0.3, 0.1, -0.2],
        [0.1, 0.1, -0.1],
        [-0.1, -0.4, 0.2],
        [0.3, -0.1, -0.2],
    ];
    let shells: Vec<_> = centers
        .into_iter()
        .enumerate()
        .map(|(i, center)| CoulombShell {
            angular_momentum: 3,
            center,
            ao_offset: 7 * i,
            exponents: vec![0.4 + 0.1 * i as f64],
            coefficients: vec![1.0],
        })
        .collect();
    let response = |velocities: [[f64; 3]; 4]| {
        velocities
            .into_iter()
            .map(|center| ShellResponse {
                center,
                coefficients: vec![0.0],
            })
            .collect::<Vec<_>>()
    };
    let aos = functions(&shells).unwrap();
    let x = response(x);
    let y = response(y);
    let zero = [0.0; 3];
    let dx = basis_response(&shells, &aos, &x, zero).unwrap();
    let dy = basis_response(&shells, &aos, &y, zero).unwrap();
    let dxy = mixed_basis_response(&shells, &aos, &x, &y, &vec![vec![0.0]; 4], zero, zero).unwrap();
    let orbital = |index: usize| OrbitalTerms {
        value: aos[index].as_slice(),
        x: dx[index].as_slice(),
        y: dy[index].as_slice(),
        xy: dxy[index].as_slice(),
    };
    // Independent PySCF spherical ERIs at all displaced centres, with
    // Richardson finite differences from 0.002 and 0.001 bohr.
    let oracle = [
        ([0, 2, 3, 5], 4.664576327343487e-3, 8.678224201734390e-3),
        ([1, 1, 6, 2], 2.511960888062527e-2, 1.869317947482407e-2),
        ([6, 5, 1, 4], 1.273267981990172e-2, -3.712578755055498e-3),
        ([3, 3, 3, 3], 8.875430680606659e-2, 6.030397304111525e-2),
        ([4, 5, 2, 6], -2.025667620909917e-3, 2.949084184212906e-3),
        ([2, 4, 5, 0], 1.253497492116816e-3, -1.318169670146394e-3),
    ];
    let mut error = [0.0_f64; 2];
    for ([i, j, k, l], first, mixed) in oracle {
        let a = PairResponse::new(orbital(i), orbital(j + 7)).unwrap();
        let b = PairResponse::new(orbital(k + 14), orbital(l + 21)).unwrap();
        error[0] = error[0].max((a.repulsion_derivative(&b).unwrap() - first).abs());
        error[1] = error[1].max((a.repulsion_mixed_derivative(&b).unwrap() - mixed).abs());
    }
    assert!(error.iter().all(|&e| e < 2e-9), "{error:?}");
    println!("First and mixed nuclear f-quartet derivative max errors {error:?}");
}
