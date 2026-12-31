// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! TD variational response in the real spin-conserving particle-hole basis.
//! The indefinite metric and stability conditions follow Thouless,
//! <https://doi.org/10.1016/0029-5582(61)90364-9>. Keeping the resonant
//! block alone is the Tamm–Dancoff approximation of Hirata and Head-Gordon,
//! <https://doi.org/10.1016/S0009-2614(99)01149-5>.

use super::{
    ExtendedStateCharacter, ExtendedTdOptions,
    functional::{Functional, Ground},
    invalid, sum,
};
use crate::matrix::Matrix;
use crate::response::TdMethod;
use crate::{Result, virtual_orbitals::symmetric_eigen};

#[derive(Clone, Copy)]
pub(super) struct Pair {
    pub spin: usize,
    pub occupied: usize,
    pub virtual_: usize,
}

pub(super) struct Spectrum {
    pub dimension: usize,
    pub energies: Vec<f64>,
    pub dipoles: Matrix,
    pub strengths: Vec<f64>,
    pub characters: Vec<ExtendedStateCharacter>,
    pub residual: f64,
    pub norm_error: f64,
    pub rpa: Option<RpaSpectrum>,
    pub transitions: Option<Vec<[Matrix; 2]>>,
}

#[derive(Debug)]
pub(super) struct RpaSpectrum {
    energies: Vec<f64>,
    moments: Matrix,
}

impl RpaSpectrum {
    /// Lehmann spectral representation of the retarded linear response.
    /// See the molecular generalized response formulation in Olsen and
    /// Jørgensen, <https://doi.org/10.1063/1.448223>.
    pub fn polarizability(&self, frequency: f64) -> Result<[[f64; 3]; 3]> {
        if !frequency.is_finite() || frequency < 0.0 || !frequency.powi(2).is_finite() {
            return Err(invalid(
                "the polarizability frequency must be finite and nonnegative",
            ));
        }
        let mut tensor = [[0.0; 3]; 3];
        for (i, &energy) in self.energies.iter().enumerate() {
            let denom = (energy - frequency) * (energy + frequency);
            if (energy - frequency).abs() < 64.0 * f64::EPSILON * energy.max(1.0) {
                return Err(invalid(format!(
                    "the requested frequency is at an undamped RPA pole ({energy:.12e} Eh)"
                )));
            }
            let scale = 2.0 * energy / denom;
            for (d, row) in tensor.iter_mut().enumerate() {
                for (e, value) in row.iter_mut().enumerate() {
                    *value += scale * self.moments[(i, d)] * self.moments[(i, e)];
                }
            }
        }
        Ok(tensor)
    }
}

pub(super) fn blocks(
    model: &mut Functional,
    ground: &Ground,
    pairs: &[Pair],
) -> Result<(Matrix, Matrix)> {
    let dimension = pairs.len();
    let n = model.basis.ncols();
    let mut a = Matrix::zeros(dimension, dimension);
    let mut b = Matrix::zeros(dimension, dimension);
    for (j, input) in pairs.iter().enumerate() {
        let c = &ground.orbitals[input.spin].vectors;
        let mut d = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
        for row in 0..n {
            for col in 0..n {
                let value = c[(row, input.virtual_)] * c[(col, input.occupied)];
                if model.restricted {
                    d[0][(row, col)] = value * std::f64::consts::FRAC_1_SQRT_2;
                    d[1][(row, col)] = d[0][(row, col)];
                } else {
                    d[input.spin][(row, col)] = value;
                }
            }
        }
        let [f_a, f_b] = model.kernel(ground, &d[0], &d[1])?;
        let transform = |f: &Matrix, spin: usize| {
            let c = &ground.orbitals[spin].vectors;
            c.transpose().mul(&f.mul(c)?)
        };
        let mo = [
            transform(&f_a, 0)?,
            if model.restricted {
                Matrix::zeros(0, 0)
            } else {
                transform(&f_b, 1)?
            },
        ];
        let spin_factor = if model.restricted {
            std::f64::consts::SQRT_2
        } else {
            1.0
        };
        for (i, output) in pairs.iter().enumerate() {
            let k = &mo[output.spin];
            a[(i, j)] = spin_factor * k[(output.virtual_, output.occupied)];
            b[(i, j)] = spin_factor * k[(output.occupied, output.virtual_)];
        }
        let energies = &ground.orbitals[input.spin].values;
        a[(j, j)] += energies[input.virtual_] - energies[input.occupied];
    }
    for block in [&mut a, &mut b] {
        if block.data().iter().any(|v| !v.is_finite()) {
            return Err(invalid("the response matrix contains a non-finite entry"));
        }
        let defect = block.sub(&block.transpose())?.max_abs();
        if !defect.is_finite() || defect > 1e-9 * block.max_abs().max(1.0) {
            return Err(invalid(format!(
                "the response block lost pair symmetry by {defect:.3e} Eh, as near-dependent added functions amplify the rounding of the integrals; raise the metric cutoff or remove layers"
            )));
        }
        block.symmetrize();
    }
    Ok((a, b))
}

fn positive(values: &[f64], label: &str) -> Result<()> {
    let floor = 64.0
        * f64::EPSILON
        * values.len() as f64
        * values.last().copied().unwrap_or(0.0).abs().max(1.0);
    if values[0] <= floor {
        return Err(invalid(format!(
            "{label} is unstable or singular (lowest eigenvalue {:.6e})",
            values[0],
        )));
    }
    Ok(())
}

fn scaled_columns(matrix: &Matrix, factors: impl Iterator<Item = f64>) -> Matrix {
    let mut out = matrix.clone();
    for (j, f) in factors.enumerate() {
        for i in 0..out.nrows() {
            out[(i, j)] *= f;
        }
    }
    out
}

pub(super) fn amplitudes(
    a: &Matrix,
    b: &Matrix,
    method: TdMethod,
) -> Result<(Vec<f64>, Matrix, Matrix)> {
    if method == TdMethod::Tda {
        let roots = symmetric_eigen(a)?;
        positive(&roots.values, "TDA A")?;
        return Ok((
            roots.values,
            roots.vectors,
            Matrix::zeros(a.nrows(), a.ncols()),
        ));
    }
    // M=A−B is a general positive-definite matrix in this model. The
    // congruence M^(1/2)(A+B)M^(1/2) gives the squared frequencies.
    let minus = symmetric_eigen(&a.sub(b)?)?;
    positive(&minus.values, "RPA A−B")?;
    let factor = scaled_columns(&minus.vectors, minus.values.iter().map(|v| v.sqrt()));
    let inv_factor = scaled_columns(
        &minus.vectors,
        minus.values.iter().map(|v| v.sqrt().recip()),
    );
    let plus_block = sum(a, b)?;
    let squared = symmetric_eigen(&crate::virtual_orbitals::congruence(&plus_block, &factor)?)?;
    positive(&squared.values, "RPA squared frequencies (Eh²)")?;
    let omega: Vec<f64> = squared.values.iter().map(|v| v.sqrt()).collect();
    let plus = scaled_columns(
        &factor.mul(&squared.vectors)?,
        omega.iter().map(|w| w.sqrt().recip()),
    );
    let minus = scaled_columns(
        &inv_factor.mul(&squared.vectors)?,
        omega.iter().map(|w| w.sqrt()),
    );
    let x = sum(&plus, &minus)?.scaled(0.5);
    let y = plus.sub(&minus)?.scaled(0.5);
    Ok((omega, x, y))
}

fn moments(
    model: &Functional,
    ground: &Ground,
    dipole: &[Matrix; 3],
    pairs: &[Pair],
) -> Result<Matrix> {
    let coefficients = [
        model.basis.mul(&ground.orbitals[0].vectors)?,
        model.basis.mul(&ground.orbitals[1].vectors)?,
    ];
    let mut result = Matrix::zeros(pairs.len(), 3);
    let spin_factor = if model.restricted {
        std::f64::consts::SQRT_2
    } else {
        1.0
    };
    for (axis, dipole) in dipole.iter().enumerate() {
        let project = |c: &Matrix| c.transpose().mul(&dipole.mul(c)?);
        let mo = [project(&coefficients[0])?, project(&coefficients[1])?];
        for (k, pair) in pairs.iter().enumerate() {
            result[(k, axis)] = spin_factor * mo[pair.spin][(pair.virtual_, pair.occupied)];
        }
    }
    Ok(result)
}

fn character(
    model: &Functional,
    ground: &Ground,
    pairs: &[Pair],
    counts: &[usize],
    property: &Matrix,
    state: usize,
) -> ExtendedStateCharacter {
    let n0 = model.original_count;
    let mut diffuse = Matrix::zeros(model.basis.ncols() - n0, counts.iter().sum());
    let mut dominant = pairs[0];
    let mut largest = 0.0_f64;
    let mut norm = 0.0;
    for (k, &pair) in pairs.iter().enumerate() {
        let amplitude = property[(k, state)];
        let weight = amplitude * amplitude;
        norm += weight;
        if weight > largest {
            largest = weight;
            dominant = pair;
        }
        let column = pair.occupied + if pair.spin == 1 { counts[0] } else { 0 };
        let c = &ground.orbitals[pair.spin].vectors;
        for i in 0..diffuse.nrows() {
            diffuse[(i, column)] += c[(n0 + i, pair.virtual_)] * amplitude;
        }
    }
    ExtendedStateCharacter {
        spin_channel: if model.restricted {
            "restricted"
        } else {
            ["alpha", "beta"][dominant.spin]
        },
        from: dominant.occupied,
        to: dominant.virtual_,
        pair_weight: largest / norm,
        diffuse_particle_weight: diffuse.data().iter().map(|x| x * x).sum::<f64>() / norm,
    }
}

pub(super) fn pairs(model: &Functional, counts: &[usize]) -> Result<Vec<Pair>> {
    let n = model.basis.ncols();
    let dimension: usize = counts.iter().map(|&occ| occ * (n - occ)).sum();
    if dimension == 0 {
        return Err(invalid("the response has no particle–hole pair"));
    }
    Ok(counts
        .iter()
        .enumerate()
        .flat_map(|(spin, &occ)| {
            (0..occ).flat_map(move |occupied| {
                (occ..n).map(move |virtual_| Pair {
                    spin,
                    occupied,
                    virtual_,
                })
            })
        })
        .collect())
}

pub(super) fn solve_with_shapes(
    model: &mut Functional,
    ground: &Ground,
    counts: [usize; 2],
    dipole: &[Matrix; 3],
    options: &ExtendedTdOptions,
    retain_shapes: bool,
) -> Result<Spectrum> {
    let channels = if model.restricted {
        &counts[..1]
    } else {
        &counts[..]
    };
    let pairs = pairs(model, channels)?;
    let dimension = pairs.len();
    let (a, b) = blocks(model, ground, &pairs)?;
    let (all_energies, x, y) = amplitudes(&a, &b, options.method)?;
    let degeneracy_tolerance = 256.0
        * f64::EPSILON
        * dimension as f64
        * all_energies.last().copied().unwrap_or(0.0).max(1.0);
    let last = all_energies[options.states.min(dimension) - 1];
    let count = all_energies.partition_point(|&e| e <= last + degeneracy_tolerance);
    let property = sum(&x, &y)?;
    let contracted = property
        .transpose()
        .mul(&moments(model, ground, dipole, &pairs)?)?;
    let mut dipoles = Matrix::zeros(count, 3);
    let energies = all_energies[..count].to_vec();
    let mut strengths = Vec::with_capacity(count);
    let mut characters = Vec::with_capacity(count);
    for (i, &omega) in energies.iter().enumerate() {
        for d in 0..3 {
            dipoles[(i, d)] = contracted[(i, d)];
        }
        strengths.push((2.0 / 3.0) * omega * (0..3).map(|d| dipoles[(i, d)].powi(2)).sum::<f64>());
        characters.push(character(model, ground, &pairs, channels, &property, i));
    }
    let ax = sum(&a.mul(&x)?, &b.mul(&y)?)?;
    let ay = sum(&a.mul(&y)?, &b.mul(&x)?)?;
    let gram = x.transpose().mul(&x)?.sub(&y.transpose().mul(&y)?)?;
    let mut residual: f64 = 0.0;
    let mut norm_error: f64 = 0.0;
    for (i, &omega) in all_energies.iter().enumerate() {
        for j in 0..dimension {
            residual = residual.max((ax[(j, i)] - omega * x[(j, i)]).abs());
            if options.method == TdMethod::Rpa {
                residual = residual.max((ay[(j, i)] + omega * y[(j, i)]).abs());
            }
        }
        for j in 0..dimension {
            norm_error = norm_error.max((gram[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs());
        }
    }
    let transitions = if retain_shapes {
        let physical = [
            model.basis.mul(&ground.orbitals[0].vectors)?,
            model.basis.mul(&ground.orbitals[1].vectors)?,
        ];
        let n = model.basis.nrows();
        let mut shapes = Vec::with_capacity(count);
        for root in 0..count {
            let norm = (0..dimension)
                .map(|i| property[(i, root)].powi(2))
                .sum::<f64>()
                .sqrt();
            let mut spin = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
            for (index, pair) in pairs.iter().enumerate() {
                let c = &physical[pair.spin];
                let z = property[(index, root)] / norm;
                for i in 0..n {
                    for j in 0..n {
                        spin[pair.spin][(i, j)] +=
                            z * c[(i, pair.virtual_)] * c[(j, pair.occupied)];
                    }
                }
            }
            if model.restricted {
                spin[0] = spin[0].scaled(std::f64::consts::FRAC_1_SQRT_2);
                spin[1] = spin[0].clone();
            }
            shapes.push(spin);
        }
        Some(shapes)
    } else {
        None
    };
    Ok(Spectrum {
        dimension,
        energies,
        dipoles,
        strengths,
        characters,
        residual,
        norm_error,
        transitions,
        rpa: (options.method == TdMethod::Rpa).then_some(RpaSpectrum {
            energies: all_energies,
            moments: contracted,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inverse_2(a: &Matrix) -> Matrix {
        let det = a[(0, 0)] * a[(1, 1)] - a[(0, 1)] * a[(1, 0)];
        Matrix::from_vec(2, 2, vec![a[(1, 1)], -a[(0, 1)], -a[(1, 0)], a[(0, 0)]])
            .unwrap()
            .scaled(det.recip())
    }

    #[test]
    fn noncommuting_blocks_agree_with_direct_frequency_domain_solve() {
        let a = Matrix::from_vec(2, 2, vec![1.14, 0.13, 0.13, 0.91]).unwrap();
        let b = Matrix::from_vec(2, 2, vec![0.24, 0.09, 0.09, -0.1]).unwrap();
        let dipole = Matrix::from_vec(2, 3, vec![0.81, -0.23, 0.34, -0.20, 0.32, 0.52]).unwrap();
        let (energies, x, y) = amplitudes(&a, &b, TdMethod::Rpa).unwrap();
        assert!(y.max_abs() > 0.05);
        let spectrum = RpaSpectrum {
            energies,
            moments: sum(&x, &y).unwrap().transpose().mul(&dipole).unwrap(),
        };
        let m_inverse = inverse_2(&a.sub(&b).unwrap());
        for frequency in [0.0_f64, 0.25, 0.51, 1.35] {
            let operator = sum(&a, &b)
                .unwrap()
                .sub(&m_inverse.scaled(frequency.powi(2)))
                .unwrap();
            let direct = dipole
                .transpose()
                .mul(&inverse_2(&operator).mul(&dipole).unwrap())
                .unwrap()
                .scaled(2.0);
            let spectral = spectrum.polarizability(frequency).unwrap();
            for d in 0..3 {
                for e in 0..3 {
                    assert!((direct[(d, e)] - spectral[d][e]).abs() < 2e-13);
                }
            }
        }
        assert!(spectrum.polarizability(spectrum.energies[0]).is_err());
    }
}
