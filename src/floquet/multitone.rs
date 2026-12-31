// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Stationary, commensurate multicolor Floquet response with a static bias.
//! The Fourier-block construction follows Shirley (1965), DOI 10.1103/PhysRev.138.B979. See docs/floquet-validation.md for the common-frequency and static-field convention.

use super::dynamics::{Envelope, FieldTone};
use super::{FloquetSpectrum, FrozenFloquetModel, invalid, matched_columns};
use crate::Result;
use crate::matrix::Matrix;
use crate::periodic::complex::generalized_hermitian_eigen;
use faer::{Mat, c64};

#[derive(Clone, Debug)]
pub struct PeriodicDriveOptions {
    pub fundamental: f64,
    pub tones: Vec<FieldTone>,
    pub dc_field: [f64; 3],
    pub cutoff: usize,
    pub harmonic_order: usize,
    pub ramp_steps: usize,
}

impl FrozenFloquetModel {
    /// Build complex positive/negative Fourier blocks of the field coupling and continue physical branches.
    pub fn solve_periodic(&self, opts: &PeriodicDriveOptions) -> Result<FloquetSpectrum> {
        let (n, occ, m) = (self.energies.len(), self.occupied, opts.cutoff);
        let dim = m
            .checked_mul(2)
            .and_then(|k| k.checked_add(1))
            .and_then(|blocks| blocks.checked_mul(n))
            .filter(|dim| *dim <= 1024)
            .ok_or_else(|| {
                invalid("the dense multicolor solver supports at most 1024 photon-orbital basis functions")
            })?;
        if m == 0
            || opts.ramp_steps == 0
            || opts.harmonic_order > 2 * m
            || opts.fundamental <= 0.
            || !opts.fundamental.is_finite()
            || opts.dc_field.iter().any(|x| !x.is_finite())
        {
            return Err(invalid(
                "invalid multicolor Floquet frequency, cutoff, order, DC bias or field ramp",
            ));
        }
        let mut couplings = std::collections::BTreeMap::new();
        let dc = Mat::from_fn(n, n, |i, j| {
            c64::new(
                (0..3)
                    .map(|axis| opts.dc_field[axis] * self.coupling[axis][(i, j)])
                    .sum(),
                0.,
            )
        });
        couplings.insert(0_isize, dc);
        for tone in &opts.tones {
            let [x, y, z] = tone.polarization;
            let norm = x.hypot(y).hypot(z);
            let ratio = tone.omega / opts.fundamental;
            if tone.envelope != Envelope::Continuous
                || !ratio.is_finite()
                || ratio < 1. - 1e-10
                || (ratio - ratio.round()).abs() > 1e-10
                || ratio.round() > m as f64
            {
                return Err(invalid(
                    "stationary tones require integer multiples of the fundamental within the cutoff; use time propagation for incommensurate or pulsed drives",
                ));
            }
            if !norm.is_finite()
                || norm == 0.
                || !tone.amplitude.is_finite()
                || !tone.phase.is_finite()
            {
                return Err(invalid(
                    "each tone requires finite field, phase and nonzero polarization",
                ));
            }
            let index = ratio.round() as isize;
            let (s, c) = tone.phase.sin_cos();
            let phase = c64::new(c, s) * (0.5 * tone.amplitude);
            let positive = couplings.entry(index).or_insert_with(|| Mat::zeros(n, n));
            for i in 0..n {
                for j in 0..n {
                    positive[(i, j)] += phase
                        * (0..3)
                            .map(|k| (tone.polarization[k] / norm) * self.coupling[k][(i, j)])
                            .sum::<f64>();
                }
            }
        }
        let negative: Vec<_> = couplings
            .iter()
            .filter(|(k, _)| **k > 0)
            .map(|(&k, v)| (-k, Mat::from_fn(n, n, |i, j| v[(j, i)].conj())))
            .collect();
        couplings.extend(negative);
        for &e in &self.energies[..occ] {
            for &v in &self.energies[occ..] {
                let gap = v - e;
                if (gap - (gap / opts.fundamental).round() * opts.fundamental).abs() < 1e-9 {
                    return Err(invalid("resonant zero-field occupation is ambiguous"));
                }
            }
        }
        let photons: Vec<_> = (-(m as isize)..=m as isize).collect();
        let mut prev = Mat::from_fn(dim, n, |i, j| c64::new(f64::from(i == m * n + j), 0.));
        let mut energies = self.energies.clone();
        let mut minimum = 1.0_f64;
        let id = Mat::identity(dim, dim);
        for step in 1..=opts.ramp_steps {
            let scale = step as f64 / opts.ramp_steps as f64;
            let h = Mat::from_fn(dim, dim, |i, j| {
                let (b, q) = (i / n, j / n);
                let mut value = couplings
                    .get(&(b as isize - q as isize))
                    .map_or(c64::new(0., 0.), |v| v[(i % n, j % n)] * scale);
                if i == j {
                    value.re += self.energies[i % n] + photons[b] as f64 * opts.fundamental;
                }
                value
            });
            let eig = generalized_hermitian_eigen(&h, &id)?;
            let overlap = prev.adjoint() * &eig.vectors;
            let mut magnitudes = Matrix::zeros(n, dim);
            for i in 0..n {
                for j in 0..dim {
                    magnitudes[(i, j)] = overlap[(i, j)].norm();
                }
            }
            let assignment = matched_columns(&magnitudes);
            let selected = Mat::from_fn(occ, occ, |i, j| overlap[(i, assignment[j])]);
            let gram = selected.adjoint() * &selected;
            let singular = generalized_hermitian_eigen(&gram, &Mat::identity(occ, occ))?.values[0]
                .max(0.)
                .sqrt();
            if singular < 0.7 {
                return Err(invalid(
                    "ambiguous occupied branch; increase the amplitude ramp resolution",
                ));
            }
            minimum = minimum.min(singular);
            energies = assignment.iter().map(|&j| eig.values[j]).collect();
            prev = Mat::from_fn(dim, n, |i, j| eig.vectors[(i, assignment[j])]);
        }
        let blocks = photons.len();
        let kmax = *couplings.keys().last().unwrap_or(&0);
        let mut sideband = vec![vec![0.; blocks]; occ];
        let mut orbital = vec![vec![0.; n]; occ];
        let mut residual = 0.0_f64;
        let mut boundary = 0.0_f64;
        for a in 0..occ {
            let mut error2 = 0.;
            let mut normal2 = 0.;
            for b in -kmax..blocks as isize + kmax {
                let mut error = vec![c64::new(0., 0.); n];
                let mut metric_norm = vec![c64::new(0., 0.); n];
                if (0..blocks as isize).contains(&b) {
                    for i in 0..n {
                        let v = prev[(b as usize * n + i, a)];
                        let weight = v.norm_sqr();
                        sideband[a][b as usize] += weight;
                        orbital[a][i] += weight;
                        error[i] += v
                            * (self.energies[i] + photons[b as usize] as f64 * opts.fundamental
                                - energies[a]);
                        for j in 0..n {
                            metric_norm[j] += self.metric_orbitals[(j, i)] * v;
                        }
                    }
                }
                for (q, op) in &couplings {
                    let neighbor = b - q;
                    if (0..blocks as isize).contains(&neighbor) {
                        for i in 0..n {
                            for j in 0..n {
                                error[i] += op[(i, j)] * prev[(neighbor as usize * n + j, a)];
                            }
                        }
                    }
                }
                for j in 0..n {
                    let e: c64 = (0..n)
                        .map(|i| self.metric_orbitals[(j, i)] * error[i])
                        .sum();
                    error2 += e.norm_sqr();
                    normal2 += metric_norm[j].norm_sqr();
                }
            }
            boundary = boundary.max(sideband[a][0] + sideband[a][blocks - 1]);
            residual = residual.max((error2 / normal2).sqrt());
        }
        let mut real = Vec::new();
        let mut imag = Vec::new();
        for k in 0..=opts.harmonic_order {
            let mut mu = [c64::new(0., 0.); 3];
            for axis in 0..3 {
                for b in 0..blocks - k {
                    for a in 0..occ {
                        for i in 0..n {
                            for j in 0..n {
                                mu[axis] -= self.occupancy
                                    * prev[(b * n + i, a)].conj()
                                    * self.coupling[axis][(i, j)]
                                    * prev[((b + k) * n + j, a)];
                            }
                        }
                    }
                }
            }
            real.push(mu.map(|z| z.re));
            imag.push(mu.map(|z| z.im));
        }
        let mut max_charge_error = 0.0_f64;
        for k in 0..8 * m + 1 {
            let t = std::f64::consts::TAU * k as f64 / (8 * m + 1) as f64;
            let u = Mat::from_fn(n, occ, |i, a| {
                photons
                    .iter()
                    .enumerate()
                    .map(|(b, &q)| {
                        let (s, c) = (q as f64 * t).sin_cos();
                        c64::new(c, s) * prev[(b * n + i, a)]
                    })
                    .sum::<c64>()
            });
            let gram = u.adjoint() * &u;
            let mut charge = 0.;
            for a in 0..occ {
                charge += self.occupancy * gram[(a, a)].re;
                for j in 0..occ {
                    if (gram[(a, j)] - f64::from(a == j)).norm() > 1e-2 {
                        return Err(invalid(
                            "multicolor occupied modes fail pointwise orthonormality; increase cutoff",
                        ));
                    }
                }
            }
            max_charge_error = max_charge_error.max((charge - self.occupancy * occ as f64).abs());
        }
        let rectified = std::array::from_fn(|axis| {
            real[0][axis] + self.occupancy * (0..occ).map(|i| self.coupling[axis][(i, i)]).sum::<f64>()
        });
        Ok(FloquetSpectrum {
            quasienergies: energies[..occ].to_vec(),
            quasienergy_shifts: (0..occ).map(|i| energies[i] - self.energies[i]).collect(),
            all_quasienergies: energies,
            field_free_energies: self.energies.clone(),
            photon_indices: photons,
            virtual_population: self.occupancy
                * orbital
                    .iter()
                    .map(|row| row[occ..].iter().sum::<f64>())
                    .sum::<f64>(),
            orbital_weights: orbital,
            sideband_weights: sideband,
            harmonics_real: real,
            harmonics_imag: imag,
            rectified_dipole: rectified,
            residual,
            boundary_weight: boundary,
            max_charge_error,
            min_continuation_overlap: minimum,
            electron_count: (self.occupancy as usize) * occ,
        })
    }
}
