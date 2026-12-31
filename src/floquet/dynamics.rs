// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Coherent, frozen-Fock time evolution from a specified initial Slater determinant.
//! Exponential midpoint follows Castro et al. (2004), DOI 10.1063/1.1774980. The prepared-state benchmark uses Rabi (1937), DOI 10.1103/PhysRev.51.652.

use super::{FrozenFloquetModel, invalid};
use crate::matrix::Matrix;
use crate::{Result, generalized_symmetric_eigen};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Envelope {
    /// Constant amplitude throughout the observation window, switched on at t=0.
    Continuous,
    /// sin²(pi*t/duration) between t=0 and duration.
    SinSquared,
}

#[derive(Clone, Debug)]
pub struct FieldTone {
    pub omega: f64,
    pub amplitude: f64,
    pub polarization: [f64; 3],
    pub phase: f64,
    pub envelope: Envelope,
}

#[derive(Clone, Debug)]
pub struct DynamicsOptions {
    pub tones: Vec<FieldTone>,
    pub dc_field: [f64; 3],
    pub duration: f64,
    pub steps: usize,
    /// Zero-based field-free doubly occupied orbitals. None prepares the ground state.
    pub initial_orbitals: Option<Vec<usize>>,
    /// Angular frequencies to demodulate over the supplied finite time window.
    pub analysis_frequencies: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct DynamicsResult {
    pub times: Vec<f64>,
    /// Spin-summed field-free MO occupations for each sample, including both endpoints.
    pub orbital_populations: Vec<Vec<f64>>,
    pub virtual_population: Vec<f64>,
    pub dipoles: Vec<[f64; 3]>,
    pub analysis_frequencies: Vec<f64>,
    /// Finite-window trapezoidal integral of mu(t)*exp(-i*omega*t)/duration.
    pub harmonics_real: Vec<[f64; 3]>,
    pub harmonics_imag: Vec<[f64; 3]>,
    pub max_charge_error: f64,
}

impl FrozenFloquetModel {
    pub fn propagate(&self, opts: &DynamicsOptions) -> Result<DynamicsResult> {
        self.propagate_with_bath(opts, None, None)
    }

    /// Spin-summed one-body density with optional reset to the field-free ground determinant
    /// and optional field-free MO dephasing. Rates are specified by their positive time constants.
    pub fn propagate_with_bath(
        &self,
        opts: &DynamicsOptions,
        relaxation_time: Option<f64>,
        dephasing_time: Option<f64>,
    ) -> Result<DynamicsResult> {
        if [relaxation_time, dephasing_time]
            .into_iter()
            .flatten()
            .any(|t| !t.is_finite() || t <= 0.)
        {
            return Err(invalid(
                "relaxation and pure-dephasing times must be finite and positive",
            ));
        }
        let n = self.energies.len();
        let occ = self.occupied;
        if !opts.duration.is_finite()
            || opts.duration <= 0.
            || opts.steps == 0
            || opts
                .steps
                .checked_add(1)
                .and_then(|k| k.checked_mul(n + 4))
                .is_none_or(|k| k > 32_000_000)
        {
            return Err(invalid(
                "use a positive duration and step count with at most 32 million stored scalar samples",
            ));
        }
        if opts
            .dc_field
            .iter()
            .chain(&opts.analysis_frequencies)
            .any(|x| !x.is_finite())
            || opts.analysis_frequencies.iter().any(|w| *w < 0.)
        {
            return Err(invalid(
                "DC components and analysis frequencies must be finite, with nonnegative analysis frequencies",
            ));
        }
        let dt = opts.duration / opts.steps as f64;
        let mut projected = Vec::new();
        for tone in &opts.tones {
            let [x, y, z] = tone.polarization;
            let norm = x.hypot(y).hypot(z);
            if !norm.is_finite()
                || norm == 0.
                || !tone.amplitude.is_finite()
                || !tone.phase.is_finite()
                || !tone.omega.is_finite()
                || tone.omega <= 0.
            {
                return Err(invalid(
                    "each tone requires a finite field, phase and nonzero polarization and a positive frequency",
                ));
            }
            projected.push(tone.polarization.map(|p| tone.amplitude * (p / norm)));
        }
        if opts
            .tones
            .iter()
            .map(|t| t.omega)
            .chain(opts.analysis_frequencies.iter().copied())
            .any(|w| w * dt >= std::f64::consts::PI)
        {
            return Err(invalid(
                "sampling grid aliases a drive or analysis frequency; increase steps",
            ));
        }
        let initial = opts
            .initial_orbitals
            .clone()
            .unwrap_or_else(|| (0..occ).collect());
        let mut filled = vec![false; n];
        let mut re = Matrix::zeros(n, n);
        let mut im = Matrix::zeros(n, n);
        if initial.len() != occ {
            return Err(invalid(
                "initial_orbitals must contain one orbital index per occupied pair",
            ));
        }
        for i in initial {
            if i >= n || filled[i] {
                return Err(invalid(
                    "initial orbital indices must be in range and unique",
                ));
            }
            filled[i] = true;
            re[(i, i)] = self.occupancy;
        }
        let identity = Matrix::identity(n);
        let mut result = DynamicsResult {
            times: Vec::with_capacity(opts.steps + 1),
            orbital_populations: Vec::with_capacity(opts.steps + 1),
            dipoles: Vec::with_capacity(opts.steps + 1),
            virtual_population: Vec::with_capacity(opts.steps + 1),
            analysis_frequencies: opts.analysis_frequencies.clone(),
            harmonics_real: vec![[0.; 3]; opts.analysis_frequencies.len()],
            harmonics_imag: vec![[0.; 3]; opts.analysis_frequencies.len()],
            max_charge_error: 0.,
        };
        let mut base = Matrix::zeros(n, n);
        for (i, &e) in self.energies.iter().enumerate() {
            base[(i, i)] = e;
        }
        for (axis, op) in opts.dc_field.iter().zip(&self.coupling) {
            base.add_scaled_assign(op, *axis)?;
        }
        for step in 0..=opts.steps {
            let time = dt * step as f64;
            let populations: Vec<_> = (0..n).map(|i| re[(i, i)]).collect();
            let dipole = [
                -re.trace_product(&self.coupling[0])?,
                -re.trace_product(&self.coupling[1])?,
                -re.trace_product(&self.coupling[2])?,
            ];
            result.max_charge_error = result
                .max_charge_error
                .max((populations.iter().sum::<f64>() - self.occupancy * occ as f64).abs());
            result.times.push(time);
            result.dipoles.push(dipole);
            result
                .virtual_population
                .push(populations[occ..].iter().sum());
            result.orbital_populations.push(populations);
            let weight = if step == 0 || step == opts.steps {
                0.5
            } else {
                1.
            } / opts.steps as f64;
            for (k, w) in opts.analysis_frequencies.iter().enumerate() {
                let (s, c) = (-w * time).sin_cos();
                for (axis, &mu) in dipole.iter().enumerate() {
                    result.harmonics_real[k][axis] += weight * c * mu;
                    result.harmonics_imag[k][axis] += weight * s * mu;
                }
            }
            if step == opts.steps {
                break;
            }
            let midpoint = time + 0.5 * dt;
            let mut drive = [0.; 3];
            for (tone, vector) in opts.tones.iter().zip(&projected) {
                let window = match tone.envelope {
                    Envelope::Continuous => 1.,
                    Envelope::SinSquared => (std::f64::consts::PI * midpoint / opts.duration)
                        .sin()
                        .powi(2),
                };
                let wave = window * (tone.omega * midpoint + tone.phase).cos();
                for axis in 0..3 {
                    drive[axis] += wave * vector[axis];
                }
            }
            let mut h = base.clone();
            for (f, op) in drive.iter().zip(&self.coupling) {
                h.add_scaled_assign(op, *f)?;
            }
            let eig = generalized_symmetric_eigen(&h, &identity)?;
            let vt = eig.vectors.transpose();
            // Exact CPTP reset and dephasing maps commute in the field-free basis.
            // A half step on each side of the unitary gives a second-order splitting.
            let half_reset = relaxation_time.map_or(1., |tau| (-dt / (2. * tau)).exp());
            let half_coherence =
                half_reset * dephasing_time.map_or(1., |tau| (-dt / (2. * tau)).exp());
            let dissipate = |re: &mut Matrix, im: &mut Matrix| {
                if relaxation_time.is_none() && dephasing_time.is_none() {
                    return;
                }
                for i in 0..n {
                    for j in 0..n {
                        if i == j {
                            let equilibrium = if i < occ { self.occupancy } else { 0. };
                            re[(i, i)] = equilibrium + half_reset * (re[(i, i)] - equilibrium);
                        } else {
                            re[(i, j)] *= half_coherence;
                            im[(i, j)] *= half_coherence;
                        }
                    }
                }
            };
            dissipate(&mut re, &mut im);
            let mut next_re = vt.mul(&re)?.mul(&eig.vectors)?;
            let mut next_im = vt.mul(&im)?.mul(&eig.vectors)?;
            for (i, e) in eig.values.iter().enumerate() {
                for (a, other) in eig.values.iter().enumerate() {
                    let (s, c) = (-dt * (e - other)).sin_cos();
                    let (x, y) = (next_re[(i, a)], next_im[(i, a)]);
                    next_re[(i, a)] = c * x - s * y;
                    next_im[(i, a)] = s * x + c * y;
                }
            }
            re = eig.vectors.mul(&next_re)?.mul(&vt)?;
            im = eig.vectors.mul(&next_im)?.mul(&vt)?;
            dissipate(&mut re, &mut im);
        }
        Ok(result)
    }
}
