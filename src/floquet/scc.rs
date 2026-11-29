// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Periodic fixed points of the adiabatic molecular g-xTB Fock functional in a fixed AO basis.
//! The occupied density can be complex. A converged trajectory is checked at interleaved times.
//! Combine the Sambe action (DOI 10.1103/PhysRevA.7.2203) with the molecular g-xTB energy (DOI 10.26434/chemrxiv-2025-bjxvt). The two adiabatic kernels and collocation solver are project extensions.

use super::{FloquetOptions, FrozenFloquetModel, invalid, matched_columns};
use crate::magnetic::field::zero_field_complex_fock;
use crate::magnetic::scf_complex::{ComplexFockBuilder, ComplexMatrix};
use crate::matrix::Matrix;
use crate::periodic::complex::generalized_hermitian_eigen;
use crate::{
    GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Molecule, Result,
    generalized_symmetric_eigen,
};
use faer::{Mat, c64};

pub struct SccOptions {
    pub kernel: DensityKernel,
    pub drive: FloquetOptions,
    pub samples: usize,
    pub max_iterations: usize,
    pub tolerance: f64,
    pub mixing: f64,
    /// Optional independent self-consistent midpoint time steps over one period.
    pub rt_steps: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensityKernel {
    /// `F[P]` from the Hermitian density, including time-odd exchange.
    FullComplex,
    /// F[Re P] using the E(Sym P) functional of the perturbative response reference.
    RealSymmetric,
}
impl DensityKernel {
    pub fn from_name(value: &str) -> Result<Self> {
        match value {
            "full_complex" => Ok(Self::FullComplex),
            "real_symmetric" => Ok(Self::RealSymmetric),
            _ => Err(invalid("kernel must be full_complex or real_symmetric")),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::FullComplex => "full_complex",
            Self::RealSymmetric => "real_symmetric",
        }
    }
}

pub struct SccSpectrum {
    pub kernel: DensityKernel,
    /// Period-averaged total molecular action, including the field-free nuclear energy.
    pub total_quasienergy: f64,
    pub reference_total_energy: f64,
    pub nuclear_gradient: Option<Vec<[f64; 3]>>,
    pub nuclear_hessian: Option<super::scc_hessian::ActionHessian>,
    pub(super) modes: Mat<c64>,
    pub quasienergies: Vec<f64>,
    pub harmonics_real: Vec<[f64; 3]>,
    pub harmonics_imag: Vec<[f64; 3]>,
    pub virtual_population: f64,
    pub max_charge_error: f64,
    pub max_fock_change: f64,
    pub equation_residual: f64,
    pub iterations: Vec<usize>,
    pub min_continuation_overlap: f64,
    pub rt_periodicity_error: Option<f64>,
    pub rt_harmonic_error: Option<f64>,
    pub rt_harmonics_real: Option<Vec<[f64; 3]>>,
    pub rt_harmonics_imag: Option<Vec<[f64; 3]>>,
    pub converged: bool,
}

fn cis(angle: f64) -> c64 {
    let (s, c) = angle.sin_cos();
    c64::new(c, s)
}

fn density(u: &Mat<c64>) -> Mat<c64> {
    let p = u * u.adjoint();
    Mat::from_fn(p.nrows(), p.ncols(), |i, j| 2. * p[(i, j)])
}

fn max_difference(a: &Mat<c64>, b: &Mat<c64>) -> f64 {
    (0..a.ncols())
        .flat_map(|j| (0..a.nrows()).map(move |i| (a[(i, j)] - b[(i, j)]).norm()))
        .fold(0., f64::max)
}

struct Functional<B> {
    kernel: DensityKernel,
    fock: B,
    orbitals: Mat<c64>,
    w: Matrix,
}
impl<B: ComplexFockBuilder> Functional<B> {
    fn energy_and_fock(&mut self, p: &Mat<c64>) -> Result<(f64, Mat<c64>)> {
        let ao = &self.orbitals * p * self.orbitals.adjoint();
        let n = p.nrows();
        let mut density = ComplexMatrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                density.re[(i, j)] = ao[(i, j)].re;
                if self.kernel == DensityKernel::FullComplex {
                    density.im[(i, j)] = ao[(i, j)].im;
                }
            }
        }
        let (energy, h) = self.fock.energy_and_fock(&density)?;
        if h.hermiticity_defect() > 1e-8 {
            return Err(invalid("the complex g-xTB Fock operator lost Hermiticity"));
        }
        Ok((
            energy,
            self.orbitals.adjoint() * h.to_faer() * &self.orbitals,
        ))
    }
    fn driven_energy_and_fock(&mut self, p: &Mat<c64>, field: f64) -> Result<(f64, Mat<c64>)> {
        let (mut energy, mut h) = self.energy_and_fock(p)?;
        for i in 0..h.nrows() {
            for j in 0..h.ncols() {
                h[(i, j)].re += field * self.w[(i, j)];
                energy += field * p[(j, i)].re * self.w[(i, j)];
            }
        }
        Ok((energy, h))
    }
    fn driven(&mut self, p: &Mat<c64>, field: f64) -> Result<Mat<c64>> {
        Ok(self.driven_energy_and_fock(p, field)?.1)
    }
}

fn periodic_part(
    coeff: &Mat<c64>,
    n: usize,
    cutoff: usize,
    angle: f64,
    weighted: bool,
) -> Mat<c64> {
    Mat::from_fn(n, coeff.ncols(), |i, a| {
        (0..2 * cutoff + 1)
            .map(|b| {
                let photon = b as f64 - cutoff as f64;
                coeff[(b * n + i, a)] * cis(photon * angle) * if weighted { photon } else { 1. }
            })
            .sum()
    })
}

fn moments(model: &FrozenFloquetModel, p: &Mat<c64>) -> [f64; 3] {
    std::array::from_fn(|axis| {
        -(0..p.nrows())
            .flat_map(|i| (0..p.ncols()).map(move |j| model.coupling[axis][(i, j)] * p[(j, i)].re))
            .sum::<f64>()
    })
}

fn diagnostic_charge(p: &Mat<c64>, occ: usize) -> f64 {
    ((0..p.nrows()).map(|i| p[(i, i)].re).sum::<f64>() - 2. * occ as f64).abs()
}

fn eigenspace(
    samples: &[Mat<c64>],
    previous: &Mat<c64>,
    n: usize,
    opts: &FloquetOptions,
) -> Result<(Vec<f64>, Mat<c64>, f64)> {
    let m = opts.cutoff;
    let dimension = n * (2 * m + 1);
    let coeff: Vec<_> = (0..4 * m + 1)
        .map(|index| {
            let photon = index as f64 - 2. * m as f64;
            Mat::from_fn(n, n, |i, j| {
                samples
                    .iter()
                    .enumerate()
                    .map(|(t, h)| {
                        h[(i, j)]
                            * cis(-std::f64::consts::TAU * photon * t as f64 / samples.len() as f64)
                    })
                    .sum::<c64>()
                    / samples.len() as f64
            })
        })
        .collect();
    let sambe = Mat::from_fn(dimension, dimension, |i, j| {
        let mut h = coeff[2 * m + i / n - j / n][(i % n, j % n)];
        if i == j {
            h.re += (i / n) as f64 * opts.omega - m as f64 * opts.omega;
        }
        h
    });
    let eig = generalized_hermitian_eigen(&sambe, &Mat::identity(dimension, dimension))?;
    let overlap = previous.adjoint() * &eig.vectors;
    let mut weights = Matrix::zeros(previous.ncols(), dimension);
    for j in 0..dimension {
        for i in 0..previous.ncols() {
            weights[(i, j)] = overlap[(i, j)].norm();
        }
    }
    let cols = matched_columns(&weights);
    let o = cols.len();
    let block = Mat::from_fn(o, o, |i, j| overlap[(i, cols[j])]);
    let gram = block.adjoint() * &block;
    let singular = generalized_hermitian_eigen(&gram, &Mat::identity(o, o))?.values[0]
        .max(0.)
        .sqrt();
    if singular < 0.7 {
        return Err(invalid(
            "the nonlinear iteration lost the selected occupied subspace",
        ));
    }
    Ok((
        cols.iter().map(|&j| eig.values[j]).collect(),
        Mat::from_fn(dimension, o, |i, j| eig.vectors[(i, cols[j])]),
        singular,
    ))
}

/// Continue a periodic closed-shell density while rebuilding the full complex Fock operator at every phase.
pub fn periodic_scc(
    calc: &GxtbCalculator,
    mol: &Molecule,
    scf: &GeneratedScfOptions,
    state: &GeneratedScfState,
    opts: &SccOptions,
) -> Result<SccSpectrum> {
    solve(calc, mol, scf, state, opts, 0)
}

/// Include the analytic nuclear gradient of the many-electron periodic action.
pub fn periodic_scc_with_gradient(
    calc: &GxtbCalculator,
    mol: &Molecule,
    scf: &GeneratedScfOptions,
    state: &GeneratedScfState,
    opts: &SccOptions,
) -> Result<SccSpectrum> {
    solve(calc, mol, scf, state, opts, 1)
}

/// Include the analytic gradient and implicit-density Cartesian Hessian of the periodic action.
pub fn periodic_scc_with_hessian(
    calc: &GxtbCalculator,
    mol: &Molecule,
    scf: &GeneratedScfOptions,
    state: &GeneratedScfState,
    opts: &SccOptions,
) -> Result<SccSpectrum> {
    solve(calc, mol, scf, state, opts, 2)
}

fn solve(
    calc: &GxtbCalculator,
    mol: &Molecule,
    scf: &GeneratedScfOptions,
    state: &GeneratedScfState,
    opts: &SccOptions,
    nuclear_order: usize,
) -> Result<SccSpectrum> {
    let model = FrozenFloquetModel::from_state(calc, mol, scf, state)?;
    let drive = &opts.drive;
    let m = drive.cutoff;
    let n = model.energies.len();
    let occ = model.occupied;
    let (dimension, norm) = model.validate_drive(drive)?;
    let grid = opts.samples;
    if dimension > 512
        || grid < 4 * m + 1
        || grid.checked_mul(n * n).is_none_or(|v| v > 4_000_000)
        || opts.max_iterations == 0
        || !(0. < opts.tolerance && opts.tolerance.is_finite())
        || !(0. < opts.mixing && opts.mixing <= 1.)
        || (opts.rt_steps != 0 && opts.rt_steps <= 2 * drive.harmonic_order)
    {
        return Err(invalid(
            "invalid SCC truncation, sampling, mixing, iteration or residual controls",
        ));
    }
    let c = generalized_symmetric_eigen(&state.scf.fock, &state.overlap)?.vectors;
    let mut w = Matrix::zeros(n, n);
    for (k, op) in model.coupling.iter().enumerate() {
        w.add_scaled_assign(op, drive.polarization[k] / norm)?;
    }
    let mut functional = Functional {
        kernel: opts.kernel,
        fock: zero_field_complex_fock(state, scf)?,
        orbitals: Mat::from_fn(n, n, |i, j| c64::new(c[(i, j)], 0.)),
        w,
    };
    let base = Mat::from_fn(n, n, |i, j| {
        c64::new(if i == j { model.energies[i] } else { 0. }, 0.)
    });
    let p0 = Mat::from_fn(n, n, |i, j| {
        c64::new(if i == j && i < occ { 2. } else { 0. }, 0.)
    });
    let (reference_electronic_energy, reference_fock) = functional.energy_and_fock(&p0)?;
    let reference_total_energy = calc.calculate(mol, &state.electronic_state)?.energy.total();
    let mismatch = max_difference(&reference_fock, &base);
    if mismatch > 2e-6 {
        return Err(invalid(
            "complex zero-field Fock differs from the reference SCF operator",
        ));
    }
    let mut stored = vec![base; grid];
    let mut modes = Mat::from_fn(dimension, occ, |i, j| {
        c64::new(f64::from(i == m * n + j), 0.)
    });
    let mut energies = model.energies[..occ].to_vec();
    let mut changes = f64::INFINITY;
    let mut minimum = 1.0_f64;
    let mut iterations = Vec::new();
    for ramp in 1..=drive.ramp_steps {
        let field = drive.field * ramp as f64 / drive.ramp_steps as f64;
        for iter in 1..=opts.max_iterations {
            let samples = stored
                .iter()
                .enumerate()
                .map(|(t, h)| {
                    let amp = field
                        * (std::f64::consts::TAU * t as f64 / grid as f64 + drive.phase).cos();
                    Mat::from_fn(n, n, |i, j| h[(i, j)] + amp * functional.w[(i, j)])
                })
                .collect::<Vec<_>>();
            let (q, c, singular) = eigenspace(&samples, &modes, n, drive)?;
            energies = q;
            modes = c;
            minimum = minimum.min(singular);
            changes = 0.;
            for (t, h) in stored.iter_mut().enumerate() {
                let angle = std::f64::consts::TAU * t as f64 / grid as f64;
                let u = periodic_part(&modes, n, m, angle, false);
                let (_, target) = functional.energy_and_fock(&density(&u))?;
                changes = changes.max(max_difference(&target, h));
                for i in 0..n {
                    for j in 0..n {
                        let delta = target[(i, j)] - h[(i, j)];
                        h[(i, j)] += opts.mixing * delta;
                    }
                }
            }
            if changes <= opts.tolerance {
                iterations.push(iter);
                break;
            }
            if iter == opts.max_iterations {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "Floquet SCC did not converge at ramp {ramp}; maximum Fock update {changes:.3e} Eh"
                )));
            }
        }
    }
    let mut harmonic = vec![[c64::new(0., 0.); 3]; drive.harmonic_order + 1];
    let mut residual = 0.0_f64;
    let mut charge = 0.0_f64;
    let mut virtual_population = 0.;
    let mut total_quasienergy = reference_total_energy;
    let mut gradient_state = (nuclear_order > 0).then(|| state.clone());
    let mut nuclear_gradient = (nuclear_order > 0).then(|| vec![[0.; 3]; mol.len()]);
    // Interleave collocation phases. This evaluates the nonlinear time-domain equation, including discarded Fourier modes.
    for point in 0..2 * grid {
        let angle = std::f64::consts::TAU * point as f64 / (2 * grid) as f64;
        let u = periodic_part(&modes, n, m, angle, false);
        let photons = periodic_part(&modes, n, m, angle, true);
        if let (Some(st), Some(sum)) = (&mut gradient_state, &mut nuclear_gradient) {
            let field = drive.field * (angle + drive.phase).cos();
            let g = super::scc_gradient::phase_gradient(
                calc,
                st,
                opts.kernel,
                drive.polarization.map(|p| p / norm * field),
                drive.omega,
                &functional.orbitals,
                &u,
                &photons,
                &energies,
            )?;
            for (a, da) in sum.iter_mut().zip(g) {
                for j in 0..3 {
                    a[j] += da[j] / (2 * grid) as f64;
                }
            }
        }
        let p = density(&u);
        charge = charge.max(diagnostic_charge(&p, occ));
        let gram = u.adjoint() * &u;
        if max_difference(&gram, &Mat::identity(occ, occ)) > 1e-2 {
            return Err(invalid(
                "periodic SCC orbitals fail pointwise orthonormality; increase the photon cutoff",
            ));
        }
        let (energy, h) =
            functional.driven_energy_and_fock(&p, drive.field * (angle + drive.phase).cos())?;
        // For positive photon exponents the expectation of -i d/dt contributes +n*omega.
        let berry: f64 = (0..occ)
            .map(|a| {
                (0..n)
                    .map(|i| (u[(i, a)].conj() * photons[(i, a)]).re)
                    .sum::<f64>()
            })
            .sum();
        total_quasienergy +=
            (energy - reference_electronic_energy + 2. * drive.omega * berry) / (2 * grid) as f64;
        let hu = &h * &u;
        for a in 0..occ {
            let norm = (0..n)
                .map(|i| {
                    (hu[(i, a)] + drive.omega * photons[(i, a)] - energies[a] * u[(i, a)])
                        .norm_sqr()
                })
                .sum::<f64>()
                .sqrt();
            residual = residual.max(norm);
        }
        virtual_population += (occ..n).map(|i| p[(i, i)].re).sum::<f64>() / (2 * grid) as f64;
        let dipole = moments(&model, &p);
        for (k, harm) in harmonic.iter_mut().enumerate() {
            for j in 0..3 {
                harm[j] += cis(-(k as f64) * angle) * dipole[j] / (2 * grid) as f64;
            }
        }
    }
    let rt = if opts.rt_steps == 0 {
        None
    } else {
        let initial = periodic_part(&modes, n, m, 0., false);
        Some(propagate_check(
            &mut functional,
            &model,
            initial,
            drive,
            opts.rt_steps,
            &harmonic,
        )?)
    };
    let converged = residual <= 1e-8_f64.max(10. * opts.tolerance) && charge <= 1e-8;
    if nuclear_order > 0 && !converged {
        return Err(invalid(
            "SCC action nuclear derivatives require a converged periodic branch",
        ));
    }
    let nuclear_hessian = if nuclear_order == 2 {
        Some(super::scc_hessian::evaluate(
            calc, mol, scf, state, opts, &modes,
        )?)
    } else {
        None
    };
    Ok(SccSpectrum {
        nuclear_hessian,
        modes,
        kernel: opts.kernel,
        total_quasienergy,
        reference_total_energy,
        nuclear_gradient,
        quasienergies: energies,
        harmonics_real: harmonic.iter().map(|r| r.map(|z| z.re)).collect(),
        harmonics_imag: harmonic.iter().map(|r| r.map(|z| z.im)).collect(),
        virtual_population,
        max_charge_error: charge,
        max_fock_change: changes,
        equation_residual: residual,
        iterations,
        min_continuation_overlap: minimum,
        rt_periodicity_error: rt.as_ref().map(|a| a.0),
        rt_harmonic_error: rt.as_ref().map(|a| a.1),
        rt_harmonics_real: rt
            .as_ref()
            .map(|a| a.2.iter().map(|r| r.map(|z| z.re)).collect()),
        rt_harmonics_imag: rt
            .as_ref()
            .map(|a| a.2.iter().map(|r| r.map(|z| z.im)).collect()),
        converged,
    })
}

fn evolve(h: &Mat<c64>, u: &Mat<c64>, dt: f64) -> Result<Mat<c64>> {
    let n = h.nrows();
    let eig = generalized_hermitian_eigen(h, &Mat::identity(n, n))?;
    let v = eig.vectors.adjoint() * u;
    let phased = Mat::from_fn(n, u.ncols(), |i, j| v[(i, j)] * cis(-dt * eig.values[i]));
    Ok(&eig.vectors * phased)
}

fn propagate_check<B: ComplexFockBuilder>(
    functional: &mut Functional<B>,
    model: &FrozenFloquetModel,
    initial: Mat<c64>,
    opts: &FloquetOptions,
    steps: usize,
    target: &[[c64; 3]],
) -> Result<(f64, f64, Vec<[c64; 3]>)> {
    let p0 = density(&initial);
    let mut u = initial;
    let dt = std::f64::consts::TAU / (steps as f64 * opts.omega);
    let mut harmonics = vec![[c64::new(0., 0.); 3]; target.len()];
    for step in 0..steps {
        let angle = std::f64::consts::TAU * step as f64 / steps as f64;
        let mut midpoint = density(&u);
        let dip = moments(model, &midpoint);
        for (k, h) in harmonics.iter_mut().enumerate() {
            for j in 0..3 {
                h[j] += cis(-(k as f64) * angle) * dip[j] / steps as f64;
            }
        }
        let field = opts.field * (angle + opts.phase + 0.5 * dt * opts.omega).cos();
        let mut success = false;
        for _ in 0..30 {
            let h = functional.driven(&midpoint, field)?;
            let next = density(&evolve(&h, &u, dt / 2.)?);
            if max_difference(&next, &midpoint) < 1e-11 {
                u = evolve(&h, &u, dt)?;
                success = true;
                break;
            }
            midpoint = next;
        }
        if !success {
            return Err(invalid(
                "independent self-consistent RT midpoint iteration failed; refine rt_steps",
            ));
        }
    }
    let error = harmonics
        .iter()
        .flatten()
        .zip(target.iter().flatten())
        .map(|(a, b)| (a - b).norm())
        .fold(0., f64::max);
    Ok((max_difference(&p0, &density(&u)), error, harmonics))
}
