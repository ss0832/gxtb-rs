// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Monochromatic length-gauge response of a frozen molecular Fock operator.
//! Energies, electric fields, dipoles and angular frequencies use atomic units.
//! The photon pencil follows Sambe (1973), DOI 10.1103/PhysRevA.7.2203. The AO sign and metric are derived in docs/floquet-validation.md.

use crate::matrix::Matrix;
#[path = "floquet/dynamics.rs"]
pub mod dynamics;
#[path = "floquet/geometry.rs"]
pub mod geometry;
#[path = "floquet/multitone.rs"]
pub mod multitone;
#[path = "floquet/scc.rs"]
pub mod scc;
#[path = "floquet/scc_exchange_jet.rs"]
mod scc_exchange_jet;
#[path = "floquet/scc_gradient.rs"]
mod scc_gradient;
#[path = "floquet/scc_hessian.rs"]
mod scc_hessian;
#[path = "floquet/tracking.rs"]
pub mod tracking;
use crate::response::perturbation::{AoBlocks, ElectricField, Perturbation, ResponseContext};
use crate::{
    GeneratedScfOptions, GeneratedScfState, GxtbCalculator, GxtbError, Molecule, Result,
    generalized_symmetric_eigen,
};

/// The field is `field * normalized(polarization) * cos(omega*t + phase)`.
#[derive(Clone, Debug)]
pub struct FloquetOptions {
    pub omega: f64,
    pub field: f64,
    pub polarization: [f64; 3],
    pub cutoff: usize,
    pub harmonic_order: usize,
    pub phase: f64,
    pub ramp_steps: usize,
}

#[derive(Clone, Debug)]
pub struct FloquetSpectrum {
    /// Unfolded eigenvalues continued from the occupied central replicas.
    pub quasienergies: Vec<f64>,
    pub quasienergy_shifts: Vec<f64>,
    /// All physical branches in field-free orbital order, including virtual branches.
    pub all_quasienergies: Vec<f64>,
    pub field_free_energies: Vec<f64>,
    pub photon_indices: Vec<isize>,
    /// Per occupied branch, summed over orbitals in each photon sector.
    pub sideband_weights: Vec<Vec<f64>>,
    /// Per occupied branch, period-averaged probability in each field-free MO.
    pub orbital_weights: Vec<Vec<f64>>,
    /// Period-averaged number of electrons projected onto field-free virtual orbitals.
    pub virtual_population: f64,
    /// Electronic dipole coefficients for exp(+i*l*omega*t), orders zero through harmonic_order.
    pub harmonics_real: Vec<[f64; 3]>,
    pub harmonics_imag: Vec<[f64; 3]>,
    /// Electronic dipole change upon driving, averaged over the field period.
    pub rectified_dipole: [f64; 3],
    /// Maximum AO generalized residual norm divided by ||S C||, including omitted neighbor blocks.
    pub residual: f64,
    pub boundary_weight: f64,
    pub max_charge_error: f64,
    pub min_continuation_overlap: f64,
    pub electron_count: usize,
}

impl FloquetSpectrum {
    /// Fixed accuracy targets for the truncated occupied space in atomic units.
    pub fn converged(&self) -> bool {
        self.residual <= 1e-8 && self.boundary_weight <= 1e-8 && self.max_charge_error <= 1e-8
    }
}

/// An integer-filled molecular independent-particle reference: a restricted
/// closed shell (two electrons per occupied orbital) or one spin channel of an
/// unrestricted determinant (one electron per occupied spin orbital).
pub struct FrozenFloquetModel {
    energies: Vec<f64>,
    occupied: usize,
    coupling: [Matrix; 3],
    /// S*C maps MO residuals into the original generalized AO equation.
    metric_orbitals: Matrix,
    /// Electrons per occupied orbital: 2 for a closed shell, 1 for a spin channel.
    occupancy: f64,
}

fn invalid(message: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("Floquet: {message}"))
}

impl FrozenFloquetModel {
    /// Diagonalize the AO pencil F*C=S*C*e. Field operators are +dF/dE.
    pub fn from_ao(
        overlap: &Matrix,
        fock: &Matrix,
        field_operators: &[Matrix; 3],
        electrons: usize,
    ) -> Result<Self> {
        let n = overlap.nrows();
        if electrons == 0 || !electrons.is_multiple_of(2) || electrons / 2 >= n {
            return Err(invalid(
                "a closed shell with an occupied and a virtual orbital is required",
            ));
        }
        for op in [overlap, fock].into_iter().chain(field_operators) {
            if op.nrows() != n
                || op.ncols() != n
                || !op.is_symmetric(1e-11)
                || op.data().iter().any(|x| !x.is_finite())
            {
                return Err(invalid(
                    "the AO matrices must be finite and symmetric with matching dimensions",
                ));
            }
        }
        Self::diagonalize(overlap, fock, field_operators, electrons / 2, 2.0)
    }

    /// One spin channel of an unrestricted determinant: `electrons` singly
    /// occupied spin orbitals of the spin Fock operator. Field operators are
    /// +dF/dE, which for the external field is the same for both spins.
    pub fn from_spin_channel(
        overlap: &Matrix,
        fock: &Matrix,
        field_operators: &[Matrix; 3],
        electrons: usize,
    ) -> Result<Self> {
        let n = overlap.nrows();
        if electrons == 0 || electrons >= n {
            return Err(invalid(
                "a spin channel with an occupied and a virtual orbital is required",
            ));
        }
        Self::validate_matrices(overlap, fock, field_operators)?;
        Self::diagonalize(overlap, fock, field_operators, electrons, 1.0)
    }

    fn validate_matrices(
        overlap: &Matrix,
        fock: &Matrix,
        field_operators: &[Matrix; 3],
    ) -> Result<()> {
        let n = overlap.nrows();
        for op in [overlap, fock].into_iter().chain(field_operators) {
            if op.nrows() != n
                || op.ncols() != n
                || !op.is_symmetric(1e-11)
                || op.data().iter().any(|x| !x.is_finite())
            {
                return Err(invalid(
                    "the AO matrices must be finite and symmetric with matching dimensions",
                ));
            }
        }
        Ok(())
    }

    fn diagonalize(
        overlap: &Matrix,
        fock: &Matrix,
        field_operators: &[Matrix; 3],
        occupied: usize,
        occupancy: f64,
    ) -> Result<Self> {
        let eig = generalized_symmetric_eigen(fock, overlap)?;
        let ct = eig.vectors.transpose();
        let transform = |op: &Matrix| ct.mul(op)?.mul(&eig.vectors);
        let [x, y, z] = field_operators;
        Ok(Self {
            energies: eig.values,
            occupied,
            coupling: [transform(x)?, transform(y)?, transform(z)?],
            metric_orbitals: overlap.mul(&eig.vectors)?,
            occupancy,
        })
    }

    /// Electrons per occupied orbital (2 restricted, 1 for a spin channel).
    pub fn occupancy(&self) -> f64 {
        self.occupancy
    }

    /// Field-free orbital energies of the reference.
    pub fn field_free_energies(&self) -> &[f64] {
        &self.energies
    }

    /// Number of occupied (spin) orbitals.
    pub fn occupied_count(&self) -> usize {
        self.occupied
    }

    /// Extract the actual electric-field perturbation and check the ground-state filling.
    pub fn from_state(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        state: &GeneratedScfState,
    ) -> Result<Self> {
        if molecule.cell().is_some()
            || molecule.spin_multiplicity() != 1
            || state.unrestricted_scf.is_some()
            || state.scf.dc.is_some()
            || options.resolved_electronic_kt() != 0.0
        {
            return Err(invalid(
                "a molecular restricted singlet with zero electronic temperature is required",
            ));
        }
        if !state.scf.converged || !state.scc_converged {
            return Err(invalid("a converged SCF and SCC reference is required"));
        }
        let context = ResponseContext {
            calculator,
            molecule,
            options,
            state,
            density: &state.scf.density,
        };
        let operator = |i| match ElectricField::new(i).first_order(&context)?.fock {
            AoBlocks::Molecular(m) => Ok(m),
            _ => Err(invalid("expected a molecular electric-field operator")),
        };
        let electrons = state.scf.density.trace_product(&state.overlap)?;
        if !electrons.is_finite() || (electrons - electrons.round()).abs() > 1e-7 {
            return Err(invalid("the ground-state density must have integer trace"));
        }
        let model = Self::from_ao(
            &state.overlap,
            &state.scf.fock,
            &[operator(0)?, operator(1)?, operator(2)?],
            electrons.round() as usize,
        )?;
        let sc = &model.metric_orbitals;
        let density_mo = sc.transpose().mul(&state.scf.density)?.mul(sc)?;
        for i in 0..density_mo.nrows() {
            for j in 0..density_mo.ncols() {
                let target = if i == j && i < model.occupied {
                    2.0
                } else {
                    0.0
                };
                if (density_mo[(i, j)] - target).abs() > 2e-6 {
                    return Err(invalid(
                        "the reference density differs from the closed-shell spectral projector",
                    ));
                }
            }
        }
        Ok(model)
    }

    /// Check the dimension, driving parameters and field-free occupation shared by both models.
    fn validate_drive(&self, options: &FloquetOptions) -> Result<(usize, f64)> {
        let n = self.energies.len();
        let m = options.cutoff;
        let size = m
            .checked_mul(2)
            .and_then(|k| k.checked_add(1))
            .and_then(|k| k.checked_mul(n));
        let Some(dim) = size.filter(|d| *d <= 2048) else {
            return Err(invalid(
                "the dense validation solver supports at most 2048 photon-orbital basis functions",
            ));
        };
        if m == 0
            || options.harmonic_order > 2 * m
            || options.ramp_steps == 0
            || !options.omega.is_finite()
            || options.omega <= 0.
            || !options.field.is_finite()
            || !options.phase.is_finite()
        {
            return Err(invalid(
                "use finite drive parameters, positive omega, cutoff and ramp_steps, and harmonic_order <= 2*cutoff",
            ));
        }
        let [x, y, z] = options.polarization;
        let norm = x.hypot(y).hypot(z);
        if !norm.is_finite() || norm == 0. {
            return Err(invalid("polarization must be a finite nonzero vector"));
        }
        for &e in &self.energies[..self.occupied] {
            for &v in &self.energies[self.occupied..] {
                let gap = v - e;
                if (gap - options.omega * (gap / options.omega).round()).abs() < 1e-9 {
                    return Err(invalid(
                        "resonant occupied and virtual replicas make zero-field branch occupation ambiguous",
                    ));
                }
            }
        }
        Ok((dim, norm))
    }

    /// Continue one representative of each field-free orbital through the monochromatic drive.
    pub fn solve(&self, options: &FloquetOptions) -> Result<FloquetSpectrum> {
        Ok(self.tracked_solution(options)?.0)
    }

    fn tracked_solution(&self, options: &FloquetOptions) -> Result<(FloquetSpectrum, Matrix)> {
        let (dim, norm) = self.validate_drive(options)?;
        let n = self.energies.len();
        let m = options.cutoff;
        let photon_indices: Vec<_> = (-(m as isize)..=m as isize).collect();
        let mut w = Matrix::zeros(n, n);
        for (axis, op) in options.polarization.iter().zip(&self.coupling) {
            w.add_scaled_assign(op, 0.5 * options.field * (axis / norm))?;
        }
        let mut previous = Matrix::zeros(dim, n);
        for i in 0..n {
            previous[(m * n + i, i)] = 1.;
        }
        let identity = Matrix::identity(dim);
        let mut all_quasienergies = self.energies.clone();
        let mut min_overlap = 1.0_f64;
        if options.field != 0.0 {
            for step in 1..=options.ramp_steps {
                let mut h = Matrix::zeros(dim, dim);
                let scale = step as f64 / options.ramp_steps as f64;
                for (b, &photon) in photon_indices.iter().enumerate() {
                    for (i, &e) in self.energies.iter().enumerate() {
                        let row = b * n + i;
                        h[(row, row)] = e + photon as f64 * options.omega;
                        if b > 0 {
                            for j in 0..n {
                                let col = (b - 1) * n + j;
                                h[(row, col)] = scale * w[(i, j)];
                                h[(col, row)] = h[(row, col)];
                            }
                        }
                    }
                }
                let eig = generalized_symmetric_eigen(&h, &identity)?;
                let overlaps = previous.transpose().mul(&eig.vectors)?;
                let columns = matched_columns(&overlaps);
                let mut occupied_overlap = Matrix::zeros(self.occupied, self.occupied);
                for (j, &col) in columns.iter().enumerate() {
                    all_quasienergies[j] = eig.values[col];
                    for k in 0..dim {
                        previous[(k, j)] = eig.vectors[(k, col)];
                    }
                    if j < self.occupied {
                        for i in 0..self.occupied {
                            occupied_overlap[(i, j)] = overlaps[(i, col)];
                        }
                    }
                }
                let gram = occupied_overlap.transpose().mul(&occupied_overlap)?;
                let overlap = generalized_symmetric_eigen(&gram, &Matrix::identity(self.occupied))?
                    .values[0]
                    .max(0.)
                    .sqrt();
                min_overlap = min_overlap.min(overlap);
                if overlap < 0.7 {
                    return Err(invalid(
                        "occupied branch continuation is ambiguous; refine the field ramp",
                    ));
                }
            }
        }
        let spectrum = self.observables(
            options,
            &w,
            photon_indices,
            &previous,
            all_quasienergies,
            min_overlap,
        )?;
        Ok((spectrum, previous))
    }

    fn observables(
        &self,
        opts: &FloquetOptions,
        w: &Matrix,
        photons: Vec<isize>,
        amplitudes: &Matrix,
        all_quasienergies: Vec<f64>,
        min_overlap: f64,
    ) -> Result<FloquetSpectrum> {
        let n = self.energies.len();
        let occ = self.occupied;
        let blocks = photons.len();
        let mut sideband = vec![vec![0.; blocks]; occ];
        let mut orbital = vec![vec![0.; n]; occ];
        let mut residual = 0.0_f64;
        let mut boundary_weight = 0.0_f64;
        for a in 0..occ {
            let mut norm2 = 0.;
            let mut err2 = 0.;
            for b in -1..=blocks as isize {
                let mut coeff = vec![0.; n];
                let mut err = vec![0.; n];
                if (0..blocks as isize).contains(&b) {
                    let sector = b as usize;
                    for i in 0..n {
                        let c = amplitudes[(sector * n + i, a)];
                        coeff[i] = c;
                        err[i] = (self.energies[i] + photons[sector] as f64 * opts.omega
                            - all_quasienergies[a])
                            * c;
                        orbital[a][i] += c * c;
                        sideband[a][sector] += c * c;
                    }
                    norm2 += self
                        .metric_orbitals
                        .mul_vec(&coeff)?
                        .iter()
                        .map(|v| v * v)
                        .sum::<f64>();
                }
                for neighbor in [b - 1, b + 1]
                    .into_iter()
                    .filter(|k| (0..blocks as isize).contains(k))
                {
                    for i in 0..n {
                        for j in 0..n {
                            err[i] += w[(i, j)] * amplitudes[(neighbor as usize * n + j, a)];
                        }
                    }
                }
                err2 += self
                    .metric_orbitals
                    .mul_vec(&err)?
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>();
            }
            residual = residual.max((err2 / norm2).sqrt());
            boundary_weight = boundary_weight.max(sideband[a][0] + sideband[a][blocks - 1]);
        }
        let mut harmonics_real = Vec::new();
        let mut harmonics_imag = Vec::new();
        for k in 0..=opts.harmonic_order {
            let mut dipole = [0.; 3];
            for (value, op) in dipole.iter_mut().zip(&self.coupling) {
                for b in 0..blocks - k {
                    for a in 0..occ {
                        for i in 0..n {
                            for j in 0..n {
                                *value -= self.occupancy
                                    * amplitudes[(b * n + i, a)]
                                    * op[(i, j)]
                                    * amplitudes[((b + k) * n + j, a)];
                            }
                        }
                    }
                }
            }
            let (sin, cos) = (k as f64 * opts.phase).sin_cos();
            harmonics_real.push(dipole.map(|x| x * cos));
            harmonics_imag.push(dipole.map(|x| x * sin));
        }
        let rectified_dipole = std::array::from_fn(|axis| {
            harmonics_real[0][axis]
                + self.occupancy * (0..occ).map(|i| self.coupling[axis][(i, i)]).sum::<f64>()
        });
        // The periodic parts of distinct physical states must remain orthonormal at each time.
        let samples = 8 * opts.cutoff + 1;
        let mut max_charge_error = 0.0_f64;
        for point in 0..samples {
            let angle = std::f64::consts::TAU * point as f64 / samples as f64;
            let mut re = Matrix::zeros(n, occ);
            let mut im = Matrix::zeros(n, occ);
            for (b, &photon) in photons.iter().enumerate() {
                let (s, c) = (angle * photon as f64).sin_cos();
                for i in 0..n {
                    for a in 0..occ {
                        let v = amplitudes[(b * n + i, a)];
                        re[(i, a)] += c * v;
                        im[(i, a)] += s * v;
                    }
                }
            }
            let mut trace = 0.;
            for a in 0..occ {
                for j in 0..=a {
                    let mut real = 0.;
                    let mut imag = 0.;
                    for i in 0..n {
                        real += re[(i, a)] * re[(i, j)] + im[(i, a)] * im[(i, j)];
                        imag += re[(i, a)] * im[(i, j)] - im[(i, a)] * re[(i, j)];
                    }
                    if a == j {
                        trace += real;
                        real -= 1.;
                    }
                    if real.hypot(imag) > 1e-2 {
                        return Err(invalid(
                            "truncated states fail pointwise orthonormality; increase the photon cutoff",
                        ));
                    }
                }
            }
            max_charge_error = max_charge_error
                .max((self.occupancy * trace - self.occupancy * occ as f64).abs());
        }
        let quasienergies = all_quasienergies[..occ].to_vec();
        Ok(FloquetSpectrum {
            quasienergy_shifts: quasienergies
                .iter()
                .zip(&self.energies)
                .map(|(q, e)| q - e)
                .collect(),
            quasienergies,
            all_quasienergies,
            field_free_energies: self.energies.clone(),
            photon_indices: photons,
            virtual_population: self.occupancy
                * orbital
                    .iter()
                    .map(|row| row[occ..].iter().sum::<f64>())
                    .sum::<f64>(),
            sideband_weights: sideband,
            orbital_weights: orbital,
            harmonics_real,
            harmonics_imag,
            rectified_dipole,
            residual,
            boundary_weight,
            max_charge_error,
            min_continuation_overlap: min_overlap,
            electron_count: (self.occupancy as usize) * occ,
        })
    }
}

// Rectangular maximum-weight assignment of prior modes to distinct eigenvectors.
// Minimize the negative squared overlaps by augmenting the matching one row at a time.
fn matched_columns(overlap: &Matrix) -> Vec<usize> {
    let (rows, cols) = (overlap.nrows(), overlap.ncols());
    let mut u = vec![0.; rows + 1];
    let mut v = vec![0.; cols + 1];
    let mut matched = vec![0; cols + 1];
    let mut parent = vec![0; cols + 1];
    for i in 1..=rows {
        matched[0] = i;
        let mut best = vec![f64::INFINITY; cols + 1];
        let mut visited = vec![false; cols + 1];
        let mut col = 0;
        loop {
            visited[col] = true;
            let row = matched[col];
            let mut delta = f64::INFINITY;
            let mut next = 0;
            for j in 1..=cols {
                if visited[j] {
                    continue;
                }
                let candidate = -overlap[(row - 1, j - 1)].powi(2) - u[row] - v[j];
                if candidate < best[j] {
                    best[j] = candidate;
                    parent[j] = col;
                }
                if best[j] < delta {
                    delta = best[j];
                    next = j;
                }
            }
            for j in 0..=cols {
                if visited[j] {
                    u[matched[j]] += delta;
                    v[j] -= delta;
                } else {
                    best[j] -= delta;
                }
            }
            col = next;
            if matched[col] == 0 {
                break;
            }
        }
        while col != 0 {
            let next = parent[col];
            matched[col] = matched[next];
            col = next;
        }
    }
    let mut columns = vec![0; rows];
    for j in 1..=cols {
        if matched[j] > 0 {
            columns[matched[j] - 1] = j - 1;
        }
    }
    columns
}

/// Frozen Floquet response of an unrestricted (open-shell) molecular
/// determinant. Each spin channel is an independent frozen Sambe problem with
/// its own spin Fock operator and one electron per occupied spin orbital; the
/// external length-gauge coupling `+dF/dE` is spin independent. Observables
/// add over the channels. A closed-shell unrestricted reference reproduces
/// the restricted model.
pub struct UnrestrictedFloquetModel {
    /// Alpha then beta. A channel without electrons is `None`.
    channels: [Option<FrozenFloquetModel>; 2],
}

/// Spin-resolved frozen Floquet spectrum and its spin-summed observables.
#[derive(Clone, Debug)]
pub struct UnrestrictedFloquetSpectrum {
    pub alpha: Option<FloquetSpectrum>,
    pub beta: Option<FloquetSpectrum>,
    /// Spin-summed electronic dipole coefficients for exp(+i*l*omega*t).
    pub harmonics_real: Vec<[f64; 3]>,
    pub harmonics_imag: Vec<[f64; 3]>,
    pub rectified_dipole: [f64; 3],
    pub virtual_population: f64,
    pub electron_count: usize,
}

impl UnrestrictedFloquetSpectrum {
    pub fn converged(&self) -> bool {
        [&self.alpha, &self.beta]
            .into_iter()
            .flatten()
            .all(FloquetSpectrum::converged)
    }

    fn combine(alpha: Option<FloquetSpectrum>, beta: Option<FloquetSpectrum>) -> Result<Self> {
        let parts: Vec<&FloquetSpectrum> = [&alpha, &beta].into_iter().flatten().collect();
        let first = parts
            .first()
            .ok_or_else(|| invalid("an unrestricted reference needs at least one electron"))?;
        let orders = first.harmonics_real.len();
        let mut real = vec![[0.0; 3]; orders];
        let mut imag = vec![[0.0; 3]; orders];
        let mut rectified = [0.0; 3];
        let mut virtual_population = 0.0;
        let mut electrons = 0;
        for part in &parts {
            for k in 0..orders {
                for axis in 0..3 {
                    real[k][axis] += part.harmonics_real[k][axis];
                    imag[k][axis] += part.harmonics_imag[k][axis];
                }
            }
            for axis in 0..3 {
                rectified[axis] += part.rectified_dipole[axis];
            }
            virtual_population += part.virtual_population;
            electrons += part.electron_count;
        }
        Ok(Self {
            alpha,
            beta,
            harmonics_real: real,
            harmonics_imag: imag,
            rectified_dipole: rectified,
            virtual_population,
            electron_count: electrons,
        })
    }
}

impl UnrestrictedFloquetModel {
    /// Build both spin channels from AO matrices. `electrons = [Nα, Nβ]`.
    pub fn from_ao(
        overlap: &Matrix,
        focks: [&Matrix; 2],
        field_operators: &[Matrix; 3],
        electrons: [usize; 2],
    ) -> Result<Self> {
        let channel = |spin: usize| -> Result<Option<FrozenFloquetModel>> {
            if electrons[spin] == 0 {
                return Ok(None);
            }
            FrozenFloquetModel::from_spin_channel(
                overlap,
                focks[spin],
                field_operators,
                electrons[spin],
            )
            .map(Some)
        };
        let channels = [channel(0)?, channel(1)?];
        if channels.iter().all(Option::is_none) {
            return Err(invalid("an unrestricted reference needs at least one electron"));
        }
        Ok(Self { channels })
    }

    /// Extract the spin Fock operators and the field operator of a converged
    /// zero-temperature unrestricted molecular state and check that each spin
    /// density is the spectral projector of its own Fock operator.
    pub fn from_state(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        state: &GeneratedScfState,
    ) -> Result<Self> {
        let Some(unrestricted) = state.unrestricted_scf.as_ref() else {
            return Err(invalid(
                "an unrestricted SCF reference is required; use the restricted model for closed shells",
            ));
        };
        if molecule.cell().is_some()
            || state.scf.dc.is_some()
            || unrestricted.dc.is_some()
            || options.resolved_electronic_kt() != 0.0
        {
            return Err(invalid(
                "a molecular unrestricted determinant with zero electronic temperature is required",
            ));
        }
        if !state.scf.converged || !state.scc_converged || !unrestricted.converged {
            return Err(invalid("a converged SCF and SCC reference is required"));
        }
        let context = ResponseContext {
            calculator,
            molecule,
            options,
            state,
            density: &state.scf.density,
        };
        let operator = |i| match ElectricField::new(i).first_order(&context)?.fock {
            AoBlocks::Molecular(m) => Ok(m),
            _ => Err(invalid("expected a molecular electric-field operator")),
        };
        let operators = [operator(0)?, operator(1)?, operator(2)?];
        let count = |density: &Matrix| -> Result<usize> {
            let electrons = density.trace_product(&state.overlap)?;
            if !electrons.is_finite() || (electrons - electrons.round()).abs() > 1e-7 {
                return Err(invalid("each spin density must have integer trace"));
            }
            Ok(electrons.round() as usize)
        };
        let electrons = [
            count(&unrestricted.alpha_density)?,
            count(&unrestricted.beta_density)?,
        ];
        let model = Self::from_ao(
            &state.overlap,
            [&unrestricted.alpha_fock, &unrestricted.beta_fock],
            &operators,
            electrons,
        )?;
        for (channel, density) in model
            .channels
            .iter()
            .zip([&unrestricted.alpha_density, &unrestricted.beta_density])
        {
            let Some(channel) = channel else { continue };
            let sc = &channel.metric_orbitals;
            let density_mo = sc.transpose().mul(density)?.mul(sc)?;
            for i in 0..density_mo.nrows() {
                for j in 0..density_mo.ncols() {
                    let target = if i == j && i < channel.occupied { 1.0 } else { 0.0 };
                    if (density_mo[(i, j)] - target).abs() > 2e-6 {
                        return Err(invalid(
                            "a spin density differs from the aufbau projector of its Fock operator",
                        ));
                    }
                }
            }
        }
        Ok(model)
    }

    /// The alpha and beta channel models (`None` for an empty channel).
    pub fn channels(&self) -> [Option<&FrozenFloquetModel>; 2] {
        [self.channels[0].as_ref(), self.channels[1].as_ref()]
    }

    /// Monochromatic drive: both channels follow their occupied branches.
    pub fn solve(&self, options: &FloquetOptions) -> Result<UnrestrictedFloquetSpectrum> {
        let solve = |c: &Option<FrozenFloquetModel>| c.as_ref().map(|m| m.solve(options)).transpose();
        UnrestrictedFloquetSpectrum::combine(solve(&self.channels[0])?, solve(&self.channels[1])?)
    }

    /// Commensurate multicolor drive with an optional static bias.
    pub fn solve_periodic(
        &self,
        options: &multitone::PeriodicDriveOptions,
    ) -> Result<UnrestrictedFloquetSpectrum> {
        let solve = |c: &Option<FrozenFloquetModel>| {
            c.as_ref().map(|m| m.solve_periodic(options)).transpose()
        };
        UnrestrictedFloquetSpectrum::combine(solve(&self.channels[0])?, solve(&self.channels[1])?)
    }
}
