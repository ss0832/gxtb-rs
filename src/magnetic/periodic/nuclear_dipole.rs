// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gaussian matrix elements of the periodic nuclear dipole field.
//!
//! The tin-foil, zero-mean field is \(-\nabla\Gamma_{\rm per}\).
//! Its reciprocal coefficients are \(-i (4\pi/V) G/G^2\) for \(G\ne0\).
//! The Gaussian product theorem makes the reciprocal matrix elements
//! exponentially convergent without a real-space Ewald split. The
//! numerator contains the exact Fourier transform of the Cartesian
//! Gaussian pair or its ket derivative, including the phase of the
//! primitive-pair product centre.
//!
//! The periodic array of local moments follows the zero-macroscopic-field
//! convention of [Thonhauser et al.](https://arxiv.org/abs/0709.4429). The
//! separate uniform-field response enters direct shielding as in
//! [Pickard and Mauri](https://doi.org/10.1103/PhysRevB.63.245101).

use faer::c64;

use crate::error::{GxtbError, Result};
use crate::formula::coulomb::{CoulombShell, coulomb_basis_ao_count};
use crate::formula::diatomic::{cartesian_angular_tuples, spherical_overlap_from_cartesian};
use crate::formula::overlap::cartesian_primitive_normalization;
use crate::hessian::cpscf::refuse_smeared_reference;
use crate::integrals::GeneratedScfState;
use crate::magnetic::giao::SPEED_OF_LIGHT_AU;
use crate::magnetic::london::london_moment_1d_orders;
use crate::magnetic::susceptibility::{
    AntiHermitianKernel, ImaginaryResponse, ImaginarySector, UnrestrictedImaginarySector,
    antisymmetry_defect,
};
use crate::matrix::Matrix;
use crate::molecule::dot;
use crate::periodic::neighbors::pair_margin_positions;
use crate::periodic::{Lattice, lattice_translations_within};
use crate::response::ResponseSolverConfig;
use crate::response::assembly_2np1::unrestricted_system;
use crate::response::perturbation::Provenance;
use crate::response::solver::{ResponseReport, SolveSummary};

/// Nuclear moment operators between the home basis and its translated copy.
#[derive(Clone, Debug)]
pub struct NuclearDipoleImage {
    /// Primitive integer translation of the ket.
    pub image: [i32; 3],
    /// Cartesian ket translation, bohr.
    pub translation: [f64; 3],
    /// Raw PSO operators \(\epsilon_{\alpha\beta\gamma}E_\beta\nabla_\gamma\)
    /// in bohr⁻³. Multiply by \(-i/c\) for the linear orbital Hamiltonian.
    pub pso: [Matrix; 3],
    /// Raw mixed DSO operators in bohr⁻¹, with position referred to each AO
    /// pair's midpoint. Indices are uniform magnetic field and nuclear
    /// moment respectively. The kinetic energy prefactor is \(1/(2c^2)\).
    pub dso_midpoint: [[Matrix; 3]; 3],
}

/// The first-order periodic orbital response to one repeated nuclear dipole.
#[derive(Clone, Debug)]
pub struct PeriodicNuclearDensityResponse {
    /// Zero-based atom bearing the moment in the represented cell.
    pub atom: usize,
    /// Imaginary Fock derivatives from the bare nuclear perturbation.
    pub bare_fock: [Matrix; 3],
    /// Imaginary AO density derivatives per spin channel and moment axis.
    /// One spin-summed matrix set is returned for a restricted state.
    pub density: Vec<[Matrix; 3]>,
    /// Imaginary exchange Fock response per spin channel and moment axis.
    pub induced_fock: Vec<[Matrix; 3]>,
    /// Greatest measured relative residual of the three moment solves.
    pub residual: f64,
    /// Total number of response operator applications.
    pub iterations: usize,
    /// Whether every coupled response converged.
    pub converged: bool,
    /// Actual provenance of the computed orbital response.
    pub provenance: Provenance,
    /// Response diagnostics.
    pub warnings: Vec<String>,
}

struct FourierMode {
    wave: [f64; 3],
    field_coefficients: [f64; 3],
}

struct PrimitivePair<'a> {
    center_a: [f64; 3],
    center_b: [f64; 3],
    angular_a: [usize; 3],
    angular_b: [usize; 3],
    exponent_a: f64,
    exponent_b: f64,
    modes: &'a [FourierMode],
    nucleus: [f64; 3],
}

impl PrimitivePair<'_> {
    fn axis_moment(
        &self,
        axis: usize,
        ket_angular: usize,
        wave: f64,
        origin: f64,
        re: &mut [f64],
        im: &mut [f64],
    ) {
        london_moment_1d_orders(
            self.angular_a[axis],
            ket_angular,
            self.exponent_a,
            self.exponent_b,
            self.center_a[axis],
            self.center_b[axis],
            origin,
            wave,
            re,
            im,
        );
    }

    fn operators(&self) -> [f64; 12] {
        let mut operators = [0.0; 12];
        let p = self.exponent_a + self.exponent_b;
        let centre_minus_nucleus = std::array::from_fn(|axis| {
            (self.exponent_a * (self.center_a[axis] - self.nucleus[axis])
                + self.exponent_b * (self.center_b[axis] - self.nucleus[axis]))
                / p
        });
        let midpoint: [f64; 3] =
            std::array::from_fn(|axis| 0.5 * (self.center_a[axis] + self.center_b[axis]));
        for mode in self.modes {
            let phase = crate::periodic::complex::unit_phase(dot(mode.wave, centre_minus_nucleus));
            let mut base = [c64::new(0.0, 0.0); 3];
            let mut position = base;
            let mut derivative = base;
            for axis in 0..3 {
                let ell = self.angular_b[axis];
                let wave = mode.wave[axis];
                let origin = midpoint[axis];
                let mut re = [0.0; 2];
                let mut im = [0.0; 2];
                self.axis_moment(axis, ell, wave, origin, &mut re, &mut im);
                base[axis] = c64::new(re[0], im[0]);
                position[axis] = c64::new(re[1], im[1]);
                self.axis_moment(axis, ell + 1, wave, origin, &mut re[..1], &mut im[..1]);
                derivative[axis] = -2.0 * self.exponent_b * c64::new(re[0], im[0]);
                if ell > 0 {
                    self.axis_moment(axis, ell - 1, wave, origin, &mut re[..1], &mut im[..1]);
                    derivative[axis] += ell as f64 * c64::new(re[0], im[0]);
                }
            }
            let integrated = |axes: &[c64; 3], axis: usize| {
                let first = (axis + 1) % 3;
                let second = (axis + 2) % 3;
                (phase * axes[axis] * base[first] * base[second]).im
            };
            let derivative = [0, 1, 2].map(|axis| integrated(&derivative, axis));
            let position = [0, 1, 2].map(|axis| integrated(&position, axis));
            let field = mode.field_coefficients;
            let trace = dot(field, position);
            for alpha in 0..3 {
                let first = (alpha + 1) % 3;
                let second = (alpha + 2) % 3;
                operators[alpha] +=
                    field[first] * derivative[second] - field[second] * derivative[first];
                for beta in 0..3 {
                    operators[3 + 3 * alpha + beta] += if alpha == beta {
                        trace - field[alpha] * position[beta]
                    } else {
                        -field[alpha] * position[beta]
                    };
                }
            }
        }
        operators
    }
}

/// Integrate the tin-foil periodic nuclear dipole on Gaussian AO images.
///
/// The explicit cutoffs are the maximum bra--ket centre separation in
/// bohr and the reciprocal sphere radius in bohr⁻¹. The caller can verify
/// independent convergence of both. The omitted reciprocal zero mode
/// means the source has no macroscopic magnetic field. These matrices
/// are Hamiltonian ingredients and do not include screening or a
/// magnetization or shielding response.
pub fn periodic_nuclear_dipole_operators(
    lattice: &Lattice,
    shells: &[CoulombShell],
    nucleus: [f64; 3],
    real_cutoff: f64,
    reciprocal_cutoff: f64,
) -> Result<Vec<NuclearDipoleImage>> {
    if lattice.periodicity().axes() != [true; 3] {
        return Err(GxtbError::InvalidInput(
            "the periodic nuclear dipole operator requires a three-dimensional bulk lattice".into(),
        ));
    }
    if ![real_cutoff, reciprocal_cutoff]
        .into_iter()
        .all(|cutoff| cutoff.is_finite() && cutoff > 0.0)
        || !nucleus.iter().all(|value| value.is_finite())
        || shells.is_empty()
    {
        return Err(GxtbError::InvalidInput(
            "the periodic nuclear dipole needs positive finite cutoffs, a finite nucleus and a nonempty basis"
                .into(),
        ));
    }
    for shell in shells {
        shell.validate()?;
        if !shell
            .coefficients
            .iter()
            .chain(&shell.center)
            .all(|value| value.is_finite())
        {
            return Err(GxtbError::InvalidInput(
                "non-finite Gaussian shell for the periodic nuclear dipole".into(),
            ));
        }
    }
    let reciprocal_lattice = Lattice::new(*lattice.reciprocal())?;
    let prefactor = 8.0 * std::f64::consts::PI / lattice.volume();
    let modes: Vec<_> = lattice_translations_within(&reciprocal_lattice, reciprocal_cutoff, 0.0)?
        .into_iter()
        // A single member of each conjugate pair is sufficient. Its factor
        // of two is included in the prefactor.
        .filter(|point| {
            point.n > [0; 3]
                && dot(point.translation, point.translation)
                    <= reciprocal_cutoff * reciprocal_cutoff
        })
        .map(|point| {
            let wave = point.translation;
            let scale = prefactor / dot(wave, wave);
            FourierMode {
                wave,
                field_coefficients: wave.map(|value| scale * value),
            }
        })
        .collect();
    if modes.is_empty() {
        return Err(GxtbError::InvalidInput(
            "the periodic nuclear dipole reciprocal cutoff contains no nonzero vectors".into(),
        ));
    }
    let centres: Vec<_> = shells.iter().map(|shell| shell.center).collect();
    let margin = pair_margin_positions(lattice, &centres);
    let images = lattice_translations_within(lattice, real_cutoff, margin)?;
    let nao = coulomb_basis_ao_count(shells);
    let angular: Vec<_> = shells
        .iter()
        .map(|shell| cartesian_angular_tuples(shell.angular_momentum))
        .collect();
    let mut result = Vec::new();
    let radius_squared = real_cutoff * real_cutoff;
    let within_cutoff = |a: [f64; 3], b: [f64; 3]| {
        let delta = std::array::from_fn(|axis| b[axis] - a[axis]);
        dot(delta, delta) <= radius_squared
    };
    for image in images {
        let translated: Vec<[f64; 3]> = centres
            .iter()
            .map(|centre| std::array::from_fn(|axis| centre[axis] + image.translation[axis]))
            .collect();
        if !centres
            .iter()
            .any(|&a| translated.iter().any(|&b| within_cutoff(a, b)))
        {
            continue;
        }
        let mut blocks: [Matrix; 12] = std::array::from_fn(|_| Matrix::zeros(nao, nao));
        for (left_index, left) in shells.iter().enumerate() {
            for (right_index, right) in shells.iter().enumerate() {
                let center_b = translated[right_index];
                if !within_cutoff(left.center, center_b) {
                    continue;
                }
                let left_angular = &angular[left_index];
                let right_angular = &angular[right_index];
                let mut cartesian: [Matrix; 12] =
                    std::array::from_fn(|_| Matrix::zeros(left_angular.len(), right_angular.len()));
                for (i, &angular_a) in left_angular.iter().enumerate() {
                    for (j, &angular_b) in right_angular.iter().enumerate() {
                        for (&exponent_a, &coefficient_a) in
                            left.exponents.iter().zip(&left.coefficients)
                        {
                            for (&exponent_b, &coefficient_b) in
                                right.exponents.iter().zip(&right.coefficients)
                            {
                                let weight = coefficient_a
                                    * coefficient_b
                                    * cartesian_primitive_normalization(exponent_a, angular_a)
                                    * cartesian_primitive_normalization(exponent_b, angular_b);
                                let values = PrimitivePair {
                                    center_a: left.center,
                                    center_b,
                                    angular_a,
                                    angular_b,
                                    exponent_a,
                                    exponent_b,
                                    modes: &modes,
                                    nucleus,
                                }
                                .operators();
                                for (matrix, value) in cartesian.iter_mut().zip(values) {
                                    matrix[(i, j)] += weight * value;
                                }
                            }
                        }
                    }
                }
                for (block, cartesian) in blocks.iter_mut().zip(&cartesian) {
                    let spherical = spherical_overlap_from_cartesian(
                        cartesian,
                        left.angular_momentum,
                        right.angular_momentum,
                    )?;
                    for i in 0..spherical.nrows() {
                        for j in 0..spherical.ncols() {
                            block[(left.ao_offset + i, right.ao_offset + j)] = spherical[(i, j)];
                        }
                    }
                }
            }
        }
        let [
            pso_x,
            pso_y,
            pso_z,
            dxx,
            dxy,
            dxz,
            dyx,
            dyy,
            dyz,
            dzx,
            dzy,
            dzz,
        ] = blocks;
        result.push(NuclearDipoleImage {
            image: image.n,
            translation: image.translation,
            pso: [pso_x, pso_y, pso_z],
            dso_midpoint: [[dxx, dxy, dxz], [dyx, dyy, dyz], [dzx, dzy, dzz]],
        });
    }
    Ok(result)
}

/// Solve the orbital response to a nuclear dipole periodically repeated
/// over a real, integer-filled Γ-point reference cell.
///
/// A Γ-point supercell is admissible and carries one dipole per supercell.
/// The source changes the kinetic Fock through PSO, with no first-order
/// change of the AO metric. The first-order density is imaginary and
/// antisymmetric, so the real shell charges are constant to this order.
/// The exchange kernel is evaluated for the same real reference density and
/// metric. The result is an ingredient of the converse shielding method.
pub fn periodic_nuclear_dipole_response(
    state: &GeneratedScfState,
    atom: usize,
    real_cutoff: f64,
    reciprocal_cutoff: f64,
    config: &ResponseSolverConfig,
) -> Result<PeriodicNuclearDensityResponse> {
    if state.scc_options.kpoint_grid.is_some() || state.magnetic_field.is_some() {
        return Err(GxtbError::InvalidInput(
            "the periodic nuclear-dipole response needs a real Γ-point reference cell".into(),
        ));
    }
    let potential = &state.scc_potential;
    let molecule = &potential.molecule;
    let lattice = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput("the periodic nuclear-dipole response needs a bulk cell".into())
    })?;
    let nucleus = molecule.atoms().get(atom).ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "periodic nuclear dipole atom index {atom} is outside this cell"
        ))
    })?;
    config.validate()?;
    crate::calculator::require_converged_probe(state, "periodic nuclear dipole")?;
    refuse_smeared_reference(&state.electronic_state, "periodic nuclear dipole response")?;
    let shells = crate::formula::coulomb::coulomb_basis_from_shells(&potential.shells)?;
    let images = periodic_nuclear_dipole_operators(
        lattice,
        &shells,
        nucleus.position,
        real_cutoff,
        reciprocal_cutoff,
    )?;
    let nao = state.ao_count;
    let mut bare_fock = std::array::from_fn(|_| Matrix::zeros(nao, nao));
    for image in images {
        for (sum, block) in bare_fock.iter_mut().zip(image.pso) {
            sum.add_scaled_assign(&block, -1.0 / SPEED_OF_LIGHT_AU)?;
        }
    }
    solve_periodic_dipole_source(state, atom, bare_fock, config)
}

pub(super) fn solve_periodic_dipole_source(
    state: &GeneratedScfState,
    atom: usize,
    bare_fock: [Matrix; 3],
    config: &ResponseSolverConfig,
) -> Result<PeriodicNuclearDensityResponse> {
    for block in &bare_fock {
        let defect = antisymmetry_defect(block);
        if !defect.is_finite() || defect > 1e-10 * block.max_abs().max(1.0) {
            return Err(GxtbError::InvalidInput(format!(
                "periodic PSO violates real-space antisymmetry: defect {defect:.6e} Hartree"
            )));
        }
    }
    let mut report = ResponseReport::new();
    let mut record = |label: &str, response: &ImaginaryResponse| {
        report.absorb_summary(
            SolveSummary {
                perturbation: label.into(),
                residual: response.residual,
                iterations: response.iterations,
                converged: response.converged,
            },
            &response.warnings,
        );
    };
    let mut density = Vec::new();
    let mut induced_fock = Vec::new();
    if state.unrestricted_scf.is_some() {
        let reference = unrestricted_system(state)?;
        let solver = UnrestrictedImaginarySector::new(
            state,
            &reference,
            state.shell_charges.clone(),
            *config,
        )?;
        let mut alpha = Vec::new();
        let mut beta = Vec::new();
        let mut alpha_fock = Vec::new();
        let mut beta_fock = Vec::new();
        for (axis, perturbation) in bare_fock.iter().enumerate() {
            let label = format!("periodic nuclear dipole, atom {atom}, axis {axis}");
            let [up, down] = solver.solve([perturbation; 2], None, &label)?;
            // The two channels share one coupled solve and its diagnostics.
            record(&label, &up);
            alpha_fock.push(solver.kernel(&up.density)?);
            beta_fock.push(solver.kernel(&down.density)?);
            alpha.push(up.density);
            beta.push(down.density);
        }
        density.push(take_components(alpha)?);
        density.push(take_components(beta)?);
        induced_fock.push(take_components(alpha_fock)?);
        induced_fock.push(take_components(beta_fock)?);
    } else {
        let solver = ImaginarySector::new(state, state.shell_charges.clone(), *config)?;
        let mut response_density = Vec::new();
        let mut response_fock = Vec::new();
        for (axis, perturbation) in bare_fock.iter().enumerate() {
            let label = format!("periodic nuclear dipole, atom {atom}, axis {axis}");
            let response = solver.solve(perturbation, None, &label)?;
            record(&label, &response);
            response_fock.push(solver.kernel(&response.density)?);
            response_density.push(response.density);
        }
        density.push(take_components(response_density)?);
        induced_fock.push(take_components(response_fock)?);
    }
    let provenance = report.provenance();
    Ok(PeriodicNuclearDensityResponse {
        atom,
        bare_fock,
        density,
        induced_fock,
        residual: report.max_residual,
        iterations: report.iterations,
        converged: report.converged,
        provenance,
        warnings: report.warnings,
    })
}

fn take_components(components: Vec<Matrix>) -> Result<[Matrix; 3]> {
    components
        .try_into()
        .map_err(|components: Vec<Matrix>| GxtbError::DimensionMismatch {
            context: "periodic nuclear dipole Cartesian response".into(),
            expected: "three moment axes".into(),
            actual: format!("{} matrices", components.len()),
        })
}
