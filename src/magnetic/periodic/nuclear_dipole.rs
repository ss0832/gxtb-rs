// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gaussian matrix elements of the periodic nuclear dipole field.
//!
//! The tin-foil, zero-mean field is \(-\nabla\Gamma_{\rm per}\).
//! Its reciprocal coefficients are \(-i (4\pi/V) G/G^2\) for \(G\ne0\).
//! A Gaussian pair damps its modes by \(e^{-G^2/4p}\), too slowly for a
//! contracted pair next to the nucleus. An Ewald split with the exponent
//! \(\eta\) moves the remainder to Boys functions of nearby nuclear images:
//! the modes keep \(e^{-G^2/4\beta}\) with \(1/\beta=1/p+1/\eta\). The
//! exponent follows from the reciprocal cutoff, so the matrix elements are
//! converged for every cutoff. Both sums act on the Hermite expansion of the
//! Gaussian pair or of its ket derivative.
//!
//! The periodic array of local moments follows the zero-macroscopic-field
//! convention of [Thonhauser et al.](https://arxiv.org/abs/0709.4429). The
//! separate uniform-field response enters direct shielding as in
//! [Pickard and Mauri](https://doi.org/10.1103/PhysRevB.63.245101).

use rayon::prelude::*;

use crate::error::{GxtbError, Result};
use crate::formula::coulomb::{CoulombShell, boys_function_table, coulomb_basis_ao_count};
use crate::formula::diatomic::{cartesian_angular_tuples, spherical_overlap_from_cartesian};
use crate::formula::overlap::cartesian_primitive_normalization;
use crate::hessian::cpscf::refuse_smeared_reference;
use crate::integrals::GeneratedScfState;
use crate::magnetic::giao::SPEED_OF_LIGHT_AU;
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

/// Exponent beyond which a Gaussian no longer matters.
const GAUSSIAN_TAIL: f64 = 48.0;

/// Exponent of the Gaussian split at the reciprocal cutoff.
const SPLIT_TAIL: f64 = 40.0;

/// The periodic field of one nuclear dipole.
struct NuclearField<'a> {
    lattice: &'a Lattice,
    /// Reciprocal modes in the order of ascending length.
    modes: Vec<FourierMode>,
    /// The Gaussian exponent that divides the two sums.
    split: f64,
    /// Nuclear images for a pair centre in the cell around the nucleus.
    images: Vec<[f64; 3]>,
}

struct FourierMode {
    wave: [f64; 3],
    square: f64,
    field_coefficients: [f64; 3],
}

/// Expansion coefficients of `(x−A)ⁱ (x−B)ʲ exp(−a(x−A)² − b(x−B)²)` in the
/// Hermite Gaussians of the product centre, by `[i][j][t]`
/// (McMurchie and Davidson, 1978).
fn hermite_expansion(
    max_i: usize,
    max_j: usize,
    [a, b]: [f64; 2],
    [center_a, center_b]: [f64; 2],
) -> Vec<Vec<Vec<f64>>> {
    let p = a + b;
    let centre = (a * center_a + b * center_b) / p;
    let (pa, pb) = (centre - center_a, centre - center_b);
    let width = max_i + max_j + 1;
    let mut e = vec![vec![vec![0.0; width + 2]; max_j + 1]; max_i + 1];
    e[0][0][0] = (-a * b / p * (center_a - center_b).powi(2)).exp();
    for i in 0..=max_i {
        for j in 0..=max_j {
            if i + j == 0 {
                continue;
            }
            for t in 0..=i + j {
                let (previous, shift) = if i > 0 {
                    (&e[i - 1][j], pa)
                } else {
                    (&e[i][j - 1], pb)
                };
                let mut value = shift * previous[t] + (t + 1) as f64 * previous[t + 1];
                if t > 0 {
                    value += previous[t - 1] / (2.0 * p);
                }
                e[i][j][t] = value;
            }
        }
    }
    e
}

/// `[c][t][u][v]`, flattened: the lattice sums of the nuclear field component
/// `c` against the Hermite Gaussian of orders `(t, u, v)`.
struct HermiteField {
    width: usize,
    values: Vec<f64>,
}

impl HermiteField {
    /// `last` is the highest total order and `centre` the product centre
    /// relative to the nucleus.
    fn new(field: &NuclearField<'_>, p: f64, centre: [f64; 3], last: usize) -> Result<Self> {
        let width = last + 1;
        let block = width * width * width;
        let mut values = vec![0.0; 3 * block];
        let beta = if p > field.split {
            p * field.split / (p + field.split)
        } else {
            p
        };
        // `exp(−k²/4β)` damps each mode, and the polynomial factors do not
        // reach the margin.
        let limit = 4.0 * beta * GAUSSIAN_TAIL;
        let mut powers = [[1.0; 12]; 3];
        if width > powers[0].len() {
            return Err(GxtbError::InvalidInput(
                "angular momentum above the nuclear dipole integrals".into(),
            ));
        }
        for mode in field.modes.iter().take_while(|mode| mode.square <= limit) {
            let damping = (-mode.square / (4.0 * beta)).exp();
            let phase = crate::periodic::complex::unit_phase(dot(mode.wave, centre));
            for (powers, &wave) in powers.iter_mut().zip(&mode.wave) {
                for order in 1..width {
                    powers[order] = powers[order - 1] * wave;
                }
            }
            // The imaginary part of `iⁿ exp(iφ)`.
            let parts = [phase.im, phase.re, -phase.im, -phase.re].map(|x| x * damping);
            for t in 0..width {
                for u in 0..width - t {
                    let plane = powers[0][t] * powers[1][u];
                    for v in 0..width - t - u {
                        let value = plane * powers[2][v] * parts[(t + u + v) % 4];
                        let index = (t * width + u) * width + v;
                        for (c, field) in mode.field_coefficients.iter().enumerate() {
                            values[c * block + index] += field * value;
                        }
                    }
                }
            }
        }
        if p > field.split {
            field.add_nearby(p, beta, centre, width, &mut values)?;
        }
        Ok(Self { width, values })
    }

    /// The field component `c` against a product of one-dimensional functions
    /// given by their Hermite coefficients.
    fn contract(&self, c: usize, [x, y, z]: [&[f64]; 3]) -> f64 {
        let block = &self.values[c * self.width.pow(3)..][..self.width.pow(3)];
        let mut total = 0.0;
        for (t, x) in x.iter().enumerate().take(self.width) {
            for (u, y) in y.iter().enumerate().take(self.width - t) {
                let row = &block[(t * self.width + u) * self.width..][..self.width - t - u];
                let inner: f64 = row.iter().zip(z).map(|(a, b)| a * b).sum();
                total += x * y * inner;
            }
        }
        total
    }
}

/// `∂ₓᵗ∂ᵧᵘ∂_zᵛ [erf(√p r)/r − erf(√β r)/r]` at `r`, through the total order
/// `last`, by the recursion of McMurchie and Davidson.
fn hermite_coulomb_difference(p: f64, beta: f64, r: [f64; 3], last: usize) -> Result<Vec<f64>> {
    let width = last + 1;
    let index = |t: usize, u: usize, v: usize| (t * width + u) * width + v;
    // `previous` holds auxiliary order `m + 1`.
    let mut previous = vec![0.0; width * width * width];
    let mut seeds = vec![0.0; width];
    for (exponent, sign) in [(p, 1.0), (beta, -1.0)] {
        let mut boys = vec![0.0; width];
        boys_function_table(last, exponent * dot(r, r), &mut boys)?;
        let mut factor = 2.0 * (exponent / std::f64::consts::PI).sqrt() * sign;
        for (seed, boys) in seeds.iter_mut().zip(&boys) {
            *seed += factor * boys;
            factor *= -2.0 * exponent;
        }
    }
    for m in (0..=last).rev() {
        let mut current = vec![0.0; previous.len()];
        current[0] = seeds[m];
        for order in 1..=last - m {
            for t in 0..=order {
                for u in 0..=order - t {
                    let v = order - t - u;
                    // Lower one nonzero index.
                    let (axis, count, one, two) = if t > 0 {
                        (
                            0,
                            t,
                            index(t - 1, u, v),
                            (t > 1).then(|| index(t - 2, u, v)),
                        )
                    } else if u > 0 {
                        (
                            1,
                            u,
                            index(t, u - 1, v),
                            (u > 1).then(|| index(t, u - 2, v)),
                        )
                    } else {
                        (
                            2,
                            v,
                            index(t, u, v - 1),
                            (v > 1).then(|| index(t, u, v - 2)),
                        )
                    };
                    current[index(t, u, v)] = r[axis] * previous[one]
                        + two.map_or(0.0, |two| (count - 1) as f64 * previous[two]);
                }
            }
        }
        previous = current;
    }
    Ok(previous)
}

impl NuclearField<'_> {
    /// The part of the field that the damped modes leave out: the difference
    /// of the two smeared point charges summed over nearby nuclei.
    fn add_nearby(
        &self,
        p: f64,
        beta: f64,
        centre: [f64; 3],
        width: usize,
        values: &mut [f64],
    ) -> Result<()> {
        let block = width * width * width;
        let mut reduced = centre;
        for (vector, reciprocal) in self.lattice.vectors().iter().zip(self.lattice.reciprocal()) {
            let turns = (dot(centre, *reciprocal) / std::f64::consts::TAU).round();
            for (x, step) in reduced.iter_mut().zip(vector) {
                *x -= turns * step;
            }
        }
        let radius_squared = GAUSSIAN_TAIL / beta;
        for image in &self.images {
            let r: [f64; 3] = std::array::from_fn(|axis| reduced[axis] - image[axis]);
            if dot(r, r) > radius_squared {
                continue;
            }
            // The field is the negative gradient, one order above.
            let table = hermite_coulomb_difference(p, beta, r, width)?;
            let index = |t: usize, u: usize, v: usize| (t * (width + 1) + u) * (width + 1) + v;
            for t in 0..width {
                for u in 0..width - t {
                    for v in 0..width - t - u {
                        let target = (t * width + u) * width + v;
                        values[target] -= table[index(t + 1, u, v)];
                        values[block + target] -= table[index(t, u + 1, v)];
                        values[2 * block + target] -= table[index(t, u, v + 1)];
                    }
                }
            }
        }
        Ok(())
    }
}

/// The three PSO and nine midpoint DSO integrals of one shell pair over the
/// Cartesian components, contracted over the primitives.
fn shell_pair_operators(
    left: &CoulombShell,
    right: &CoulombShell,
    center_b: [f64; 3],
    nucleus: [f64; 3],
    field: &NuclearField<'_>,
    angular: [&[[usize; 3]]; 2],
) -> Result<[Matrix; 12]> {
    let [left_angular, right_angular] = angular;
    let mut out: [Matrix; 12] =
        std::array::from_fn(|_| Matrix::zeros(left_angular.len(), right_angular.len()));
    let (la, lb) = (left.angular_momentum, right.angular_momentum);
    for (&a, &coefficient_a) in left.exponents.iter().zip(&left.coefficients) {
        for (&b, &coefficient_b) in right.exponents.iter().zip(&right.coefficients) {
            let p = a + b;
            let centre = std::array::from_fn(|axis| {
                (a * (left.center[axis] - nucleus[axis]) + b * (center_b[axis] - nucleus[axis])) / p
            });
            let field = HermiteField::new(field, p, centre, la + lb + 1)?;
            let volume = (std::f64::consts::PI / p).powf(1.5);
            let expansions: [_; 3] = std::array::from_fn(|axis| {
                hermite_expansion(la, lb + 1, [a, b], [left.center[axis], center_b[axis]])
            });
            for (i, &angular_a) in left_angular.iter().enumerate() {
                for (j, &angular_b) in right_angular.iter().enumerate() {
                    let weight = coefficient_a
                        * coefficient_b
                        * volume
                        * cartesian_primitive_normalization(a, angular_a)
                        * cartesian_primitive_normalization(b, angular_b);
                    // The product, its electronic ket derivative and its
                    // moment about the pair midpoint, along each axis.
                    let base: [&[f64]; 3] = std::array::from_fn(|x| {
                        expansions[x][angular_a[x]][angular_b[x]].as_slice()
                    });
                    let derivative: [Vec<f64>; 3] = std::array::from_fn(|x| {
                        let rows = &expansions[x][angular_a[x]];
                        let ell = angular_b[x];
                        (0..rows[ell].len())
                            .map(|t| {
                                let lower = if ell > 0 {
                                    ell as f64 * rows[ell - 1][t]
                                } else {
                                    0.0
                                };
                                lower - 2.0 * b * rows[ell + 1][t]
                            })
                            .collect()
                    });
                    let position: [Vec<f64>; 3] = std::array::from_fn(|x| {
                        let rows = &expansions[x][angular_a[x]];
                        let offset = 0.5 * (center_b[x] - left.center[x]);
                        rows[angular_b[x] + 1]
                            .iter()
                            .zip(&rows[angular_b[x]])
                            .map(|(raised, plain)| raised + offset * plain)
                            .collect()
                    });
                    let with = |axis: usize, replacement: &[Vec<f64>; 3], c: usize| {
                        let mut factors = base;
                        factors[axis] = &replacement[axis];
                        field.contract(c, factors)
                    };
                    let trace: f64 = (0..3).map(|axis| with(axis, &position, axis)).sum();
                    for alpha in 0..3 {
                        let first = (alpha + 1) % 3;
                        let second = (alpha + 2) % 3;
                        out[alpha][(i, j)] += weight
                            * (with(second, &derivative, first) - with(first, &derivative, second));
                        for beta in 0..3 {
                            let diagonal = if alpha == beta { trace } else { 0.0 };
                            out[3 + 3 * alpha + beta][(i, j)] +=
                                weight * (diagonal - with(beta, &position, alpha));
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Integrate the tin-foil periodic nuclear dipole on Gaussian AO images.
///
/// The explicit cutoffs are the maximum bra--ket centre separation in
/// bohr and the reciprocal sphere radius in bohr⁻¹. The first truncates the
/// basis pairs. The second only divides the work between the reciprocal sum
/// and nearby nuclear images; a larger value means more modes. The omitted reciprocal zero mode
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
    let mut modes: Vec<_> =
        lattice_translations_within(&reciprocal_lattice, reciprocal_cutoff, 0.0)?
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
                let square = dot(wave, wave);
                let scale = prefactor / square;
                FourierMode {
                    wave,
                    square,
                    field_coefficients: wave.map(|value| scale * value),
                }
            })
            .collect();
    if modes.is_empty() {
        return Err(GxtbError::InvalidInput(
            "the periodic nuclear dipole reciprocal cutoff contains no nonzero vectors".into(),
        ));
    }
    modes.sort_by(|a, b| a.square.total_cmp(&b.square));
    let split = reciprocal_cutoff * reciprocal_cutoff / (4.0 * SPLIT_TAIL);
    // The damped exponent of a divided pair is at least half the split.
    let reach = (2.0 * GAUSSIAN_TAIL / split).sqrt();
    let field = NuclearField {
        lattice,
        modes,
        split,
        images: lattice_translations_within(lattice, reach, 0.0)?
            .into_iter()
            .map(|image| image.translation)
            .collect(),
    };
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
        let pairs: Vec<(usize, usize)> = (0..shells.len())
            .flat_map(|left| (0..shells.len()).map(move |right| (left, right)))
            .filter(|&(left, right)| within_cutoff(shells[left].center, translated[right]))
            .collect();
        let integrals = pairs
            .par_iter()
            .map(|&(left_index, right_index)| -> Result<Vec<Matrix>> {
                let (left, right) = (&shells[left_index], &shells[right_index]);
                let center_b = translated[right_index];
                let cartesian = shell_pair_operators(
                    left,
                    right,
                    center_b,
                    nucleus,
                    &field,
                    [&angular[left_index], &angular[right_index]],
                )?;
                cartesian
                    .iter()
                    .map(|cartesian| {
                        spherical_overlap_from_cartesian(
                            cartesian,
                            left.angular_momentum,
                            right.angular_momentum,
                        )
                    })
                    .collect()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut blocks: [Matrix; 12] = std::array::from_fn(|_| Matrix::zeros(nao, nao));
        for (&(left, right), integrals) in pairs.iter().zip(&integrals) {
            for (block, spherical) in blocks.iter_mut().zip(integrals) {
                for i in 0..spherical.nrows() {
                    for j in 0..spherical.ncols() {
                        block[(shells[left].ao_offset + i, shells[right].ao_offset + j)] =
                            spherical[(i, j)];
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
