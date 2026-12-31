// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The polarizability at every frequency from one Krylov space: the resolvent
//! of the linear-response superoperator without its eigenvectors.
//!
//! The first-order density matrix of the coupled response at a complex
//! frequency `z = ω + iγ` obeys `(z − ℒ) ρ¹ = −[V, ρ⁰]`. In the
//! occupied–virtual amplitudes of real orbitals the superoperator squares to a
//! product of two symmetric matrices, `D = A − B` and `K = A + B`:
//!
//! ```text
//! α(z) = 2 s² V† D (K D − z²)⁻¹ V        s² = 2 closed shell, 1 open shell
//! ```
//!
//! `K D` is symmetric in the inner product `⟨x, y⟩_D = x† D y` when `D` is
//! positive definite, so the three field operators `V` start a Lanczos
//! recursion in that product. After `m` vectors `K D` is a small symmetric
//! matrix `T` with eigenvalues `θ_k`, and
//!
//! ```text
//! α_m(z) = Σ_k w_k w_k† / (θ_k − z²)
//! ```
//!
//! is a sum over `m` poles with nonnegative weights at every `m`. It
//! reproduces the moments `Σ_n f_n ω_n^{2p}` of the exact spectrum up to
//! `p = 2m/3 − 1` for three independent starting vectors, among them the first
//! one, the oscillator-strength sum `2 s² V† D V`. One vector costs one
//! application of the coupled kernel; no unoccupied sum over states is formed
//! and no frequency is solved for.
//!
//! With `D = Δε` (the default, no time-odd exchange) one application of `D`
//! is a multiplication by the orbital gaps.

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, refuse_smeared_reference};
use crate::hessian::cpscf_uhf::UcphfSystem;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;

use super::TdSpin;
use super::polarizability::field_coupling_operators;
use super::rpa::{coupling_restricted, coupling_unrestricted};
use super::tda::OvSpace;
use super::time_odd_exchange::TimeOddExchange;

/// A direction whose remainder is this small beside the vector it came from
/// adds nothing to the space.
const DEFLATION: f64 = 1.0e-10;

/// Controls of [`lanczos_spectrum`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LanczosSpectrumOptions {
    /// The largest number of Krylov vectors, shared by the three field axes.
    pub vectors: usize,
    /// The recursion stops once the relative residual of every requested
    /// frequency is below this.
    pub tolerance: f64,
    /// Include the time-odd exchange kernel in `A − B`
    /// ([`super::dynamic_polarizability::DynamicPolarizabilityOptions`]).
    pub time_odd_exchange: bool,
}

impl Default for LanczosSpectrumOptions {
    fn default() -> Self {
        Self {
            vectors: 600,
            tolerance: 1.0e-6,
            time_odd_exchange: false,
        }
    }
}

/// `α(ω + iγ)` as a sum over the poles of a Krylov space.
#[derive(Clone, Debug)]
pub struct LanczosSpectrum {
    /// Pole positions `√θ_k` (Eh), ascending. They approach excitation
    /// energies from the edges of the spectrum inwards; inside a dense part
    /// one pole stands for several excitations.
    pub poles: Vec<f64>,
    /// `w_k` with `α(z) = Σ_k w_k w_k† / (θ_k − z²)`.
    pub weights: Vec<[f64; 3]>,
    /// The Krylov vectors used.
    pub vectors: usize,
    /// The dimension of the occupied–virtual space: with as many vectors as
    /// this the poles are the exact spectrum.
    pub dimension: usize,
    /// The largest relative residual `‖V − (K D − z²) x‖_D / ‖V‖_D` over the
    /// requested frequencies and the three axes; the largest over the poles'
    /// range when none was requested.
    pub residual: f64,
    /// [`Self::residual`] is below the tolerance, or the space is exhausted.
    pub converged: bool,
    /// The eigenvectors of `T` times the starting coefficients and the
    /// coupling to the vectors outside, for [`Self::residual_at`].
    outside: Vec<Vec<f64>>,
    norms: [f64; 3],
}

impl LanczosSpectrum {
    /// The real and imaginary part of `α(ω + iγ)` (bohr³).
    ///
    /// # Errors
    /// A frequency or width that is not finite, a negative width, or a real
    /// frequency on a pole.
    pub fn polarizability(&self, omega: f64, gamma: f64) -> Result<[[[f64; 3]; 3]; 2]> {
        if !(omega.is_finite() && gamma.is_finite() && gamma >= 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "the spectrum needs a finite frequency and a nonnegative width, got {omega} and \
                 {gamma}"
            )));
        }
        let mut out = [[[0.0; 3]; 3]; 2];
        for (&pole, w) in self.poles.iter().zip(&self.weights) {
            let [re, im] = resolvent(pole, omega, gamma);
            if !(re.is_finite() && im.is_finite()) {
                return Err(GxtbError::InvalidInput(format!(
                    "the frequency {omega} Eh is a pole of the spectrum; give a width"
                )));
            }
            for a in 0..3 {
                for b in 0..3 {
                    out[0][a][b] += w[a] * w[b] * re;
                    out[1][a][b] += w[a] * w[b] * im;
                }
            }
        }
        Ok(out)
    }

    /// The orientational average of the photoabsorption cross section
    /// `σ(ω) = (4πω/c) Im ᾱ(ω + iγ)` (bohr²).
    ///
    /// # Errors
    /// Those of [`Self::polarizability`].
    pub fn cross_section(&self, omega: f64, gamma: f64) -> Result<f64> {
        let [_, imaginary] = self.polarizability(omega, gamma)?;
        let mean = (imaginary[0][0] + imaginary[1][1] + imaginary[2][2]) / 3.0;
        Ok(4.0 * std::f64::consts::PI * omega * mean / crate::magnetic::giao::SPEED_OF_LIGHT_AU)
    }

    /// `Σ_n f_n^{ab} ω_n^{2p}`, the moments of the oscillator-strength
    /// distribution with `α(z) = Σ_n f_n / (ω_n² − z²)`.
    ///
    /// `p = 0` is the oscillator-strength sum of the basis and exact at any
    /// number of vectors. It counts the electrons only in a complete basis;
    /// g-xTB's minimal one stays far below. `p = −1` is the static
    /// polarizability.
    pub fn moment(&self, p: i32) -> [[f64; 3]; 3] {
        let mut out = [[0.0; 3]; 3];
        for (&pole, w) in self.poles.iter().zip(&self.weights) {
            let power = (pole * pole).powi(p);
            for a in 0..3 {
                for b in 0..3 {
                    out[a][b] += w[a] * w[b] * power;
                }
            }
        }
        out
    }

    /// The largest relative residual of the three response vectors at
    /// `ω + iγ`.
    pub fn residual_at(&self, omega: f64, gamma: f64) -> f64 {
        let mut worst = 0.0f64;
        for axis in 0..3 {
            if self.norms[axis] == 0.0 {
                continue;
            }
            let mut norm = 0.0f64;
            for row in &self.outside {
                let mut sum = [0.0; 2];
                for ((&pole, w), c) in self.poles.iter().zip(&self.weights).zip(row) {
                    let [re, im] = resolvent(pole, omega, gamma);
                    sum[0] += c * w[axis] * re;
                    sum[1] += c * w[axis] * im;
                }
                norm = norm.hypot(sum[0]).hypot(sum[1]);
            }
            worst = worst.max(norm / self.norms[axis]);
        }
        worst
    }
}

/// `1 / (pole² − (ω + iγ)²)`.
fn resolvent(pole: f64, omega: f64, gamma: f64) -> [f64; 2] {
    let re = (pole - omega) * (pole + omega) + gamma * gamma;
    let im = -2.0 * omega * gamma;
    let scale = 1.0 / (re * re + im * im);
    [re * scale, -im * scale]
}

/// The two operators of the response and its three right-hand sides in the
/// flat occupied–virtual layout.
struct Operators<'a> {
    /// `K x`.
    sum: Box<dyn FnMut(&[f64]) -> Result<Vec<f64>> + 'a>,
    /// `D x`.
    difference: Box<dyn Fn(&[f64]) -> Result<Vec<f64>> + 'a>,
    fields: [Vec<f64>; 3],
    dimension: usize,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn subtract(x: &mut [f64], factor: f64, y: &[f64]) {
    for (x, y) in x.iter_mut().zip(y) {
        *x -= factor * y;
    }
}

/// A `D`-orthonormal basis and its image under `D`.
struct Basis<'a> {
    vectors: Vec<Vec<f64>>,
    images: Vec<Vec<f64>>,
    difference: &'a dyn Fn(&[f64]) -> Result<Vec<f64>>,
}

impl Basis<'_> {
    /// The coefficients of `x` on the basis, extended by its remainder when
    /// that is not negligible.
    fn absorb(&mut self, mut x: Vec<f64>) -> Result<Vec<f64>> {
        let norm = |x: &[f64], image: &[f64]| -> Result<f64> {
            let square = dot(x, image);
            if square < 0.0 {
                return Err(GxtbError::InvalidInput(format!(
                    "the Lanczos spectrum needs A - B positive definite (the reference is a \
                     minimum for time-odd rotations); found the curvature {square:.3e}"
                )));
            }
            Ok(square.sqrt())
        };
        let mut image = (self.difference)(&x)?;
        let before = norm(&x, &image)?;
        let mut coefficients = vec![0.0; self.vectors.len()];
        // Twice is enough to keep the basis orthogonal to rounding.
        for _ in 0..2 {
            for ((q, dq), c) in self.vectors.iter().zip(&self.images).zip(&mut coefficients) {
                let part = dot(&x, dq);
                *c += part;
                subtract(&mut x, part, q);
            }
        }
        image = (self.difference)(&x)?;
        let after = norm(&x, &image)?;
        if after > DEFLATION * before {
            for value in x.iter_mut().chain(image.iter_mut()) {
                *value /= after;
            }
            self.vectors.push(x);
            self.images.push(image);
            coefficients.push(after);
        }
        Ok(coefficients)
    }
}

fn recursion(
    mut operators: Operators<'_>,
    factor: f64,
    frequencies: &[(f64, f64)],
    options: &LanczosSpectrumOptions,
) -> Result<LanczosSpectrum> {
    let mut basis = Basis {
        vectors: Vec::new(),
        images: Vec::new(),
        difference: &*operators.difference,
    };
    let mut starts = Vec::with_capacity(3);
    for field in &operators.fields {
        starts.push(basis.absorb(field.clone())?);
    }
    let norms = std::array::from_fn(|axis| starts[axis].iter().fold(0.0f64, |n, x| n.hypot(*x)));
    if basis.vectors.is_empty() {
        return Err(GxtbError::InvalidInput(
            "the Lanczos spectrum has no dipole-allowed excitation to start from".to_string(),
        ));
    }
    let limit = options.vectors.min(operators.dimension);
    // `columns[j][i] = ⟨q_i, K D q_j⟩_D`.
    let mut columns: Vec<Vec<f64>> = Vec::new();
    let mut next_check = basis.vectors.len();
    let spectrum = loop {
        let j = columns.len();
        let exhausted = j == basis.vectors.len();
        if exhausted || j >= limit || j >= next_check {
            let current = small_problem(
                &columns,
                &starts,
                norms,
                factor,
                operators.dimension,
                frequencies,
            )?;
            // The residual is known from the small problem alone, whose cost
            // grows with its cube: look again after a tenth more vectors.
            next_check = j + (j / 10).max(3);
            let done = exhausted || j >= limit;
            let converged = exhausted || current.residual <= options.tolerance;
            if done || converged {
                break LanczosSpectrum {
                    converged,
                    ..current
                };
            }
        }
        let image = (operators.sum)(&basis.images[j])?;
        columns.push(basis.absorb(image)?);
    };
    if !spectrum.converged {
        crate::diagnostics::warning_sink::emit(&format!(
            "WARNING [lanczos] the spectrum stopped at {} of {} vectors with a relative residual \
             of {:.2e}; a wider broadening or more vectors resolve it",
            spectrum.vectors, spectrum.dimension, spectrum.residual
        ));
    }
    Ok(spectrum)
}

/// Diagonalize `T` of the first `columns.len()` vectors.
fn small_problem(
    columns: &[Vec<f64>],
    starts: &[Vec<f64>],
    norms: [f64; 3],
    factor: f64,
    dimension: usize,
    frequencies: &[(f64, f64)],
) -> Result<LanczosSpectrum> {
    let m = columns.len();
    let entry = |i: usize, j: usize| columns[j].get(i).copied().unwrap_or(0.0);
    let mut t = Matrix::zeros(m, m);
    for i in 0..m {
        for j in 0..m {
            t[(i, j)] = 0.5 * (entry(i, j) + entry(j, i));
        }
    }
    let eigen = crate::scf::generalized_symmetric_eigen(&t, &Matrix::identity(m))?;
    let scale = (2.0 * factor).sqrt();
    let mut poles = Vec::with_capacity(m);
    let mut weights = Vec::with_capacity(m);
    for (k, &theta) in eigen.values.iter().enumerate() {
        if theta <= 0.0 || !theta.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "RPA instability: ω² = {theta:.6e} ≤ 0 in the Lanczos space (the reference is \
                 unstable)"
            )));
        }
        poles.push(theta.sqrt());
        weights.push(std::array::from_fn(|axis| {
            scale
                * starts[axis]
                    .iter()
                    .enumerate()
                    .map(|(i, c)| c * eigen.vectors[(i, k)])
                    .sum::<f64>()
        }));
    }
    let size = columns.iter().map(Vec::len).max().unwrap_or(0);
    let outside: Vec<Vec<f64>> = (m..size)
        .map(|i| {
            (0..m)
                .map(|k| {
                    (0..m)
                        .map(|j| entry(i, j) * eigen.vectors[(j, k)])
                        .sum::<f64>()
                        / scale
                })
                .collect()
        })
        .collect();
    let mut spectrum = LanczosSpectrum {
        poles,
        weights,
        vectors: m,
        dimension,
        residual: 0.0,
        converged: false,
        outside,
        norms,
    };
    spectrum.residual = frequencies
        .iter()
        .map(|&(omega, gamma)| spectrum.residual_at(omega, gamma))
        .fold(0.0, f64::max);
    Ok(spectrum)
}

/// The coupled electric response of a converged molecule at every frequency
/// (see the module text). `frequencies` holds the `(ω, γ)` in Eh whose
/// residual decides when the recursion may stop; the result can be evaluated
/// anywhere, and [`LanczosSpectrum::residual_at`] tells how well.
///
/// # Errors
/// A cell, smeared occupations, the iterated q-vSZP basis, post-SCF CPCM-X, an
/// empty list of frequencies, no positive number of vectors, an unstable
/// reference or a kernel failure.
pub fn lanczos_spectrum(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    frequencies: &[(f64, f64)],
    options: &LanczosSpectrumOptions,
) -> Result<LanczosSpectrum> {
    const WHAT: &str = "the Lanczos spectrum";
    super::polarizability::require_molecular_polarizability(
        &generated.scc_potential.molecule,
        WHAT,
    )?;
    refuse_smeared_reference(&generated.electronic_state, WHAT)?;
    if super::polarizability::has_iterated_basis(generated, scf_options)
        || crate::solvation::cpcmx_post::requested(scf_options)
    {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "{WHAT} with the iterated q-vSZP basis or post-SCF CPCM-X (dynamic_polarizability \
                 covers both)"
            ),
            stage: "linear response".to_string(),
        });
    }
    if frequencies.is_empty()
        || frequencies
            .iter()
            .any(|&(omega, gamma)| !(omega.is_finite() && gamma.is_finite() && gamma >= 0.0))
    {
        return Err(GxtbError::InvalidInput(format!(
            "{WHAT} needs finite frequencies with nonnegative widths"
        )));
    }
    if options.vectors == 0 || !(options.tolerance > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "{WHAT} needs at least one vector and a positive tolerance"
        )));
    }
    let missing = |what: &str| GxtbError::InvalidInput(format!("{WHAT} needs the {what}"));
    let density = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| missing("converged density"))?;
    let field = field_coupling_operators(&mut generated.scc_potential, &density)?;
    let overlap = generated
        .electronic_state
        .overlap
        .clone()
        .ok_or_else(|| missing("overlap"))?;
    let odd_operator = |odd: Option<TimeOddExchange>, spaces: Vec<(OvSpace, usize)>| {
        move |x: &[f64]| -> Result<Vec<f64>> {
            let Some(odd) = &odd else {
                return Ok(spaces
                    .iter()
                    .flat_map(|(space, _)| &space.gaps)
                    .zip(x)
                    .map(|(gap, x)| gap * x)
                    .collect());
            };
            let mut rest = x;
            let mut blocks = Vec::with_capacity(spaces.len());
            for (space, norb) in &spaces {
                let (head, tail) = rest.split_at(space.dim());
                blocks.push(space.unflatten(head, *norb));
                rest = tail;
            }
            Ok(odd
                .apply(&blocks)?
                .iter()
                .zip(&spaces)
                .flat_map(|(block, (space, _))| space.flatten(block))
                .collect())
        }
    };
    if generated.electronic_state.alpha_density.is_none() {
        let state = &generated.electronic_state;
        let propagator = OccVirtResponsePropagator::from_converged_restricted(
            state.fock.as_ref().ok_or_else(|| missing("Fock matrix"))?,
            &overlap,
            state
                .electron_count
                .ok_or_else(|| missing("electron count"))?,
        )?;
        let odd = options
            .time_odd_exchange
            .then(|| TimeOddExchange::restricted(generated, &propagator))
            .transpose()?;
        let space = OvSpace::from_propagator(&propagator);
        let mut fields = Vec::with_capacity(3);
        for operator in &field {
            fields.push(space.flatten(&super::kernel::project_occ_virt(&propagator, operator)?));
        }
        let state = &generated.electronic_state;
        let potential = &mut generated.scc_potential;
        let dimension = space.dim();
        let sum = |x: &[f64]| -> Result<Vec<f64>> {
            let mut out = coupling_restricted(
                state,
                potential,
                scf_options,
                &propagator,
                &space,
                TdSpin::Singlet,
                x,
            )?;
            for ((out, gap), x) in out.iter_mut().zip(&space.gaps).zip(x) {
                *out = gap * x + 2.0 * *out;
            }
            Ok(out)
        };
        let difference = odd_operator(
            odd,
            vec![(
                OvSpace::from_propagator(&propagator),
                propagator.num_orbitals(),
            )],
        );
        return recursion(
            Operators {
                sum: Box::new(sum),
                difference: Box::new(difference),
                fields: fields.try_into().map_err(|_| missing("three field axes"))?,
                dimension,
            },
            2.0,
            frequencies,
            options,
        );
    }
    let state = &generated.electronic_state;
    let base_alpha = state
        .alpha_density
        .clone()
        .ok_or_else(|| missing("alpha density"))?;
    let base_beta = state
        .beta_density
        .clone()
        .ok_or_else(|| missing("beta density"))?;
    let system = UcphfSystem::from_converged(
        state
            .alpha_fock
            .as_ref()
            .ok_or_else(|| missing("alpha Fock matrix"))?,
        state
            .beta_fock
            .as_ref()
            .ok_or_else(|| missing("beta Fock matrix"))?,
        &overlap,
        state
            .alpha_electron_count
            .ok_or_else(|| missing("alpha electron count"))?,
        state
            .beta_electron_count
            .ok_or_else(|| missing("beta electron count"))?,
    )?;
    let odd = options
        .time_odd_exchange
        .then(|| TimeOddExchange::unrestricted(generated, &system))
        .transpose()?;
    let spaces = [
        OvSpace::from_propagator(&system.alpha),
        OvSpace::from_propagator(&system.beta),
    ];
    let mut fields = Vec::with_capacity(3);
    for operator in &field {
        let mut flat =
            spaces[0].flatten(&super::kernel::project_occ_virt(&system.alpha, operator)?);
        flat.extend(spaces[1].flatten(&super::kernel::project_occ_virt(&system.beta, operator)?));
        fields.push(flat);
    }
    let state = &generated.electronic_state;
    let potential = &mut generated.scc_potential;
    let dimension = spaces[0].dim() + spaces[1].dim();
    let sum = |x: &[f64]| -> Result<Vec<f64>> {
        let mut out = coupling_unrestricted(
            state,
            potential,
            scf_options,
            &system,
            [&base_alpha, &base_beta],
            [&spaces[0], &spaces[1]],
            x,
        )?;
        let gaps = spaces.iter().flat_map(|space| &space.gaps);
        for ((out, gap), x) in out.iter_mut().zip(gaps).zip(x) {
            *out = gap * x + 2.0 * *out;
        }
        Ok(out)
    };
    let difference = odd_operator(
        odd,
        vec![
            (
                OvSpace::from_propagator(&system.alpha),
                system.alpha.num_orbitals(),
            ),
            (
                OvSpace::from_propagator(&system.beta),
                system.beta.num_orbitals(),
            ),
        ],
    );
    recursion(
        Operators {
            sum: Box::new(sum),
            difference: Box::new(difference),
            fields: fields.try_into().map_err(|_| missing("three field axes"))?,
            dimension,
        },
        1.0,
        frequencies,
        options,
    )
}
