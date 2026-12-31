// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Stability of a collinear reference against orbitals it does not contain:
//! the spin-flip and imaginary rotations of an unrestricted determinant, and
//! the spinor solution an external instability leads to.
//!
//! # Spin-flip rotations
//!
//! Mix the occupied α orbitals `i` with the virtual β orbitals `a` through
//! `x_{ai}`, and the occupied β orbitals `j` with the virtual α orbitals `b`
//! through `y_{bj}`. To first order in the angle only the transverse block of
//! the density moves,
//!
//! ```text
//!   δP^{βα} = C_β^v x C_α^{o†} + C_β^o y† C_α^{v†} ,   δP^{αβ} = (δP^{βα})† ,
//! ```
//!
//! and the energy along the exact rotation is
//!
//! ```text
//!   E(θ) = E(0) + θ² ⟨z, A z⟩ + O(θ⁴) ,   z = (x, y) ,
//!   (A z)_{ai} = (ε^β_a − ε^α_i) x_{ai} + [C_β^{v†} δF^{βα} C_α^o]_{ai} ,
//!   (A z)_{bj} = (ε^α_b − ε^β_j) y_{bj} + [C_β^{o†} δF^{βα} C_α^v]*_{jb} .
//! ```
//!
//! With `U = x` on the first set of pairs and `U = −y†` on the second this is
//! `(D + K̃)[U]` of [`crate::spin::magnon::MagnonOperator`], pair by pair, so
//! the operator is that one and only the metric differs: a magnon frequency
//! weights the two sets with opposite signs, a curvature weights both with
//! `+1`.
//!
//! Imaginary amplitudes carry the same spectrum, because `(x, y) → (ix, −iy)`
//! turns the spin about `z` and leaves the energy unchanged. Every eigenvalue
//! is therefore twofold and one real problem determines all of them.
//!
//! A uniform rotation of a polarized reference costs no energy and is an
//! exact null vector of `A`. It is not an instability and it is projected
//! out; [`super::stability::StabilityReport::rotation_residual`] holds
//! `‖A z_rot‖` of the normalized vector, which measures how stationary the
//! reference is.
//!
//! At a closed shell the two sets coincide and `A` splits into `x = y`, the
//! triplet `A + B` block, and `x = −y`, the `A − B` block. The generalized
//! channel holds nothing there that the two restricted channels do not.
//!
//! # Imaginary rotations
//!
//! An imaginary rotation within one spin channel makes `i(C^v x C^{o†} − h.c.)`,
//! an antisymmetric density that no population, multipole or spin term sees.
//! Exchange couples only equal spins, so the two channels decouple.
//!
//! # Following an external instability
//!
//! [`follow_external_instability`] applies the finite rotation and minimizes
//! the covariant spinor functional from there with a single total electron
//! count. The solution is a determinant of `2n` complex spinors and can not
//! be expressed as the real collinear state the other response properties
//! start from.

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::OccVirtResponsePropagator;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::spin::magnon::MagnonOperator;
use crate::spin::noncollinear::{
    ComplexBlock, NoncollinearExchangeRoute, NoncollinearScfInput, NoncollinearScfResult,
    SecondOrderReference, SpinBlockDensity, SpinorOccupation, run_gks_spinor_scf,
};

use super::SpinChannel;
use super::kernel::project_occ_virt;
use super::stability::{
    StabilityChannel, StabilityOptions, StabilityReport, WARNING_PREFIX, add_gaps,
    antisymmetric_embedding, assemble_report, matrix_exponential, missing_exchange_note,
    plain_dot, reference_electronic_energy, restricted_reference, solve_channel,
    unrestricted_reference,
};
use super::tda::OvSpace;

/// Orbitals and energies of the two collinear channels, with the pairs a spin
/// flip connects.
struct SpinFlipSpace {
    operator: MagnonOperator,
    /// Occupied α to virtual β.
    lowering: OvSpace,
    /// Occupied β to virtual α.
    raising: OvSpace,
}

impl SpinFlipSpace {
    fn new(generated: &GeneratedScfState) -> Result<Self> {
        let operator = MagnonOperator::from_converged_uhf(generated)?;
        let count = |electrons: Option<usize>| {
            electrons.ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the stability analysis requires the per-spin electron counts".into(),
                )
            })
        };
        let n_alpha = count(generated.electronic_state.alpha_electron_count)?;
        let n_beta = count(generated.electronic_state.beta_electron_count)?;
        let pairs = |n_occupied: usize, from: &[f64], n_filled: usize, to: &[f64]| {
            let occupied: Vec<usize> = (0..n_occupied).collect();
            let virtuals: Vec<usize> = (n_filled..to.len()).collect();
            let gaps = occupied
                .iter()
                .flat_map(|&i| virtuals.iter().map(move |&a| to[a] - from[i]))
                .collect();
            OvSpace {
                occupied,
                virtuals,
                gaps,
            }
        };
        let lowering = pairs(n_alpha, &operator.eps_alpha, n_beta, &operator.eps_beta);
        let raising = pairs(n_beta, &operator.eps_beta, n_alpha, &operator.eps_alpha);
        Ok(Self {
            operator,
            lowering,
            raising,
        })
    }

    fn dim(&self) -> usize {
        self.lowering.dim() + self.raising.dim()
    }

    /// `(x, y) → U`, with `U = x` on α → β and `U = −yᵀ` on β → α.
    fn amplitudes(&self, flat: &[f64]) -> Result<Matrix> {
        let norb = self.operator.g.nrows();
        let (x, y) = flat.split_at(self.lowering.dim());
        let mut amplitudes = self.lowering.unflatten(x, norb);
        amplitudes.add_scaled_assign(&self.raising.unflatten(y, norb).transpose(), -1.0)?;
        Ok(amplitudes)
    }

    /// The pair elements of a β × α matrix, in the order of [`Self::amplitudes`].
    fn flatten(&self, matrix: &Matrix) -> Vec<f64> {
        let mut flat = self.lowering.flatten(matrix);
        flat.extend(self.raising.flatten(&matrix.transpose()));
        flat
    }

    /// The normalized uniform rotation, `None` for an unpolarized reference.
    fn uniform_rotation(&self) -> Result<Option<Vec<f64>>> {
        if !(self.operator.magnetization_density.max_abs()
            > MagnonOperator::GOLDSTONE_MAGNETIZATION_FLOOR)
        {
            return Ok(None);
        }
        let projection = self
            .operator
            .c_beta
            .transpose()
            .mul(&self.operator.overlap)?
            .mul(&self.operator.c_alpha)?;
        let mut rotation = self.lowering.flatten(&projection);
        rotation.extend(
            self.raising
                .flatten(&projection.transpose())
                .iter()
                .map(|value| -value),
        );
        let norm = plain_dot(&rotation, &rotation).sqrt();
        if !(norm > 0.0) {
            return Ok(None);
        }
        for value in &mut rotation {
            *value /= norm;
        }
        Ok(Some(rotation))
    }
}

/// UHF → GHF: the lowest curvatures of the spin-flip rotations.
pub(super) fn spin_flip_channel(
    generated: &mut GeneratedScfState,
    options: &StabilityOptions,
) -> Result<StabilityReport> {
    let channel = StabilityChannel::ExternalGeneralized;
    let space = SpinFlipSpace::new(generated)?;
    let rotation = space.uniform_rotation()?;
    let dim = space.dim();
    if dim <= usize::from(rotation.is_some()) {
        return Err(GxtbError::InvalidInput(format!(
            "the stability analysis ({}): the reference has no spin-flip rotation other than the \
             uniform one",
            channel.label()
        )));
    }
    let mut gaps = space.lowering.gaps.clone();
    gaps.extend_from_slice(&space.raising.gaps);
    // The rotation is moved above the pairs, not to zero, so that neither the
    // Davidson nor the descent can return it.
    let ceiling = gaps.iter().fold(1.0_f64, |top, gap| top.max(gap.abs())) * 2.0;
    let potential = &generated.scc_potential;
    let apply = |flat: &[f64]| -> Result<Vec<f64>> {
        let image = space
            .operator
            .apply(potential, &space.amplitudes(flat)?)?;
        Ok(space.flatten(&image))
    };
    let rotation_residual = match &rotation {
        Some(rotation) => {
            let image = apply(rotation)?;
            Some(plain_dot(&image, &image).sqrt())
        }
        None => None,
    };
    let mut sigma = |flat: &[f64]| -> Result<Vec<f64>> {
        let Some(rotation) = &rotation else {
            return apply(flat);
        };
        let along = plain_dot(rotation, flat);
        let inner: Vec<f64> = flat
            .iter()
            .zip(rotation)
            .map(|(value, r)| value - along * r)
            .collect();
        let mut image = apply(&inner)?;
        let leak = plain_dot(rotation, &image);
        for (value, r) in image.iter_mut().zip(rotation) {
            *value += (ceiling * along - leak) * r;
        }
        Ok(image)
    };
    let (davidson, matvec_count, overturned) = solve_channel(dim, &gaps, &mut sigma, options)?;
    let mut report = assemble_report(
        channel,
        davidson,
        matvec_count,
        &[
            (&space.lowering, SpinChannel::Alpha),
            (&space.raising, SpinChannel::Beta),
        ],
        options,
    )
    .with_overturned(overturned);
    if let Some(residual) = rotation_residual.filter(|residual| *residual > report.resolution) {
        report.warnings.push(format!(
            "{WARNING_PREFIX} {}: the uniform spin rotation, whose curvature is exactly zero at a \
             stationary point, leaves a residual of {residual:.3e} Eh, above the resolution \
             {:.1e} Eh. The SCF is not converged tightly enough for this verdict; tighten its \
             tolerances",
            channel.label(),
            report.resolution
        ));
    }
    report.rotation_residual = rotation_residual;
    Ok(report)
}

/// UHF → complex UHF: the per-spin `A − B` blocks.
pub(super) fn unrestricted_complex_channel(
    generated: &GeneratedScfState,
    options: &StabilityOptions,
) -> Result<StabilityReport> {
    let channel = StabilityChannel::ExternalComplex;
    let (system, _, _) = unrestricted_reference(&generated.electronic_state)?;
    let spaces = [
        OvSpace::from_propagator(&system.alpha),
        OvSpace::from_propagator(&system.beta),
    ];
    let dim = spaces[0].dim() + spaces[1].dim();
    if dim == 0 {
        return Err(GxtbError::InvalidInput(format!(
            "the stability analysis ({}): the occupied→virtual space is empty",
            channel.label()
        )));
    }
    let note = missing_exchange_note(generated)?;
    let mut gaps = spaces[0].gaps.clone();
    gaps.extend_from_slice(&spaces[1].gaps);
    let mut sigma = |flat: &[f64]| -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(dim);
        let (alpha, beta) = flat.split_at(spaces[0].dim());
        for (propagator, space, flat) in [
            (&system.alpha, &spaces[0], alpha),
            (&system.beta, &spaces[1], beta),
        ] {
            out.extend(imaginary_curvature(generated, propagator, space, flat)?);
        }
        Ok(out)
    };
    let (davidson, matvec_count, overturned) = solve_channel(dim, &gaps, &mut sigma, options)?;
    Ok(assemble_report(
        channel,
        davidson,
        matvec_count,
        &[
            (&spaces[0], SpinChannel::Alpha),
            (&spaces[1], SpinChannel::Beta),
        ],
        options,
    )
    .with_overturned(overturned)
    .with_note(note))
}

/// `Δε x + 2 [C_v† K_anti[C_v x C_o† − h.c.] C_o]` for one spin channel.
pub(super) fn imaginary_curvature(
    generated: &GeneratedScfState,
    propagator: &OccVirtResponsePropagator,
    space: &OvSpace,
    flat: &[f64],
) -> Result<Vec<f64>> {
    let x = space.unflatten(flat, propagator.num_orbitals());
    let density = antisymmetric_embedding(propagator, &x)?;
    let mut out = match crate::magnetic::antisymmetric_exchange_kernel(
        &generated.scc_potential,
        &generated.shell_charges,
        &density,
    )? {
        Some(kernel) => space
            .flatten(&project_occ_virt(propagator, &kernel)?)
            .iter()
            .map(|value| 2.0 * value)
            .collect(),
        None => vec![0.0; flat.len()],
    };
    add_gaps(&mut out, flat, space);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Finite rotations
// ---------------------------------------------------------------------------

/// The occupied orbitals after a rotation by `theta` along `x`, separated into
/// the part `C_o cos(θ√(x†x))` that stays in the occupied space and the part
/// `C_v x sin(θ√(x†x))/√(x†x)` that enters the virtual one.
fn rotated_parts(
    occupied: &Matrix,
    virtuals: &Matrix,
    x: &Matrix,
    theta: f64,
) -> Result<(Matrix, Matrix)> {
    let (n_virtual, n_occupied) = (x.nrows(), x.ncols());
    let mut generator = Matrix::zeros(n_occupied + n_virtual, n_occupied + n_virtual);
    for i in 0..n_occupied {
        for a in 0..n_virtual {
            generator[(n_occupied + a, i)] = theta * x[(a, i)];
            generator[(i, n_occupied + a)] = -theta * x[(a, i)];
        }
    }
    let rotation = matrix_exponential(&generator)?;
    let block = |offset: usize, rows: usize| {
        let mut out = Matrix::zeros(rows, n_occupied);
        for row in 0..rows {
            for column in 0..n_occupied {
                out[(row, column)] = rotation[(offset + row, column)];
            }
        }
        out
    };
    Ok((
        occupied.mul(&block(0, n_occupied))?,
        virtuals.mul(&block(n_occupied, n_virtual))?,
    ))
}

fn columns(matrix: &Matrix, selected: &[usize]) -> Matrix {
    let mut out = Matrix::zeros(matrix.nrows(), selected.len());
    for (column, &index) in selected.iter().enumerate() {
        for row in 0..matrix.nrows() {
            out[(row, column)] = matrix[(row, index)];
        }
    }
    out
}

/// The `(virtual, occupied)` matrix of a flat amplitude vector.
fn block_amplitudes(space: &OvSpace, flat: &[f64]) -> Matrix {
    let n_virtual = space.virtuals.len();
    let mut x = Matrix::zeros(n_virtual, space.occupied.len());
    for (k, &value) in flat.iter().enumerate() {
        x[(k % n_virtual, k / n_virtual)] = value;
    }
    x
}

fn outer(left: &Matrix, right: &Matrix) -> Result<Matrix> {
    left.mul(&right.transpose())
}

/// `(c + i s)(c + i s)†`.
fn complex_projector(cosine: &Matrix, sine: &Matrix) -> Result<ComplexBlock> {
    let mut re = outer(cosine, cosine)?;
    re.add_assign(&outer(sine, sine)?)?;
    let mut im = outer(sine, cosine)?;
    im.add_scaled_assign(&outer(cosine, sine)?, -1.0)?;
    Ok(ComplexBlock { re, im })
}

/// The spinor density of the reference after rotating its occupied orbitals by
/// `theta` along the flat eigenvector of an external `channel`.
///
/// The rotation is exact, so the density stays idempotent and
/// `E(θ) + E(−θ) − 2E(0) = 2 f λ θ² + O(θ⁴)` with `λ` the eigenvalue of the
/// channel and `f` the occupation of a reference orbital, 2 for a restricted
/// reference and 1 for an unrestricted one.
///
/// # Errors
/// An internal channel, a reference class the channel is not defined for, or
/// an eigenvector whose length does not match its rotation space.
pub fn rotated_spinor_density(
    generated: &GeneratedScfState,
    channel: StabilityChannel,
    eigenvector: &[f64],
    theta: f64,
) -> Result<SpinBlockDensity> {
    let state = &generated.electronic_state;
    let unrestricted = state.alpha_density.is_some();
    let check = |expected: usize| {
        if eigenvector.len() == expected {
            Ok(())
        } else {
            Err(GxtbError::DimensionMismatch {
                context: format!("rotation along the {} eigenvector", channel.label()),
                expected: expected.to_string(),
                actual: eigenvector.len().to_string(),
            })
        }
    };
    let parts = |propagator: &OccVirtResponsePropagator, flat: &[f64]| {
        let space = OvSpace::from_propagator(propagator);
        rotated_parts(
            &columns(&propagator.orbital_coefficients, &space.occupied),
            &columns(&propagator.orbital_coefficients, &space.virtuals),
            &block_amplitudes(&space, flat),
            theta,
        )
    };
    match (channel, unrestricted) {
        (StabilityChannel::ExternalSpin, false) => {
            let (propagator, _) = restricted_reference(state)?;
            check(OvSpace::from_propagator(&propagator).dim())?;
            let (cosine, sine) = parts(&propagator, eigenvector)?;
            let spin = |sign: f64| -> Result<Matrix> {
                let mut orbitals = cosine.clone();
                orbitals.add_scaled_assign(&sine, sign)?;
                outer(&orbitals, &orbitals)
            };
            SpinBlockDensity::from_collinear(&spin(1.0)?, &spin(-1.0)?)
        }
        (StabilityChannel::ExternalComplex, false) => {
            let (propagator, _) = restricted_reference(state)?;
            check(OvSpace::from_propagator(&propagator).dim())?;
            let (cosine, sine) = parts(&propagator, eigenvector)?;
            let block = complex_projector(&cosine, &sine)?;
            let zero = ComplexBlock::zeros(block.re.nrows());
            Ok(SpinBlockDensity {
                aa: block.clone(),
                ab: zero.clone(),
                ba: zero,
                bb: block,
            })
        }
        (StabilityChannel::ExternalComplex, true) => {
            let (system, _, _) = unrestricted_reference(state)?;
            let n_alpha = OvSpace::from_propagator(&system.alpha).dim();
            check(n_alpha + OvSpace::from_propagator(&system.beta).dim())?;
            let (alpha, beta) = eigenvector.split_at(n_alpha);
            let block = |propagator, flat| -> Result<ComplexBlock> {
                let (cosine, sine) = parts(propagator, flat)?;
                complex_projector(&cosine, &sine)
            };
            let aa = block(&system.alpha, alpha)?;
            let zero = ComplexBlock::zeros(aa.re.nrows());
            Ok(SpinBlockDensity {
                aa,
                ab: zero.clone(),
                ba: zero,
                bb: block(&system.beta, beta)?,
            })
        }
        (StabilityChannel::ExternalGeneralized, true) => {
            let space = SpinFlipSpace::new(generated)?;
            check(space.dim())?;
            let (x, y) = eigenvector.split_at(space.lowering.dim());
            let (alpha, beta) = (&space.operator.c_alpha, &space.operator.c_beta);
            // Occupied α spinors: α part c_x, β part s_x.
            let (c_x, s_x) = rotated_parts(
                &columns(alpha, &space.lowering.occupied),
                &columns(beta, &space.lowering.virtuals),
                &block_amplitudes(&space.lowering, x),
                theta,
            )?;
            // Occupied β spinors: β part c_y, α part s_y.
            let (c_y, s_y) = rotated_parts(
                &columns(beta, &space.raising.occupied),
                &columns(alpha, &space.raising.virtuals),
                &block_amplitudes(&space.raising, y),
                theta,
            )?;
            let sum = |left: Matrix, right: Matrix| -> Result<Matrix> {
                let mut total = left;
                total.add_assign(&right)?;
                Ok(total)
            };
            let lower = sum(outer(&s_x, &c_x)?, outer(&c_y, &s_y)?)?;
            Ok(SpinBlockDensity {
                aa: ComplexBlock::real(sum(outer(&c_x, &c_x)?, outer(&s_y, &s_y)?)?),
                ab: ComplexBlock::real(lower.transpose()),
                ba: ComplexBlock::real(lower),
                bb: ComplexBlock::real(sum(outer(&s_x, &s_x)?, outer(&c_y, &c_y)?)?),
            })
        }
        _ => Err(GxtbError::InvalidInput(format!(
            "the {} channel has no spinor rotation of {} reference",
            channel.label(),
            if unrestricted {
                "an unrestricted"
            } else {
                "a restricted"
            }
        ))),
    }
}

// ---------------------------------------------------------------------------
// Following
// ---------------------------------------------------------------------------

/// The spinor solution reached from an external instability.
#[derive(Clone, Debug)]
pub struct GeneralizedReference {
    /// The channel whose eigenvector was followed.
    pub channel: StabilityChannel,
    /// Its eigenvalue at the collinear reference (Eh, negative).
    pub eigenvalue: f64,
    /// Rotation angle of the starting density (radians).
    pub theta: f64,
    /// Electronic energy of the collinear reference (Eh).
    pub energy_before: f64,
    /// Electronic energy of the spinor solution (Eh).
    pub energy_after: f64,
    /// `⟨S²⟩` of the spinor determinant.
    pub spin_squared: f64,
    /// Spin moment of each atom, from its shells (`μ_B`, `|m| = N_α − N_β`
    /// for a collinear atom).
    pub atomic_moments: Vec<[f64; 3]>,
    /// Largest imaginary density element, zero for a real solution.
    pub imaginary_density_max_abs: f64,
    /// The spinor SCF: density, Fock, orbitals and local moments.
    pub spinor: NoncollinearScfResult,
    /// Whether the spinor SCF converged and lies below the reference.
    pub converged: bool,
}

impl GeneralizedReference {
    /// `energy_after − energy_before` (Eh). The nuclear terms cancel, so this
    /// is the difference of the total energies.
    pub fn energy_change(&self) -> f64 {
        self.energy_after - self.energy_before
    }
}

/// Rotate the collinear reference by `theta` along an unstable external
/// eigenvector and minimize the spinor energy from there.
///
/// The SCF settings are those of `scf_options` without a level shift, which the
/// spinor iteration does not have, and without DIIS, whose extrapolation can
/// leave the basin that the rotation points into; the second-order minimizer
/// of the spinor SCF finishes the descent. Only one sign of `theta` is
/// needed, since time reversal or a half turn of the spin maps an external
/// rotation onto its opposite.
///
/// # Errors
/// A report that is not an unstable, converged external channel, a mismatch
/// between report and reference, and errors of the spinor SCF. A spinor SCF
/// that stops at its cycle limit is returned with `converged = false`.
pub fn follow_external_instability(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    report: &StabilityReport,
    theta: f64,
) -> Result<GeneralizedReference> {
    if report.channel.is_internal() {
        return Err(GxtbError::InvalidInput(format!(
            "the {} channel stays within the class of the reference and is followed by stabilize",
            report.channel.label()
        )));
    }
    if !report.verdict.is_unstable() || !report.converged {
        return Err(GxtbError::InvalidInput(format!(
            "following the {} channel needs a converged negative eigenvalue; this report is {} \
             with λ = {:.6e} Eh and {}",
            report.channel.label(),
            report.verdict.id(),
            report.lowest,
            if report.converged {
                "converged"
            } else {
                "not converged"
            }
        )));
    }
    if !(theta != 0.0) || !theta.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "following an instability needs a finite nonzero rotation angle, got {theta}"
        )));
    }
    let initial = rotated_spinor_density(generated, report.channel, &report.eigenvector, theta)?;
    let energy_before = reference_electronic_energy(generated)?;
    let overlap = Matrix::clone(&generated.overlap);
    let electrons = initial.charge_density()?.trace_product(&overlap)?.round() as usize;
    let input = NoncollinearScfInput {
        h_core: crate::integrals::roks::core_hamiltonian(generated)?,
        overlap: overlap.clone(),
        occupation: SpinorOccupation::Aufbau { electrons },
        initial,
        route: NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder,
    };
    let mut scf = scf_options.scf.clone();
    scf.diis_size = 1;
    scf.level_shift = 0.0;
    let spinor = run_gks_spinor_scf(
        &input,
        &mut generated.scc_potential,
        &scf,
        None,
        0.0,
        None,
        &SecondOrderReference {
            state: &generated.electronic_state,
            options: &generated.scc_options,
        },
    )?;
    let imaginary = [
        &spinor.density.aa,
        &spinor.density.ab,
        &spinor.density.ba,
        &spinor.density.bb,
    ]
    .iter()
    .fold(0.0_f64, |top, block| top.max(block.im.max_abs()));
    let spin_squared =
        crate::spin::generalized_ks::spinor_spin_weights(&spinor.orbitals, &overlap)?
            .determinant_spin_squared;
    let mut atomic_moments = vec![[0.0; 3]; generated.shell_atoms.iter().max().map_or(0, |atom| atom + 1)];
    for (moment, &atom) in spinor.magnetization.iter().zip(&generated.shell_atoms) {
        for axis in 0..3 {
            atomic_moments[atom][axis] += moment[axis];
        }
    }
    let energy_after = spinor.energy_electronic;
    Ok(GeneralizedReference {
        channel: report.channel,
        eigenvalue: report.lowest,
        theta,
        energy_before,
        energy_after,
        spin_squared,
        atomic_moments,
        imaginary_density_max_abs: imaginary,
        converged: spinor.converged && energy_after < energy_before,
        spinor,
    })
}
