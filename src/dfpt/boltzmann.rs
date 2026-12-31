// This file is part of gxtb-rs.
//! ELECTRONIC Boltzmann transport in the CONSTANT RELAXATION TIME
//! approximation (electronic Boltzmann transport).
//!
//! # What this is, and what it is not
//!
//! design §18.1 (quasi-harmonic expansion and thermal transport) puts the PHONON Boltzmann solver — scattering rates, the
//! linearized phonon BTE, `κ_L` — explicitly OUT of scope, because it is a
//! different theory that CONSUMES the force-constant tensors rather than being
//! a derivative of the energy. This module is the ELECTRONIC transport
//! integral, which is a different object: a closed-form post-processing of the
//! band velocities `∂ε_n/∂k` that band-derived quantities already produces analytically.
//! No finite difference enters a production value here.
//!
//! # The integrals
//!
//! With `x = (ε_{nk} − μ)/kT` and the Fermi window
//! `−∂f/∂ε = 1/(4 kT cosh²(x/2))`, define the reduced moments
//!
//! ```text
//!   M^{(m)}_{αβ} = (1/V) Σ_{σ D k} g_σ w_k (−∂f/∂ε) x^m tr_D(V_α V_β)
//! ```
//!
//!
//! so the Onsager coefficients are `L^{(m)} = (kT)^m M^{(m)}` and, in atomic
//! units where `e = ħ = 1`,
//!
//! ```text
//!   σ/τ        = M^{(0)}
//!   S          = −M^{(0)+} M^{(1)}                  in units of k_B/e
//!   κ_e/τ      = k_B kT [M^{(2)} − M^{(1)} M^{(0)+} M^{(1)}]
//!   L (Lorenz) = [M^{(2)} − M^{(1)} M^{(0)+} M^{(1)}] M^{(0)+}   in (k_B/e)²
//! ```
//!
//! The Sommerfeld (Wiedemann–Franz) value of the last one is `π²/3`, and that
//! is the gate this module is held to.
//!
//! # The velocity is a MATRIX, not a diagonal
//!
//! `D` runs over band MULTIPLETS and `V_α` is the interband velocity matrix
//! `dfpt::effective_mass::band_velocity_matrices`, whose diagonal is the
//! group velocity. For a simple band `tr_D(V_α V_β)` is exactly `v_α v_β` and
//! the expression above is the textbook one. Inside a DEGENERATE multiplet it
//! is not: the individual eigenvectors there are an arbitrary basis of the
//! degenerate subspace, so the band-diagonal velocity is BASIS-DEPENDENT and
//! `Σ_{n∈D} v_{nα} v_{nβ}` is a number that depends on what the diagonalizer
//! happened to return. The trace is the invariant, and it is what a
//! δ-function in energy — which cannot tell the members of a multiplet apart
//! — actually integrates.
//!
//! **The cubic isotropy gate is what caught this.** The diagonal-only form
//! gave a 0.9% conductivity anisotropy on an `O_h` crystal, where the point
//! group forbids any anisotropy at all. `degenerate_fraction` reports how much
//! of `tr σ` came from the off-diagonal block, so a fixture that cannot test
//! this says so instead of looking like it passed.
//!
//! # Why `σ/τ` and not `σ`
//!
//! CRTA means `τ` is an INPUT, not a result — nothing in a ground-state
//! calculation determines a scattering time. Returning a `σ` would mean
//! inventing one. So `σ` and `κ_e` are reported DIVIDED BY `τ`, and the caller
//! multiplies by whatever `τ` they can defend. The Seebeck coefficient and the
//! Lorenz number are `τ`-FREE in CRTA — `τ` cancels in `σ⁺ν` and in
//! `κ/(σT)` — so those two are reported outright, and they are the quantities
//! the gates use.
//!
//! # The pseudo-inverse, and why it is not a fudge
//!
//! `σ` is SINGULAR whenever a direction carries no dispersion — a chain in
//! vacuum, a slab normal. `S = σ⁻¹ν` does not exist there, and flooring the
//! inverse would manufacture a thermopower along a direction that carries no
//! current at all. `M^{(0)}` is diagonalized instead and inverted only on the
//! subspace above the propagated arithmetic
//! error. Moments share a common scale before inversion. Unresolved ratios
//! are NaN; raw conductivity and its componentwise error estimate remain
//! available. The estimate excludes SCF, interpolation and mesh error. The
//! higher-moment component outside the retained subspace is measured separately
//! ([`BoltzmannTransport::range_defect`]).

use std::f64::consts::PI;

use faer::{Mat, c64};

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;

use super::dk_sternheimer::{BlochImages, KDerivative};
use super::effective_mass::{MASS_DEGENERACY_TOLERANCE, band_multiplets, band_velocity_matrices};

/// The Sommerfeld Lorenz number `π²/3`, in units of `(k_B/e)²`.
pub const SOMMERFELD_LORENZ: f64 = PI * PI / 3.0;

/// `k_B/e` in μV/K — the unit the reduced Seebeck coefficient is in.
pub const SEEBECK_UNIT_MICROVOLT_PER_KELVIN: f64 = 86.173_332_621_45;

/// Legacy relative rank threshold, retained for source compatibility.
/// The current integrator resolves rank from propagated arithmetic error
/// and eigensolver roundoff; this constant does not truncate conductivity.
pub const CONDUCTION_FLOOR: f64 = 1.0e-12;

/// One collinear channel of the reference, with the filling that goes with it.
pub struct TransportChannel<'a> {
    /// The channel's minimum-image Bloch family.
    pub images: &'a BlochImages,
    /// Full occupation of one band: `2` for a restricted reference, `1` for
    /// one spin channel of a collinear open shell.
    pub degeneracy: f64,
    /// Electrons per primitive cell IN THIS CHANNEL.
    pub electrons_per_cell: f64,
}

/// What to evaluate the transport integrals at.
#[derive(Clone, Copy, Debug)]
pub struct TransportRequest {
    /// Γ-centered `k` mesh.
    pub mesh: [usize; 3],
    /// Temperature in kelvin.
    pub temperature_kelvin: f64,
    /// `μ` in Eh. `None` solves it from the carrier count, which is the
    /// physical statement (the crystal has the electrons it has); `Some`
    /// places it by hand, which is what a doping study wants.
    pub chemical_potential: Option<f64>,
    /// Electrons ADDED per primitive cell (negative removes them). Ignored
    /// when `chemical_potential` is given, and the report says so.
    pub doping_per_cell: f64,
    /// Upper bound (Eh) for grouping numerically degenerate eigenvalues.
    /// Resolved interband velocity never enters the intraband DC trace.
    pub degeneracy_tolerance: Option<f64>,
}

/// The CRTA transport tensors at one `(μ, T)`.
#[derive(Clone, Debug)]
pub struct BoltzmannTransport {
    /// The mesh the integrals were taken on.
    pub mesh: [usize; 3],
    /// Temperature (K).
    pub temperature_kelvin: f64,
    /// `kT` (Eh).
    pub kt: f64,
    /// Primitive-cell volume (bohr³).
    pub volume: f64,
    /// The `μ` used (Eh), solved or supplied.
    pub chemical_potential: f64,
    /// Whether `μ` was supplied rather than solved.
    pub chemical_potential_supplied: bool,
    /// Electrons per cell the solved `μ` actually reproduces.
    pub carriers_per_cell: f64,
    /// `|N(μ) − N_target|`. Zero when `μ` was supplied.
    pub carrier_residual: f64,
    /// `σ_{αβ}/τ` in atomic units.
    pub sigma_over_tau: [[f64; 3]; 3],
    /// Componentwise absolute arithmetic error estimate for `sigma_over_tau`.
    /// Covers AO-to-band velocity contraction, subtraction, trace products
    /// and moment summation; excludes SCF, interpolation and sampling error.
    pub sigma_roundoff_bound: [[f64; 3]; 3],
    /// `κ_{e,αβ}/τ = k_B kT [M² − M¹M⁰⁺M¹]`, atomic units per kelvin.
    /// Evaluated on the resolved subspace; NaN when no direction is resolved.
    pub kappa_over_tau: [[f64; 3]; 3],
    /// Seebeck tensor in units of `k_B/e` (multiply by
    /// [`SEEBECK_UNIT_MICROVOLT_PER_KELVIN`] for μV/K). `τ`-FREE.
    /// All entries are NaN when no ratio direction is numerically resolved.
    pub seebeck: [[f64; 3]; 3],
    /// Lorenz tensor in units of `(k_B/e)²`. `τ`-FREE; the Sommerfeld value
    /// is [`SOMMERFELD_LORENZ`]. All entries are NaN when no ratio direction
    /// is numerically resolved.
    pub lorenz: [[f64; 3]; 3],
    /// Principal values of `σ/τ`, ascending.
    pub sigma_principal: [f64; 3],
    /// Principal directions above propagated arithmetic error and eigensolver
    /// roundoff. This does not certify mesh convergence.
    pub conducting_directions: usize,
    /// `max |σ_{αβ} − σ_{βα}|` — MEASURED. `tr_D(V_α V_β) = tr_D(V_β V_α)`
    /// for Hermitian `V`, so the tensor is symmetric by construction and a
    /// non-zero value is an assembly fault, not a tolerance.
    pub onsager_defect: f64,
    /// `‖M¹ − P M¹ P‖_max` with `P` the projector onto the conducting
    /// subspace: the identity that the higher moments live where `σ` does.
    pub range_defect: f64,
    /// `(1/V) Σ g w_k (−∂f/∂ε)` — the Fermi-window-weighted DOS at `μ`, in
    /// states/(Eh·bohr³). It is what says whether the answer is a metal's.
    pub dos_at_mu: f64,
    /// Band multiplets whose energy came within the Fermi window at all.
    pub bands: usize,
    /// The fraction of `tr σ` contributed by the OFF-DIAGONAL part of
    /// `tr_D(V_α V_β)` — i.e. by degenerate multiplets.
    ///
    /// Exactly zero when every band in the window is simple, which is what
    /// makes it a non-vacuity measure: a fixture where this is zero cannot
    /// test the multiplet treatment at all.
    pub degenerate_fraction: f64,
    /// Requested upper bound (Eh) on the local numerical degeneracy tolerance.
    pub degeneracy_tolerance: f64,
    pub warnings: Vec<String>,
}

impl BoltzmannTransport {
    /// The Seebeck tensor in μV/K.
    #[must_use]
    pub fn seebeck_microvolt_per_kelvin(&self) -> [[f64; 3]; 3] {
        let mut out = [[0.0f64; 3]; 3];
        for alpha in 0..3 {
            for beta in 0..3 {
                out[alpha][beta] = self.seebeck[alpha][beta] * SEEBECK_UNIT_MICROVOLT_PER_KELVIN;
            }
        }
        out
    }

    /// The isotropic average of the Lorenz tensor over the CONDUCTING
    /// directions only, in units of `(k_B/e)²`.
    ///
    /// `None` when no conductivity direction is numerically resolved.
    #[must_use]
    pub fn lorenz_average(&self) -> Option<f64> {
        if self.conducting_directions == 0 {
            return None;
        }
        let trace: f64 = (0..3).map(|a| self.lorenz[a][a]).sum();
        Some(trace / self.conducting_directions as f64)
    }
}

/// `−∂f/∂ε · kT = 1/(4 cosh²(x/2))`, the REDUCED Fermi window.
pub(crate) fn fermi_window(x: f64) -> f64 {
    let tail = (-x.abs()).exp();
    tail / ((1.0 + tail) * (1.0 + tail))
}

/// `f(x) = 1/(1 + e^x)`, guarded at both ends.
pub(crate) fn fermi(x: f64) -> f64 {
    let tail = (-x.abs()).exp();
    if x >= 0.0 { tail / (1.0 + tail) } else { 1.0 / (1.0 + tail) }
}

/// Forward error for the two dense complex congruences and the energy
/// subtraction forming a band velocity. Absolute contractions retain the
/// scale before cancellation, with O(n^3) cost and O(n^2) storage.
fn velocity_roundoff(derivative: &KDerivative) -> Result<[Matrix; 3]> {
    let c = &derivative.coefficients;
    let n = c.nrows();
    let bands = c.ncols();
    let mut absolute_c = Matrix::zeros(n, bands);
    for i in 0..n { for j in 0..bands {
        absolute_c[(i,j)] = c[(i,j)].re.abs() + c[(i,j)].im.abs();
    }}
    let transpose = absolute_c.transpose();
    let operations = (16 * n + 32) as f64 * f64::EPSILON;
    let gamma = operations / (1.0 - operations);
    let mut result = std::array::from_fn(|_| Matrix::zeros(bands,bands));
    for axis in 0..3 {
        let mut absolute_a = Matrix::zeros(n,n);
        let mut absolute_b = Matrix::zeros(n,n);
        for i in 0..n { for j in 0..n {
            let a = derivative.fock_first[axis][(i,j)];
            let b = derivative.overlap_first[axis][(i,j)];
            absolute_a[(i,j)] = a.re.abs() + a.im.abs();
            absolute_b[(i,j)] = b.re.abs() + b.im.abs();
        }}
        let a = transpose.mul(&absolute_a.mul(&absolute_c)?)?;
        let b = transpose.mul(&absolute_b.mul(&absolute_c)?)?;
        for i in 0..bands { for j in 0..bands {
            let energy = 0.5 * (derivative.energies[i].abs() + derivative.energies[j].abs());
            result[axis][(i,j)] = gamma * (a[(i,j)] + energy*b[(i,j)]);
        }}
    }
    Ok(result)
}

struct MomentRatios {
    seebeck: [[f64;3];3],
    lorenz: [[f64;3];3],
    thermal_core: [[f64;3];3],
    principal: [f64;3],
    conducting: usize,
    range_defect: f64,
}

/// Divide moments by a common scale before inversion. Rank resolution uses
/// a spectral perturbation bound from the componentwise arithmetic error;
/// neither tiny conductivity nor subnormal conductivity is an absolute veto.
fn moment_ratios(moments: &[[[f64;3];3];3], error: &[[f64;3];3],
    spectral_weights: impl IntoIterator<Item=(f64, [[f64;3];3])>,
) -> Result<MomentRatios> {
    let scale = moments[0].iter().flatten().fold(0.0_f64,|s,v|s.max(v.abs()));
    let mut normalized = [[[0.0;3];3];3];
    if scale > 0.0 {
        for m in 0..3 { for a in 0..3 { for b in 0..3 {
            normalized[m][a][b] = moments[m][a][b] / scale;
        }}}
    }
    let (values,axes) = eigen3(&normalized[0])?;
    let relative_error = if scale > 0.0 {
        let rows=error.iter().map(|row|row.iter().map(|v|v.abs()/scale).sum::<f64>()).fold(0.0_f64,f64::max);
        let columns=(0..3).map(|b|(0..3).map(|a|error[a][b].abs()/scale).sum::<f64>()).fold(0.0_f64,f64::max);
        rows.max(columns)
    } else { 0.0 };
    let largest = values.iter().copied().fold(0.0_f64,f64::max);
    let threshold = relative_error + 64.0*f64::EPSILON*largest;
    let mut inverse = [[0.0;3];3];
    let mut projector = [[0.0;3];3];
    let mut conducting = 0;
    for i in 0..3 {
        if values[i] <= threshold { continue; }
        conducting += 1;
        for a in 0..3 { for b in 0..3 {
            let outer = axes[i][a]*axes[i][b];
            inverse[a][b] += outer/values[i];
            projector[a][b] += outer;
        }}
    }
    let projected = mul3(&projector,&mul3(&normalized[1],&projector));
    let mut range_defect = 0.0_f64;
    for a in 0..3 { for b in 0..3 {
        range_defect = range_defect.max((normalized[1][a][b]-projected[a][b]).abs()*scale);
    }}
    let mut seebeck = mul3(&inverse,&projected);
    for value in seebeck.iter_mut().flatten() { *value = -*value; }
    // The open-circuit thermal tensor is the weighted residual covariance
    // of x I about the transport mean. Forming it at each energy avoids
    // cancellation between two large raw second moments of a narrow line.
    let mut core = [[0.0;3];3];
    if conducting != 0 {
        for (x, weight) in spectral_weights {
            let residual: [[f64;3];3] = std::array::from_fn(|i|
                std::array::from_fn(|j| x*projector[i][j] + seebeck[i][j]));
            let normalized_weight = weight.map(|row| row.map(|w| w/scale));
            let transpose = std::array::from_fn(|i| std::array::from_fn(|j| residual[j][i]));
            let contribution = mul3(&transpose,&mul3(&normalized_weight,&residual));
            for i in 0..3 { for j in 0..3 { core[i][j] += contribution[i][j]; } }
        }
    }
    let mut lorenz = mul3(&core,&inverse);
    let mut thermal_core = core;
    for value in thermal_core.iter_mut().flatten() { *value *= scale; }
    if conducting == 0 {
        seebeck = [[f64::NAN;3];3];
        lorenz = [[f64::NAN;3];3];
        thermal_core = [[f64::NAN;3];3];
    }
    Ok(MomentRatios { seebeck, lorenz, thermal_core, principal: values.map(|v|v*scale), conducting, range_defect })
}

/// Logarithm of the Fermi occupation without a window cutoff. Carrier
/// balance in a wide gap depends on tails smaller than the precision of
/// subtracting the total electron count from an integer filling.
fn log_fermi(x: f64) -> f64 {
    if x > 0.0 { -x - (-x).exp().ln_1p() } else { -x.exp().ln_1p() }
}

fn log_add(a: f64, b: f64) -> f64 {
    let large = a.max(b);
    if large == f64::NEG_INFINITY { return large; }
    large + (a.min(b)-large).exp().ln_1p()
}

/// Solve the electron count as electron-tail/hole-tail balance. Neutral
/// filling and doping share the units of the level weights and enter
/// separately to retain target changes smaller than an ulp of the filling.
/// Returns the chemical potential (Eh) and absolute count residual.
pub(crate) fn carrier_balanced_mu(
    levels: &[(f64, f64)],
    neutral: f64,
    doping: f64,
    kt: f64,
) -> Result<(f64, f64)> {
    if levels.is_empty()
        || levels.iter().any(|&(energy, weight)| {
            !energy.is_finite() || !weight.is_finite() || weight <= 0.0
        })
        || !neutral.is_finite()
        || !doping.is_finite()
        || !kt.is_finite()
        || kt <= 0.0
    {
        return Err(GxtbError::InvalidInput(
            "carrier balance requires finite band energies, positive weights and kT, and finite filling and doping".into(),
        ));
    }

    let mut sorted = levels.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let count_from_empty = neutral + doping;
    let remainder = |rounded: f64, compensation: f64| (neutral - rounded) + (doping + compensation);
    let mut capacity = 0.0;
    let mut compensation = 0.0;
    let mut filled = 0;
    let mut excess = count_from_empty;
    let mut nearest = false;
    for (index, &(_, weight)) in sorted.iter().enumerate() {
        let corrected = weight - compensation;
        let next = capacity + corrected;
        compensation = (next - capacity) - corrected;
        capacity = next;
        if !nearest {
            let candidate = remainder(capacity, compensation);
            if candidate.abs() < excess.abs() {
                filled = index + 1;
                excess = candidate;
            }
            nearest = candidate <= 0.0;
        }
    }
    let count_from_full = -remainder(capacity, compensation);
    if !capacity.is_finite() || count_from_empty <= 0.0 || count_from_full <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "carrier target (neutral {neutral}, doping {doping}) outside the band capacity 0..{capacity}"
        )));
    }

    // The nearest zero-temperature prefix defines the reference. Charge
    // conservation sets the difference between the signed thermal tails.
    // Add the requested excess to one side of the equation in log space.
    let excess_electrons = (-excess).max(0.0).ln();
    let excess_holes = excess.max(0.0).ln();
    let shift = kt * (count_from_empty.ln() - count_from_full.ln());
    let mut low = sorted[0].0 + shift;
    let mut high = sorted[sorted.len() - 1].0 + shift;
    if !low.is_finite() || !high.is_finite() {
        return Err(GxtbError::InvalidInput(
            "carrier balance chemical-potential bracket is outside the finite energy range".into(),
        ));
    }
    for (_, weight) in &mut sorted {
        *weight = weight.ln();
    }
    let log_tails = |mu: f64| {
        let mut electrons = excess_electrons;
        let mut holes = excess_holes;
        for (index, &(energy, log_weight)) in sorted.iter().enumerate() {
            if index < filled {
                holes = log_add(holes, log_weight + log_fermi((mu - energy) / kt));
            } else {
                electrons = log_add(electrons, log_weight + log_fermi((energy - mu) / kt));
            }
        }
        (electrons, holes)
    };
    let count_error = |(electrons, holes): (f64, f64)| {
        if electrons == holes {
            0.0
        } else {
            let larger = electrons.max(holes);
            let smaller = electrons.min(holes);
            (larger + (-(smaller - larger).exp_m1()).ln()).exp()
        }
    };
    // A spectrum collapsed to either edge brackets the requested filling.
    // Stop at neighbouring representable chemical potentials.
    loop {
        let middle = low.midpoint(high);
        if middle == low || middle == high {
            break;
        }
        let (electrons, holes) = log_tails(middle);
        if electrons == holes {
            return Ok((middle, 0.0));
        }
        if electrons < holes {
            low = middle;
        } else {
            high = middle;
        }
    }
    let low_error = count_error(log_tails(low));
    let high_error = count_error(log_tails(high));
    Ok(if low_error <= high_error {
        (low, low_error)
    } else {
        (high, high_error)
    })
}

/// Primitive-cell volume from the reciprocal rows: `V = (2π)³/|det B|`.
pub(crate) fn cell_volume(reciprocal: [[f64; 3]; 3]) -> Result<f64> {
    let b = reciprocal;
    let determinant = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
        - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
        + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
    if !(determinant.abs() > 0.0) {
        return Err(GxtbError::InvalidInput(
            "Boltzmann transport: the reciprocal rows are degenerate, so the cell has no \
             volume to normalize by"
                .to_string(),
        ));
    }
    Ok((2.0 * PI).powi(3) / determinant.abs())
}

/// `C = A · B` for 3×3.
fn mul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            let mut acc = 0.0f64;
            for t in 0..3 {
                acc += a[row][t] * b[t][col];
            }
            out[row][col] = acc;
        }
    }
    out
}

/// Ascending eigenpairs of a real symmetric 3×3, through the production
/// solver with an identity metric.
fn eigen3(m: &[[f64; 3]; 3]) -> Result<([f64; 3], [[f64; 3]; 3])> {
    let mut matrix = Matrix::zeros(3, 3);
    let mut identity = Matrix::zeros(3, 3);
    for row in 0..3 {
        identity[(row, row)] = 1.0;
        for col in 0..3 {
            matrix[(row, col)] = m[row][col];
        }
    }
    let eigen = crate::scf::generalized_symmetric_eigen(&matrix, &identity)?;
    let mut values = [0.0f64; 3];
    let mut vectors = [[0.0f64; 3]; 3];
    for index in 0..3 {
        values[index] = eigen.values[index];
        for component in 0..3 {
            vectors[index][component] = eigen.vectors[(component, index)];
        }
    }
    Ok((values, vectors))
}

// Band MULTIPLETS and their velocity traces on the whole mesh, once.
// Each sample carries its own channel degeneracy so the two spin channels
// of an open shell share ONE chemical potential, which is the physical
// statement.
struct Sample {
    energy: f64,
    /// `tr_D(V_α V_β)` — the invariant, not the band-diagonal product.
    trace: [[f64; 3]; 3],
    trace_roundoff: [[f64; 3]; 3],
    /// The same, keeping only the DIAGONAL terms, so the off-diagonal
    /// contribution can be reported rather than assumed negligible.
    diagonal_only: [[f64; 3]; 3],
    /// `|D|`, for the carrier count.
    members: f64,
    degeneracy: f64,
}

impl Sample {
    fn window_weight(&self, mu: f64, kt: f64, weight: f64, volume: f64) -> Option<(f64, f64)> {
        let x = (self.energy - mu) / kt;
        let window = fermi_window(x);
        (window != 0.0).then(|| (x, self.degeneracy * weight * window / (kt * volume)))
    }
}

fn multiplet_sample(
    derivative: &KDerivative,
    velocity: &[Mat<c64>; 3],
    velocity_error: &[Matrix; 3],
    first: usize,
    last: usize,
    degeneracy: f64,
) -> (Sample, f64) {
    let members = last - first + 1;
    let energy: f64 =
        (first..=last).map(|b| derivative.energies[b]).sum::<f64>()
            / members as f64;
    let mut worst_imaginary = 0.0_f64;
    let mut trace = [[0.0f64; 3]; 3];
    let mut trace_roundoff = [[0.0f64; 3]; 3];
    let mut diagonal_only = [[0.0f64; 3]; 3];
    for alpha in 0..3 {
        for beta in 0..3 {
            let mut full = c64::new(0.0, 0.0);
            let mut diag = 0.0f64;
            for m in first..=last {
                diag += velocity[alpha][(m, m)].re * velocity[beta][(m, m)].re;
                for n in first..=last {
                    full += velocity[alpha][(m, n)] * velocity[beta][(n, m)];
                    let va = velocity[alpha][(m,n)];
                    let vb = velocity[beta][(n,m)];
                    let ea = velocity_error[alpha][(m,n)];
                    let eb = velocity_error[beta][(n,m)];
                    let aa = va.re.abs()+va.im.abs();
                    let ab = vb.re.abs()+vb.im.abs();
                    trace_roundoff[alpha][beta] += aa*eb+ea*ab+ea*eb
                        + (8*members*members+4) as f64*f64::EPSILON*aa*ab;
                }
            }
            worst_imaginary = worst_imaginary.max(full.im.abs());
            trace[alpha][beta] = full.re;
            diagonal_only[alpha][beta] = diag;
        }
    }
    (
        Sample {
            energy,
            trace,
            trace_roundoff,
            diagonal_only,
            members: members as f64,
            degeneracy,
        },
        worst_imaginary,
    )
}

struct TransportMoments {
    moments: [[[f64; 3]; 3]; 3],
    sigma_roundoff_bound: [[f64; 3]; 3],
    degenerate_fraction: f64,
    dos: f64,
    bands_in_window: usize,
}

fn transport_moments(samples: &[Sample], mu: f64, kt: f64, weight: f64, volume: f64) -> TransportMoments {
    // The three reduced moments, and the window-weighted DOS.
    let mut moments = [[[0.0f64; 3]; 3]; 3];
    let mut sigma_roundoff_bound = [[0.0f64;3];3];
    let mut absolute_sigma = [[0.0f64;3];3];
    let mut diagonal_sigma = [[0.0f64; 3]; 3];
    let mut dos = 0.0f64;
    let mut bands_in_window = 0usize;
    for sample in samples {
        let Some((x, prefactor)) = sample.window_weight(mu, kt, weight, volume) else {
            continue;
        };
        bands_in_window += 1;
        dos += prefactor * sample.members;
        let mut power = 1.0f64;
        for moment in moments.iter_mut() {
            for alpha in 0..3 {
                for beta in 0..3 {
                    moment[alpha][beta] += prefactor * power * sample.trace[alpha][beta];
                }
            }
            power *= x;
        }
        for alpha in 0..3 {
            for beta in 0..3 {
                diagonal_sigma[alpha][beta] += prefactor * sample.diagonal_only[alpha][beta];
                sigma_roundoff_bound[alpha][beta] += prefactor.abs()*sample.trace_roundoff[alpha][beta];
                absolute_sigma[alpha][beta] += (prefactor*sample.trace[alpha][beta]).abs();
            }
        }
    }
    let sum_operations = (samples.len()+8) as f64*f64::EPSILON;
    for a in 0..3 { for b in 0..3 {
        sigma_roundoff_bound[a][b] += sum_operations/(1.0-sum_operations)*absolute_sigma[a][b];
    }}
    let sigma_trace: f64 = (0..3).map(|a| moments[0][a][a]).sum();
    let diagonal_trace: f64 = (0..3).map(|a| diagonal_sigma[a][a]).sum();
    let degenerate_fraction = if sigma_trace.abs() > 0.0 {
        (sigma_trace - diagonal_trace).abs() / sigma_trace.abs()
    } else {
        0.0
    };
    TransportMoments { moments, sigma_roundoff_bound, degenerate_fraction, dos, bands_in_window }
}

/// The CRTA transport tensors of a crystal (electronic Boltzmann transport).
///
/// # Errors
/// [`GxtbError::InvalidInput`] for an empty channel list, a mesh with a zero
/// division, a non-positive temperature, a non-finite doping, a carrier target
/// outside the band manifold (the bisection cannot bracket it), or a
/// degenerate cell; anything the `d/dk` construction raises.
pub fn boltzmann_transport(
    channels: &[TransportChannel<'_>],
    request: &TransportRequest,
) -> Result<BoltzmannTransport> {
    if channels.is_empty() {
        return Err(GxtbError::InvalidInput(
            "Boltzmann transport: no reference channel was given".to_string(),
        ));
    }
    if request.mesh.contains(&0) {
        return Err(GxtbError::InvalidInput(format!(
            "Boltzmann transport: the k mesh must be positive in every direction, got {:?}",
            request.mesh
        )));
    }
    if !(request.temperature_kelvin.is_finite() && request.temperature_kelvin > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "Boltzmann transport: the temperature must be finite and positive, got {} K. The \
             T -> 0 limit is a LADDER of finite temperatures, not a division by zero: the \
             Fermi window 1/(4 kT cosh^2) has no value at kT = 0",
            request.temperature_kelvin
        )));
    }
    if !request.doping_per_cell.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "Boltzmann transport: the doping must be finite, got {}",
            request.doping_per_cell
        )));
    }
    let kt = request.temperature_kelvin * crate::scf::KT_PER_KELVIN;
    let volume = cell_volume(channels[0].images.reciprocal)?;
    let divisions = request
        .mesh
        .iter()
        .try_fold(1usize, |total, &n| total.checked_mul(n))
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "a mesh of {:?} divisions has more points than can be counted",
                request.mesh
            ))
        })?;
    let weight = 1.0 / divisions as f64;

    let tolerance = request
        .degeneracy_tolerance
        .unwrap_or(MASS_DEGENERACY_TOLERANCE);
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "Boltzmann transport: the degeneracy tolerance must be finite and positive, got \
             {tolerance}"
        )));
    }
    let mut samples: Vec<Sample> = Vec::new();
    let mut neutral = 0.0_f64;
    let mut worst_imaginary = 0.0f64;
    for channel in channels {
        neutral += channel.electrons_per_cell;
        for i in 0..request.mesh[0] {
            for j in 0..request.mesh[1] {
                for l in 0..request.mesh[2] {
                    let k = [
                        i as f64 / request.mesh[0] as f64,
                        j as f64 / request.mesh[1] as f64,
                        l as f64 / request.mesh[2] as f64,
                    ];
                    let derivative = KDerivative::at(channel.images, k)?;
                    let velocity = band_velocity_matrices(&derivative)?;
                    let velocity_error = velocity_roundoff(&derivative)?;
                    for band in 0..derivative.bands() {
                        for axis in 0..3 {
                            let (_, imaginary) = derivative.band_energy_gradient(band, axis)?;
                            worst_imaginary = worst_imaginary.max(imaginary.abs());
                        }
                    }
                    // Only numerically identical eigenvalues share an intraband
                    // projector. Resolved bands have distinct Fermi windows even
                    // when their separation lies below a visual grouping tolerance.
                    let bandwidth_scale=derivative.energies.iter().fold(1.0_f64, |m,e|m.max(e.abs()));
                    let resolution=tolerance.min(64.0*f64::EPSILON*bandwidth_scale);
                    for (first, last) in band_multiplets(&derivative.energies, resolution)? {
                        let (sample, imaginary) = multiplet_sample(
                            &derivative, &velocity, &velocity_error, first, last, channel.degeneracy,
                        );
                        worst_imaginary = worst_imaginary.max(imaginary);
                        samples.push(sample);
                    }
                }
            }
        }
    }
    let count = |mu: f64| -> f64 {
        samples
            .iter()
            .map(|s| s.members * s.degeneracy * weight * fermi((s.energy - mu) / kt))
            .sum()
    };

    let mut warnings: Vec<String> = Vec::new();
    let (mu, carrier_residual) = match request.chemical_potential {
        Some(value) => {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "Boltzmann transport: the supplied chemical potential must be finite, \
                     got {value}"
                )));
            }
            if request.doping_per_cell != 0.0 {
                warnings.push(format!(
                    "WARNING [transport] a doping of {:+.6} electrons per cell was given \
                     TOGETHER with an explicit chemical potential {value:.9} Eh. The \
                     chemical potential wins and the doping is ignored: mu already fixes \
                     the carrier count, and honouring both would mean solving one equation \
                     twice with two answers",
                    request.doping_per_cell
                ));
            }
            (value, 0.0)
        }
        None => {
            // Equal k weights cancel from the balance in mesh-count units.
            let levels: Vec<_> = samples
                .iter()
                .map(|s| (s.energy, s.members * s.degeneracy))
                .collect();
            let mesh_count = divisions as f64;
            let (mu, residual) = carrier_balanced_mu(
                &levels,
                neutral * mesh_count,
                request.doping_per_cell * mesh_count,
                kt,
            )?;
            (mu, residual / mesh_count)
        }
    };

    let TransportMoments {
        moments, sigma_roundoff_bound, degenerate_fraction, dos, bands_in_window,
    } = transport_moments(&samples, mu, kt, weight, volume);

    // Onsager symmetry is an IDENTITY of the velocity trace, so it is
    // measured and asserted, never imposed.
    let mut onsager_defect = 0.0f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            onsager_defect =
                onsager_defect.max((moments[0][alpha][beta] - moments[0][beta][alpha]).abs());
        }
    }

    let sigma = moments[0];
    let spectral_weights = samples.iter().filter_map(|sample| {
        let (x, factor) = sample.window_weight(mu, kt, weight, volume)?;
        Some((x, sample.trace.map(|row| row.map(|v| factor * v))))
    });
    let ratios = moment_ratios(&moments,&sigma_roundoff_bound,spectral_weights)?;
    let principal = ratios.principal;
    let conducting = ratios.conducting;
    if conducting == 0 {
        warnings.push(format!(
            "WARNING [transport] no conductivity direction is resolved above the \
             propagated arithmetic error and eigensolver roundoff at mu = {mu:.9} Eh, \
             kT = {kt:.3e} Eh. Seebeck, Lorenz and open-circuit thermal transport \
             are unavailable (NaN); \
             raw conductivity is retained. Refine the mesh before interpreting transport."
        ));
    }
    let range_defect = ratios.range_defect;
    let seebeck = ratios.seebeck;
    let lorenz = ratios.lorenz;
    let mut kappa_over_tau = ratios.thermal_core;
    for row in kappa_over_tau.iter_mut() {
        for value in row.iter_mut() {
            *value *= crate::scf::KT_PER_KELVIN * kt;
        }
    }

    if worst_imaginary > 1.0e-12 {
        warnings.push(format!(
            "WARNING [transport] a band velocity came back with an imaginary part \
             {worst_imaginary:.3e}; dE/dk is real for a Hermitian pencil"
        ));
    }
    if bands_in_window == 0 {
        warnings.push(format!(
            "WARNING [transport] NO band came within the Fermi window at mu = {mu:.9} Eh \
             and kT = {kt:.3e} Eh. The sampled moments underflow to zero and their \
             ratios are unavailable. This does not establish zero physical transport; \
             refine the mesh and examine thermal activation before interpreting it."
        ));
    }

    Ok(BoltzmannTransport {
        mesh: request.mesh,
        temperature_kelvin: request.temperature_kelvin,
        kt,
        volume,
        chemical_potential: mu,
        chemical_potential_supplied: request.chemical_potential.is_some(),
        carriers_per_cell: count(mu),
        carrier_residual,
        sigma_over_tau: sigma,
        sigma_roundoff_bound,
        kappa_over_tau,
        seebeck,
        lorenz,
        sigma_principal: principal,
        conducting_directions: conducting,
        onsager_defect,
        range_defect,
        dos_at_mu: dos,
        bands: bands_in_window,
        degenerate_fraction,
        degeneracy_tolerance: tolerance,
        warnings,
    })
}

#[cfg(test)]
mod carrier_balance_tests {
    use super::*;
    #[test]
    fn open_circuit_heat_is_the_weighted_least_squares_residual() {
        let positions = [-2.0_f64, -1.0, 0.0, 1.0, 2.0];
        let weights = [0.1, 0.2, 0.3, 0.15, 0.25];
        let velocities = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
                          [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]];
        // Exact rational normal-equation solution z = Z u for the five
        // rows sqrt(w_s) v_s and target sqrt(w_s) x_s (v_s · u).
        let minimizer = [
            [-103.0/218.0, 87.0/218.0, -45.0/109.0],
            [99.0/218.0, 73.0/218.0, 75.0/109.0],
            [-45.0/218.0, 165.0/218.0, 65.0/109.0],
        ];
        let directions = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 2.0, -1.0]];
        let kt = 2.0_f64.powi(-10);
        let mut worst_covariance_error = 0.0_f64;
        let mut worst_variational_error = 0.0_f64;
        let mut rotation_error = 0.0_f64;
        let mut origin_error = 0.0_f64;
        let mut origin_reference: Option<[[f64; 3]; 3]> = None;
        for mu in [0.0, 1048576.0] {
            let mut baseline: Option<[[f64; 3]; 3]> = None;
            for rotate in [false, true] {
                let rotate_vector = |v: [f64; 3]| {
                    let [x, y, z] = v;
                    if rotate { [0.6*x-0.8*y, 0.8*x+0.6*y, z] } else { v }
                };
                let mut samples = Vec::new();
                let mut residuals = [[0.0; 3]; 5];
                for (i, (x, velocity)) in positions.into_iter().zip(velocities).enumerate() {
                    let v = rotate_vector(velocity);
                    let trace = std::array::from_fn(|a| std::array::from_fn(|b| {
                        (4.0 * (0.5 * x).cosh().powi(2) * weights[i]) * v[a] * v[b]
                    }));
                    samples.push(Sample {
                        energy: mu + kt*x, trace, diagonal_only: trace,
                        trace_roundoff: [[0.0; 3]; 3], members: 1.0, degeneracy: 1.0,
                    });
                    residuals[i] = rotate_vector(std::array::from_fn(|b| {
                        x*velocity[b] - (0..3).map(|a| velocity[a]*minimizer[a][b]).sum::<f64>()
                    }));
                }
                let moments = transport_moments(&samples, mu, kt, 1.0, 1.0/kt);
                let spectral = samples.iter().map(|sample| {
                    let (x, factor) = sample.window_weight(mu, kt, 1.0, 1.0/kt).unwrap();
                    (x, sample.trace.map(|row| row.map(|v| v*factor)))
                });
                let answer = moment_ratios(&moments.moments, &moments.sigma_roundoff_bound, spectral).unwrap();
                assert_eq!(answer.conducting, 3);
                assert!(answer.range_defect < 1.0e-13);
                let core = answer.thermal_core;
                for a in 0..3 {
                    for b in 0..3 {
                        let oracle = residuals.iter().zip(weights).map(|(row, w)| w*row[a]*row[b]).sum::<f64>();
                        worst_covariance_error = worst_covariance_error.max((core[a][b] - oracle).abs());
                    }
                }
                for u in directions {
                    let u = rotate_vector(u);
                    let variance = residuals.iter().zip(weights).map(|(row, w)| {
                        w * row.iter().zip(u).map(|(r, u)| r*u).sum::<f64>().powi(2)
                    }).sum::<f64>();
                    let quadratic = (0..3).map(|a| {
                        u[a] * (0..3).map(|b| core[a][b]*u[b]).sum::<f64>()
                    }).sum::<f64>();
                    assert!(quadratic > 0.0);
                    worst_variational_error = worst_variational_error.max((variance - quadratic).abs());
                }
                // Five samples span only two least-squares residual
                // directions after the three electrical currents are fitted.
                let spectrum = eigen3(&core).unwrap().0;
                assert!(spectrum[0].abs() < 1.0e-13 && spectrum[1] > 0.05);
                if let Some(original) = baseline {
                    let axes = directions[..3].iter().map(|&v| rotate_vector(v)).collect::<Vec<_>>();
                    let rotated = (0..3).flat_map(|a| (0..3).map(move |b| (a,b))).map(|(a,b)| {
                        let rotated_entry = (0..3).map(|i| {
                            (0..3).map(|j| axes[i][a]*original[i][j]*axes[j][b]).sum::<f64>()
                        }).sum::<f64>();
                        (rotated_entry - core[a][b]).abs()
                    }).fold(0.0_f64,f64::max);
                    rotation_error = rotation_error.max(rotated);
                } else {
                    assert!((core[0][0] - 999.0/2180.0).abs() < 1.0e-13);
                    baseline = Some(core);
                    if let Some(reference) = origin_reference {
                        for (got, expected) in core.iter().flatten().zip(reference.iter().flatten()) {
                            origin_error = origin_error.max((got - expected).abs());
                        }
                    } else {
                        origin_reference = Some(core);
                    }
                }
            }
        }
        assert!(worst_covariance_error < 3.0e-11 && worst_variational_error < 5.0e-11);
        assert!(rotation_error < 3.0e-11 && origin_error == 0.0);
        println!("heat covariance {worst_covariance_error:.3e}, least-squares quadratic {worst_variational_error:.3e}, rotation {rotation_error:.3e}, origin {origin_error:.3e}");
    }

    #[test]
    fn degenerate_transport_uses_the_full_complex_velocity_trace() {
        use super::super::dk_sternheimer::hermitian_mo_derivative;
        let r = c64::new;
        let z = r(0.0, 0.0);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let physical = [
            [[z, r(1.0, 0.0)], [r(1.0, 0.0), z]],
            [[z, r(0.0, -1.0)], [r(0.0, 1.0), z]],
            [[r(2.0, 0.0), z], [z, r(-2.0, 0.0)]],
        ].map(|block| Mat::from_fn(2, 2, |i, j| block[i][j]));
        let gauges = [
            [[r(1.0, 0.0), z], [z, r(1.0, 0.0)]],
            [[r(h, 0.0), r(0.0, h)], [r(0.0, h), r(h, 0.0)]],
            [[r(0.6, 0.0), r(-0.8, 0.0)], [r(0.8, 0.0), r(0.6, 0.0)]],
        ];
        let expected = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 8.0]];
        let mut trace_error = 0.0_f64;
        let mut weighted_error = 0.0_f64;
        let mut diagnostic_change = 0.0_f64;
        for basis in gauges {
            let coefficients = Mat::from_fn(2, 2, |i, j| basis[i][j]);
            let reference = KDerivative {
                k_fractional: [0.0; 3], k_cartesian: [0.0; 3],
                energies: vec![0.0; 2],
                fock_first_mo: std::array::from_fn(|a| hermitian_mo_derivative(&coefficients, &physical[a]).unwrap()),
                coefficients,
                fock_first: physical.clone(),
                overlap_first: std::array::from_fn(|_| Mat::zeros(2, 2)),
                overlap_first_mo: std::array::from_fn(|_| Mat::zeros(2, 2)),
            };
            let velocity = band_velocity_matrices(&reference).unwrap();
            let error = velocity_roundoff(&reference).unwrap();
            let (sample, imaginary) = multiplet_sample(&reference, &velocity, &error, 0, 1, 2.0);
            assert!(imaginary < 1.0e-13);
            diagnostic_change = diagnostic_change.max(sample.diagonal_only[0][0]);
            let moments = transport_moments(std::slice::from_ref(&sample), 0.0, 1.0, 0.5, 1.0);
            assert_eq!(moments.dos, 0.5);
            for a in 0..3 {
                for b in 0..3 {
                    trace_error = trace_error.max((sample.trace[a][b] - expected[a][b]).abs());
                    weighted_error = weighted_error.max((moments.moments[0][a][b] - 0.25*expected[a][b]).abs());
                }
            }
        }
        assert!(diagnostic_change > 1.0);
        assert!(trace_error < 2.0e-12 && weighted_error < 2.0e-12);
        println!("degenerate velocity trace error {trace_error:.3e}, Fermi-weighted {weighted_error:.3e}, non-invariant diagonal-only change {diagnostic_change:.3e}");
    }

    #[test]
    fn a_narrow_thermal_distribution_retains_its_positive_variance() {
        let x=[5.0,5.0+1e-8];
        let w=x.map(fermi_window);
        let mut moments=[[[0.0;3];3];3];
        for order in 0..3 {
            moments[order][0][0]=w[0]*x[0].powi(order as i32)+w[1]*x[1].powi(order as i32);
        }
        let weights=(0..2).map(|i| (x[i],[[w[i],0.0,0.0],[0.0;3],[0.0;3]]));
        let ratios=moment_ratios(&moments,&[[0.;3];3],weights).unwrap();
        let variance=w[0]*w[1]/(w[0]+w[1]).powi(2)*(x[1]-x[0]).powi(2);
        assert!(variance > 0.0);
        assert!((ratios.lorenz[0][0]/variance-1.0).abs()<2e-12);
    }

    #[test]
    fn tiny_and_subnormal_conductivities_preserve_resolved_ratios() {
        for scale in [1.0,1.0e-12,1.0e-100,1.0e-280,1.0e-310] {
            let mut moments = [[[0.0;3];3];3];
            for a in 0..3 {
                moments[0][a][a] = scale;
                moments[1][a][a] = 0.25*scale;
                moments[2][a][a] = 4.0625*scale;
            }
            let ratios = moment_ratios(&moments,&[[0.0;3];3], [-1.75,2.25].map(|x| (x,moments[0].map(|row| row.map(|v| 0.5*v))))).unwrap();
            assert_eq!(ratios.conducting,3,"scale={scale}");
            for a in 0..3 {
                assert!((ratios.seebeck[a][a]+0.25).abs()<1.0e-12,"scale={scale}");
                assert!((ratios.lorenz[a][a]-4.0).abs()<1.0e-12,"scale={scale}");
                assert_eq!(ratios.principal[a],scale);
            }
        }
    }
    #[test]
    fn rotated_rank_two_moments_have_a_common_transport_null_direction() {
        let u = [1.0 / 2.0_f64.sqrt(), -1.0 / 2.0_f64.sqrt(), 0.0];
        let v = [1.0 / 6.0_f64.sqrt(), 1.0 / 6.0_f64.sqrt(), -2.0 / 6.0_f64.sqrt()];
        let normal = [1.0 / 3.0_f64.sqrt(); 3];
        let sectors = [(u, 2.0, 0.7, 4.0_f64), (v, 5.0, -0.3, 9.0)];
        let mut moments = [[[0.0; 3]; 3]; 3];
        let mut spectral = Vec::new();
        let mut expected = [[[0.0; 3]; 3]; 3];
        for (direction, conductance, mean, variance) in sectors {
            let outer: [[f64; 3]; 3] =
                std::array::from_fn(|a| std::array::from_fn(|b| direction[a] * direction[b]));
            for position in [mean - variance.sqrt(), mean + variance.sqrt()] {
                let weight = outer.map(|row| row.map(|value| 0.5 * conductance * value));
                spectral.push((position, weight));
                for (order, moment) in moments.iter_mut().enumerate() {
                    for a in 0..3 {
                        for b in 0..3 {
                            moment[a][b] += weight[a][b] * position.powi(order as i32);
                        }
                    }
                }
            }
            for (m, prefactor) in [-mean, variance, conductance * variance].into_iter().enumerate() {
                for a in 0..3 {
                    for b in 0..3 {
                        expected[m][a][b] += prefactor * outer[a][b];
                    }
                }
            }
        }
        let calculated = moment_ratios(&moments, &[[0.0; 3]; 3], spectral).unwrap();
        assert_eq!(calculated.conducting, 2);
        let mut principal = calculated.principal;
        principal.sort_by(f64::total_cmp);
        assert!(principal[0].abs() < 1.0e-13);
        assert!((principal[1] - 2.0).abs() < 1.0e-13);
        assert!((principal[2] - 5.0).abs() < 1.0e-13);
        let mut max_error = 0.0_f64;
        for (actual, reference) in
            [calculated.seebeck, calculated.lorenz, calculated.thermal_core].into_iter().zip(expected)
        {
            for a in 0..3 {
                let null_component: f64 = (0..3).map(|b| actual[a][b] * normal[b]).sum();
                assert!(null_component.abs() < 1.0e-13);
                for b in 0..3 {
                    max_error = max_error.max((actual[a][b] - reference[a][b]).abs());
                }
            }
        }
        assert!(max_error < 1.0e-13, "rotated transport tensor error {max_error:e}");
        println!("rank-two transport with rotated null direction: tensor error {max_error:.3e}");
    }

    #[test]
    fn noise_dominated_denominators_do_not_define_finite_ratios() {
        for scale in [1.0e-20,1.0e-40,1.0e-80,1.0e-140,1.0e-280] {
            let mut moments = [[[0.0;3];3];3];
            let mut error = [[0.0;3];3];
            for a in 0..3 {
                moments[0][a][a]=scale;
                moments[1][a][a]=3.0*scale;
                moments[2][a][a]=10.0*scale;
                error[a][a]=2.0*scale;
            }
            let ratios=moment_ratios(&moments,&error,std::iter::empty()).unwrap();
            assert_eq!(ratios.conducting,0);
            assert!(ratios.seebeck.iter().flatten().all(|v|v.is_nan()));
            assert!(ratios.lorenz.iter().flatten().all(|v|v.is_nan()));
            assert!(ratios.thermal_core.iter().flatten().all(|v|v.is_nan()));
            assert_eq!(ratios.principal,[scale;3]);
        }
    }
    #[test]
    fn resolved_weak_directions_are_not_cut_by_a_fixed_relative_floor() {
        for weak in [5.0e-14,1.0e-13,2.0e-13,5.0e-13,9.0e-13] {
            let mut moments=[[[0.0;3];3];3];
            for (a,value) in [1.0,weak,weak].into_iter().enumerate() {
                moments[0][a][a]=value;
                moments[1][a][a]=0.25*value;
                moments[2][a][a]=4.0625*value;
            }
            let ratios=moment_ratios(&moments,&[[0.0;3];3], [-1.75,2.25].map(|x| (x,moments[0].map(|row| row.map(|v| 0.5*v))))).unwrap();
            assert_eq!(ratios.conducting,3,"weak={weak}");
            for a in 0..3 {
                assert!((ratios.seebeck[a][a]+0.25).abs()<1.0e-12);
                assert!((ratios.lorenz[a][a]-4.0).abs()<1.0e-12);
            }
        }
    }
    #[test]
    fn fermi_tails_remain_representable_beyond_the_old_cutoff() {
        for x in [700.0_f64,701.0,710.0,730.0,740.0] {
            let expected=(-x).exp();
            assert!(expected>0.0);
            assert_eq!(fermi_window(x),expected);
            assert_eq!(fermi_window(-x),expected);
            assert_eq!(fermi(x),expected);
        }
        assert_eq!(fermi_window(0.0),0.25);
        assert_eq!(fermi(0.0),0.5);
        assert_eq!(fermi_window(1000.0),0.0);
    }
    #[test]
    fn a_cancelling_ao_contraction_has_a_nonzero_forward_error_scale() {
        use faer::{Mat,c64};
        let n=2;
        let h=std::f64::consts::FRAC_1_SQRT_2;
        let c=Mat::from_fn(n,n,|i,j|c64::new(if i==1 && j==1 {-h} else {h},0.0));
        let a=Mat::from_fn(n,n,|i,j|c64::new(if i!=j {0.0} else if i==0 {1.0} else {-1.0+f64::EPSILON},0.0));
        let zero=Mat::zeros(n,n);
        let mo=super::super::dk_sternheimer::hermitian_mo_derivative(&c,&a).unwrap();
        let derivative=KDerivative {
            k_fractional:[0.0;3], k_cartesian:[0.0;3], energies:vec![0.0;2], coefficients:c,
            fock_first:std::array::from_fn(|_|a.clone()), overlap_first:std::array::from_fn(|_|zero.clone()),
            fock_first_mo:std::array::from_fn(|_|mo.clone()), overlap_first_mo:std::array::from_fn(|_|zero.clone()),
        };
        let velocities=band_velocity_matrices(&derivative).unwrap();
        let error=velocity_roundoff(&derivative).unwrap();
        for axis in 0..3 { for band in 0..2 {
            assert!(velocities[axis][(band,band)].re.abs()<=error[axis][(band,band)]);
            assert!(error[axis][(band,band)]>0.0);
        }}
    }
    #[test]
    fn five_wide_gaps_balance_tails_without_integer_count_cancellation() {
        for gap in [0.1,0.4,0.8,2.0,10.0] {
            let kt=1.0e-4;
            let levels=[(-0.5*gap,2.0),(0.5*gap,2.0)];
            let (mu, _) = carrier_balanced_mu(&levels, 2.0, 0.0, kt).unwrap();
            assert!(mu.abs()<1.0e-12,"gap={gap} mu={mu}");
            let weighted=[(-0.5*gap,2.0),(0.5*gap,6.0)];
            let expected=-0.5*kt*3.0_f64.ln();
            let (mu, _) = carrier_balanced_mu(&weighted, 2.0, 0.0, kt).unwrap();
            assert!((mu-expected).abs()<1.0e-12,"weighted gap={gap} mu={mu} expected={expected}");
        }
    }
    #[test]
    fn carrier_balance_resolves_both_band_capacity_edges() {
        let levels = [(0.3, 2.0)];
        let kt = 2.0e-3;
        let tiny = 2.0_f64.powi(-60);
        for (neutral, doping) in [(0.0, tiny), (2.0, -tiny)] {
            let (mu, residual) = carrier_balanced_mu(&levels, neutral, doping, kt).unwrap();
            let expected = 0.3 + doping.signum() * kt * (tiny / (2.0 - tiny)).ln();
            assert!((mu - expected).abs() <= f64::EPSILON);
            assert!(residual < 1.0e-12 * tiny);
        }
        for (neutral, doping) in [(0.0, 0.0), (2.0, 0.0), (2.0, tiny), (0.0, -tiny)] {
            assert!(matches!(
                carrier_balanced_mu(&levels, neutral, doping, kt),
                Err(GxtbError::InvalidInput(message)) if message.contains("outside the band capacity")
            ));
        }
    }

    #[test]
    fn a_fractional_single_level_preserves_the_requested_filling() {
        for target in [0.1,0.4,1.0,1.6,1.9] {
            let kt=0.02;
            let (mu, _) = carrier_balanced_mu(&[(0.3, 2.0)], target, 0.0, kt).unwrap();
            let expected=0.3+kt*(target/(2.0-target)).ln();
            assert!((mu-expected).abs()<1.0e-14);
        }
    }
}
