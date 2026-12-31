// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Equation of state: `E(V)` over an isotropic volume scan, fitted to the
//! third-order Birch–Murnaghan and Vinet forms (design §18.2, route the equation of state).
//!
//! Only ENERGIES are needed, which is why this is the cheapest route in §18
//! and why it is worth having: `--elastic` reports
//! `B = (C₁₁ + 2C₁₂)/3` with nothing to compare it against, and `B₀` here is a
//! genuinely independent second route onto the same number — one is a second
//! strain derivative of the stress, the other a second volume derivative of
//! the energy.
//!
//! ## Why the Birch–Murnaghan fit is not iterative
//!
//! The third-order Birch–Murnaghan energy is EXACTLY a cubic polynomial in
//! `η = V^{−2/3}`:
//!
//! ```text
//!   E(V) = a + b η + c η² + d η³
//! ```
//!
//! so the fit is ordinary linear least squares — deterministic, with no
//! starting guess and no convergence to report. `V₀`, `B₀` and `B₀′` then come
//! out of `(a, b, c, d)` in closed form through the chain rule at the
//! stationary point. The Vinet form has no such linearisation and is fitted by
//! Gauss–Newton from the Birch–Murnaghan parameters; it reports its own
//! convergence, and a Vinet fit that did not converge is not silently reported
//! as one that did.
//!
//! ## Two forms, because the spread IS the uncertainty
//!
//! Birch–Murnaghan is polynomial and Vinet is exponential in the strain, so
//! they extrapolate differently outside the sampled window. When they disagree
//! about `B₀` by more than the scan can resolve, that disagreement is the
//! honest error bar, and [`EquationOfState::bulk_modulus_spread`] is what a
//! caller should quote — not either fit's own residual, which only measures
//! how well the form describes the points it was given.
//!
//! ## Units
//!
//! Volumes in bohr³, energies in Eh, `B₀` in Eh/bohr³
//! ([`super::EH_PER_BOHR3_TO_GPA`] converts), `B₀′` dimensionless.

use crate::error::{GxtbError, Result};

/// Which closed form a set of parameters came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EosForm {
    /// Third-order Birch–Murnaghan (linear in `η = V^{−2/3}`).
    BirchMurnaghan3,
    /// Vinet / universal (exponential in the linear strain).
    Vinet,
}

/// One fitted equation of state.
#[derive(Debug, Clone)]
pub struct EosFit {
    /// Which form was fitted.
    pub form: EosForm,
    /// Equilibrium volume, bohr³.
    pub v0: f64,
    /// Equilibrium energy, Eh.
    pub e0: f64,
    /// Bulk modulus at `V₀`, Eh/bohr³.
    pub b0: f64,
    /// Pressure derivative of the bulk modulus at `V₀`, dimensionless.
    pub b0_prime: f64,
    /// RMS of `E_fit − E_data` over the scan, Eh. Reported so a bad fit
    /// cannot pass as a good one.
    pub residual_rms: f64,
    /// `true` for the (non-iterative) Birch–Murnaghan fit; for Vinet, whether
    /// Gauss–Newton converged.
    pub converged: bool,
}

impl EosFit {
    /// `B₀` in GPa.
    pub fn b0_gpa(&self) -> f64 {
        self.b0 * super::EH_PER_BOHR3_TO_GPA
    }
}

/// The scan and both fits.
#[derive(Debug, Clone)]
pub struct EquationOfState {
    /// Sampled volumes, bohr³, ascending.
    pub volumes: Vec<f64>,
    /// Total energy at each, Eh.
    pub energies: Vec<f64>,
    /// Isotropic scale factor applied to the lattice vectors at each point
    /// (`V = s³ V_ref`).
    pub scales: Vec<f64>,
    /// The Birch–Murnaghan fit.
    pub birch_murnaghan: EosFit,
    /// The Vinet fit.
    pub vinet: EosFit,
    /// Every line a surface prints, in order.
    pub messages: Vec<String>,
    /// The subset that crossed a threshold.
    pub warnings: Vec<String>,
}

impl EquationOfState {
    /// `|B₀(BM) − B₀(Vinet)|`, Eh/bohr³ — the honest error bar (see the
    /// module docs).
    pub fn bulk_modulus_spread(&self) -> f64 {
        (self.birch_murnaghan.b0 - self.vinet.b0).abs()
    }
}

/// Choices rather than data.
#[derive(Debug, Clone)]
pub struct EosOptions {
    /// Isotropic LINEAR scale factors applied to the lattice vectors. The
    /// default spans ±3 % in length (≈ ±9 % in volume), which is wide enough
    /// for the curvature to be well determined and narrow enough to stay
    /// inside the harmonic-ish region the forms describe.
    pub scales: Vec<f64>,
    /// Relax the internal coordinates at every volume. `false` (the default)
    /// scales the fractional coordinates rigidly, which is the right choice
    /// when every atom sits on a symmetry site and a large saving otherwise.
    pub relax_ions: bool,
}

impl Default for EosOptions {
    fn default() -> Self {
        Self {
            scales: vec![0.97, 0.98, 0.99, 1.0, 1.01, 1.02, 1.03],
            relax_ions: false,
        }
    }
}

/// Fit `(V, E)` to the third-order Birch–Murnaghan form.
///
/// Exact linear least squares in `η = V^{−2/3}`; see the module docs. Needs at
/// least five points (four parameters plus one degree of freedom, so the
/// residual means something).
pub fn fit_birch_murnaghan(volumes: &[f64], energies: &[f64]) -> Result<EosFit> {
    if volumes.len() != energies.len() {
        return Err(GxtbError::InvalidInput(format!(
            "{} volumes and {} energies",
            volumes.len(),
            energies.len()
        )));
    }
    if volumes.len() < 5 {
        return Err(GxtbError::InvalidInput(format!(
            "a third-order Birch-Murnaghan fit has four parameters and needs at least five \
             points to leave a residual worth reporting; got {}",
            volumes.len()
        )));
    }
    for volume in volumes {
        if !(*volume > 0.0) || !volume.is_finite() {
            return Err(GxtbError::InvalidInput(
                "every sampled volume must be positive and finite".to_string(),
            ));
        }
    }
    for energy in energies {
        if !energy.is_finite() {
            return Err(GxtbError::InvalidInput(
                "every sampled energy must be finite".to_string(),
            ));
        }
    }

    let polynomial = StrainPolynomial::fit(volumes, energies)?;
    let eta_mid = polynomial.eta_mid;
    let eta_half = polynomial.eta_half;
    let [_, b, c, d] = polynomial.coefficients;

    // dE/dV = 0 <=> dE/dt = 0 (both dt/deta and deta/dV are non-zero
    // constants of fixed sign), i.e. b + 2c·t + 3d·t² = 0.
    let t0 = stationary_eta(b, c, d, eta_mid, eta_half)?;
    let eta0 = eta_half.mul_add(t0, eta_mid);
    let v0 = eta0.powf(-1.5);
    let e0 = polynomial.value_at_coordinate(t0);

    // At the stationary point, B = (4/9) (eta0/eta_half)^2 E_tt/V0.
    // In B' the absolute volume powers cancel analytically. Keeping
    // them separate squares or cubes values that depend on the chosen
    // volume units even when the final modulus and B' are finite.
    let curvature = 2.0 * c + 6.0 * d * t0;
    let ratio = eta0 / eta_half;
    let b0 = (polynomial.value_scale / v0) * ((4.0 / 9.0) * ratio * ratio * curvature);
    let b0_prime = (ratio * (2.0 / 3.0)).mul_add(6.0 * d / curvature, 4.0);
    if !(b0 > 0.0 && b0.is_finite() && v0.is_finite() && v0 > 0.0
        && e0.is_finite() && polynomial.rms.is_finite() && b0_prime.is_finite())
    {
        return Err(GxtbError::InvalidInput(format!(
            "the Birch-Murnaghan fit has no finite positive-volume minimum \
             with positive bulk modulus (V0 {v0:.6e} bohr^3, B0 {b0:.6e} Eh/bohr^3)"
        )));
    }

    Ok(EosFit {
        form: EosForm::BirchMurnaghan3,
        v0,
        e0,
        b0,
        b0_prime,
        residual_rms: polynomial.rms,
        converged: true,
    })
}

/// Cubic fit in the Eulerian strain coordinate used by Birch-Murnaghan.
pub(crate) struct StrainPolynomial {
    eta_mid: f64,
    eta_half: f64,
    coefficients: [f64; 4],
    value_origin: f64,
    value_scale: f64,
    pub(crate) rms: f64,
}

impl StrainPolynomial {
    pub(crate) fn fit(volumes: &[f64], values: &[f64]) -> Result<Self> {
        let eta: Vec<f64> = volumes.iter().map(|v| v.powf(-2.0 / 3.0)).collect();
        // CENTRE AND SCALE before fitting. A typical cell has `V ~ 300 bohr³`, so
        // `η ~ 0.02` and the cubic Vandermonde spans `η⁰ .. η⁶` = ten orders of
        // magnitude; the normal equations are then singular to double precision
        // and the solver correctly refuses them (measured: this exact fixture).
        // Fitting in `t = (η − η_mid)/η_half` conditions the basis, and every
        // derivative below carries the matching power of `η_half`.
        let eta_min = eta.iter().copied().fold(f64::INFINITY, f64::min);
        let eta_max = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let eta_mid = 0.5 * (eta_min + eta_max);
        let eta_half = 0.5 * (eta_max - eta_min);
        if !(eta_half > 0.0) {
            return Err(GxtbError::InvalidInput(
                "every sampled volume is the same: there is no E(V) curve to fit".to_string(),
            ));
        }
        let value_min = values.iter().copied().fold(f64::INFINITY, f64::min);
        let value_max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let value_origin = 0.5 * value_min + 0.5 * value_max;
        let half_span = (value_max - value_origin).max(value_origin - value_min);
        let value_scale = if half_span > 0.0 { half_span } else { 1.0 };

        let mut normal = vec![vec![0.0f64; 4]; 4];
        let mut rhs = vec![0.0f64; 4];
        for (index, x) in eta.iter().enumerate() {
            let t = (x - eta_mid) / eta_half;
            let basis = [1.0, t, t * t, t * t * t];
            for i in 0..4 {
                for j in 0..4 {
                    normal[i][j] += basis[i] * basis[j];
                }
                rhs[i] += basis[i] * ((values[index] - value_origin) / value_scale);
            }
        }
        let coefficients =
            crate::accel::solve_dense_linear_system(normal, rhs).ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the Birch-Murnaghan normal equations are singular: the sampled volumes are \
                 degenerate or too few distinct values"
                        .to_string(),
                )
            })?;
        let coefficients = [
            coefficients[0],
            coefficients[1],
            coefficients[2],
            coefficients[3],
        ];
        let residual = eta
            .iter()
            .zip(values)
            .map(|(x, value)| {
                let t = (x - eta_mid) / eta_half;
                let [a, b, c, d] = coefficients;
                let normalized = (value - value_origin) / value_scale;
                (a + t * (b + t * (c + t * d)) - normalized).powi(2)
            })
            .sum::<f64>();
        Ok(Self {
            eta_mid,
            eta_half,
            coefficients,
            value_origin,
            value_scale,
            rms: (residual / volumes.len() as f64).sqrt() * value_scale,
        })
    }

    pub(crate) fn value(&self, volume: f64) -> f64 {
        let eta = volume.powf(-2.0 / 3.0);
        self.value_at_coordinate((eta - self.eta_mid) / self.eta_half)
    }

    fn value_at_coordinate(&self, t: f64) -> f64 {
        let [a, b, c, d] = self.coefficients;
        (a + t * (b + t * (c + t * d))).mul_add(self.value_scale, self.value_origin)
    }

    pub(crate) fn volume_derivative(&self, volume: f64) -> f64 {
        let eta = volume.powf(-2.0 / 3.0);
        let t = (eta - self.eta_mid) / self.eta_half;
        let [_, b, c, d] = self.coefficients;
        (b + 2.0 * c * t + 3.0 * d * t * t) * (-2.0 / 3.0)
            * (eta / self.eta_half) * (self.value_scale / volume)
    }
}

/// The Vinet energy at one volume, for the given parameters.
///
/// ```text
///   x = (V/V₀)^{1/3},  u = 1 − x,  η = (3/2)(B₀′ − 1)
///   E = E₀ + (4B₀V₀/(B₀′−1)²) · [ 1 − (1 − ηu) e^{ηu} ]
/// ```
///
/// The sign inside the bracket is `1 − ηu` and it is the whole content of the
/// form: with `1 + ηu` the derivative at `u = 0` is `2ηA ≠ 0`, so `V₀` is not
/// the minimum and the fit chases a stationary point that is not there. It
/// falls out of integrating the Vinet pressure
/// `P = 3B₀ x⁻²(1−x)e^{ηu}` back — `∫ u e^{ηu} du = (u/η − 1/η²)e^{ηu}` — and
/// the module's own recovery test is what catches getting it wrong.
pub fn vinet_energy(volume: f64, v0: f64, e0: f64, b0: f64, b0_prime: f64) -> f64 {
    vinet_value_and_gradient(volume, [v0, e0, b0, b0_prime]).0
}

/// Energy and derivatives with respect to V0, E0, B0 and B0'.
fn vinet_value_and_gradient(volume: f64, parameters: [f64; 4]) -> (f64, [f64; 4]) {
    let [v0, e0, b0, bp] = parameters;
    let x = (volume / v0).cbrt();
    let u = ((v0 - volume) / v0) / (1.0 + x + x * x);
    let t = 1.5 * (bp - 1.0) * u;
    // h(t) = integral_0^1 s exp(t s) ds. Its derivative is the second
    // moment of the same exponential. Both are regular at t=0.
    let (h, dh) = if t.abs() <= 0.5 {
        let mut h = 0.5;
        let mut dh = 1.0 / 3.0;
        let mut power = 1.0;
        for k in 1..=18 {
            power *= t / f64::from(k);
            h += power / f64::from(k + 2);
            dh += power / f64::from(k + 3);
        }
        (h, dh)
    } else {
        let exp = t.exp();
        let h = (1.0 + (t - 1.0) * exp) / (t * t);
        (h, (exp - 2.0 * h) / t)
    };
    let per_bulk = 9.0 * v0 * u * u * h;
    let energy = e0 + b0 * per_bulk;
    let gradient = [
        9.0 * b0 * u * (u * h + x * t.exp() / 3.0),
        1.0,
        per_bulk,
        13.5 * b0 * v0 * u * u * u * dh,
    ];
    (energy, gradient)
}

/// Difference of the Vinet sums of squared residuals along a short step.
///
/// Integrating the directional derivative avoids subtracting nearly equal
/// residual norms. Two Gauss points on the unit interval are sufficient at
/// steps on the scale of the square root of machine epsilon.
fn vinet_objective_change(
    volumes: &[f64],
    energies: &[f64],
    start: [f64; 4],
    end: [f64; 4],
) -> f64 {
    let change: [f64; 4] = std::array::from_fn(|slot| end[slot] - start[slot]);
    let offset = 1.0 / (2.0 * 3.0_f64.sqrt());
    let mut integral = 0.0;
    for position in [0.5 - offset, 0.5 + offset] {
        let parameters = std::array::from_fn(|slot| change[slot].mul_add(position, start[slot]));
        for (&volume, &energy) in volumes.iter().zip(energies) {
            let (model, gradient) = vinet_value_and_gradient(volume, parameters);
            let directional: f64 = gradient.iter().zip(change).map(|(g, d)| g * d).sum();
            // The quadrature weight of 1/2 cancels the derivative's factor of two.
            integral += (model - energy) * directional;
        }
    }
    integral
}

/// Fit `(V, E)` to the Vinet form by Gauss–Newton from a Birch–Murnaghan
/// starting point.
///
/// The analytic Jacobian uses the same regular pressure integral as the energy.
pub fn fit_vinet(volumes: &[f64], energies: &[f64], start: &EosFit) -> Result<EosFit> {
    // The same validation [`fit_birch_murnaghan`] performs. Without it this
    // `pub fn` reads `energies[row]` indexed by `volumes`' row (the normal-
    // equation loop below), so a short `energies` is an index PANIC rather than
    // a typed refusal, and an empty scan divides the residual by zero and
    // reports a NaN `residual_rms` as a fit.
    if volumes.len() != energies.len() {
        return Err(GxtbError::InvalidInput(format!(
            "{} volumes and {} energies",
            volumes.len(),
            energies.len()
        )));
    }
    if volumes.len() < 5 {
        return Err(GxtbError::InvalidInput(format!(
            "the Vinet form has four parameters and needs at least five points to leave a \
             residual worth reporting; got {}",
            volumes.len()
        )));
    }
    for volume in volumes {
        if !(*volume > 0.0) || !volume.is_finite() {
            return Err(GxtbError::InvalidInput(
                "every sampled volume must be positive and finite".to_string(),
            ));
        }
    }
    for energy in energies {
        if !energy.is_finite() {
            return Err(GxtbError::InvalidInput(
                "every sampled energy must be finite".to_string(),
            ));
        }
    }
    if !(start.v0 > 0.0 && start.v0.is_finite())
        || !start.e0.is_finite()
        || !(start.b0 > 0.0 && start.b0.is_finite())
        || !start.b0_prime.is_finite()
    {
        return Err(GxtbError::InvalidInput(format!(
            "the Vinet starting point must have a positive finite V0 and B0 and finite E0 and \
             B0'; got V0 = {}, E0 = {}, B0 = {}, B0' = {}",
            start.v0, start.e0, start.b0, start.b0_prime
        )));
    }
    // The energy zero is arbitrary. Work on the variation, not an absolute
    // electronic energy of thousands of Hartree: differencing that number
    // erased the small parameter Jacobian and could stall a valid fit.
    let offset = energies[0];
    let energies: Vec<f64> = energies.iter().map(|e| e - offset).collect();
    let mut parameters = [start.v0, start.e0 - offset, start.b0, start.b0_prime];
    let residual_of = |p: &[f64; 4]| -> f64 {
        volumes
            .iter()
            .zip(energies.iter())
            .map(|(v, e)| (vinet_energy(*v, p[0], p[1], p[2], p[3]) - e).powi(2))
            .sum::<f64>()
    };
    let mut converged = false;
    let mut previous = residual_of(&parameters);
    // The four parameters span five orders of magnitude (`V₀ ~ 300 bohr³`
    // against `B₀ ~ 2.5e-3 Eh/bohr³`), so a Jacobian in the RAW parameters
    // gives a normal matrix that is singular to double precision and the
    // solver refuses it — measured, on this module's own synthetic fixture,
    // the same way the Birch-Murnaghan Vandermonde failed. Solve for the
    // step in RELATIVE units instead and map back.
    let scale: [f64; 4] = [
        parameters[0].abs().max(1.0e-8),
        energies.iter().fold(1.0e-8_f64, |a, e| a.max(e.abs())),
        parameters[2].abs().max(1.0e-8),
        parameters[3].abs().max(1.0e-8),
    ];
    for iteration in 0..200 {
        // Analytic Jacobian in scaled parameters, independent of energy zero.
        let mut normal = vec![vec![0.0f64; 4]; 4];
        let mut rhs = vec![0.0f64; 4];
        for (row, volume) in volumes.iter().enumerate() {
            let (model, gradient) = vinet_value_and_gradient(*volume, parameters);
            let jacobian: [f64; 4] = std::array::from_fn(|slot| gradient[slot] * scale[slot]);
            let delta = energies[row] - model;
            for i in 0..4 {
                for j in 0..4 {
                    normal[i][j] += jacobian[i] * jacobian[j];
                }
                rhs[i] += jacobian[i] * delta;
            }
        }
        // Marquardt damping keeps a rank-deficient step from exploding.
        for (i, row) in normal.iter_mut().enumerate() {
            row[i] *= 1.0 + 1.0e-8;
        }
        let Some(step) = crate::accel::solve_dense_linear_system(normal, rhs) else {
            break;
        };
        // A least-squares optimum may have a nonzero model residual. Test
        // stationarity in parameter space instead of demanding a perfect fit.
        if step.iter().any(|s| !s.is_finite()) {
            break;
        }
        let step_size = step.iter().fold(0.0_f64, |a, s| a.max(s.abs()));
        if step_size < 1e-9 {
            converged = true;
            break;
        }
        // BACKTRACKING. A full Gauss-Newton step from the Birch-Murnaghan
        // start overshoots on this problem — measured: the residual rose on
        // the first iteration and the loop gave up having never improved
        // anything. Halving until the residual decreases costs a few model
        // evaluations and makes the fit converge from a start that is only
        // roughly right, which is the situation it will always be in.
        let mut damping = 1.0f64;
        let mut accepted: Option<([f64; 4], f64)> = None;
        for _ in 0..40 {
            let mut candidate = parameters;
            for slot in 0..4 {
                // `step` is in relative units; map it back.
                candidate[slot] += damping * scale[slot] * step[slot];
            }
            if candidate.iter().all(|value| value.is_finite())
                && candidate[0] > 0.0
                && candidate[2] > 0.0
            {
                let current = residual_of(&candidate);
                let decreases = if damping * step_size < f64::EPSILON.sqrt() {
                    vinet_objective_change(volumes, &energies, parameters, candidate) < 0.0
                } else {
                    current < previous
                };
                if current.is_finite() && decreases {
                    accepted = Some((candidate, current));
                    break;
                }
            }
            damping *= 0.5;
        }
        let Some((candidate, current)) = accepted else {
            // If roundoff prevents further descent on an almost exact fit,
            // accept only a residual small relative to the energy variation.
            let energy_scale = energies
                .iter()
                .fold(0.0f64, |worst, e| worst.max(e.abs()))
                .max(1.0e-12);
            let rms = (previous / volumes.len().max(1) as f64).sqrt();
            if iteration >= 2 && rms <= 1.0e-9 * energy_scale {
                converged = true;
            }
            break;
        };
        parameters = candidate;
        // `step` is already relative, so the damped step IS the movement.
        let movement = step
            .iter()
            .fold(0.0f64, |worst, s| worst.max((damping * s).abs()));
        previous = current;
        // Require an undamped stationary step: backtracking alone can make
        // movement tiny even when the normal-equation direction is large.
        if damping == 1.0 && movement < 1.0e-10 {
            converged = true;
            break;
        }
    }
    Ok(EosFit {
        form: EosForm::Vinet,
        v0: parameters[0],
        e0: parameters[1] + offset,
        b0: parameters[2],
        b0_prime: parameters[3],
        residual_rms: (previous / volumes.len() as f64).sqrt(),
        converged,
    })
}

/// Scan the volume isotropically, fit both forms, and narrate.
///
/// One entry point for all three surfaces (design §11c). Every point is an
/// ordinary total-energy evaluation of the scaled cell, so this route adds no
/// new physics — which is exactly why it is a trustworthy second opinion on
/// the elastic bulk modulus.
pub fn equation_of_state(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &crate::Molecule,
    scf_options: &crate::integrals::GeneratedScfOptions,
    options: &EosOptions,
) -> Result<EquationOfState> {
    // design §12 PERF instrumentation: one scope per CALL, so each
    // periodic property has a total to attribute its children against.
    let _profile = crate::profiler::profile_scope("eos.scan");
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "an equation of state needs periodic input (a cell): E(V) is the energy as a \
             function of the CELL volume, and a molecule has none"
                .to_string(),
        )
    })?;
    if !cell.periodicity().is_bulk() {
        return Err(GxtbError::InvalidInput(
            "the equation of state requires a three-dimensional periodic bulk cell".into(),
        ));
    }
    if options.relax_ions {
        return Err(GxtbError::NotImplemented {
            feature: "relaxing the internal coordinates at every volume of an E(V) scan"
                .to_string(),
            stage: "the equation of state (design §18.2)".to_string(),
        });
    }
    let mut scales: Vec<f64> = options.scales.clone();
    scales.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if scales.len() < 5 {
        return Err(GxtbError::InvalidInput(format!(
            "an E(V) scan needs at least five volumes for a four-parameter fit to leave a \
             residual; got {}",
            scales.len()
        )));
    }
    for scale in &scales {
        if !(*scale > 0.0) || !scale.is_finite() {
            return Err(GxtbError::InvalidInput(
                "every linear scale factor must be positive and finite".to_string(),
            ));
        }
    }

    let reference = *cell.vectors();
    let mut log = crate::features::ReportLog::new();
    log.say(String::new());
    log.say(format!(
        "Equation of state: {} isotropic volumes, linear scales {:.4} to {:.4}",
        scales.len(),
        scales[0],
        scales[scales.len() - 1]
    ));
    let mut volumes = Vec::with_capacity(scales.len());
    let mut energies = Vec::with_capacity(scales.len());
    for scale in &scales {
        let mut vectors = reference;
        for row in vectors.iter_mut() {
            for value in row.iter_mut() {
                *value *= scale;
            }
        }
        let lattice = crate::periodic::Lattice::with_periodicity(vectors, cell.periodicity())?;
        // Fractional coordinates are held fixed, so the atoms follow the cell
        // affinely — the same convention the clamped-ion elastic tensor uses.
        let mut atoms = molecule.atoms().to_vec();
        for atom in atoms.iter_mut() {
            for value in atom.position.iter_mut() {
                *value *= scale;
            }
        }
        let scaled = crate::Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )?
        .with_cell(lattice);
        let (point, state) =
            calculator.calculate_with_generated_state(&scaled, scf_options.clone())?;
        crate::calculator::require_converged_probe(
            &state,
            &format!("equation-of-state energy at scale {scale:.8}"),
        )?;
        volumes.push(scaled.cell().expect("just set").volume());
        energies.push(point.energy.free_energy());
        log.say(format!(
            "  scale {scale:.4}  V = {:12.4} bohr^3  E = {:.9} Eh",
            volumes[volumes.len() - 1],
            energies[energies.len() - 1]
        ));
    }

    let birch_murnaghan = fit_birch_murnaghan(&volumes, &energies)?;
    let vinet = fit_vinet(&volumes, &energies, &birch_murnaghan)?;
    for fit in [&birch_murnaghan, &vinet] {
        log.say(format!(
            "  {:?}: V0 = {:.4} bohr^3, B0 = {:.4} GPa, B0' = {:.4}, RMS residual {:.3e} Eh",
            fit.form,
            fit.v0,
            fit.b0_gpa(),
            fit.b0_prime,
            fit.residual_rms
        ));
    }
    if !vinet.converged {
        log.warn(
            "WARNING [eos] the Vinet Gauss-Newton did not converge; its parameters are the \
             last iterate, not a fit, and the two-form spread below is meaningless"
                .to_string(),
        );
    }
    let spread = (birch_murnaghan.b0 - vinet.b0).abs();
    log.say(format!(
        "  B0 spread between the two forms: {:.4} GPa ({:.2} % of B0) - this, not either \
         fit's own residual, measures sensitivity to the fit form (valid only if both fits converge)",
        spread * super::EH_PER_BOHR3_TO_GPA,
        100.0 * spread / birch_murnaghan.b0.abs().max(f64::MIN_POSITIVE)
    ));
    // A V0 outside the sampled window means the fit EXTRAPOLATED to its
    // minimum, and neither form is trustworthy there.
    let (lowest, highest) = (volumes[0], volumes[volumes.len() - 1]);
    if birch_murnaghan.v0 < lowest || birch_murnaghan.v0 > highest {
        log.warn(format!(
            "WARNING [eos] the fitted V0 = {:.4} bohr^3 lies OUTSIDE the sampled window \
             [{lowest:.4}, {highest:.4}]: the minimum was extrapolated, so B0 and B0' \
             describe a region the scan never visited. Re-centre the scan on the relaxed \
             cell",
            birch_murnaghan.v0
        ));
    }

    let (messages, warnings) = log.into_parts();
    Ok(EquationOfState {
        volumes,
        energies,
        scales,
        birch_murnaghan,
        vinet,
        messages,
        warnings,
    })
}

/// The root of `b + 2c·t + 3d·t² = 0` that is a MINIMUM in `V`, in the
/// centred/scaled variable `t = (η − η_mid)/η_half`.
///
/// Returns `t`, not `η`: the caller maps back. The physical requirement is
/// `η = η_mid + η_half·t > 0`, which is why both are arguments.
fn stationary_eta(b: f64, c: f64, d: f64, eta_mid: f64, eta_half: f64) -> Result<f64> {
    let scale = b.abs().max(c.abs()).max(d.abs());
    if scale == 0.0 || !scale.is_finite() {
        return Err(GxtbError::InvalidInput(
            "the E(V) fit has no finite curvature".into(),
        ));
    }
    let (b, c, d) = (b / scale, c / scale, d / scale);
    // Only the root with positive second derivative can be the minimum.
    // Rationalize its numerator when c is positive, including d=0.
    let discriminant = (-3.0 * d).mul_add(b, c * c);
    if discriminant <= 0.0 {
        return Err(GxtbError::InvalidInput(
            "the E(V) fit has no strict minimum".into(),
        ));
    }
    let root = discriminant.sqrt();
    let t = if c >= 0.0 {
        -b / (c + root)
    } else {
        (root - c) / (3.0 * d)
    };
    if !t.is_finite() || !(eta_mid + eta_half * t > 0.0) {
        return Err(GxtbError::InvalidInput(
            "the E(V) fit has no minimum at a positive volume".into(),
        ));
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    const V0: f64 = 300.0;
    const E0: f64 = -12.5;
    const B0: f64 = 2.5e-3;
    const B0_PRIME: f64 = 4.2;

    /// The third-order Birch–Murnaghan energy, written from the standard
    /// closed form rather than from this module's polynomial — so recovering
    /// the parameters below is a real inversion, not a round trip through the
    /// same expression.
    fn birch_energy(volume: f64) -> f64 {
        let ratio = (V0 / volume).powf(2.0 / 3.0) - 1.0;
        E0 + 9.0 * V0 * B0 / 16.0
            * (ratio.powi(3) * B0_PRIME
                + ratio.powi(2) * (6.0 - 4.0 * (V0 / volume).powf(2.0 / 3.0)))
    }

    fn scan() -> (Vec<f64>, Vec<f64>) {
        let volumes: Vec<f64> = (0..9).map(|i| V0 * (0.90 + 0.025 * i as f64)).collect();
        let energies = volumes.iter().map(|v| birch_energy(*v)).collect();
        (volumes, energies)
    }

    /// The decisive gate: synthetic Birch–Murnaghan data must return the
    /// parameters it was generated from. The fit is linear least squares on a
    /// cubic in `η`, so "exact" here means exact, and any error in the closed
    /// forms for `V₀`, `B₀` or `B₀′` shows up immediately.
    #[test]
    fn birch_murnaghan_parameters_are_covariant_under_volume_and_energy_units() {
        let (v0, e0, b0, bp) = (296.0, -1.25, 0.003, 4.2);
        let volumes = [0.92, 0.94, 0.96, 0.98, 1.0, 1.02, 1.04, 1.06, 1.08];
        // Excursions generated at 70 decimal digits with the original
        // Birch-Murnaghan finite-strain expression for each volume ratio.
        let excursions: [f64; 9] = [
            0.0032828589562097425,
            0.0017791825318417343,
            0.0007624544269842107,
            0.0001839274071171512,
            0.0,
            0.00017160562001186408,
            0.0006636832212242151,
            0.0014447173720863163,
            0.0024863376229614645,
        ];
        let mut max_residual_relative = 0.0_f64;
        let mut worst = [0.0_f64; 3];
        for (volume_exp, energy_exp, energy_offset) in [
            (0, 0, 0.0), (-20, -10, 0.0), (20, 10, 1048576.0),
            (-400, -200, 0.0), (400, 200, 0.0),
        ] {
            let s = 2.0_f64.powi(volume_exp);
            let a = 2.0_f64.powi(energy_exp);
            let origin = a*e0 + energy_offset;
            let volume_data = volumes.map(|v| v*v0*s);
            let energy_data = excursions.map(|e| e.mul_add(a, origin));
            let fit = fit_birch_murnaghan(&volume_data, &energy_data).unwrap();
            assert!(fit.converged && fit.v0 > volume_data[0] && fit.v0 < volume_data[8]);
            let errors = [(fit.v0/(s*v0) - 1.0).abs(),
                          ((fit.b0/b0)*(s/a) - 1.0).abs(),
                          (fit.b0_prime-bp).abs()];
            for (result, error) in worst.iter_mut().zip(errors) { *result = result.max(error); }
            let budget = 100.0 * f64::EPSILON * origin.abs() + 1.0e-10 * a * excursions[0];
            assert!((fit.e0-origin).abs() < budget);
            assert!(fit.residual_rms < budget);
            max_residual_relative = max_residual_relative.max(fit.residual_rms/(a*excursions[0]));
            for (vol, energy) in volume_data.into_iter().zip(energy_data) {
                let z = (fit.v0/vol).powf(2.0/3.0);
                let delta = z - 1.0;
                let prediction = fit.e0 + (9.0/16.0)*(fit.b0*fit.v0)*delta*delta
                    * (delta*fit.b0_prime + 6.0 - 4.0*z);
                assert!((prediction-energy).abs() < budget);
            }
            println!("volume 2^{volume_exp}, energy 2^{energy_exp}, V/B/B' errors {errors:?}");
        }
        assert!(worst[0] < 2.0e-6 && worst[1] < 2.0e-6 && worst[2] < 5.0e-4);
        println!("largest RMS relative to the sampled energy span {max_residual_relative:.3e}");
    }

    #[test]
    fn nearly_quadratic_strain_polynomials_recover_their_stationary_volume() {
        let v0 = 100.0;
        let volumes: [f64; 5] = [90., 95., 100., 105., 110.];
        for cubic in [0.0, -1e-8, 1e-8, -0.7, 0.7] {
            let energies: Vec<_> = volumes
                .iter()
                .map(|v| {
                    let u = (v0 / v).powf(2.0 / 3.0) - 1.0;
                    u * u * (1.0 + cubic * u)
                })
                .collect();
            let fit = fit_birch_murnaghan(&volumes, &energies).unwrap();
            let u = (v0 / fit.v0).powf(2.0 / 3.0) - 1.0;
            let slope = -(2.0 / 3.0) * (u + 1.0) / fit.v0 * (2.0 * u + 3.0 * cubic * u * u);
            assert!(slope.abs() < 2e-16 && (v0 - fit.v0).abs() < 1e-12);
            assert!((fit.b0 - 8.0 / (9.0 * v0)).abs() < 2e-14);
            assert!((fit.b0_prime - (4.0 + 2.0 * cubic)).abs() < 3e-9);
        }
    }

    // Simpson integration of -P dV uses the Vinet pressure directly.
    fn integrated_vinet(volume: f64, v0: f64, b0: f64, bp: f64) -> f64 {
        let pressure = |v: f64| {
            let x = (v / v0).cbrt();
            3.0 * b0 * (1.0 - x) * (-1.5 * (bp - 1.0) * (x - 1.0)).exp() / (x * x)
        };
        let panels = 4096;
        let step = (volume - v0) / f64::from(panels);
        let mut sum = pressure(volume) + pressure(v0);
        for i in 1..panels {
            sum += if i % 2 == 0 { 2.0 } else { 4.0 } * pressure(v0 + f64::from(i) * step);
        }
        -step * sum / 3.0
    }

    #[test]
    fn vinet_energy_pressure_and_all_parameter_derivatives_are_regular() {
        for bp in [0.6, 1.0 - 1e-8, 1.0, 1.0 + 1e-8, 4.2] {
            for volume in [65., 72.9, 100., 120.] {
                let p = [100., 0.0, 0.01, bp];
                let (value, gradient) = vinet_value_and_gradient(volume, p);
                let integral = integrated_vinet(volume, p[0], p[2], p[3]);
                assert!(
                    (value - integral).abs() < 2e-13,
                    "V {volume}, B' {bp}, integral {integral}, energy {value}"
                );
                let pressure = -(vinet_energy(volume + 1e-3, p[0], 0., p[2], bp)
                    - vinet_energy(volume - 1e-3, p[0], 0., p[2], bp))
                    / 2e-3;
                let x = (volume / p[0]).cbrt();
                let expected =
                    3.0 * p[2] * (1.0 - x) * (1.5 * (bp - 1.0) * (1.0 - x)).exp() / (x * x);
                assert!((pressure - expected).abs() < 5e-11);
                for (i, h) in [1e-3, 1e-4, 1e-5, 1e-4].into_iter().enumerate() {
                    let energy = |sign: f64| {
                        let mut q = p;
                        q[i] += sign * h;
                        q[1] + integrated_vinet(volume, q[0], q[2], q[3])
                    };
                    let numerical = (energy(1.0) - energy(-1.0)) / (2.0 * h);
                    assert!(
                        (gradient[i] - numerical).abs() < 1e-9,
                        "parameter {i}, bp {bp}, V {volume}"
                    );
                }
            }
        }
        assert!((vinet_energy(72.9, 100., 0., 0.01, 1.) - 0.045).abs() < 1e-15);
    }

    #[test]
    fn vinet_fits_and_quasiharmonic_minima_cross_one_in_pressure_derivative() {
        use crate::phonon::qha::{QhaOutcome, quasi_harmonic_point};
        let volumes = [74., 83., 91., 100., 111., 124., 136.];
        for bp in [0.8, 1.0 - 1e-8, 1., 1.0 + 1e-8, 1.2] {
            let energies: Vec<_> = volumes
                .iter()
                .map(|&v| integrated_vinet(v, 100., 0.01, bp) - 3.0)
                .collect();
            let bm = fit_birch_murnaghan(&volumes, &energies).unwrap();
            let fit = fit_vinet(&volumes, &energies, &bm).unwrap();
            assert!(fit.converged);
            assert!((fit.v0 - 100.).abs() < 1e-8 && (fit.b0 - 0.01).abs() < 1e-11);
            assert!((fit.b0_prime - bp).abs() < 1e-8);
            let QhaOutcome::Point(point) = quasi_harmonic_point(
                &volumes,
                &energies,
                &[0.; 7],
                &[1e-5; 7],
                300.,
                EosForm::Vinet,
            )
            .unwrap() else {
                panic!("regular Vinet curve refused");
            };
            assert!(
                (point.volume - 100.).abs() < 1e-8 && (point.bulk_modulus - 0.01).abs() < 1e-11
            );
        }
    }

    #[test]
    fn the_birch_murnaghan_fit_recovers_its_own_parameters() {
        let (volumes, energies) = scan();
        let fit = fit_birch_murnaghan(&volumes, &energies).expect("fit");
        assert!((fit.v0 - V0).abs() < 1.0e-8 * V0, "V0 {}", fit.v0);
        assert!((fit.e0 - E0).abs() < 1.0e-12, "E0 {}", fit.e0);
        assert!((fit.b0 - B0).abs() < 1.0e-8 * B0, "B0 {}", fit.b0);
        assert!(
            (fit.b0_prime - B0_PRIME).abs() < 1.0e-7 * B0_PRIME,
            "B0' {}",
            fit.b0_prime
        );
        assert!(fit.residual_rms < 1.0e-14, "residual {}", fit.residual_rms);
    }

    /// `B₀ = V d²E/dV²` at the minimum, checked against a finite difference of
    /// the GENERATING function. A second route onto the fitted number that
    /// shares no algebra with it.
    #[test]
    fn the_fitted_bulk_modulus_is_the_curvature_of_the_energy() {
        let (volumes, energies) = scan();
        let fit = fit_birch_murnaghan(&volumes, &energies).expect("fit");
        let h = 1.0e-3 * V0;
        let second =
            (birch_energy(V0 + h) - 2.0 * birch_energy(V0) + birch_energy(V0 - h)) / (h * h);
        let expected = V0 * second;
        assert!(
            (fit.b0 - expected).abs() < 1.0e-5 * B0,
            "B0 {} vs V d^2E/dV^2 = {expected}",
            fit.b0
        );
    }

    /// Vinet data must return Vinet parameters. This is what makes the
    /// two-form spread meaningful: if the Vinet fit could not recover its own
    /// form, the spread would measure the fitter, not the physics.
    #[test]
    fn vinet_converges_on_the_usage_scan_with_an_arbitrary_energy_zero() {
        let volumes = [
            1947.6582, 2011.1639, 2076.0353, 2142.2868, 2209.9330, 2278.9885, 2349.4678, 2421.3853,
            2494.7557,
        ];
        let energies = [
            -4980.952813299,
            -4980.958370828,
            -4980.961901950,
            -4980.963399164,
            -4980.962985180,
            -4980.960893605,
            -4980.957348296,
            -4980.952549503,
            -4980.946688639,
        ];
        let fit = |offset: f64| {
            let shifted: Vec<f64> = energies.iter().map(|e| e + offset).collect();
            let start = fit_birch_murnaghan(&volumes, &shifted).unwrap();
            fit_vinet(&volumes, &shifted, &start).unwrap()
        };
        let original = fit(0.0);
        let shifted = fit(4980.0);
        assert!(original.converged && shifted.converged);
        assert!((original.v0 - shifted.v0).abs() < 1e-5);
        assert!((original.b0 - shifted.b0).abs() < 1e-10);
        assert!(original.residual_rms < 6e-5);
    }

    #[test]
    fn the_vinet_fit_recovers_its_own_parameters() {
        let volumes: Vec<f64> = (0..9).map(|i| V0 * (0.90 + 0.025 * i as f64)).collect();
        let energies: Vec<f64> = volumes
            .iter()
            .map(|v| vinet_energy(*v, V0, E0, B0, B0_PRIME))
            .collect();
        let start = fit_birch_murnaghan(&volumes, &energies).expect("start");
        let fit = fit_vinet(&volumes, &energies, &start).expect("vinet");
        assert!(fit.converged, "the Gauss-Newton did not converge");
        assert!((fit.v0 - V0).abs() < 1.0e-6 * V0, "V0 {}", fit.v0);
        assert!((fit.b0 - B0).abs() < 1.0e-6 * B0, "B0 {}", fit.b0);
        assert!(
            (fit.b0_prime - B0_PRIME).abs() < 1.0e-5 * B0_PRIME,
            "B0' {}",
            fit.b0_prime
        );
        assert!(fit.residual_rms < 1.0e-12, "residual {}", fit.residual_rms);
        // Non-vacuity: the two forms must genuinely differ on this data, or
        // "the spread is the error bar" would be an empty statement.
        assert!(
            (start.b0 - B0).abs() > 1.0e-4 * B0,
            "the Birch-Murnaghan fit reproduced Vinet data too well ({} vs {B0}); the two \
             forms are not distinguishable on this window and the spread means nothing",
            start.b0
        );
    }

    /// A scan that does not bracket a minimum is refused, not extrapolated
    /// into a confident-looking `V₀`.
    #[test]
    fn a_scan_without_a_minimum_is_refused() {
        // A strictly monotonic, convex-in-the-wrong-direction sample.
        let volumes: Vec<f64> = (0..6).map(|i| V0 * (0.5 + 0.02 * i as f64)).collect();
        let energies: Vec<f64> = volumes.iter().map(|v| -1.0e-4 * v).collect();
        let error = fit_birch_murnaghan(&volumes, &energies).expect_err("must refuse");
        let message = error.to_string();
        assert!(
            message.contains("minimum") || message.contains("curvature"),
            "{message}"
        );
    }

    /// Four points cannot leave a residual for four parameters.
    #[test]
    fn too_few_points_are_refused() {
        let volumes = vec![280.0, 290.0, 300.0, 310.0];
        let energies: Vec<f64> = volumes.iter().map(|v| birch_energy(*v)).collect();
        assert!(fit_birch_murnaghan(&volumes, &energies).is_err());
    }
}
