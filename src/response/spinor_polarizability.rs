// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The dynamic polarizability of a complex SPINOR reference (the spinor dynamic polarizability,
//! theory §32): `α_ab(ω)` of the spinor SCF, with spin–orbit coupling in its
//! Fock, and its antisymmetric part — the Faraday / Kerr tensor at finite
//! spin–orbit strength, whose slope is the magneto-optical response tensor.
//!
//! # The object (theory §32.1, §32.4)
//!
//! ```text
//!   (Λ − ωΔ_m)(X; Y) = −(Ṽ_vo; Ṽ_vo*),   Λ(X; Y) = (ΔX + [K^ℂ δP]_vo ; ΔY + ([K^ℂ δP]_ov)ᵀ),
//!   δP = C_V X C_O† + C_O Yᵀ C_V†,        α_ab(ω) = −Σ_ai [conj(Ṽ^a_ai) X^b_ai + Ṽ^a_ai Y^b_ai],
//! ```
//!
//! on the `2N` spinors of the reference (complex `X, Y`), with the field
//! operator `h_b ⊗ 1₂` (the g-xTB field coupling of every other `α(ω)`) and the
//! complex-linear extension `K^ℂ[M] = K[H₁] + iK[H₂]` of the kernel.
//!
//! # The one exchange convention (theory §32.3)
//!
//! The model functional is `E_TD[P] = E[Π_s P]`: every density functional
//! reads only the AO-transpose symmetric part of every spin block — the crate's
//! TD convention `A − B = Δ` as ONE functional. It governs the reference as
//! well as the kernel, so the reference must have been converged on it
//! ([`SpinorFunctional::SymmetricPart`], built by
//! [`spin_orbit_spinor_reference`]); a reference converged on the covariant
//! `E` is refused unless its density is AO-symmetric, where the two coincide.
//! Why: The magneto-optical response (the Hellmann–Feynman `λ` index) is the `ζ`-derivative of `α^A`
//! in exactly this model, and the covariant `E` would add its anti-Hermitian
//! exchange `K^{NC}[iA] = −2iK₁[A]` to the reference's first-order SOC
//! response.
//!
//! # Not positive definite: the precession pair (theory §32.5)
//!
//! On a MAGNETIZED reference the rigid spin rotations are the Goldstone pair
//! of the SU(2)-invariant `E_TD` at `ζ = 0` and a precession root at
//! `ω_p = O(ζ²)` with spin–orbit coupling, so `Λ − ωΔ_m` has exactly ONE
//! negative eigenvalue at every optical frequency. The solve is therefore
//! preconditioned MINRES, not CG, and the resonance guard is an INERTIA
//! certificate: the lowest `n_p + 1` eigenvalues of `Λ − (|ω| + w)Δ_m`
//! (block Davidson) must show exactly `n_p` negative ones, which by Williamson
//! and Sylvester means no root other than the precession pair lies below
//! `|ω| + w`. The precession root is a pole of the formulation as well (for
//! `S = ½` a mean-field artifact), so a second certificate one window BELOW
//! the smallest nonzero `|ω|` must show the same count: every nonzero `|ω|`
//! then lies at least `w` above `ω_p` (measured `ω_p = 2.06e-3` Eh on the water
//! cation at `ζ_O = 2e-2`, where an `ω = 0.005` ladder reads the pole).
//!
//! # The kernel (theory §32.6)
//!
//! Exact algebra, no finite differences: the charge families at the
//! reference charges through the production analytic kernel, the covariant
//! exchange by its polarization identity plus its affine charge slot, the
//! linear spin term — `kernel::SpinorKernel`.

use faer::c64;

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::refuse_smeared_reference;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::spin::noncollinear::{
    NoncollinearScfInput, NoncollinearScfResult, SpinBlockDensity, SpinBlockOperator,
    SpinorFunctional, SpinorOccupation, extract_core_hamiltonian,
    run_noncollinear_scf_with_functional,
};
use crate::spin::{SpinOrbitScfOptions, ZetaModel, spin_orbit_operator};

use super::dynamic_polarizability::DynamicPolarizabilityOptions;
use super::perturbation::Provenance;
use super::solver_config::ResponseSolverConfig;

mod kernel;
mod solver;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod validation;

pub(crate) use kernel::SpinorKernel;
use solver::{SpinorSystem, lowest_eigenvalues, minres};

/// The spinor polarizability at ONE frequency.
#[derive(Clone, Debug)]
pub struct SpinorPolarizabilityAtFrequency {
    /// `ω` (Eh).
    pub omega: f64,
    /// `Re α_ab(ω)`, `[a][b]`, atomic units.
    pub real: [[f64; 3]; 3],
    /// `Im α_ab(ω)`.
    pub imaginary: [[f64; 3]; 3],
    /// `Im α^A_ab(ω)`, `α^A = ½(α − αᵀ) = i·antisymmetric` below resonance —
    /// the Faraday / Kerr tensor (real, antisymmetric).
    pub antisymmetric: [[f64; 3]; 3],
    /// `max_ab |α_ab − conj(α_ba)| / max |α|` — theory (32.11), measured on
    /// the assembled tensor (a check on the Hermitian solve).
    pub hermiticity_defect: f64,
    /// Every field solve converged.
    pub converged: bool,
    /// Largest TRUE relative residual of the three MINRES solves.
    pub max_residual: f64,
    /// Operator applications over the three solves.
    pub iterations: usize,
}

/// The spinor dynamic polarizability over a list of frequencies.
#[derive(Clone, Debug)]
pub struct SpinorDynamicPolarizability {
    /// One entry per requested `ω`, in the order given.
    pub at: Vec<SpinorPolarizabilityAtFrequency>,
    /// The functional the reference minimized.
    pub functional: SpinorFunctional,
    /// `Σ_l m⃗_l` of the reference.
    pub magnetization: [f64; 3],
    /// `n_p`: the precession roots below every optical root (1 on a magnetized
    /// reference, 0 on a Kramers-unpolarized one; theory (32.14)).
    pub precession_roots: usize,
    /// The Rayleigh–Ritz precession frequency on the rigid spin rotations
    /// perpendicular to the magnetization (`NaN` when `n_p = 0`, or when the
    /// 2×2 pencil has no real root — the magnetization direction is then a
    /// saddle of the anisotropy).
    pub precession_frequency: f64,
    /// `‖Λ v_J‖` of the two rigid rotations — zero on an exact Goldstone pair
    /// (`ζ = 0`), `O(ζ)` otherwise.
    pub rotation_residual: f64,
    /// The frequency of the inertia certificate, `max|ω| + w`.
    pub guard_frequency: f64,
    /// The lowest `n_p + 1` eigenvalues of `Λ − guard_frequency·Δ_m`.
    pub guard_eigenvalues: Vec<f64>,
    /// The frequency of the PRECESSION certificate, `min|ω| − w` over the
    /// nonzero requested `|ω|` (`NaN` when `n_p = 0` or only `ω = 0` was
    /// asked; theory §32.5).
    pub precession_guard_frequency: f64,
    /// The lowest `n_p + 1` eigenvalues of `Λ − precession_guard_frequency·Δ_m`
    /// (empty when that certificate did not run).
    pub precession_guard_eigenvalues: Vec<f64>,
    /// The smallest orbital gap `min Δ` (Eh).
    pub min_gap: f64,
    /// Every solve converged (and the reference too).
    pub converged: bool,
    /// Model statements and solver lines, verbatim.
    pub warnings: Vec<String>,
    /// [`Provenance::Analytic`], or `Unconverged` with the worst residual.
    pub provenance: Provenance,
}

/// The spinor SCF of a converged state with a constant spinor operator (for
/// the magneto-optical response: `s·H_SO`) in its Fock, on the chosen
/// functional (theory §32.3), started from the state's collinear density with
/// the Aufbau filling over the merged `2n` spectrum.
///
/// # Errors
/// A `k`-point stack, a smeared reference, a state without converged
/// densities, a non-integer electron count, and everything the spinor SCF
/// refuses.
pub fn spin_orbit_spinor_reference(
    generated: &mut GeneratedScfState,
    field: &SpinBlockOperator,
    options: &SpinOrbitScfOptions,
    functional: SpinorFunctional,
) -> Result<NoncollinearScfResult> {
    if generated.kpoint_bands.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the spinor reference of the magneto-optical response on a k-point stack \
                      (the spinor SCF is a Gamma / molecular 2n pencil)"
                .to_string(),
            stage: "k-point spin-orbit coupling (design section 8.7)".to_string(),
        });
    }
    refuse_smeared_reference(
        &generated.electronic_state,
        "the spinor reference of the magneto-optical response (integer Aufbau over the merged \
         spinor spectrum)",
    )?;
    let h_core = extract_core_hamiltonian(generated, options.route)?;
    let overlap = generated.overlap.clone();
    let (alpha, beta) = match (
        generated.electronic_state.alpha_density.as_ref(),
        generated.electronic_state.beta_density.as_ref(),
    ) {
        (Some(alpha), Some(beta)) => (alpha.clone(), beta.clone()),
        _ => {
            let density = generated
                .electronic_state
                .density
                .as_ref()
                .ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "spinor reference: the state carries no converged density".to_string(),
                    )
                })?
                .scaled(0.5);
            (density.clone(), density)
        }
    };
    let total = alpha.trace_product(&overlap)? + beta.trace_product(&overlap)?;
    let rounded = total.round();
    if (total - rounded).abs() > 1.0e-6 || rounded < 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "spinor reference: the state carries {total:.6} electrons, not an integer; the \
             spinor Aufbau needs an integer count"
        )));
    }
    let input = NoncollinearScfInput {
        h_core,
        overlap,
        occupation: SpinorOccupation::Aufbau {
            electrons: rounded as usize,
        },
        initial: SpinBlockDensity::from_collinear(&alpha, &beta)?,
        route: options.route,
    };
    run_noncollinear_scf_with_functional(
        &input,
        &mut generated.scc_potential,
        &options.scf,
        Some(field),
        functional,
    )
}

/// `½ e⃗·σ⃗ ⊗ S` — the spin rotation generator along `e⃗` in the AO metric
/// (theory §32.5: `J̃ = C†(S⊗1₂)(J⊗1)C`).
fn rotation_generator(direction: [f64; 3], overlap: &Matrix) -> faer::Mat<c64> {
    let n = overlap.nrows();
    let pauli = [
        [
            c64::new(direction[2], 0.0),
            c64::new(direction[0], -direction[1]),
        ],
        [
            c64::new(direction[0], direction[1]),
            c64::new(-direction[2], 0.0),
        ],
    ];
    faer::Mat::from_fn(2 * n, 2 * n, |row, column| {
        let (s, mu) = (row / n, row % n);
        let (t, nu) = (column / n, column % n);
        pauli[s][t] * (0.5 * overlap[(mu, nu)])
    })
}

/// Two unit vectors perpendicular to `m`.
fn perpendicular_pair(m: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let size = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
    let unit = [m[0] / size, m[1] / size, m[2] / size];
    let helper = if unit[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let dot = helper[0] * unit[0] + helper[1] * unit[1] + helper[2] * unit[2];
    let mut first = [
        helper[0] - dot * unit[0],
        helper[1] - dot * unit[1],
        helper[2] - dot * unit[2],
    ];
    let length = (first[0] * first[0] + first[1] * first[1] + first[2] * first[2]).sqrt();
    for value in first.iter_mut() {
        *value /= length;
    }
    let second = [
        unit[1] * first[2] - unit[2] * first[1],
        unit[2] * first[0] - unit[0] * first[2],
        unit[0] * first[1] - unit[1] * first[0],
    ];
    (first, second)
}

/// The spinor dynamic polarizability (theory §32) of `reference` at every
/// `ω` of `omegas` (Eh; negative frequencies are allowed and give
/// `α(−ω) = α(ω)*`).
///
/// # Errors
/// A `k`-point stack; a smeared state; a reference whose AO dimension does
/// not match the state; a reference converged on the covariant functional
/// whose density is not AO-symmetric (theory §32.3(b)); a reference with
/// local moments but no net spin (its Goldstone inertia is not derived); a
/// non-finite frequency; `max|ω| + w` at or above the smallest orbital gap; a
/// failed inertia certificate (a root other than the precession pair below
/// `max|ω| + w`); everything the kernel refuses.
pub fn spinor_dynamic_polarizability(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    reference: &NoncollinearScfResult,
    omegas: &[f64],
    dynamic: &DynamicPolarizabilityOptions,
    config: &ResponseSolverConfig,
) -> Result<SpinorDynamicPolarizability> {
    let asymmetric = reference_asymmetry(reference);
    if reference.functional == SpinorFunctional::Covariant && asymmetric > 1.0e-12 {
        return Err(GxtbError::InvalidInput(format!(
            "the spinor dynamic polarizability needs a reference converged on the functional \
             its kernel differentiates (theory 32.3(b)): this one minimized the COVARIANT \
             spinor functional and its density is not AO-symmetric (max |P - Pi_s P| = \
             {asymmetric:.3e}), so the TD-convention kernel would not be its Hessian and the \
             inertia guard would certify nothing. Converge it with \
             SpinorFunctional::SymmetricPart (spin_orbit_spinor_reference)"
        )));
    }
    spinor_dynamic_polarizability_inner(generated, options, reference, omegas, dynamic, config)
}

/// `max |P − Π_s P|` of the reference density.
fn reference_asymmetry(reference: &NoncollinearScfResult) -> f64 {
    let density = &reference.density;
    let symmetric = density.symmetric_part();
    let mut worst = 0.0f64;
    for (a, b) in [
        (&density.aa, &symmetric.aa),
        (&density.ab, &symmetric.ab),
        (&density.ba, &symmetric.ba),
        (&density.bb, &symmetric.bb),
    ] {
        for (x, y) in a.re.data().iter().zip(b.re.data()) {
            worst = worst.max((x - y).abs());
        }
        for (x, y) in a.im.data().iter().zip(b.im.data()) {
            worst = worst.max((x - y).abs());
        }
    }
    worst
}

fn spinor_polarizability_tensor(
    half: usize,
    field_rhs: &[Vec<c64>],
    solutions: &[Vec<c64>],
    omega: f64,
) -> Result<[[c64; 3]; 3]> {
    let mut alpha = [[c64::new(0.0, 0.0); 3]; 3];
    for a in 0..3 {
        for (b, solution) in solutions.iter().enumerate() {
            let mut value = c64::new(0.0, 0.0);
            for index in 0..half {
                let v = field_rhs[a][index];
                value -= v.conj() * solution[index] + v * solution[half + index];
            }
            if !value.re.is_finite() || !value.im.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "spinor dynamic polarizability at omega = {omega} Eh: alpha[{a}][{b}] is \
                     not finite; refusing to return the tensor"
                )));
            }
            alpha[a][b] = value;
        }
    }
    Ok(alpha)
}


/// [`spinor_dynamic_polarizability`] without the functional check — the
/// engine, reached directly only by the test that MEASURES what the
/// convention of theory §32.3(b) removes.
pub(crate) fn spinor_dynamic_polarizability_inner(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    reference: &NoncollinearScfResult,
    omegas: &[f64],
    dynamic: &DynamicPolarizabilityOptions,
    config: &ResponseSolverConfig,
) -> Result<SpinorDynamicPolarizability> {
    config.validate()?;
    dynamic.validate()?;
    if generated.kpoint_bands.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the spinor dynamic polarizability on a k-point stack (the spinor response \
                      is a Gamma / molecular object here)"
                .to_string(),
            stage: "k-point spin-orbit coupling (design section 8.7)".to_string(),
        });
    }
    refuse_smeared_reference(
        &generated.electronic_state,
        "the spinor dynamic polarizability (integer spinor occupations)",
    )?;
    if omegas.is_empty() {
        return Err(GxtbError::InvalidInput(
            "the spinor dynamic polarizability needs at least one frequency".to_string(),
        ));
    }
    if let Some(bad) = omegas.iter().find(|omega| !omega.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "the spinor dynamic polarizability needs finite frequencies, got {bad}"
        )));
    }
    let nao = generated.overlap.nrows();
    if reference.density.nao() != nao || reference.orbitals.re.nrows() != 2 * nao {
        return Err(GxtbError::DimensionMismatch {
            context: "spinor dynamic polarizability reference".to_string(),
            expected: format!("{nao} AOs ({} spinor rows)", 2 * nao),
            actual: format!(
                "{} AOs ({} spinor rows)",
                reference.density.nao(),
                reference.orbitals.re.nrows()
            ),
        });
    }
    let system = SpinorSystem::new(&reference.orbitals, &reference.orbital_energies)?;

    // n_p from the reference (theory §32.5).
    let mut magnetization = [0.0f64; 3];
    let mut local = 0.0f64;
    for moment in &reference.magnetization {
        for axis in 0..3 {
            magnetization[axis] += moment[axis];
        }
        local = local
            .max((moment[0] * moment[0] + moment[1] * moment[1] + moment[2] * moment[2]).sqrt());
    }
    let net = (magnetization[0] * magnetization[0]
        + magnetization[1] * magnetization[1]
        + magnetization[2] * magnetization[2])
        .sqrt();
    let precession_roots = if net >= 0.5 {
        1
    } else if local <= 1.0e-8 {
        0
    } else {
        return Err(GxtbError::InvalidInput(format!(
            "the spinor dynamic polarizability derives the inertia of Lambda - omega Delta_m for \
             a magnetized reference (net |m| >= 1/2, one precession root) and a \
             Kramers-unpolarized one (every shell moment zero); this reference has local moments \
             up to {local:.3e} with a net |m| of {net:.3e} (an antiferromagnetic or partially \
             polarized spinor state), whose Goldstone inertia is not derived (theory 32.5)"
        )));
    };

    let max_omega = omegas
        .iter()
        .fold(0.0f64, |acc, omega| acc.max(omega.abs()));
    let guard_frequency = max_omega + dynamic.near_resonance_window;
    let min_gap = system.min_gap();
    if !(guard_frequency < min_gap) {
        return Err(GxtbError::InvalidInput(format!(
            "spinor dynamic polarizability: max |omega| + window = {guard_frequency:.6} Eh is \
             not below the smallest orbital gap {min_gap:.6} Eh; the diagonal preconditioner \
             Delta -/+ omega loses definiteness there and the frequency is too close to the \
             spectrum to be off-resonant"
        )));
    }

    // The kernel at the reference, and the field operators h_b ⊗ 1.
    let reference_density = reference.orbitals.density();
    let kernel = SpinorKernel::new(
        &mut generated.scc_potential,
        options,
        &generated.electronic_state,
        &reference_density,
    )?;
    let mut field_rhs: Vec<Vec<c64>> = Vec::with_capacity(3);
    for axis in 0..3 {
        let mut direction = [0.0; 3];
        direction[axis] = 1.0;
        let h = generated.scc_potential.field_coupling_fock(direction)?;
        let spinor = faer::Mat::from_fn(2 * nao, 2 * nao, |row, column| {
            let (s, mu) = (row / nao, row % nao);
            let (t, nu) = (column / nao, column % nao);
            if s == t {
                c64::new(h[(mu, nu)], 0.0)
            } else {
                c64::new(0.0, 0.0)
            }
        });
        field_rhs.push(system.project(&spinor)?);
    }
    let potential = &generated.scc_potential;
    let mut warnings: Vec<String> = vec![format!(
        "MODEL [spinor-alpha] alpha_ab(omega) of the spinor reference by the linear response \
         of the 2N spinors (complex X, Y; field operator h_b (x) 1; theory 32.4) on the \
         TD-convention functional E_TD[P] = E[Pi_s P] (every density functional reads the \
         AO-symmetric part of each spin block: A - B = Delta, the convention of alpha(omega), \
         beta(omega), gamma(omega) and the magneto-optical response; theory 32.3). Reference functional: {:?}. \
         Lambda - omega Delta_m is Hermitian and, on a magnetized reference, INDEFINITE with \
         one precession root below every optical one (theory 32.5): preconditioned MINRES, \
         an inertia certificate at max|omega| + {w:.3e} Eh in place of the lowest-root test, \
         and a second one at min|omega| - {w:.3e} Eh keeping every nonzero frequency a window \
         above the precession root (a pole of the formulation; for S = 1/2 a mean-field \
         artifact)",
        reference.functional,
        w = dynamic.near_resonance_window
    )];
    if !reference.converged {
        warnings.push(
            "WARNING [spinor-alpha] the spinor reference did not converge; the response is \
             reported with converged = false"
                .to_string(),
        );
    }

    // The rigid rotations and the precession estimate (theory §32.5).
    let mut precession_frequency = f64::NAN;
    let mut rotation_residual = 0.0f64;
    let mut guesses: Vec<Vec<c64>> = Vec::new();
    if precession_roots == 1 {
        let (first, second) = perpendicular_pair(magnetization);
        let mut rotations: Vec<Vec<c64>> = Vec::with_capacity(2);
        for direction in [first, second] {
            let projected = system.project(&rotation_generator(direction, &generated.overlap))?;
            let half = system.nocc * system.nvirt;
            // v_J = (x, x*) with x = −i J̃_vo (theory §32.5).
            let minus_i = c64::new(0.0, -1.0);
            let mut vector = vec![c64::new(0.0, 0.0); 2 * half];
            for index in 0..half {
                let x = minus_i * projected[index];
                vector[index] = x;
                vector[half + index] = x.conj();
            }
            rotations.push(vector);
        }
        let images: Vec<Vec<c64>> = rotations
            .iter()
            .map(|v| system.lambda(&kernel, potential, v))
            .collect::<Result<_>>()?;
        for image in &images {
            rotation_residual = rotation_residual.max(solver::norm(image));
        }
        let half = system.nocc * system.nvirt;
        let metric = |a: &[c64], b: &[c64]| -> c64 {
            solver::inner(&a[..half], &b[..half]) - solver::inner(&a[half..], &b[half..])
        };
        let h = [
            [
                solver::inner(&rotations[0], &images[0]),
                solver::inner(&rotations[0], &images[1]),
            ],
            [
                solver::inner(&rotations[1], &images[0]),
                solver::inner(&rotations[1], &images[1]),
            ],
        ];
        let m = [
            [
                metric(&rotations[0], &rotations[0]),
                metric(&rotations[0], &rotations[1]),
            ],
            [
                metric(&rotations[1], &rotations[0]),
                metric(&rotations[1], &rotations[1]),
            ],
        ];
        // det(H − ωM) = aω² + bω + c (real for Hermitian H, M).
        let a = (m[0][0] * m[1][1] - m[0][1] * m[1][0]).re;
        let b =
            (-(h[0][0] * m[1][1] + h[1][1] * m[0][0]) + h[0][1] * m[1][0] + h[1][0] * m[0][1]).re;
        let c = (h[0][0] * h[1][1] - h[0][1] * h[1][0]).re;
        let discriminant = b * b - 4.0 * a * c;
        if a != 0.0 && discriminant >= 0.0 {
            let root = discriminant.sqrt();
            precession_frequency = ((-b + root) / (2.0 * a))
                .abs()
                .max(((-b - root) / (2.0 * a)).abs());
        }
        guesses = rotations;
    }

    // The inertia certificate at max|ω| + w (theory §32.5).
    let diagonal = system.diagonal(guard_frequency);
    let (guard_eigenvalues, guard_converged, _) = {
        let mut apply = |v: &[c64]| system.shifted(&kernel, potential, guard_frequency, v);
        lowest_eigenvalues(
            &mut apply,
            &diagonal,
            precession_roots + 1,
            &guesses,
            1.0e-6,
            200,
        )?
    };
    let negatives = guard_eigenvalues
        .iter()
        .filter(|value| **value < 0.0)
        .count();
    if !guard_converged
        || negatives != precession_roots
        || !(guard_eigenvalues[precession_roots] > 0.0)
    {
        return Err(GxtbError::InvalidInput(format!(
            "spinor dynamic polarizability: the inertia certificate at |omega| + window = \
             {guard_frequency:.6} Eh failed: the lowest {} eigenvalues of Lambda - omega \
             Delta_m are {:?} (Davidson converged: {guard_converged}), where exactly \
             {precession_roots} negative one(s) (the precession pair) and a positive next one \
             were required. A root of the spinor response lies at or below |omega| + window; \
             the undamped response has no absorptive part there and this formulation is not \
             the physical answer — refusing rather than returning a large number",
            precession_roots + 1,
            guard_eigenvalues
        )));
    }

    // The precession certificate (theory §32.5): the precession root is a
    // pole of this formulation too, so every NONZERO |ω| must lie at least
    // the window above it — certified by the same inertia count one window
    // below the smallest nonzero |ω|. ω = 0 is exempt (a minimization).
    let min_nonzero = omegas
        .iter()
        .filter(|omega| **omega != 0.0)
        .fold(f64::INFINITY, |acc, omega| acc.min(omega.abs()));
    let mut precession_guard_frequency = f64::NAN;
    let mut precession_guard_eigenvalues: Vec<f64> = Vec::new();
    if precession_roots == 1 && min_nonzero.is_finite() {
        let lower = min_nonzero - dynamic.near_resonance_window;
        if !(lower > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "spinor dynamic polarizability: the frequency |omega| = {min_nonzero:.6} Eh lies \
                 within the near-resonance window ({:.3e} Eh) of zero, so it cannot be certified \
                 away from the PRECESSION root of this magnetized spinor reference (Rayleigh-Ritz \
                 estimate omega_p = {precession_frequency:.3e} Eh; theory 32.5): that root is a \
                 pole of the formulation (for S = 1/2 a mean-field artifact, the dipole strength \
                 the exact Kramers doublet does not have). Ask omega = 0, a larger |omega|, or \
                 lower near_resonance_window explicitly",
                dynamic.near_resonance_window
            )));
        }
        let diagonal = system.diagonal(lower);
        let (eigenvalues, converged, _) = {
            let mut apply = |v: &[c64]| system.shifted(&kernel, potential, lower, v);
            lowest_eigenvalues(
                &mut apply,
                &diagonal,
                precession_roots + 1,
                &guesses,
                1.0e-6,
                200,
            )?
        };
        let negatives = eigenvalues.iter().filter(|value| **value < 0.0).count();
        if !converged || negatives != precession_roots || !(eigenvalues[precession_roots] > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "spinor dynamic polarizability: the precession certificate at |omega| - window = \
                 {lower:.6} Eh failed: the lowest {} eigenvalues of Lambda - omega Delta_m are \
                 {eigenvalues:?} (Davidson converged: {converged}), where exactly \
                 {precession_roots} negative one(s) were required. The PRECESSION root of this \
                 magnetized spinor reference (Rayleigh-Ritz estimate omega_p = \
                 {precession_frequency:.3e} Eh; theory 32.5) lies within the window of \
                 |omega| = {min_nonzero:.6} Eh or above it: a pole of the formulation (for \
                 S = 1/2 a mean-field artifact). Refusing rather than returning a resonant number",
                precession_roots + 1
            )));
        }
        precession_guard_frequency = lower;
        precession_guard_eigenvalues = eigenvalues;
    }

    let mut converged = reference.converged;
    let mut worst_residual = 0.0f64;
    let mut total_iterations = 0usize;
    let mut at: Vec<SpinorPolarizabilityAtFrequency> = Vec::with_capacity(omegas.len());
    let half = system.nocc * system.nvirt;
    for &omega in omegas {
        let precondition: Vec<f64> = system.diagonal(omega).iter().map(|d| d.abs()).collect();
        let mut solutions: Vec<Vec<c64>> = Vec::with_capacity(3);
        let mut frequency_converged = true;
        let mut frequency_residual = 0.0f64;
        let mut frequency_iterations = 0usize;
        for rhs_field in &field_rhs {
            let b: Vec<c64> = (0..2 * half)
                .map(|index| {
                    if index < half {
                        -rhs_field[index]
                    } else {
                        -rhs_field[index - half].conj()
                    }
                })
                .collect();
            let mut apply = |v: &[c64]| system.shifted(&kernel, potential, omega, v);
            let (solution, report) = minres(
                &mut apply,
                &b,
                &precondition,
                config.tolerance,
                config.max_iterations,
            )?;
            frequency_converged &= report.converged;
            frequency_residual = frequency_residual.max(report.residual);
            frequency_iterations += report.iterations;
            if !report.converged {
                warnings.push(format!(
                    "WARNING [spinor-alpha] MINRES at omega = {omega:.6} Eh stopped at relative \
                     residual {:.3e} after {} applications (tolerance {:.1e})",
                    report.residual, report.iterations, config.tolerance
                ));
            }
            solutions.push(solution);
        }
        let alpha = spinor_polarizability_tensor(half, &field_rhs, &solutions, omega)?;
        let real = alpha.map(|row| row.map(|value| value.re));
        let imaginary = alpha.map(|row| row.map(|value| value.im));
        let mut scale = 0.0f64;
        let mut defect = 0.0f64;
        let mut antisymmetric = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                scale = scale.max(alpha[a][b].norm());
                defect = defect.max((alpha[a][b] - alpha[b][a].conj()).norm());
                antisymmetric[a][b] = 0.5 * (alpha[a][b] - alpha[b][a]).im;
            }
        }
        converged &= frequency_converged;
        worst_residual = worst_residual.max(frequency_residual);
        total_iterations += frequency_iterations;
        at.push(SpinorPolarizabilityAtFrequency {
            omega,
            real,
            imaginary,
            antisymmetric,
            hermiticity_defect: if scale > 0.0 { defect / scale } else { 0.0 },
            converged: frequency_converged,
            max_residual: frequency_residual,
            iterations: frequency_iterations,
        });
    }
    if !converged {
        warnings.push(
            "WARNING [spinor-alpha] a solve (or the reference) did not converge; the tensors are \
             reported with converged = false"
                .to_string(),
        );
    }
    Ok(SpinorDynamicPolarizability {
        at,
        functional: reference.functional,
        magnetization,
        precession_roots,
        precession_frequency,
        rotation_residual,
        guard_frequency,
        guard_eigenvalues,
        precession_guard_frequency,
        precession_guard_eigenvalues,
        min_gap,
        converged,
        warnings,
        provenance: Provenance::from_convergence(converged, worst_residual, total_iterations),
    })
}

/// The spin–orbit spinor state on the TD-convention functional and its
/// dynamic polarizability — the surface product of the spinor dynamic polarizability: `H_SO` from
/// `zeta` (a required input with a provenance), the spinor SCF of
/// `E_TD + H_SO` from the converged state, then
/// [`spinor_dynamic_polarizability`].
///
/// # Errors
/// Everything [`spin_orbit_operator`], [`spin_orbit_spinor_reference`] and
/// [`spinor_dynamic_polarizability`] refuse.
pub fn spin_orbit_dynamic_polarizability(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    zeta: &ZetaModel,
    omegas: &[f64],
    dynamic: &DynamicPolarizabilityOptions,
    config: &ResponseSolverConfig,
    soc: &SpinOrbitScfOptions,
) -> Result<(NoncollinearScfResult, SpinorDynamicPolarizability)> {
    if crate::solvation::cpcmx_post::requested(options) {
        return post_scf_solvated_polarizability(
            generated, options, zeta, omegas, dynamic, config, soc,
        );
    }
    let operator = spin_orbit_operator(&generated.scc_potential, zeta)?;
    let reference = spin_orbit_spinor_reference(
        generated,
        &operator.operator,
        soc,
        SpinorFunctional::SymmetricPart,
    )?;
    let mut response =
        spinor_dynamic_polarizability(generated, options, &reference, omegas, dynamic, config)?;
    response.warnings.insert(
        0,
        format!(
            "MODEL [soc] H_SO = sum_A sum_l zeta(Z_A, l) L.S on {} shell(s) with l >= 1; zeta \
             provenance: {}. {}",
            operator.shells.len(),
            operator.parameters.provenance(),
            operator.parameters.limitation()
        ),
    );
    for line in &reference.warnings {
        if !response.warnings.contains(line) {
            response.warnings.push(line.clone());
        }
    }
    Ok((reference, response))
}

/// [`spin_orbit_dynamic_polarizability`] of post-SCF CPCM-X: the conductor's
/// tensor plus the slope of the self-consistent model's in the strength of
/// the restoring free energy, which is the quasi-energy derivative of the
/// additive term over the driven conductor density. The reference and its
/// spin diagnostics are the conductor's.
fn post_scf_solvated_polarizability(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    zeta: &ZetaModel,
    omegas: &[f64],
    dynamic: &DynamicPolarizabilityOptions,
    config: &ResponseSolverConfig,
    soc: &SpinOrbitScfOptions,
) -> Result<(NoncollinearScfResult, SpinorDynamicPolarizability)> {
    use crate::solvation::restoring_strength;
    let conductor = crate::solvation::cpcmx_post::electric::conductor_options(options);
    let (reference, mut response) = spin_orbit_dynamic_polarizability(
        generated, &conductor, zeta, omegas, dynamic, config, soc,
    )?;
    let calculator =
        crate::GxtbCalculator::new(generated.scc_potential.parameters.clone());
    let molecule = generated.scc_potential.molecule.clone();
    let mut tight = soc.clone();
    tight.scf.density_tolerance = tight.scf.density_tolerance.min(1.0e-9);
    tight.scf.residual_tolerance = tight.scf.residual_tolerance.min(1.0e-9);
    let slope = restoring_strength::slope(options, |options| {
        let mut state = calculator.generate_scf_state(&molecule, options.clone())?;
        let (_, part) = spin_orbit_dynamic_polarizability(
            &mut state, options, zeta, omegas, dynamic, config, &tight,
        )?;
        response.converged &= part.converged;
        for (total, part) in response.at.iter_mut().zip(&part.at) {
            total.converged &= part.converged;
            total.max_residual = total.max_residual.max(part.max_residual);
            total.iterations += part.iterations;
        }
        Ok(part
            .at
            .iter()
            .flat_map(|at| [at.real, at.imaginary])
            .flatten()
            .flatten()
            .collect())
    })?;
    restoring_strength::add_to(
        response
            .at
            .iter_mut()
            .flat_map(|at| [&mut at.real, &mut at.imaginary])
            .flatten()
            .flatten(),
        &slope.values,
    );
    let (mut residual, mut iterations) = (0.0_f64, 0);
    for at in &mut response.at {
        let (mut largest, mut defect) = (0.0_f64, 0.0_f64);
        for a in 0..3 {
            for b in 0..3 {
                at.antisymmetric[a][b] = 0.5 * (at.imaginary[a][b] - at.imaginary[b][a]);
                largest = largest.max(at.real[a][b].hypot(at.imaginary[a][b]));
                defect = defect.max(
                    (at.real[a][b] - at.real[b][a]).hypot(at.imaginary[a][b] + at.imaginary[b][a]),
                );
            }
        }
        at.hermiticity_defect = defect / largest.max(f64::MIN_POSITIVE);
        residual = residual.max(at.max_residual);
        iterations += at.iterations;
    }
    response.provenance = Provenance::from_convergence(response.converged, residual, iterations);
    response.warnings.push(restoring_strength::note("spinor polarizability", &slope));
    Ok((reference, response))
}
