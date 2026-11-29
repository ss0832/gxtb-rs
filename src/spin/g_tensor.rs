// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Molecular electronic g tensors with supplied spin-orbit parameters.
//!
//! The nondegenerate collinear route evaluates the coupled orbital-Zeeman/SOC
//! mixed derivative. It uses Gaussian magnetic-field atomic units:
//! `Delta g_lk = E^(B_l, lambda_k)/(mu_B S)`, `mu_B = 1/(2c)`, and
//! `S = (N_alpha - N_beta)/2`. This response is first order in the supplied
//! SOC coupling and omits relativistic mass and diamagnetic gauge corrections.
//!
//! A degenerate molecular doublet can instead use the frozen active-space
//! route in `degenerate`: SOC diagonalization followed by projection of the
//! Zeeman operator onto an isolated lowest Kramers pair. One active electron
//! or hole in 2..6 orbitals is supported. The symmetric positive splitting
//! tensor has effective pseudospin columns; remote-orbital polarization and
//! collinear magnetizability are not evaluated on that route.
//!
//! `GTensor::method`, `GTensor::manifold_dimension`, `GTensor::manifold_gap`
//! and warnings identify the route and its applicability. Numerical checks
//! cover finite-field derivatives, angular-momentum limits and rotations.

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::magnetic::field::{BOHR_MAGNETON_AU, ELECTRON_G_FACTOR};
use crate::magnetic::giao::MagneticModel;
use crate::magnetic::susceptibility::unrestricted_magnetic_first_order;
use crate::matrix::Matrix;
use crate::response::solver_config::ResponseSolverConfig;

use super::spin_orbit::ZetaModel;
use super::spin_orbit_scf::{SpinOrbitOperator, spin_orbit_operator};

mod degenerate;

/// Electronic `g` tensor from a collinear response or an active Kramers doublet.
#[derive(Clone, Debug)]
pub struct GTensor {
    /// `collinear-response` or `degenerate-active-space-kramers`.
    pub method: &'static str,
    /// Number of active spin-orbital determinants (zero on the response route).
    pub manifold_dimension: usize,
    /// SOC separation from the selected Kramers pair to the next pair, Eh.
    pub manifold_gap: Option<f64>,
    /// `g_lk = g_e δ_lk + Δg_lk`: `l` the field index, `k` the spin axis.
    pub g: [[f64; 3]; 3],
    /// Dimensionless difference from `g_e I`. It is first order in the supplied
    /// SOC coupling on the collinear route; the degenerate route diagonalizes SOC.
    pub delta_g: [[f64; 3]; 3],
    /// `Tr Δg / 3`.
    pub delta_g_isotropic: f64,
    /// The principal `g` values: the square roots of the eigenvalues of
    /// `g gᵀ`, ascending (`g` itself need not be symmetric).
    pub principal: [f64; 3],
    /// `max |Δg_lk − Δg_kl| / max |Δg|` — MEASURED, never imposed; the
    /// antisymmetric part is real physics in low symmetry.
    pub asymmetry: f64,
    /// `S = (N_α − N_β)/2`.
    pub spin: f64,
    pub alpha_electrons: usize,
    pub beta_electrons: usize,
    /// The operator, with `ζ`'s provenance and limitation.
    pub operator: SpinOrbitOperator,
    /// Which London Hamiltonian the `B` leg was solved on.
    pub magnetic_model: MagneticModel,
    /// `χ` from the collinear solve. NaN on the degenerate active-space route,
    /// where this collinear derivative is not defined.
    pub magnetizability: [[f64; 3]; 3],
    /// The imaginary CPSCF converged.
    pub converged: bool,
    /// Model statements and solver lines, verbatim.
    pub warnings: Vec<String>,
}

/// `Λ^x, Λ^y, Λ^z` — the real antisymmetric AO matrices `Im ½ζ L_k` read
/// off the spin blocks of `H_SO` (`αα = ½ζL_z`, `αβ = ½ζ(L_x − iL_y)`, with
/// `L_k` imaginary antisymmetric), and the block identities that make that
/// reading unambiguous, MEASURED rather than assumed.
///
/// # Errors
/// [`GxtbError::InvalidInput`] when the blocks do not have the structure
/// `ββ = −αα`, `βα = (αβ)†`, `Re αα = 0` to `1e-12` of `max |H_SO|`.
pub(crate) fn spin_orbit_lambda(operator: &SpinOrbitOperator) -> Result<[Matrix; 3]> {
    let blocks = &operator.operator;
    let scale = operator.max_abs.max(1.0e-300);
    let worst = |a: &Matrix, b: &Matrix, sign: f64| -> f64 {
        let mut worst = 0.0f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                worst = worst.max((a[(i, j)] - sign * b[(i, j)]).abs());
            }
        }
        worst
    };
    let zero = Matrix::zeros(blocks.aa.re.nrows(), blocks.aa.re.ncols());
    let checks = [
        ("Re H_SO^aa = 0", worst(&blocks.aa.re, &zero, 1.0)),
        ("Re H_SO^bb = 0", worst(&blocks.bb.re, &zero, 1.0)),
        (
            "Im H_SO^bb = -Im H_SO^aa",
            worst(&blocks.bb.im, &blocks.aa.im, -1.0),
        ),
        (
            "Re H_SO^ba = -Re H_SO^ab",
            worst(&blocks.ba.re, &blocks.ab.re, -1.0),
        ),
        (
            "Im H_SO^ba = Im H_SO^ab",
            worst(&blocks.ba.im, &blocks.ab.im, 1.0),
        ),
    ];
    for (label, residual) in checks {
        if !(residual <= 1.0e-12 * scale) {
            return Err(GxtbError::InvalidInput(format!(
                "g-tensor: the spin-orbit operator does not have the block structure of \
                 zeta L.S ({label} fails by {residual:.3e} on a scale of {scale:.3e}); the \
                 per-axis Lambda^k cannot be read off it"
            )));
        }
    }
    // αβ = ½ζ(L_x − iL_y) = ½ζ(iX + Y) with L_x = iX, L_y = iY:
    //   Im(αβ) = ½ζ X = Λ^x,   Re(αβ) = ½ζ Y = Λ^y,   Im(αα) = ½ζ Z = Λ^z.
    Ok([
        blocks.ab.im.clone(),
        blocks.ab.re.clone(),
        blocks.aa.im.clone(),
    ])
}

/// `Tr(X Y) = Σ_ij X_ij Y_ji`.
fn trace_of_product(x: &Matrix, y: &Matrix) -> Result<f64> {
    x.trace_product(&y.transpose())
}

/// The `g`-tensor (the g-tensor, module docs).
///
/// # Errors
/// A closed-shell (restricted) reference — there is no spin to define `g`
/// on — a k-point stack, a Fermi-smeared reference, a `ζ` source that does
/// not cover every `l ≥ 1` shell, and everything the per-spin
/// magnetizability solve refuses; all [`GxtbError::InvalidInput`] except the
/// k-stack, which names k-point spin-orbit coupling. Occupied/virtual gaps
/// below `config.min_denominator` select the molecular degenerate-active-space
/// route for a doublet with one active electron or hole. Its lowest SOC pair
/// must be isolated for a single effective spin-1/2 tensor to be defined.
pub fn g_tensor(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    zeta: &ZetaModel,
    magnetic_model: MagneticModel,
    config: &ResponseSolverConfig,
) -> Result<GTensor> {
    if state.kpoint_bands.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the g-tensor on a k-point stack (the per-spin London response and the \
                      on-site spin-orbit operator are Gamma / molecular objects here)"
                .to_string(),
            stage: "k-point spin-orbit coupling (design section 8.7)".to_string(),
        });
    }
    let (n_alpha, n_beta) = match (
        state.electronic_state.alpha_electron_count,
        state.electronic_state.beta_electron_count,
    ) {
        (Some(a), Some(b)) if state.unrestricted_scf.is_some() => (a, b),
        _ => {
            return Err(GxtbError::InvalidInput(
                "the g-tensor needs a SPIN-POLARIZED reference (a collinear open shell): a \
                 closed-shell singlet has no spin for the effective spin Hamiltonian mu_B B.g.S \
                 to act on, and its orbital moment is a structural zero. Converge the state \
                 with a spin multiplicity above 1 (--uhf N) and ask again"
                    .to_string(),
            ));
        }
    };
    if n_alpha == n_beta {
        return Err(GxtbError::InvalidInput(
            "the g-tensor needs a net spin: this unrestricted reference has N_alpha = N_beta, \
             so S = 0 and g is undefined"
                .to_string(),
        ));
    }
    let spin = (n_alpha as f64 - n_beta as f64) / 2.0;
    config.validate()?;
    // A broken-symmetry doublet can have a large occupied/virtual gap in
    // the partially filled spin channel while the uniformly filled partner
    // channel still exposes its spatial frontier degeneracy (e.g. a pi hole).
    // Inspect that manifold as well as the occupied/virtual gap below.
    if n_alpha.abs_diff(n_beta) == 1 {
        let analysis = state.electronic_state.orbital_analysis()?;
        let frontier = n_alpha.min(n_beta);
        for (channel, orbitals) in [analysis.alpha.as_ref(), analysis.beta.as_ref()]
            .into_iter()
            .enumerate()
        {
            let Some(orbitals) = orbitals else {
                continue;
            };
            let Some(&centre) = orbitals.energies.get(frontier) else {
                continue;
            };
            let start = orbitals
                .energies
                .iter()
                .position(|e| *e >= centre - config.min_denominator)
                .unwrap_or(frontier);
            let end = orbitals
                .energies
                .iter()
                .rposition(|e| *e <= centre + config.min_denominator)
                .unwrap_or(frontier)
                + 1;
            let dimension = end - start;
            let electrons = n_alpha.saturating_sub(start).min(dimension)
                + n_beta.saturating_sub(start).min(dimension);
            if (2..=6).contains(&dimension) && (electrons == 1 || electrons == 2 * dimension - 1) {
                return degenerate::g_tensor(
                    state,
                    options,
                    zeta,
                    magnetic_model,
                    channel,
                    frontier,
                    config.min_denominator,
                );
            }
        }
    }
    // A collinear single-reference derivative is undefined across an
    // occupied/virtual degeneracy, even if the iterative residual is small.
    let uhf = state
        .unrestricted_scf
        .as_ref()
        .expect("checked open-shell state");
    for (channel, (energies, occupied)) in [
        (&uhf.orbital_energies_alpha, n_alpha),
        (&uhf.orbital_energies_beta, n_beta),
    ]
    .into_iter()
    .enumerate()
    {
        if occupied > 0 && occupied < energies.len() {
            let gap = energies[occupied] - energies[occupied - 1];
            if !(gap >= config.min_denominator) {
                return degenerate::g_tensor(
                    state,
                    options,
                    zeta,
                    magnetic_model,
                    channel,
                    occupied,
                    config.min_denominator,
                );
            }
        }
    }
    let operator = spin_orbit_operator(&state.scc_potential, zeta)?;
    let lambda = spin_orbit_lambda(&operator)?;
    let response = unrestricted_magnetic_first_order(state, options, magnetic_model, config)?;
    let mut delta_g = [[0.0f64; 3]; 3];
    for l in 0..3 {
        for k in 0..3 {
            // E^{(B_l, λ_k)} = Tr[(iΛ^k)(iA^α_l)] + Tr[(−iΛ^k)(iA^β_l)]
            //                = −Tr(Λ^k A^α_l) + Tr(Λ^k A^β_l).
            let mixed = -trace_of_product(&lambda[k], &response.alpha[l])?
                + trace_of_product(&lambda[k], &response.beta[l])?;
            delta_g[l][k] = mixed / (BOHR_MAGNETON_AU * spin);
        }
    }
    let mut g = delta_g;
    for (i, row) in g.iter_mut().enumerate() {
        row[i] += ELECTRON_G_FACTOR;
    }
    let delta_g_isotropic = (delta_g[0][0] + delta_g[1][1] + delta_g[2][2]) / 3.0;
    let scale = delta_g
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0f64, |acc, v| acc.max(v.abs()));
    let mut asymmetry = 0.0f64;
    for l in 0..3 {
        for k in 0..3 {
            asymmetry = asymmetry.max((delta_g[l][k] - delta_g[k][l]).abs());
        }
    }
    let asymmetry = if scale > 0.0 { asymmetry / scale } else { 0.0 };
    // Principal values: sqrt of the eigenvalues of the symmetric g gᵀ.
    let mut ggt = Matrix::zeros(3, 3);
    for i in 0..3 {
        for j in 0..3 {
            let mut acc = 0.0;
            for k in 0..3 {
                acc += g[i][k] * g[j][k];
            }
            ggt[(i, j)] = acc;
        }
    }
    let identity = Matrix::identity(3);
    let eigen = crate::scf::generalized_symmetric_eigen(&ggt, &identity)?;
    let mut principal = [0.0f64; 3];
    for (slot, value) in principal.iter_mut().zip(eigen.values.iter()) {
        if *value < 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "g-tensor: g g^T has a negative eigenvalue {value:.3e}; the principal values \
                 are not real"
            )));
        }
        *slot = value.sqrt();
    }
    let mut warnings = vec![
        format!(
            "MODEL [g-tensor] g = g_e 1 + Delta g with Delta g_lk = E^(B_l, lambda_k)/(mu_B S), \
             the coupled orbital-Zeeman / spin-orbit cross term (2n+1: the per-spin London \
             first-order density of the magnetizability contracted with Im(zeta L_k/2) of \
             H_SO), S = {spin}. INCLUDED: OZ/SOC to first order in zeta, coupled. OMITTED: the \
             relativistic mass correction, the diamagnetic gauge correction and every \
             second-order spin-orbit term. zeta provenance: {}. {} [experimental]",
            operator.parameters.provenance(),
            operator.parameters.limitation()
        ),
        format!("MODEL [g-tensor] B leg: {}", magnetic_model.declaration()),
    ];
    for line in &response.warnings {
        if !warnings.contains(line) {
            warnings.push(line.clone());
        }
    }
    if !response.converged {
        warnings.push(
            "WARNING [g-tensor] the imaginary CPSCF behind the B leg did not converge; the \
             tensor is reported with converged = false"
                .to_string(),
        );
    }
    Ok(GTensor {
        method: "collinear-response",
        manifold_dimension: 0,
        manifold_gap: None,
        g,
        delta_g,
        delta_g_isotropic,
        principal,
        asymmetry,
        spin,
        alpha_electrons: n_alpha,
        beta_electrons: n_beta,
        operator,
        magnetic_model,
        magnetizability: response.chi,
        converged: response.converged,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    //! The ORACLE: `E^{(B_l, λ)} = ∂⟨H_SO⟩/∂B_l` on the finite-`B` London
    //! UHF state (Hellmann–Feynman in `λ`, differenced in `B` with Richardson
    //! arbitration) against the analytic contraction. It lives here because
    //! it reads `Λ^k` and the crate-internal finite-`B` channels.
    use std::collections::BTreeMap;

    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::magnetic::field::{LondonPhaseModel, MagneticFieldOptions, magnetic_field_scf};
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn table(entries: &[(usize, f64)]) -> ZetaModel {
        let mut values = BTreeMap::new();
        for &(z, zeta) in entries {
            for l in 1..=3usize {
                values.insert((z, l), zeta);
            }
        }
        ZetaModel::Supplied {
            values,
            provenance: "g-tensor oracle: a hand-entered worked example, not a fitted table"
                .to_string(),
        }
    }

    /// NH `³Σ⁻` along `axis` (so the perpendicular shift lands on `zz` when
    /// the axis is `x`).
    fn nh_triplet(axis: [f64; 3]) -> (GeneratedScfState, GeneratedScfOptions) {
        let atoms = vec![
            Atom {
                atomic_number: 7,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.95 * axis[0], 1.95 * axis[1], 1.95 * axis[2]],
            },
        ];
        let molecule = Molecule::with_charge_and_multiplicity(atoms, 0, 3).expect("NH triplet");
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-13);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-11);
        let state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("UHF");
        (state, options)
    }

    /// `⟨H_SO⟩` on the finite-`B` UHF state: `Σ_σ Re Tr(H_SO,σσ P_σ)` with
    /// `H_SO,αα = iΛ^z`, `H_SO,ββ = −iΛ^z`, i.e.
    /// `−Tr(Λ^z Im P_α) + Tr(Λ^z Im P_β)` (the real parts drop against the
    /// antisymmetric `Λ`).
    fn soc_expectation_at_field(
        state: &GeneratedScfState,
        options: &GeneratedScfOptions,
        lambda_z: &Matrix,
        field: [f64; 3],
    ) -> f64 {
        let mut config = MagneticFieldOptions {
            phase_model: LondonPhaseModel::PairMidpoint,
            model: MagneticModel::LondonPhasePlusTmag,
            include_zero_field_reference: false,
            ..MagneticFieldOptions::default()
        };
        config.include_spin_zeeman = false;
        config.scf.energy_tolerance = 1.0e-14;
        config.scf.residual_tolerance = 1.0e-12;
        config.scf.max_cycles = 800;
        let run = magnetic_field_scf(state, options, field, &config).expect("finite-B UHF");
        assert!(
            run.converged,
            "the finite-B UHF at {field:?} did not converge"
        );
        let spin = run
            .spin
            .as_ref()
            .expect("an open-shell finite-B state has spin channels");
        let alpha = trace_of_product(lambda_z, &spin.alpha_density.im).expect("trace");
        let beta = trace_of_product(lambda_z, &spin.beta_density.im).expect("trace");
        -alpha + beta
    }

    /// GATE (oracle): on NH along `x`, `Δg_zz` (a perpendicular shift) and
    /// `Δg_xz` (a structural zero) from the finite-`B` derivative of `⟨H_SO⟩`
    /// against the analytic contraction, Richardson-arbitrated.
    #[test]
    fn the_analytic_g_shift_matches_the_finite_field_derivative_of_the_soc_expectation() {
        let (state, options) = nh_triplet([1.0, 0.0, 0.0]);
        let zeta = table(&[(7, 2.0e-3), (1, 0.0)]);
        let tensor = g_tensor(
            &state,
            &options,
            &zeta,
            MagneticModel::LondonPhasePlusTmag,
            &ResponseSolverConfig::default(),
        )
        .expect("the g-tensor");
        assert!(tensor.converged);
        let lambda = spin_orbit_lambda(&tensor.operator).expect("Lambda");
        for (l, label) in [(2usize, "zz"), (0usize, "xz")] {
            let slope_at = |h: f64| -> f64 {
                let mut plus = [0.0f64; 3];
                let mut minus = [0.0f64; 3];
                plus[l] = h;
                minus[l] = -h;
                (soc_expectation_at_field(&state, &options, &lambda[2], plus)
                    - soc_expectation_at_field(&state, &options, &lambda[2], minus))
                    / (2.0 * h)
            };
            // The steps of the chi oracle (E(±h) − E(0) is 1e-7 Eh at h = 5e-2):
            // <H_SO>(B) is linear in B at ~1e-6 Eh per a.u. of B, so 1e-3 would
            // sit on the SCF floor and the Richardson ratio would read noise.
            // At 4e-2/2e-2/1e-2 the O(h^2) term (1.8e-11 on 2.0e-5) sat on the SCF
            // floor and the ratio read 5.3; at four times the step it is 16x larger
            // and the London phases are still 1e-3.
            let coarse = slope_at(1.6e-1);
            let medium = slope_at(8.0e-2);
            let fine = slope_at(4.0e-2);
            println!(
                "[the g-tensor oracle {label}] slopes {coarse:+.10e} {medium:+.10e} {fine:+.10e}"
            );
            let richardson = (4.0 * fine - medium) / 3.0;
            // Normalize by the spin-Zeeman coefficient in the same Gaussian
            // magnetic-field units as the finite-field Hamiltonian.
            let oracle = richardson / (BOHR_MAGNETON_AU * tensor.spin);
            let analytic = tensor.delta_g[l][2];
            let ratio = (coarse - medium).abs() / (medium - fine).abs().max(1.0e-300);
            println!(
                "[the g-tensor oracle {label}] analytic {analytic:+.10e}, finite-B {oracle:+.10e} \
                 (Richardson over 1.6e-1/8e-2/4e-2, ratio {ratio:.4}), gap {:.3e}",
                (analytic - oracle).abs()
            );
            if label == "zz" {
                assert!(
                    analytic.abs() > 1.0e-6,
                    "vacuous: the perpendicular shift is zero"
                );
                assert!(
                    (3.5..=4.5).contains(&ratio),
                    "the oracle is not in its O(h^2) regime: ratio {ratio:.4}"
                );
                assert!(
                    (analytic - oracle).abs() <= 1.0e-5 * analytic.abs(),
                    "analytic {analytic:+.10e} vs oracle {oracle:+.10e}"
                );
            } else {
                assert!(
                    analytic.abs() <= 1.0e-10,
                    "Delta g_xz = {analytic:+.3e} is not a zero"
                );
                assert!(
                    oracle.abs() <= 1.0e-7,
                    "the oracle sees Delta g_xz = {oracle:+.3e}"
                );
            }
        }
    }
}
