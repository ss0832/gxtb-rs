// This file is part of gxtb-rs.
//! The frequency-dependent electric-dipole–magnetic-dipole polarizability
//! `G′(ω)` — the optical-activity tensor behind optical rotation (ORD) and
//! the Raman optical activity (ROA) it is the first ingredient of — for a
//! restricted or collinear unrestricted molecule (optical activity, theory §26).
//!
//! # The object
//!
//! The electric, magnetic and quadrupole transition conventions follow
//! [Barron and Buckingham](https://doi.org/10.1080/00268977100101091).
//!
//! ```text
//!   G′_ab(ω) = −2ω Σ_n Im(⟨0|μ_a|n⟩⟨n|m_b|0⟩) / (ω_n² − ω²)                      (Barron)
//! ```
//!
//! with `μ = −r` and `m = −L/2c` in the conventions `magnetic::ecd` pins by
//! its gates (`R_n = Im(⟨0|μ|n⟩·⟨n|m|0⟩) = −(1/2c) d_n·l_n` with `d_n` the
//! length-gauge transition dipole and `l_n` the angular-momentum contraction
//! of `X−Y` about the gauge origin `O`). So, in those objects,
//!
//! ```text
//!   G′_ab(ω) = (ω/c) Σ_n d^n_a l^n_b / (ω_n² − ω²) .                                  (26.1)
//! ```
//!
//! # The response route (no eigenstates)
//!
//! The paired Casida solve of `response::dynamic_polarizability` for the
//! electric perturbation `r_a` at `ω` gives `Z_a = (X+Y)/2`; the ODD half
//! `D_a = (X−Y)/2 = ωΔ⁻¹Z_a` is closed form under the crate's TD convention
//! `A − B = Δ` (theory §33.7.2), and the anti-Hermitian magnetic operator
//! reads only the antisymmetric part of the first-order density, which is
//! bilinear in `D`. Spectrally, `Z = −Σ_n ω_n (X+Y)_n⟨(X+Y)_n|V⟩/(ω_n²−ω²)`
//! and `D = −Σ_n ω (X−Y)_n⟨(X+Y)_n|V⟩/(ω_n²−ω²)`, so with
//! `m_ov = [CᵀM_bC]_{ai}` and `d_ov = [CᵀrC]_{ai}`,
//!
//! ```text
//!   Σ_ai m_ov[b]_ai D_a,ai = −(ω/2) Σ_n d^n_a l^n_b/(ω_n² − ω²) ,
//!   G′_ab(ω) = −(2/c) Σ_ai m_ov[b]_ai D_a,ai .                                        (26.2)
//! ```
//!
//! For a collinear unrestricted state the coupled orbital-response equation
//! determines one `Z^σ` per spin. Each channel carries occupation one, so
//! the right-hand side of (26.2) becomes
//! `−(1/c) Σ_{σ,ai} m^σ_ov[b]_ai D^σ_a,ai`. The two even contractions
//! for the dipole and the quadrupole have the corresponding weight
//! `−2 Σ_{σ,ai}`. All three use the exact length-gauge dipole as the source.
//!
//! Three solves per frequency, no diagonalization. The SOS form (26.1) over
//! the COMPLETE RPA manifold is the cross gate (a Davidson eigen route
//! against a PCG response route, the same operators).
//!
//! # What is and is not claimed
//!
//! * Length gauge, gauge origin `O` explicit: in a finite basis `G′` is
//!   origin dependent (the isotropic part included), exactly as the ECD
//!   rotatory strengths are; the dependence is MEASURED and reported, not
//!   hidden behind a London phase this route does not carry (the London
//!   route of `--td-ecd-giao` has an open translation defect, theory §22.1).
//! * ω-odd, `O(ω)` at small `ω` (Richardson ratio 4 on halving `ω`), the
//!   isotropic part vanishes on achiral molecules at a symmetry-preserving
//!   origin.
//! * ROA intensities need `∂G′/∂R` and the electric-dipole–quadrupole
//!   `∂A/∂R` at finite `ω`: a mixed `(R, F(ω), B)` third order that is stage
//!   Raman optical activity, refused by name on every surface; `G′(ω)` here is optical activity.
//! * Molecular RPA responses at integer occupations include restricted and
//!   collinear unrestricted references.

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::magnetic::giao::{MomentOrigin, SPEED_OF_LIGHT_AU, angular_momentum_matrices};
use crate::matrix::Matrix;
use crate::response::ResponseSolverConfig;
use crate::response::assembly_2np1::restricted_system;
use crate::response::dipole::ao_dipole_matrices;
use crate::response::dynamic_hyperpolarizability::field_leg_at_frequency;
use crate::response::dynamic_polarizability::{
    DynamicPolarizabilityOptions, UnrestrictedPaired, frequency_shift_scale, rpa_field_spectrum,
};

/// One frequency of the optical-activity tensor.
#[derive(Clone, Debug)]
pub struct OpticalActivityAtFrequency {
    /// `ω` (Eh).
    pub omega: f64,
    /// `G′_ab(ω)` (a.u.), `[electric a][magnetic b]`, (26.2).
    pub g_prime: [[f64; 3]; 3],
    /// `⅓ Tr G′` — the isotropic part that carries the optical rotation of a
    /// fluid. It vanishes for achiral molecules at a symmetry-preserving origin.
    pub isotropic: f64,
    /// `isotropic/ω` — finite as `ω → 0` (the `O(ω)` law).
    pub isotropic_over_omega: f64,
    /// `α_ab(ω)` of the SAME legs with the exact dipole on both slots
    /// (length gauge; NOT the model's field-coupling `α(ω)`), reported so
    /// the origin dependence of `G′` can be read against it.
    pub alpha_length: [[f64; 3]; 3],
    /// The electric-dipole–electric-quadrupole tensor `A_{a,bc}(ω) = 2 Σ_n ω_n
    /// Re(⟨0|μ_a|n⟩⟨n|Θ_bc|0⟩)/(ω_n² − ω²)` with the traceless `Θ_bc = ½ Σ e_i
    /// (3 r_b r_c − r² δ_bc)` about the SAME gauge origin as `L` (theory §27.1,
    /// (27.2)): `A_{a,bc} = −4 Σ_ai (q_bc)_ai Z_a,ai`, the even contraction of
    /// the same legs. Indexed `[a][b][c]`, symmetric and traceless in `bc`.
    /// The second ingredient of ROA (`magnetic::roa`).
    pub dipole_quadrupole: [[[f64; 3]; 3]; 3],
    /// The three solves converged.
    pub converged: bool,
    /// Largest relative residual.
    pub max_residual: f64,
}

/// The optical-activity tensor over a list of frequencies.
#[derive(Clone, Debug)]
pub struct OpticalActivity {
    pub at: Vec<OpticalActivityAtFrequency>,
    /// The gauge origin `O` (bohr) of the angular momentum.
    pub origin: [f64; 3],
    /// The lowest RPA excitation every `ω` was checked against.
    pub lowest_excitation: f64,
    pub converged: bool,
    pub warnings: Vec<String>,
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("the optical-activity tensor needs {what}"))
}

/// `G′(ω)` at every `ω` of `omegas` (module docs), gauge origin `origin`.
///
/// # Errors
/// A periodic cell, a smeared reference,
/// a negative or non-finite `ω`, an `ω` at or above the lowest RPA excitation
/// or inside its near-resonant window, and everything the paired solves
/// refuse.
pub fn optical_activity(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    omegas: &[f64],
    origin: [f64; 3],
    dynamic: &DynamicPolarizabilityOptions,
    config: &ResponseSolverConfig,
) -> Result<OpticalActivity> {
    config.validate()?;
    dynamic.validate()?;
    if generated.scc_potential.molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "the optical-activity tensor G'(omega) is molecular: its electric dipole r and \
             angular momentum L about a point are not periodic operators"
                .to_string(),
        ));
    }
    if omegas.is_empty() {
        return Err(GxtbError::InvalidInput(
            "the optical-activity tensor needs at least one frequency".to_string(),
        ));
    }
    for &omega in omegas {
        if !omega.is_finite() || omega < 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "the optical-activity tensor needs finite non-negative frequencies, got {omega} \
                 Eh (G' is odd in omega: ask for +omega and negate)"
            )));
        }
    }
    if origin.iter().any(|o| !o.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "the optical-activity gauge origin must be finite, got {origin:?}"
        )));
    }
    // The resonance test BEFORE any solve, as alpha(omega) makes it.
    let spectrum = rpa_field_spectrum(generated, options, 1, dynamic)?;
    let omega_1 = *spectrum
        .omegas
        .first()
        .ok_or_else(|| missing("an RPA root to test the frequencies against"))?;
    for &omega in omegas {
        if omega > 0.0 && (omega >= omega_1 || omega_1 - omega < dynamic.near_resonance_window) {
            return Err(GxtbError::InvalidInput(format!(
                "the optical-activity tensor at omega = {omega:.6} Eh: the lowest RPA \
                 excitation is omega_1 = {omega_1:.6} Eh and the paired operator is indefinite \
                 at or above it (near-resonant window {:.3e} Eh); the undamped response is not \
                 the physical answer there — refusing",
                dynamic.near_resonance_window
            )));
        }
    }

    let dipole = ao_dipole_matrices(&generated.scc_potential)?;
    let angular =
        angular_momentum_matrices(&generated.scc_potential, MomentOrigin::Global(origin))?;
    let quadrupole = crate::magnetic::moment_geometry::traceless_quadrupole_matrices(
        &generated.scc_potential,
        origin,
    )?;
    let mut warnings = vec![model_warning(origin)];
    if generated.unrestricted_scf.is_some() {
        warnings.push(
            "MODEL [optical-activity] collinear UHF, coupled alpha and beta responses with the \
             exact length-gauge dipole source"
                .to_string(),
        );
        let at = unrestricted_optical_activity(
            generated,
            options,
            omegas,
            &dipole,
            &angular,
            &quadrupole,
            config,
            &mut warnings,
        )?;
        return Ok(finish_optical_activity(at, origin, omega_1, warnings));
    }
    let (propagator, system) = restricted_system(generated)?;
    let overlap = generated
        .electronic_state
        .overlap
        .as_ref()
        .ok_or_else(|| missing("the overlap"))?
        .clone();
    let sc = overlap.mul(&propagator.orbital_coefficients)?;
    let sc_t = sc.transpose();
    let scale = frequency_shift_scale(&propagator)?;
    let eps = &propagator.orbital_energies;
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let m_mo: Vec<Matrix> = (0..3)
        .map(|b| propagator.fock_to_mo(&angular[b]))
        .collect::<Result<_>>()?;
    let d_mo: Vec<Matrix> = (0..3)
        .map(|b| propagator.fock_to_mo(&dipole[b]))
        .collect::<Result<_>>()?;
    let mut q_mo: Vec<Vec<Matrix>> = Vec::with_capacity(3);
    for row in &quadrupole {
        q_mo.push(
            row.iter()
                .map(|q| propagator.fock_to_mo(q))
                .collect::<Result<_>>()?,
        );
    }

    let mut at = Vec::with_capacity(omegas.len());
    for &omega in omegas {
        let mut d_over_omega: Vec<Matrix> = Vec::with_capacity(3);
        let mut z: Vec<Matrix> = Vec::with_capacity(3);
        let mut ok = true;
        let mut residual = 0.0f64;
        for a in 0..3 {
            let (leg, (leg_ok, leg_residual, leg_warnings)) = field_leg_at_frequency(
                generated,
                options,
                &propagator,
                &system,
                &sc,
                &sc_t,
                &scale,
                &dipole,
                a,
                omega,
                config,
            )?;
            ok &= leg_ok;
            residual = residual.max(leg_residual);
            for line in leg_warnings {
                if !warnings.contains(&line) {
                    warnings.push(line);
                }
            }
            let mut d_a = Matrix::zeros(eps.len(), eps.len());
            for &v in &virtuals {
                for &i in &occupied {
                    let gap = eps[v] - eps[i];
                    if !(gap > 0.0) || !gap.is_finite() {
                        return Err(GxtbError::InvalidInput(format!(
                            "the optical-activity tensor: the orbital-energy gap {i} -> {v} is \
                             {gap} Eh; the odd half D divides by it"
                        )));
                    }
                    d_a[(v, i)] = leg.rotation[(v, i)] / gap;
                }
            }
            d_over_omega.push(d_a);
            z.push(leg.rotation);
        }
        let mut g_over_omega = [[0.0f64; 3]; 3];
        let mut alpha_length = [[0.0f64; 3]; 3];
        let mut dipole_quadrupole = [[[0.0f64; 3]; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let mut acc_m = 0.0;
                let mut acc_d = 0.0;
                let mut acc_q = [0.0f64; 3];
                for &v in &virtuals {
                    for &i in &occupied {
                        acc_m += m_mo[b][(v, i)] * d_over_omega[a][(v, i)];
                        acc_d += d_mo[b][(v, i)] * z[a][(v, i)];
                        for c in 0..3 {
                            acc_q[c] += q_mo[b][c][(v, i)] * z[a][(v, i)];
                        }
                    }
                }
                // (26.2), and alpha_ab = -Tr(r_b dP(Z_a)) = -4 sum_ai d_ov[b] Z_a
                // for a closed shell (f = 2, both blocks of the symmetric
                // density) with the perturbation +r_a F_a: the response of
                // <mu_b> = -<r_b> to F_a is +4 sum d Z... the crate's alpha(omega)
                // convention is -Tr(dP h): alpha_ab = -4 sum_ai d_ov[b] Z_a.
                g_over_omega[a][b] = -2.0 / SPEED_OF_LIGHT_AU * acc_m;
                alpha_length[a][b] = -4.0 * acc_d;
                for c in 0..3 {
                    dipole_quadrupole[a][b][c] = -4.0 * acc_q[c];
                }
            }
        }
        at.push(optical_frequency(
            omega,
            g_over_omega,
            alpha_length,
            dipole_quadrupole,
            ok,
            residual,
        ));
    }
    Ok(finish_optical_activity(at, origin, omega_1, warnings))
}

fn model_warning(origin: [f64; 3]) -> String {
    format!(
        "MODEL [optical-activity] G'_ab(omega) = -2 omega sum_n Im(<0|mu_a|n><n|m_b|0>)/(omega_n^2 \
         - omega^2), mu = -r, m = -L/2c, L about the gauge origin O = ({:.6}, {:.6}, {:.6}) bohr; \
         computed WITHOUT eigenstates from the paired Casida response at omega (the odd half \
         D = omega Delta^-1 Z contracted with L, theory 26) and cross-gated against the \
         complete-manifold sum over states. Length gauge: origin dependent in a finite basis \
         (measured and reported), no London phase. [experimental] g-xTB is ground-state \
         parameterized and carries no gauge-including AOs; the signs and the shape are its \
         honest linear response, the magnitudes are not calibrated. The electric-dipole-\
         quadrupole tensor A_(a,bc)(omega) about the same origin travels with G' \
         (dipole_quadrupole, theory 27.1); ROA intensities are magnetic::roa",
        origin[0], origin[1], origin[2]
    )
}

fn unrestricted_optical_activity(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    omegas: &[f64],
    dipole: &[Matrix; 3],
    angular: &[Matrix; 3],
    quadrupole: &[[Matrix; 3]; 3],
    config: &ResponseSolverConfig,
    warnings: &mut Vec<String>,
) -> Result<Vec<OpticalActivityAtFrequency>> {
    let paired = UnrestrictedPaired::from_state(generated)?;
    let mut projections = Vec::with_capacity(2);
    for propagator in [&paired.system.alpha, &paired.system.beta] {
        let project = |operators: &[Matrix]| -> Result<Vec<Matrix>> {
            operators
                .iter()
                .map(|op| propagator.fock_to_mo(op))
                .collect()
        };
        let q_mo: Vec<Vec<Matrix>> = quadrupole
            .iter()
            .map(|row| project(row))
            .collect::<Result<_>>()?;
        projections.push((
            project(dipole)?,
            project(angular)?,
            q_mo,
            propagator.occupied_indices(),
            propagator.virtual_indices(),
            &propagator.orbital_energies,
        ));
    }

    let mut at = Vec::with_capacity(omegas.len());
    for &omega in omegas {
        let mut g_over_omega = [[0.0; 3]; 3];
        let mut alpha_length = [[0.0; 3]; 3];
        let mut dipole_quadrupole = [[[0.0; 3]; 3]; 3];
        let mut converged = true;
        let mut max_residual = 0.0_f64;
        for (a, source) in dipole.iter().enumerate() {
            let (response, amplitudes) = paired.solve(
                generated,
                options,
                source,
                omega,
                &format!("optical activity dipole {a} at omega = {omega:.8} Eh"),
                config,
            )?;
            converged &= response.converged;
            max_residual = max_residual.max(response.residual);
            for line in response.warnings {
                if !warnings.contains(&line) {
                    warnings.push(line);
                }
            }
            for ((d, m, q, occupied, virtuals, eps), z) in projections.iter().zip(amplitudes) {
                for &v in virtuals {
                    for &i in occupied {
                        let even = z[(v, i)];
                        let odd_over_omega = even / (eps[v] - eps[i]);
                        for b in 0..3 {
                            g_over_omega[a][b] -= m[b][(v, i)] * odd_over_omega / SPEED_OF_LIGHT_AU;
                            alpha_length[a][b] -= 2.0 * d[b][(v, i)] * even;
                            for c in 0..3 {
                                dipole_quadrupole[a][b][c] -= 2.0 * q[b][c][(v, i)] * even;
                            }
                        }
                    }
                }
            }
        }
        at.push(optical_frequency(
            omega,
            g_over_omega,
            alpha_length,
            dipole_quadrupole,
            converged,
            max_residual,
        ));
    }
    Ok(at)
}

fn optical_frequency(
    omega: f64,
    g_over_omega: [[f64; 3]; 3],
    alpha_length: [[f64; 3]; 3],
    dipole_quadrupole: [[[f64; 3]; 3]; 3],
    converged: bool,
    max_residual: f64,
) -> OpticalActivityAtFrequency {
    let isotropic_over_omega = (g_over_omega[0][0] + g_over_omega[1][1] + g_over_omega[2][2]) / 3.0;
    OpticalActivityAtFrequency {
        omega,
        g_prime: g_over_omega.map(|row| row.map(|value| omega * value)),
        isotropic: omega * isotropic_over_omega,
        isotropic_over_omega,
        alpha_length,
        dipole_quadrupole,
        converged,
        max_residual,
    }
}

fn finish_optical_activity(
    at: Vec<OpticalActivityAtFrequency>,
    origin: [f64; 3],
    omega_1: f64,
    mut warnings: Vec<String>,
) -> OpticalActivity {
    let converged = at.iter().all(|at| at.converged);
    if !converged {
        warnings.push(
            "WARNING [optical-activity] a paired field solve did not converge; the tensors are \
             reported with converged = false"
                .to_string(),
        );
    }
    OpticalActivity {
        at,
        origin,
        lowest_excitation: omega_1,
        converged,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::magnetic::ecd::{EcdOptions, rotatory_strengths};
    use crate::molecule::{Atom, CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::{TdMethod, TdOptions, TdSpin, excitations_from_state};

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// H2O2 at a 90 degree HOOH dihedral (bohr): the smallest chiral closed
    /// shell — the geometry `magnetic::ecd` gates on.
    fn hooh() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 1.393673],
                },
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -1.393673],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.767968, 0.0, 1.705407],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.767968, -1.705407],
                },
            ],
            0,
        )
        .expect("HOOH")
    }

    fn options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-13;
        options.scf.density_tolerance = 1.0e-11;
        options
    }

    fn tight() -> ResponseSolverConfig {
        ResponseSolverConfig {
            tolerance: 1.0e-12,
            ..ResponseSolverConfig::default()
        }
    }

    fn max_abs(t: &[[f64; 3]; 3]) -> f64 {
        t.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    /// GATE 1: the response route (26.2) against the complete-manifold sum
    /// over states (26.1) built from `magnetic::ecd`'s per-state moments —
    /// a PCG response route against a Davidson eigen route, the same
    /// operators, on the chiral H2O2 at two frequencies. Non-vacuity and the
    /// O(omega) law ride along.
    #[test]
    fn the_response_route_matches_the_complete_sum_over_states() {
        let calc = calculator();
        let molecule = hooh();
        let opts = options();
        let mut generated = calc
            .generate_scf_state(&molecule, opts.clone())
            .expect("SCF");
        let origin = [0.0, 0.0, 0.0];
        let omegas = [0.04, 0.02, 0.01, 0.0];
        let oa = optical_activity(
            &mut generated,
            &opts,
            &omegas,
            origin,
            &DynamicPolarizabilityOptions::default(),
            &tight(),
        )
        .expect("G'(omega)");
        assert!(oa.converged, "{:?}", oa.warnings);
        // The complete RPA manifold.
        let (propagator, _) = restricted_system(&generated).expect("system");
        let dim = propagator.occupied_indices().len() * propagator.virtual_indices().len();
        let td = TdOptions {
            n_states: dim,
            method: TdMethod::Rpa,
            spin: TdSpin::Singlet,
            tolerance: 1.0e-10,
            ..TdOptions::default()
        };
        let td_result = excitations_from_state(&mut generated, &opts, &td).expect("RPA");
        let spectrum =
            rotatory_strengths(&generated, &td_result, td.tolerance, &EcdOptions { origin })
                .expect("ECD moments");
        assert!(
            spectrum.manifold_complete,
            "the RPA manifold is not complete: {} of {dim}",
            spectrum.states.len()
        );
        for (k, at) in oa.at.iter().enumerate() {
            let mut sos = [[0.0f64; 3]; 3];
            for state in &spectrum.states {
                let denominator = state.omega * state.omega - at.omega * at.omega;
                for a in 0..3 {
                    for b in 0..3 {
                        sos[a][b] +=
                            state.electric_dipole[a] * state.magnetic_dipole[b] / denominator;
                    }
                }
            }
            // `EcdState::magnetic_dipole` is `l/2c` (the magnetic transition
            // moment, `R_n = −d·m`), so (26.1) in those objects reads
            // G' = (ω/c) Σ d_a l_b/(ω_n²−ω²) = 2ω Σ d_a m_b/(ω_n²−ω²).
            let reference_slope = (2.0 / 3.0) * (sos[0][0] + sos[1][1] + sos[2][2]);
            assert!(
                (at.isotropic_over_omega - reference_slope).abs() < 1e-7 * reference_slope.abs()
            );
            if at.omega == 0.0 {
                assert_eq!(at.g_prime, [[0.0; 3]; 3]);
                assert!(reference_slope.abs() > 1e-6);
                continue;
            }
            for row in sos.iter_mut() {
                for value in row.iter_mut() {
                    *value *= 2.0 * at.omega;
                }
            }
            let scale = max_abs(&at.g_prime);
            let mut gap = 0.0f64;
            for a in 0..3 {
                for b in 0..3 {
                    gap = gap.max((at.g_prime[a][b] - sos[a][b]).abs());
                }
            }
            eprintln!(
                "[optical activity H2O2 omega {:.3}] |G'| {scale:.6e}; isotropic {:+.6e} (over omega {:+.6e}); \
                 response vs SOS ({} states) {gap:.3e} ({:.3e} rel); G'_xx {:+.6e} vs SOS {:+.6e}",
                at.omega,
                at.isotropic,
                at.isotropic_over_omega,
                spectrum.states.len(),
                gap / scale,
                at.g_prime[0][0],
                sos[0][0]
            );
            assert!(scale > 1.0e-6, "vacuous: {scale:.3e}");
            assert!(
                gap <= 1.0e-7 * scale,
                "response vs SOS: {gap:.3e} on {scale:.3e}"
            );
            let _ = k;
        }
        // The O(omega) law on the isotropic part: G'/omega converges with a
        // Richardson ratio of 4 on the ladder 0.04, 0.02, 0.01.
        let s: Vec<f64> = oa.at.iter().map(|at| at.isotropic_over_omega).collect();
        let ratio = (s[0] - s[1]) / (s[1] - s[2]);
        eprintln!(
            "[optical activity H2O2] isotropic G'/omega: {:+.10e} {:+.10e} {:+.10e}, ratio {ratio:.4}",
            s[0], s[1], s[2]
        );
        assert!((s[2] - s[3]).abs() < (s[1] - s[3]).abs());
        assert!(s[2].abs() > 1.0e-6, "vacuous isotropic part");
        assert!(
            (3.5..=4.5).contains(&ratio),
            "G'/omega is not O(omega^2)-corrected: {ratio:.4}"
        );
    }

    /// GATE 2: an achiral molecule has an isotropic G' that is a structural
    /// zero (water, C2v); the origin dependence of the isotropic part is
    /// MEASURED on H2O2 for a 1-bohr shift and printed, as the ECD gate does
    /// for R_n, not asserted away.
    #[test]
    fn the_achiral_isotropic_part_vanishes_and_the_origin_dependence_is_measured() {
        let calc = calculator();
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let opts = options();
        let mut generated = calc.generate_scf_state(&water, opts.clone()).expect("SCF");
        let oa = optical_activity(
            &mut generated,
            &opts,
            &[0.02],
            [0.0, 0.0, 0.0],
            &DynamicPolarizabilityOptions::default(),
            &tight(),
        )
        .expect("G'(omega) on water");
        let at = &oa.at[0];
        let scale = max_abs(&at.g_prime).max(1.0e-12);
        eprintln!(
            "[optical activity water] |G'| {scale:.3e}; isotropic {:+.3e} ({:.3e} of the scale)",
            at.isotropic,
            at.isotropic.abs() / scale
        );
        assert!(
            at.isotropic.abs() <= 1.0e-10 * scale,
            "achiral isotropic G' {:.3e}",
            at.isotropic
        );

        let molecule = hooh();
        let mut generated = calc
            .generate_scf_state(&molecule, opts.clone())
            .expect("SCF");
        let mut isotropic = Vec::new();
        for origin in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]] {
            let oa = optical_activity(
                &mut generated,
                &opts,
                &[0.02],
                origin,
                &DynamicPolarizabilityOptions::default(),
                &tight(),
            )
            .expect("G'(omega) on H2O2");
            isotropic.push((oa.at[0].isotropic, max_abs(&oa.at[0].g_prime)));
        }
        eprintln!(
            "[optical activity H2O2 origin shift 1 bohr along x] isotropic {:+.6e} -> {:+.6e} (change {:.3e}, \
             {:.3e} of |G'|): the finite-basis origin dependence of the length gauge, reported",
            isotropic[0].0,
            isotropic[1].0,
            (isotropic[1].0 - isotropic[0].0).abs(),
            (isotropic[1].0 - isotropic[0].0).abs() / isotropic[0].1
        );
    }
}
