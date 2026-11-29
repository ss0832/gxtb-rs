// This file is part of gxtb-rs.
//! The MAGNETO-OPTICAL response (the magneto-optical response): the antisymmetric part of the
//! frequency-dependent electric polarizability of a magnetized (collinear
//! open-shell) reference at first order in the spin–orbit coupling — the
//! molecular quantity behind the Faraday rotation and the magneto-optical
//! Kerr effect (theory §33.7).
//!
//! # The object
//!
//! ```text
//!   α^{MO}_{ab,k}(ω) := the a↔b-odd part of ∂α_ab(ω)/∂λ_k, as a real coefficient:
//!   ½[α_ab(ω) − α_ba(ω)] = i · α^{MO}_{ab,k}(ω) · λ_k   (first order in the SOC strength),
//! ```
//!
//! `λ_k` scaling `H_SO` with the spin quantized along `k` as for the
//! `g`-tensor. By the Hellmann–Feynman theorem of the quasienergy in the
//! static parameter `λ`,
//!
//! ```text
//!   E^{(F_a(−ω), F_b(ω), λ_k)} = Σ_σ Tr[(s_σ iΛ^k) P^{(ab),σ}_DC] = i Σ_σ s_σ Tr(Λ^k A^{(ab),σ}),
//!   α^{MO}_{ab,k}(ω) = −Σ_σ s_σ Tr(Λ^k A^{(ab),σ}),
//! ```
//!
//! with `A^{(ab),σ}` the ANTISYMMETRIC part of the DC second-order density
//! bilinear in the complex field amplitudes `F_a(−ω)F_b(ω)` — which the `Z`-only
//! dynamic legs of the crate's `β(ω)`/`γ(ω)` assemblies drop identically,
//! because it is bilinear in `Z` and the ODD half `D = (X − Y)/2 = ωΔ⁻¹Z` of
//! the Casida response (theory §33.7.2, (33.18)). Under the crate's frozen TD
//! convention `A − B = Δ` the antisymmetric DC sector is ALGEBRAIC — no
//! second-order solve — (33.22)–(33.25):
//!
//! ```text
//!   A_vv = −(Z_a D_bᵀ + D_a Z_bᵀ − Z_b D_aᵀ − D_b Z_aᵀ)
//!   A_oo = −(Z_aᵀ D_b + D_aᵀ Z_b − Z_bᵀ D_a − D_bᵀ Z_a)
//!   (ε_a − ε_i) U_−,ai = −[𝔉^a D_b − 𝔉^b D_a]_ai + [D_b 𝔉^a − D_a 𝔉^b]_ai ,  A_vo = U_−, A_ov = −U_−ᵀ
//! ```
//!
//! per channel, with the channel's own `Z, D`, its field Fock `𝔉` (the
//! coupled kernel of both channels' `Z` densities inside) and orbital energies.
//!
//! # What is and is not included
//!
//! * INCLUDED: the coupled TD-HF response of both channels to the two fields
//!   at `±ω` (the paired Casida solve, `A − B = Δ`), their DC second order in
//!   the antisymmetric sector, and the on-site `ζ L·S` to first order.
//! * OMITTED, and said on every surface: the relativistic mass and
//!   diamagnetic gauge corrections and every second-order spin–orbit term;
//!   any anti-Hermitian exchange in the dynamic response (the TD convention
//!   of `α(ω)`, `β(ω)`, `γ(ω)`; the static magnetic sector's `K_anti` is a
//!   different Hamiltonian — theory OPEN 15.8(a) — and MOKE inherits the TD
//!   one); every nuclear/vibrational and local-field contribution, and the
//!   bulk conversion to a Kerr rotation angle, which needs a medium.
//! * `ζ` is a REQUIRED input with no default; `ω` must lie below the lowest
//!   UHF-RPA excitation (refused by name above it, as `α(ω)` is).
//!
//! # Gates (theory §33.7.5)
//!
//! Structural: zero at `ω = 0`, odd in `ω`, odd in `a↔b` (measured as a
//! defect, never imposed), zero on a closed shell, linear in `ζ`, covariant
//! under a rigid rotation on all three indices; the `O(ω)` law with a
//! Richardson ratio of 4 on halving `ω`; non-vacuity on the water cation.
//!
//! The ORACLE (the spinor dynamic polarizability, theory §32): the antisymmetric `α(ω)` of the
//! spin–orbit SPINOR state
//! ([`crate::response::spinor_polarizability`]) at `±sζ`, differenced in `s`
//! with Richardson arbitration, on the water cation at `ω = 0.02` Eh with
//! `ζ_O = 2e-2`: extrapolate `−2.6648050571e-3` against this module's
//! `−2.6648045369e-3`, worst component `5.2e-10` on `2.665e-3`, ratio 4.43.
//! Both are the TD-convention model (theory §32.3): the spinor reference is
//! converged on `E[Π_s P]`, and a reference converged on the covariant
//! Spin-orbit coupling in the spinor Fock functional misses this tensor by 24.5 % — the anti-Hermitian
//! exchange that functional puts into the reference's SOC response.

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::response::dynamic_polarizability::{
    DynamicPolarizabilityOptions, UnrestrictedDynamicLegs, rpa_field_spectrum,
    unrestricted_dynamic_legs,
};
use crate::response::solver_config::ResponseSolverConfig;

use super::g_tensor::spin_orbit_lambda;
use super::spin_orbit::ZetaModel;
use super::spin_orbit_scf::{SpinOrbitOperator, spin_orbit_operator};

/// One frequency of the magneto-optical response.
#[derive(Clone, Debug)]
pub struct MagnetoOpticalAtFrequency {
    /// `ω` (Eh).
    pub omega: f64,
    /// `α^{MO}_{ab,k}(ω)` in atomic units, `[F axis a][F axis b][spin axis k]`,
    /// antisymmetric in `a↔b`.
    pub tensor: [[[f64; 3]; 3]; 3],
    /// The pseudo-vector `v_{c,k} = ½ ε_{abc} α^{MO}_{ab,k}` — the Faraday /
    /// Kerr axis per spin axis, `[c][k]`.
    pub vector: [[f64; 3]; 3],
    /// `max |α^{MO}|`.
    pub scale: f64,
    /// `max |α^{MO}_{ab,k} + α^{MO}_{ba,k}| / scale` — the `a↔b` antisymmetry,
    /// MEASURED on the assembled tensor (it is odd term by term, so this is
    /// a check on the assembly, not on the physics).
    pub antisymmetry_defect: f64,
    /// The paired solves converged.
    pub converged: bool,
    /// Largest relative residual of the paired solves.
    pub max_residual: f64,
}

/// The magneto-optical response of a collinear open-shell reference over a
/// list of frequencies.
#[derive(Clone, Debug)]
pub struct MagnetoOptical {
    /// One entry per requested `ω`, in the order given.
    pub at: Vec<MagnetoOpticalAtFrequency>,
    /// The lowest UHF-RPA excitation (Eh) every `ω` was checked against.
    pub lowest_excitation: f64,
    /// `S = (N_α − N_β)/2`.
    pub spin: f64,
    pub alpha_electrons: usize,
    pub beta_electrons: usize,
    /// The operator, with `ζ`'s provenance and limitation.
    pub operator: SpinOrbitOperator,
    /// Every solve converged.
    pub converged: bool,
    /// Model statements and solver lines, verbatim.
    pub warnings: Vec<String>,
}

/// `Tr(X Y) = Σ_pq X_pq Y_qp`.
fn trace_of_product(x: &Matrix, y: &Matrix) -> Result<f64> {
    x.trace_product(&y.transpose())
}

/// The antisymmetric DC second-order density `A^{(ab)}` of one channel in
/// the MO basis, (33.22)–(33.25): `z[·]` and `d[·]` the channel's `Z` and
/// `D = ωΔ⁻¹Z` amplitudes in the square MO layout (`vo` block only), `fock[·]`
/// its full first-order field Fock in the MO basis, `eps` its orbital
/// energies. The full-matrix products land in the right blocks on their own:
/// a `vo`-only factor projects `𝔉` onto `vv` from the left and onto `oo` from
/// the right.
#[allow(clippy::too_many_arguments)]
fn antisymmetric_dc_density(
    z: &[Matrix; 3],
    d: &[Matrix; 3],
    fock: &[Matrix; 3],
    eps: &[f64],
    occupied: &[usize],
    virtuals: &[usize],
    a: usize,
    b: usize,
) -> Result<Matrix> {
    // vv: −(Z_a D_bᵀ + D_a Z_bᵀ − Z_b D_aᵀ − D_b Z_aᵀ).
    let mut out = z[a].mul(&d[b].transpose())?;
    out.add_assign(&d[a].mul(&z[b].transpose())?)?;
    out.add_scaled_assign(&z[b].mul(&d[a].transpose())?, -1.0)?;
    out.add_scaled_assign(&d[b].mul(&z[a].transpose())?, -1.0)?;
    // oo: −(Z_aᵀ D_b + D_aᵀ Z_b − Z_bᵀ D_a − D_bᵀ Z_a).
    out.add_assign(&z[a].transpose().mul(&d[b])?)?;
    out.add_assign(&d[a].transpose().mul(&z[b])?)?;
    out.add_scaled_assign(&z[b].transpose().mul(&d[a])?, -1.0)?;
    out.add_scaled_assign(&d[b].transpose().mul(&z[a])?, -1.0)?;
    let mut out = out.scaled(-1.0);
    // vo: (ε_a − ε_i) U_−,ai = −[𝔉^a D_b − 𝔉^b D_a]_ai + [D_b 𝔉^a − D_a 𝔉^b]_ai.
    let mut rhs = fock[a].mul(&d[b])?.scaled(-1.0);
    rhs.add_assign(&fock[b].mul(&d[a])?)?;
    rhs.add_assign(&d[b].mul(&fock[a])?)?;
    rhs.add_scaled_assign(&d[a].mul(&fock[b])?, -1.0)?;
    for &v in virtuals {
        for &i in occupied {
            let gap = eps[v] - eps[i];
            if !(gap > 0.0) || !gap.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "magneto-optical response: the orbital-energy gap of the pair {i} -> {v} is \
                     {gap} Eh; the antisymmetric DC sector divides by it"
                )));
            }
            let u = rhs[(v, i)] / gap;
            out[(v, i)] = u;
            out[(i, v)] = -u;
        }
    }
    Ok(out)
}

/// `Λ^k` in one channel's MO basis: `Tr(Λ · C A_MO Cᵀ) = Tr((CᵀΛC) · A_MO)`.
fn lambda_in_mo_basis(lambda: &[Matrix; 3], c: &Matrix) -> Result<[Matrix; 3]> {
    let ct = c.transpose();
    let mut out: Vec<Matrix> = Vec::with_capacity(3);
    for l in lambda {
        out.push(ct.mul(l)?.mul(c)?);
    }
    out.try_into().map_err(|_| {
        GxtbError::InvalidInput(
            "magneto-optical response: three Lambda^k blocks were expected".to_string(),
        )
    })
}

/// The magneto-optical response (the magneto-optical response, module docs) at every `ω` of
/// `omegas` (Eh, each below the lowest UHF-RPA excitation).
///
/// # Errors
/// A closed-shell (restricted) reference or an unrestricted reference with
/// `N_α = N_β` (no net spin: the first-order-in-`ζ` antisymmetric response is
/// a structural zero), a k-point stack, a Fermi-smeared reference, a `ζ`
/// source that does not cover every `l ≥ 1` shell, a non-finite or negative
/// `ω`, an `ω` at or above the lowest excitation or inside its near-resonant
/// window (as `α(ω)` refuses), and everything the paired solves refuse.
pub fn magneto_optical_response(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    zeta: &ZetaModel,
    omegas: &[f64],
    dynamic: &DynamicPolarizabilityOptions,
    config: &ResponseSolverConfig,
) -> Result<MagnetoOptical> {
    config.validate()?;
    dynamic.validate()?;
    if generated.kpoint_bands.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the magneto-optical response on a k-point stack (the per-spin paired \
                      field response and the on-site spin-orbit operator are Gamma / molecular \
                      objects here)"
                .to_string(),
            stage: "k-point spin-orbit coupling (design section 8.7)".to_string(),
        });
    }
    let (n_alpha, n_beta) = match (
        generated.electronic_state.alpha_electron_count,
        generated.electronic_state.beta_electron_count,
    ) {
        (Some(a), Some(b)) if generated.unrestricted_scf.is_some() => (a, b),
        _ => {
            return Err(GxtbError::InvalidInput(
                "the magneto-optical response needs a SPIN-POLARIZED reference (a collinear \
                 open shell): on a closed-shell singlet the antisymmetric part of alpha(omega) \
                 is a structural zero by time reversal, and its first-order-in-zeta correction \
                 has no spin to act on. Converge the state with a spin multiplicity above 1 \
                 (--uhf N) and ask again"
                    .to_string(),
            ));
        }
    };
    if n_alpha == n_beta {
        return Err(GxtbError::InvalidInput(
            "the magneto-optical response needs a net spin: this unrestricted reference has \
             N_alpha = N_beta, so the first-order-in-zeta antisymmetric polarizability is a \
             structural zero"
                .to_string(),
        ));
    }
    if omegas.is_empty() {
        return Err(GxtbError::InvalidInput(
            "the magneto-optical response needs at least one frequency".to_string(),
        ));
    }
    for &omega in omegas {
        if !omega.is_finite() || omega < 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "the magneto-optical response needs finite non-negative frequencies, got \
                 {omega} Eh (the tensor is odd in omega: ask for +omega and negate)"
            )));
        }
    }
    let spin = (n_alpha as f64 - n_beta as f64) / 2.0;
    let operator = spin_orbit_operator(&generated.scc_potential, zeta)?;
    let lambda = spin_orbit_lambda(&operator)?;

    // The resonance test BEFORE any solve, the way alpha(omega) makes it.
    let spectrum = rpa_field_spectrum(generated, options, 1, dynamic)?;
    let omega_1 = *spectrum.omegas.first().ok_or_else(|| {
        GxtbError::InvalidInput(
            "magneto-optical response: the UHF-RPA spectrum returned no root, so there is \
             nothing to test the frequencies against"
                .to_string(),
        )
    })?;
    for &omega in omegas {
        if omega > 0.0 && (omega >= omega_1 || omega_1 - omega < dynamic.near_resonance_window) {
            return Err(GxtbError::InvalidInput(format!(
                "magneto-optical response at omega = {omega:.6} Eh: the lowest UHF-RPA \
                 excitation is omega_1 = {omega_1:.6} Eh and the paired operator is \
                 indefinite at or above it (near-resonant window {:.3e} Eh); the undamped \
                 response has no absorptive part there and this formulation is not the \
                 physical answer — refusing rather than returning a large number",
                dynamic.near_resonance_window
            )));
        }
    }

    let mut warnings: Vec<String> = vec![format!(
        "MODEL [magneto-optical] alpha^MO_ab,k(omega) = -sum_sigma s_sigma Tr(Lambda^k \
         A^(ab),sigma), the a<->b-odd part of d alpha_ab(omega)/d lambda_k on the collinear \
         open-shell reference (1/2 [alpha_ab - alpha_ba] = i alpha^MO at first order in the \
         spin-orbit coupling; S = {spin}). A^(ab) is the ANTISYMMETRIC DC second-order \
         density of the two fields at -omega and +omega, bilinear in Z and the odd half \
         D = omega Delta^-1 Z of the Casida response, algebraic under the crate's TD \
         convention A - B = Delta (no anti-Hermitian exchange in the dynamic response; the \
         static magnetic sector's K_anti is a different Hamiltonian, theory OPEN 15.8(a)). \
         INCLUDED: the coupled paired TD-HF response of both channels and the on-site \
         zeta L.S to first order. OMITTED: the relativistic mass and diamagnetic gauge \
         corrections, second-order spin-orbit terms, nuclear / local-field contributions \
         and the bulk conversion to a rotation angle. ORACLE-GATED (the spinor dynamic polarizability): the \
         Richardson zeta-difference of the antisymmetric alpha(omega) of the spin-orbit \
         spinor state on the same TD-convention functional (theory 32) reproduces this \
         tensor to 5.2e-10 on 2.665e-3 (water cation, omega = 0.02 Eh); structural gates: \
         zero at omega = 0, odd in omega, odd in a<->b, zero on a closed shell, linear in \
         zeta, covariant, the O(omega) law. zeta provenance: {}. {} [experimental]",
        operator.parameters.provenance(),
        operator.parameters.limitation()
    )];
    let mut converged = true;
    let mut at: Vec<MagnetoOpticalAtFrequency> = Vec::with_capacity(omegas.len());
    for &omega in omegas {
        let legs: UnrestrictedDynamicLegs =
            unrestricted_dynamic_legs(generated, options, config, omega)?;
        converged &= legs.converged;
        for line in &legs.warnings {
            if !warnings.contains(line) {
                warnings.push(line.clone());
            }
        }
        let mut tensor = [[[0.0_f64; 3]; 3]; 3];
        for (s, sign) in [(0usize, 1.0_f64), (1usize, -1.0_f64)] {
            let channel = &legs.channels[s];
            let eps = &channel.orbital_energies;
            let occupied = &channel.occupied;
            let virtuals = &channel.virtuals;
            // D = ω Δ⁻¹ Z, elementwise on the vo block (exactly zero at ω = 0).
            let d: [Matrix; 3] = std::array::from_fn(|axis| {
                let mut out = Matrix::zeros(eps.len(), eps.len());
                for &v in virtuals.iter() {
                    for &i in occupied.iter() {
                        out[(v, i)] = omega * channel.z[axis][(v, i)] / (eps[v] - eps[i]);
                    }
                }
                out
            });
            let lambda_mo = lambda_in_mo_basis(&lambda, &channel.orbital_coefficients)?;
            for a in 0..3 {
                for b in 0..3 {
                    let density = antisymmetric_dc_density(
                        &channel.z,
                        &d,
                        &channel.fock_mo,
                        eps,
                        occupied,
                        virtuals,
                        a,
                        b,
                    )?;
                    for k in 0..3 {
                        tensor[a][b][k] -= sign * trace_of_product(&lambda_mo[k], &density)?;
                    }
                }
            }
        }
        let mut scale = 0.0_f64;
        let mut defect = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for k in 0..3 {
                    if !tensor[a][b][k].is_finite() {
                        return Err(GxtbError::InvalidInput(format!(
                            "magneto-optical response at omega = {omega} Eh: alpha^MO[{a}][{b}]\
                             [{k}] = {} is not finite; refusing to return the tensor",
                            tensor[a][b][k]
                        )));
                    }
                    scale = scale.max(tensor[a][b][k].abs());
                    defect = defect.max((tensor[a][b][k] + tensor[b][a][k]).abs());
                }
            }
        }
        let vector: [[f64; 3]; 3] = std::array::from_fn(|c| {
            std::array::from_fn(|k| {
                let (a, b) = ((c + 1) % 3, (c + 2) % 3);
                0.5 * (tensor[a][b][k] - tensor[b][a][k])
            })
        });
        at.push(MagnetoOpticalAtFrequency {
            omega,
            tensor,
            vector,
            scale,
            antisymmetry_defect: if scale > 0.0 { defect / scale } else { 0.0 },
            converged: legs.converged,
            max_residual: legs.max_residual,
        });
    }
    if !converged {
        warnings.push(
            "WARNING [magneto-optical] a paired field solve did not converge; the tensors are \
             reported with converged = false"
                .to_string(),
        );
    }
    Ok(MagnetoOptical {
        at,
        lowest_excitation: omega_1,
        spin,
        alpha_electrons: n_alpha,
        beta_electrons: n_beta,
        operator,
        converged,
        warnings,
    })
}


#[cfg(test)]
mod orbital_gauge_tests {
    use super::*;

    #[test]
    fn degenerate_occupied_and_virtual_rotations_preserve_the_dc_optical_density() {
        let matrix = |values: [[f64;4];4]| Matrix::from_vec(4,4,values.into_iter().flatten().collect()).unwrap();
        let z_vo = [[[0.2,-0.1],[0.3,0.4]], [[-0.2,0.5],[0.1,-0.3]], [[0.4,0.2],[-0.1,0.25]]];
        let z = z_vo.map(|block| {
            let mut values = [[0.0;4];4];
            for i in 0..2 { for j in 0..2 {values[2+i][j]=block[i][j];}}
            matrix(values)
        });
        let d = z.each_ref().map(|m|m.scaled(1.0/6.0));
        let fock = [
            [[0.1,0.02,0.3,-0.1],[0.02,-0.2,0.15,0.25],[0.3,0.15,0.4,0.05],[-0.1,0.25,0.05,-0.3]],
            [[-0.1,0.03,-0.2,0.4],[0.03,0.25,0.1,-0.15],[-0.2,0.1,0.35,0.04],[0.4,-0.15,0.04,-0.2]],
            [[0.15,-0.02,0.1,0.05],[-0.02,-0.1,-0.3,0.2],[0.1,-0.3,0.15,-0.06],[0.05,0.2,-0.06,0.05]],
        ].map(matrix);
        let skew = |terms: &[(usize,usize,f64)]| {
            let mut result = Matrix::zeros(4,4);
            for &(i,j,v) in terms {result[(i,j)]=v; result[(j,i)]=-v;}
            result
        };
        let lambda = [
            skew(&[(0,1,0.01),(0,2,0.03),(1,3,-0.02),(2,3,0.04)]),
            skew(&[(0,3,0.02),(1,2,0.05),(2,3,-0.01)]),
            skew(&[(0,1,-0.03),(0,2,0.01),(1,3,0.04)]),
        ];
        let u = matrix([[0.6,-0.8,0.0,0.0],[0.8,0.6,0.0,0.0],
                        [0.0,0.0,5.0/13.0,-12.0/13.0],[0.0,0.0,12.0/13.0,5.0/13.0]]);
        let changed = |m: &Matrix|u.transpose().mul(m).unwrap().mul(&u).unwrap();
        let zu = z.each_ref().map(changed);
        let du = d.each_ref().map(changed);
        let fu = fock.each_ref().map(changed);
        let lu = lambda_in_mo_basis(&lambda,&u).unwrap();
        let energies=[-0.25,-0.25,0.5,0.5];
        let mut density_error=0.0_f64;
        let mut trace_error=0.0_f64;
        let mut witness=0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                let original=antisymmetric_dc_density(&z,&d,&fock,&energies,&[0,1],&[2,3],a,b).unwrap();
                let rotated=antisymmetric_dc_density(&zu,&du,&fu,&energies,&[0,1],&[2,3],a,b).unwrap();
                let returned=u.mul(&rotated).unwrap().mul(&u.transpose()).unwrap();
                density_error=density_error.max(returned.sub(&original).unwrap().max_abs());
                for value in [&original,&rotated] {
                    let mut symmetric=value.clone();
                    symmetric.add_assign(&value.transpose()).unwrap();
                    assert!(symmetric.max_abs()<3.0e-13);
                }
                for k in 0..3 {
                    let reference=trace_of_product(&lambda[k],&original).unwrap();
                    let actual=trace_of_product(&lu[k],&rotated).unwrap();
                    trace_error=trace_error.max((actual-reference).abs());
                    witness=witness.max(reference.abs());
                }
                if (a,b)==(0,1) {assert!(original.max_abs()>0.05);}
            }
        }
        println!("magneto-optical DC orbital-gauge density {density_error:.3e}, trace {trace_error:.3e}, signal {witness:.3e}");
        assert!(density_error<3.0e-13 && trace_error<1.0e-13 && witness>1.0e-3);
    }
}
