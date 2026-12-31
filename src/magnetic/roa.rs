// This file is part of gxtb-rs.
//! Raman optical activity (Raman optical activity, theory §27): the nuclear derivatives
//! of the three length-gauge response tensors at the laser frequency `ω` —
//! `∂α/∂R`, `∂G′/∂R`, `∂A/∂R` — from the `(R, F(ω))` second order WITH its
//! odd sector, projected on the analytic Hessian's normal modes and folded
//! into Barron's invariants and circular intensity differentials.
//! The optical tensor and vibrational derivative definitions follow
//! [Barron and Buckingham](https://doi.org/10.1080/00268977100101091).
//!
//! # The route
//!
//! Every tensor is a first-order contraction of the paired field legs
//! (27.2): `α_ab = −⟨r_b, Π_Z^a⟩`, `A_{a,bc} = −⟨q_bc, Π_Z^a⟩`, `G′_ab =
//! −(1/2)⟨L_b, Π_D^a⟩`, with `Π_Z^a` the even (cos) and `Π_D^a` the odd (sin)
//! first-order densities of the perturbation `+r_a cos ωt`. A nuclear
//! derivative is therefore a SECOND-order object contracted with a property
//! operator, never a third-order energy derivative:
//!
//! ```text
//!   ∂_R α_ab   = −⟨∂_R r_b, Π_Z^a⟩  − ⟨r_b,  P^{(Ra)}⟩,
//!   ∂_R A_abc  = −⟨∂_R q_bc, Π_Z^a⟩ − ⟨q_bc, P^{(Ra)}⟩,
//!   ∂_R G′_ab  = −(1/2)[ ⟨∂_R L_b, Π_D^a⟩ + ⟨L_b, Π_D^{(Ra)}⟩ ],       (27.3)
//! ```
//!
//! where `P^{(Ra)}` is the even second-order density of
//! [`crate::response::second_order::second_order_pair_response_static_dynamic`]
//! — the paired solve at the shifted operator with the odd source line of
//! (27.8) that the plain frequency-shifted route lacks — and `Π_D^{(Ra)}` the
//! odd second-order density (27.10) built from its odd rotation. The
//! integral derivatives from [`crate::magnetic::moment_geometry`] include the
//! q-vSZP coefficient response. The electric dipole uses the same coordinate
//! origin as [`fn@super::optical_activity`]. The quadrupole and angular momentum
//! use the specified gauge origin.
//!
//! # Invariants (27.11)–(27.12)
//!
//! Per mode `p`, from the derivatives along the mass-weighted normal
//! coordinate (`Σ_i ∂T/∂R_i · l_{p,i}/√m_i`, exactly as
//! [`crate::vibrational`] contracts `∂α/∂R`): `α²`, `β(α)²`, `αG′`,
//! `β(G′)²`, `β(A)²` and the four CIDs `Δ(0°)`, `Δ(180°)`, `Δ_x(90°)`,
//! `Δ_z(90°)` of Barron (2004, §7.3). On an achiral molecule the three ROA
//! invariants are structural zeros (gated on water); the sign of a CID is
//! the sign of the enantiomer.
//!
//! # What is and is not claimed
//!
//! The length gauge about an explicit origin: the per-mode invariants are
//! origin dependent in a finite basis (MEASURED for a 1-bohr shift, as §26
//! measures it for `G′`); no London phase. `α` here is the exact-dipole
//! `alpha_length` of §26, not the model field-coupling polarizability of
//! `response::raman`, because ROA mixes `α` with `G′` and `A` in ONE
//! pseudoscalar and the three must be the same operator family. g-xTB is
//! ground-state parameterized: the shapes and signs are its honest linear
//! response, the magnitudes are not calibrated (`[experimental]`).
//!
//! Gates: the analytic derivatives against Richardson-arbitrated central
//! differences of [`fn@crate::magnetic::optical_activity`] along nuclear
//! coordinates of the chiral H₂O₂ (every component, ratio window `[3.5,
//! 4.5]` above the noise floor); the AO contractions against §26's `vo`
//! sums at the reference (an identity); the achiral zero on water; the
//! origin dependence measured.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf_uhf::SpinPair;
use crate::hessian::{RigidBodyTreatment, atomic_mass, harmonic_modes};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::magnetic::giao::{
    DIPOLE_POWERS, MomentOrigin, SECOND_POWERS, SPEED_OF_LIGHT_AU, angular_momentum_matrices,
    levi_civita,
};
use crate::magnetic::moment_geometry::{
    angular_momentum_geometry_derivatives, moment_geometry_derivatives,
    second_moment_blocks_from_powers, traceless_from_second_moments, traceless_quadrupole_matrices,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::assembly_2np1::{
    UnrestrictedFieldParts, field_first_order_legs_unrestricted, nuclear_first_order_legs,
    nuclear_first_order_legs_unrestricted, restricted_system,
};
use crate::response::dipole::ao_dipole_matrices;
use crate::response::dynamic_hyperpolarizability::field_leg_at_frequency;
use crate::response::dynamic_polarizability::{
    DynamicPolarizabilityOptions, UnrestrictedPaired, frequency_shift_scale, rpa_field_spectrum,
};
use crate::response::kernel_jet::FrozenKernelJet;
use crate::response::perturbation::{
    AoBlocks, FrozenJet, JetFrozenAdapter, PerturbationId, Provenance, ResponseContext,
};
use crate::response::second_order::{
    FrozenPair, FrozenPairUnrestricted, second_order_pair_response_static_dynamic,
    second_order_pair_response_unrestricted_static_dynamic,
};
use crate::response::solver::ResponseReport;
use crate::response::solver_config::ResponseSolverConfig;

/// The three tensors at the reference geometry and their Cartesian nuclear
/// derivatives at one laser frequency (theory §27.1–§27.3).
#[derive(Clone, Debug)]
pub struct RoaTensorDerivatives {
    /// The laser frequency (Eh).
    pub omega: f64,
    /// The gauge origin `O` (bohr) of `L` and of the quadrupole.
    pub origin: [f64; 3],
    /// The lowest RPA excitation the frequency was validated against (Eh).
    pub lowest_excitation: f64,
    /// `α_ab(ω)` (length gauge), `[a][b]`.
    pub alpha: [[f64; 3]; 3],
    /// `G′_ab(ω)` in the ROA convention with magnetic dipole -L/2, `[electric a][magnetic b]`.
    pub g_prime: [[f64; 3]; 3],
    /// `A_{a,bc}(ω)`, `[a][b][c]`.
    pub dipole_quadrupole: [[[f64; 3]; 3]; 3],
    /// `∂α_ab/∂R_κ` per Cartesian coordinate `κ = 3·atom + axis`.
    pub dalpha_dr: Vec<[[f64; 3]; 3]>,
    /// `∂G′_ab/∂R_κ`.
    pub dg_prime_dr: Vec<[[f64; 3]; 3]>,
    /// `∂A_{a,bc}/∂R_κ`.
    pub ddipole_quadrupole_dr: Vec<[[[f64; 3]; 3]; 3]>,
    /// Every solve converged (the `3N` static legs, the three dynamic legs,
    /// the `9N` static–dynamic pairs).
    pub converged: bool,
    /// The worst residual over those solves.
    pub max_residual: f64,
    /// The design §2.2 report lines.
    pub warnings: Vec<String>,
}

/// One normal mode's ROA record (theory §27.4).
#[derive(Clone, Debug)]
pub struct RoaMode {
    /// Harmonic frequency, cm⁻¹ (negative = imaginary).
    pub frequency_cm: f64,
    /// A rigid translation/rotation of the Eckart-projected subspace.
    pub rigid_body: bool,
    /// `∂α/∂Q_p` (a.u. per mass-weighted normal coordinate).
    pub alpha_q: [[f64; 3]; 3],
    /// `∂G′/∂Q_p`.
    pub g_prime_q: [[f64; 3]; 3],
    /// `∂A/∂Q_p`.
    pub dipole_quadrupole_q: [[[f64; 3]; 3]; 3],
    /// `α² = (1/9) α_aa α_bb` of the derivatives.
    pub alpha_squared: f64,
    /// `β(α)² = ½(3 α_ab α_ab − α_aa α_bb)`.
    pub beta_alpha_squared: f64,
    /// `αG′ = (1/9) α_aa G′_bb`.
    pub alpha_g: f64,
    /// `β(G′)² = ½(3 α_ab G′_ab − α_aa G′_bb)`.
    pub beta_g_squared: f64,
    /// `β(A)² = ½ ω α_ab ε_acd A_{c,db}`.
    pub beta_a_squared: f64,
    /// `45 α² + 7 β(α)²` — the Raman activity in atomic units (the
    /// backscattering and forward denominators).
    pub raman_activity: f64,
    /// `8 [3 β(G′)² + β(A)²] / c` — the backscattered `I^R − I^L` numerator
    /// in atomic units.
    pub roa_backward: f64,
    /// `Δ(0°)` of (27.12).
    pub cid_forward: f64,
    /// `Δ(180°)`.
    pub cid_backward: f64,
    /// `Δ_x(90°)` (polarized).
    pub cid_polarized_90: f64,
    /// `Δ_z(90°)` (depolarized).
    pub cid_depolarized_90: f64,
}

/// The whole ROA record at one laser frequency.
#[derive(Clone, Debug)]
pub struct RamanOpticalActivity {
    /// The laser frequency (Eh).
    pub omega: f64,
    /// The gauge origin (bohr).
    pub origin: [f64; 3],
    /// The lowest RPA excitation (Eh).
    pub lowest_excitation: f64,
    /// All `3N` modes, ascending frequency, rigid-body ones flagged.
    pub modes: Vec<RoaMode>,
    /// The Cartesian tensors and derivatives the modes were contracted from.
    pub derivatives: RoaTensorDerivatives,
    /// The analytic Hessian's own design §2.2 verdict.
    pub hessian_converged: bool,
    /// Every solve converged (the Hessian's and the response ones).
    pub converged: bool,
    /// The worst response residual.
    pub max_residual: f64,
    /// The design §2.2 report lines.
    pub warnings: Vec<String>,
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("Raman optical activity needs {what}"))
}

/// `Σ_μν a_μν b_μν`.
fn frobenius(a: &Matrix, b: &Matrix) -> f64 {
    let mut sum = 0.0;
    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            sum += a[(r, c)] * b[(r, c)];
        }
    }
    sum
}

/// `M f` for the diagonal occupation `f`.
fn scale_columns(m: &Matrix, f: &[f64]) -> Matrix {
    let mut out = m.clone();
    for r in 0..out.nrows() {
        for c in 0..out.ncols() {
            out[(r, c)] *= f[c];
        }
    }
    out
}

/// `C X Cᵀ`.
fn to_ao(coefficients: &Matrix, core: &Matrix) -> Result<Matrix> {
    coefficients.mul(core)?.mul(&coefficients.transpose())
}

/// `Π_D = C(D̂ f − f D̂ᵀ)Cᵀ` — the odd first-order density (27.2).
fn odd_density(coefficients: &Matrix, occupations: &[f64], d_hat: &Matrix) -> Result<Matrix> {
    let df = scale_columns(d_hat, occupations);
    let mut core = df.clone();
    core.add_scaled_assign(&df.transpose(), -1.0)?;
    to_ao(coefficients, &core)
}

/// `Π_D^{(Ra)} = C[Û_D f − f Û_Dᵀ − U^R f D̂ᵀ + D̂ f U^{Rᵀ}]Cᵀ` (27.10).
fn odd_second_order_density(
    coefficients: &Matrix,
    occupations: &[f64],
    odd_rotation: &Matrix,
    static_rotation: &Matrix,
    d_hat: &Matrix,
) -> Result<Matrix> {
    // X − Xᵀ with X = Û_D f − U^R f D̂ᵀ.
    let mut x = scale_columns(odd_rotation, occupations);
    let y = scale_columns(static_rotation, occupations).mul(&d_hat.transpose())?;
    x.add_scaled_assign(&y, -1.0)?;
    let mut core = x.clone();
    core.add_scaled_assign(&x.transpose(), -1.0)?;
    to_ao(coefficients, &core)
}

struct RoaOperators {
    dipole: [Matrix; 3],
    quadrupole: [[Matrix; 3]; 3],
    angular: [Matrix; 3],
    dmom: Vec<Vec<Matrix>>,
    dsec: Vec<[[Matrix; 3]; 3]>,
    dang: Vec<[Matrix; 3]>,
}

/// The three tensors and their Cartesian nuclear derivatives at `omega`
/// (theory §27.1–§27.3) for a restricted or collinear UHF molecule.
///
/// # Errors
/// A periodic cell, a non-positive or
/// non-finite `omega`, a non-finite origin, an `omega` at or above the
/// lowest RPA excitation or inside its near-resonant window, and everything
/// the static legs, the paired dynamic legs, the kernel Jet and the
/// static–dynamic pair solves refuse.
#[allow(clippy::too_many_arguments)]
pub fn roa_tensor_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    omega: f64,
    origin: [f64; 3],
    dynamic: &DynamicPolarizabilityOptions,
    config: &ResponseSolverConfig,
) -> Result<RoaTensorDerivatives> {
    options.refuse_moving_shifts("Raman optical activity")?;
    config.validate()?;
    dynamic.validate()?;
    if molecule.cell().is_some() || generated.scc_potential.molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "Raman optical activity is molecular: its electric dipole r, quadrupole and angular \
             momentum L about a point are not periodic operators"
                .to_string(),
        ));
    }
    if !omega.is_finite() || omega <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "Raman optical activity needs a finite POSITIVE laser frequency (Eh), got {omega} \
             (G' and beta(A)^2 are odd in omega and vanish at zero)"
        )));
    }
    if origin.iter().any(|o| !o.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "the ROA gauge origin must be finite, got {origin:?}"
        )));
    }
    let nat = molecule.len();
    if nat != generated.scc_potential.molecule.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "Raman optical activity: the molecule and the state".to_string(),
            expected: format!("{nat} atoms"),
            actual: format!("{} atoms", generated.scc_potential.molecule.len()),
        });
    }
    let ndof = 3 * nat;
    // The resonance test BEFORE any solve, as alpha(omega) and G'(omega) make it.
    let spectrum = rpa_field_spectrum(generated, options, 1, dynamic)?;
    let omega_1 = *spectrum
        .omegas
        .first()
        .ok_or_else(|| missing("an RPA root to test the frequency against"))?;
    if omega >= omega_1 || omega_1 - omega < dynamic.near_resonance_window {
        return Err(GxtbError::InvalidInput(format!(
            "Raman optical activity at omega = {omega:.6} Eh: the lowest RPA excitation is \
             omega_1 = {omega_1:.6} Eh and the paired operator is indefinite at or above it \
             (near-resonant window {:.3e} Eh); the undamped response is not the physical \
             answer there — refusing",
            dynamic.near_resonance_window
        )));
    }

    // Use the same electric dipole as the undifferentiated optical response.
    // Shifting raw AO moments introduces a term proportional to the raw
    // overlap, whose diagonal differs from the SCF metric by its regularizer.
    let operators = {
        let potential = &generated.scc_potential;
        let dipole = ao_dipole_matrices(potential)?;
        let quadrupole = traceless_quadrupole_matrices(potential, origin)?;
        let angular = angular_momentum_matrices(potential, MomentOrigin::Global(origin))?;
        let (options_local, basis_cn) =
            crate::hessian::fock_geometry::qvszp_moment_response_drivers(
                calculator, molecule, options,
            )?;
        let dmom = moment_geometry_derivatives(
            potential,
            &options_local,
            &basis_cn,
            [0.0; 3],
            &DIPOLE_POWERS,
        )?;
        let dsec_raw = moment_geometry_derivatives(
            potential,
            &options_local,
            &basis_cn,
            origin,
            &SECOND_POWERS,
        )?;
        let dsec: Vec<[[Matrix; 3]; 3]> = dsec_raw
            .iter()
            .map(|blocks| traceless_from_second_moments(&second_moment_blocks_from_powers(blocks)))
            .collect::<Result<_>>()?;
        let dang =
            angular_momentum_geometry_derivatives(potential, &options_local, &basis_cn, origin)?;
        RoaOperators { dipole, quadrupole, angular, dmom, dsec, dang }
    };
    if generated.unrestricted_scf.is_some() {
        return roa_tensor_derivatives_unrestricted(
            calculator, molecule, options, generated, omega, origin, omega_1, &operators, config,
        );
    }
    let RoaOperators { dipole, quadrupole, angular, dmom, dsec, dang } = operators;

    // --- the paired system ---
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
    let eps = propagator.orbital_energies.clone();
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let norb = propagator.num_orbitals();
    let coefficients = propagator.orbital_coefficients.clone();
    let occupations = propagator.occupations.to_vec();

    let mut warnings: Vec<String> = vec![format!(
        "MODEL [roa] Raman optical activity (Raman optical activity, theory 27): dalpha/dR, dG'/dR and \
         dA/dR at the laser frequency omega = {omega:.6} Eh from the (R, F(omega)) second order \
         WITH its odd sector (the closed-form sin equation 27.7 and the source line 27.8 the \
         frequency-shifted static route lacks), contracted with the length-gauge r, the \
         traceless quadrupole and orbital magnetic dipole -L/2 about O = ({:.6}, {:.6}, {:.6}) bohr, integral geometry \
         derivatives with the q-vSZP coefficient response. Length gauge: the per-mode invariants \
         are origin dependent in a finite basis (measured), no London phase. [experimental] \
         g-xTB is ground-state parameterized; signs and shapes are its honest linear response, \
         magnitudes are not calibrated",
        origin[0], origin[1], origin[2]
    )];
    let push_warning = |warnings: &mut Vec<String>, line: String| {
        if !warnings.contains(&line) {
            warnings.push(line);
        }
    };
    let mut converged = true;
    let mut max_residual = 0.0f64;

    // --- the three dynamic legs and their odd halves ---
    let mut dyn_legs = Vec::with_capacity(3);
    let mut d_hat = Vec::with_capacity(3);
    let mut pi_d = Vec::with_capacity(3);
    for a in 0..3 {
        let (leg, (ok, residual, lines)) = field_leg_at_frequency(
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
        converged &= ok;
        max_residual = max_residual.max(residual);
        for line in lines {
            push_warning(&mut warnings, line);
        }
        let mut d_a = Matrix::zeros(norb, norb);
        for &v in &virtuals {
            for &i in &occupied {
                let gap = eps[v] - eps[i];
                if !(gap > 0.0) || !gap.is_finite() {
                    return Err(GxtbError::InvalidInput(format!(
                        "Raman optical activity: the orbital-energy gap {i} -> {v} is {gap} Eh; \
                         the odd half D divides by it"
                    )));
                }
                d_a[(v, i)] = omega * leg.rotation[(v, i)] / gap;
            }
        }
        pi_d.push(odd_density(&coefficients, &occupations, &d_a)?);
        d_hat.push(d_a);
        dyn_legs.push(leg);
    }
    // The ROA invariants use the atomic-unit orbital magnetic dipole -L/2.
    // The radiation factor 1/c enters the observable in mode_record.
    let g_scale = -0.5;
    let mut alpha = [[0.0f64; 3]; 3];
    let mut g_prime = [[0.0f64; 3]; 3];
    let mut dipole_quadrupole = [[[0.0f64; 3]; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            alpha[a][b] = -frobenius(&dipole[b], &dyn_legs[a].density);
            g_prime[a][b] = g_scale * frobenius(&angular[b], &pi_d[a]);
            for c in 0..3 {
                dipole_quadrupole[a][b][c] = -frobenius(&quadrupole[b][c], &dyn_legs[a].density);
            }
        }
    }

    // --- the 3N static legs ---
    let (static_legs, status) = nuclear_first_order_legs(
        calculator,
        molecule,
        options,
        generated,
        &propagator,
        &system,
        config,
    )?;
    if static_legs.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "Raman optical activity: the nuclear legs".to_string(),
            expected: format!("{ndof}"),
            actual: format!("{}", static_legs.len()),
        });
    }
    converged &= status.converged;
    max_residual = max_residual.max(status.max_residual);

    // --- phase 1: the frozen objects of every (R, r_a) pair through the Jet
    // (immutable state): F^{(Ra)}_frozen = d r_a/dR (the perturbation is the
    // exact dipole, density independent, so F^{(a)}_P[P^R] = 0 and
    // S^{(Ra)} = 0), and F^{(R)}_P[Pi_Z^a] from the kernel Jet ---
    let density = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| missing("the converged density"))?;
    let frozen: Vec<Vec<FrozenPair>> = {
        let context = ResponseContext {
            calculator,
            molecule,
            options,
            state: &*generated,
            density: &density,
        };
        let adapter = JetFrozenAdapter::new(&context);
        let mut out = Vec::with_capacity(ndof);
        for coordinate in 0..ndof {
            let mut row = Vec::with_capacity(3);
            for a in 0..3 {
                let id = PerturbationId::NuclearDisplacement {
                    atom: coordinate / 3,
                    axis: coordinate % 3,
                    q: [0.0; 3],
                };
                let fock_p =
                    adapter.fock_p(&[id], &[&AoBlocks::Molecular(dyn_legs[a].density.clone())])?;
                fock_p
                    .provenance
                    .require_analytic("Raman optical activity: F^(R)_P[Pi_Z^a]")?;
                row.push(FrozenPair {
                    fock: Some(dmom[coordinate][a].clone()),
                    overlap: None,
                    fock_p_a: Some(fock_p.value.as_molecular()?.clone()),
                    fock_p_b: None,
                    provenance: Provenance::Analytic,
                });
            }
            out.push(row);
        }
        out
    };

    // --- phase 2: the 9N static-dynamic pairs and the contractions ---
    let mut dalpha_dr = vec![[[0.0f64; 3]; 3]; ndof];
    let mut dg_prime_dr = vec![[[0.0f64; 3]; 3]; ndof];
    let mut ddipole_quadrupole_dr = vec![[[[0.0f64; 3]; 3]; 3]; ndof];
    for coordinate in 0..ndof {
        for a in 0..3 {
            let pair = second_order_pair_response_static_dynamic(
                generated,
                options,
                config,
                &propagator,
                &system,
                &static_legs[coordinate],
                &dyn_legs[a],
                &frozen[coordinate][a],
                (omega, &sc, &sc_t, &scale),
                &d_hat[a],
            )?;
            converged &= pair.even.report.converged;
            max_residual = max_residual.max(pair.even.report.max_residual);
            for line in &pair.even.report.warnings {
                push_warning(&mut warnings, line.clone());
            }
            let pi_d_ra = odd_second_order_density(
                &coefficients,
                &occupations,
                &pair.odd_rotation,
                &static_legs[coordinate].rotation,
                &d_hat[a],
            )?;
            for b in 0..3 {
                dalpha_dr[coordinate][a][b] =
                    -(frobenius(&dmom[coordinate][b], &dyn_legs[a].density)
                        + frobenius(&dipole[b], &pair.even.p_ab));
                dg_prime_dr[coordinate][a][b] = g_scale
                    * (frobenius(&dang[coordinate][b], &pi_d[a])
                        + frobenius(&angular[b], &pi_d_ra));
                for c in 0..3 {
                    ddipole_quadrupole_dr[coordinate][a][b][c] =
                        -(frobenius(&dsec[coordinate][b][c], &dyn_legs[a].density)
                            + frobenius(&quadrupole[b][c], &pair.even.p_ab));
                }
            }
        }
    }
    if !converged {
        push_warning(
            &mut warnings,
            "WARNING [roa] a response solve did not converge; the derivatives are reported with \
             converged = false"
                .to_string(),
        );
    }
    Ok(RoaTensorDerivatives {
        omega,
        origin,
        lowest_excitation: omega_1,
        alpha,
        g_prime,
        dipole_quadrupole,
        dalpha_dr,
        dg_prime_dr,
        ddipole_quadrupole_dr,
        converged,
        max_residual,
        warnings,
    })
}

/// The invariants (27.11) and CIDs (27.12) of one mode's derivative tensors.
fn roa_tensor_derivatives_unrestricted(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    omega: f64,
    origin: [f64; 3],
    lowest_excitation: f64,
    operators: &RoaOperators,
    config: &ResponseSolverConfig,
) -> Result<RoaTensorDerivatives> {
    let RoaOperators { dipole, quadrupole, angular, dmom, dsec, dang } = operators;
    let paired = UnrestrictedPaired::from_state(generated)?;
    let propagators = [&paired.system.alpha, &paired.system.beta];
    let mut rotations = [Vec::with_capacity(3), Vec::with_capacity(3)];
    let mut densities = [Vec::with_capacity(3), Vec::with_capacity(3)];
    let mut report = ResponseReport::new();
    for (axis, source) in dipole.iter().enumerate() {
        let (solution, [alpha, beta]) = paired.solve(
            generated,
            options,
            source,
            omega,
            &format!("ROA electric dipole {axis} at omega={omega:.8} Eh"),
            config,
        )?;
        report.absorb(&solution);
        let density = paired.system.amplitudes_to_ao_densities(&SpinPair {
            alpha: alpha.clone(),
            beta: beta.clone(),
        })?;
        rotations[0].push(alpha);
        rotations[1].push(beta);
        densities[0].push(density.alpha);
        densities[1].push(density.beta);
    }
    let dynamic_legs = field_first_order_legs_unrestricted(
        generated,
        options,
        &paired.system,
        &UnrestrictedFieldParts {
            field_operators: dipole,
            dp_alpha: &densities[0],
            dp_beta: &densities[1],
            u_alpha: &rotations[0],
            u_beta: &rotations[1],
        },
    )?;
    let mut dynamic_odd = Vec::with_capacity(3);
    let mut odd_densities = Vec::with_capacity(3);
    for axis in 0..3 {
        let odd: [Matrix; 2] = std::array::from_fn(|spin| {
            let prop = propagators[spin];
            let mut d = Matrix::zeros(prop.num_orbitals(), prop.num_orbitals());
            for &v in prop.virtuals() {
                for &i in prop.occupied() {
                    let gap = prop.orbital_energies[v] - prop.orbital_energies[i];
                    d[(v, i)] = omega * dynamic_legs[spin][axis].rotation[(v, i)] / gap;
                }
            }
            d
        });
        let spin_density = |spin: usize| {
            let prop = propagators[spin];
            odd_density(&prop.orbital_coefficients, &prop.occupations, &odd[spin])
        };
        odd_densities.push([spin_density(0)?, spin_density(1)?]);
        dynamic_odd.push(odd);
    }

    let mut alpha = [[0.0; 3]; 3];
    let mut g_prime = [[0.0; 3]; 3];
    let mut dipole_quadrupole = [[[0.0; 3]; 3]; 3];
    for spin in 0..2 {
        for a in 0..3 {
            let even = &dynamic_legs[spin][a].density;
            let odd = &odd_densities[a][spin];
            for b in 0..3 {
                alpha[a][b] -= frobenius(&dipole[b], even);
                g_prime[a][b] -= 0.5 * frobenius(&angular[b], odd);
                for c in 0..3 {
                    dipole_quadrupole[a][b][c] -= frobenius(&quadrupole[b][c], even);
                }
            }
        }
    }

    let (static_legs, status) = nuclear_first_order_legs_unrestricted(
        calculator,
        molecule,
        options,
        generated,
        &paired.system,
        &paired.response_system,
        config,
    )?;
    let total_density = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| missing("the total UHF density"))?
        .clone();
    let ndof = 3 * molecule.len();
    let unit_direction = |coordinate: usize| {
        let mut direction = vec![[0.0; 3]; molecule.len()];
        if coordinate < ndof {
            direction[coordinate / 3][coordinate % 3] = 1.0;
        }
        direction
    };
    let mut dalpha_dr = vec![[[0.0; 3]; 3]; ndof];
    let mut dg_prime_dr = vec![[[0.0; 3]; 3]; ndof];
    let mut ddipole_quadrupole_dr = vec![[[[0.0; 3]; 3]; 3]; ndof];
    for first in (0..ndof).step_by(2) {
        let count = (ndof - first).min(2);
        let frozen = {
            let jet = FrozenKernelJet::new(calculator, molecule, options, generated, &total_density);
            let directions = [unit_direction(first), unit_direction(first + 1)];
            let mut frozen = [Vec::with_capacity(3), Vec::with_capacity(3)];
            for a in 0..3 {
                let (alpha, beta) = jet.fock_p_directions_unrestricted(
                    &directions[0],
                    &directions[1],
                    &dynamic_legs[0][a].density,
                    &dynamic_legs[1][a].density,
                )?;
                alpha.provenance.require_analytic("open-shell ROA nuclear kernel derivative")?;
                beta.provenance.require_analytic("open-shell ROA nuclear kernel derivative")?;
                for (index, slot) in [[1, 0], [0, 1]].into_iter().take(count).enumerate() {
                    let dipole_derivative = &dmom[first + index][a];
                    frozen[index].push(FrozenPairUnrestricted {
                        fock: Some([dipole_derivative.clone(), dipole_derivative.clone()]),
                        overlap: None,
                        fock_p_a: Some([
                            alpha.derivative(slot).ok_or_else(|| missing("the alpha nuclear kernel derivative"))?.clone(),
                            beta.derivative(slot).ok_or_else(|| missing("the beta nuclear kernel derivative"))?.clone(),
                        ]),
                        fock_p_b: None,
                        provenance: Provenance::Analytic,
                    });
                }
            }
            frozen
        };
        for (offset, pairs) in frozen.into_iter().take(count).enumerate() {
            let coordinate = first + offset;
            let static_pair = [&static_legs[0][coordinate], &static_legs[1][coordinate]];
            for (a, frozen_pair) in pairs.iter().enumerate() {
                let dynamic_pair = [&dynamic_legs[0][a], &dynamic_legs[1][a]];
                let odd = [&dynamic_odd[a][0], &dynamic_odd[a][1]];
                let pair = second_order_pair_response_unrestricted_static_dynamic(
                    generated,
                    options,
                    config,
                    &paired,
                    static_pair,
                    dynamic_pair,
                    frozen_pair,
                    omega,
                    odd,
                )?;
                report.converged &= pair.even.report.converged;
                report.max_residual = report.max_residual.max(pair.even.report.max_residual);
                report.warnings.extend(pair.even.report.warnings);
                for spin in 0..2 {
                    let prop = propagators[spin];
                    let odd_derivative = odd_second_order_density(
                        &prop.orbital_coefficients,
                        &prop.occupations,
                        &pair.odd_rotation[spin],
                        &static_pair[spin].rotation,
                        odd[spin],
                    )?;
                    let even = &dynamic_pair[spin].density;
                    let even_derivative = &pair.even.p_ab[spin];
                    for b in 0..3 {
                        dalpha_dr[coordinate][a][b] -= frobenius(&dmom[coordinate][b], even)
                            + frobenius(&dipole[b], even_derivative);
                        dg_prime_dr[coordinate][a][b] -= 0.5
                            * (frobenius(&dang[coordinate][b], &odd_densities[a][spin])
                                + frobenius(&angular[b], &odd_derivative));
                        for c in 0..3 {
                            ddipole_quadrupole_dr[coordinate][a][b][c] -=
                                frobenius(&dsec[coordinate][b][c], even)
                                    + frobenius(&quadrupole[b][c], even_derivative);
                        }
                    }
                }
            }
        }
    }
    let mut warnings = vec![format!(
        "MODEL [roa] collinear UHF with coupled electric and nuclear amplitudes and the \
         metric-dependent odd response in each spin channel. Length gauge at origin \
         ({:.6}, {:.6}, {:.6}) bohr. [experimental]",
        origin[0], origin[1], origin[2]
    )];
    for line in report.warnings {
        if !warnings.contains(&line) {
            warnings.push(line);
        }
    }
    Ok(RoaTensorDerivatives {
        omega,
        origin,
        lowest_excitation,
        alpha,
        g_prime,
        dipole_quadrupole,
        dalpha_dr,
        dg_prime_dr,
        ddipole_quadrupole_dr,
        converged: status.converged && report.converged,
        max_residual: status.max_residual.max(report.max_residual),
        warnings,
    })
}

fn mode_record(
    frequency_cm: f64,
    rigid_body: bool,
    omega: f64,
    alpha_q: [[f64; 3]; 3],
    g_prime_q: [[f64; 3]; 3],
    dipole_quadrupole_q: [[[f64; 3]; 3]; 3],
) -> RoaMode {
    let trace_alpha = alpha_q[0][0] + alpha_q[1][1] + alpha_q[2][2];
    let trace_g = g_prime_q[0][0] + g_prime_q[1][1] + g_prime_q[2][2];
    // Pairwise diagonal differences avoid subtracting nearly equal traces
    // for isotropic derivatives. The same bilinear form covers alpha:G'.
    let mut beta_alpha_squared = 0.0;
    let mut beta_g_squared = 0.0;
    let mut aea = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            if a < b {
                let delta = alpha_q[a][a] - alpha_q[b][b];
                beta_alpha_squared += 0.5 * delta * delta;
                beta_g_squared += 0.5 * delta * (g_prime_q[a][a] - g_prime_q[b][b]);
            }
            if a != b {
                beta_alpha_squared += 1.5 * alpha_q[a][b] * alpha_q[a][b];
                beta_g_squared += 1.5 * alpha_q[a][b] * g_prime_q[a][b];
            }
            for c in 0..3 {
                for d in 0..3 {
                    let eps = levi_civita(a, c, d);
                    if eps != 0.0 {
                        aea += alpha_q[a][b] * eps * dipole_quadrupole_q[c][d][b];
                    }
                }
            }
        }
    }
    let alpha_squared = trace_alpha * trace_alpha / 9.0;
    let alpha_g = trace_alpha * trace_g / 9.0;
    let beta_a_squared = 0.5 * omega * aea;
    let raman_activity = 45.0 * alpha_squared + 7.0 * beta_alpha_squared;
    let c = SPEED_OF_LIGHT_AU;
    let roa_backward = 8.0 * (3.0 * beta_g_squared + beta_a_squared) / c;
    let ratio = |numerator: f64, denominator: f64| {
        if denominator != 0.0 {
            numerator / denominator
        } else {
            0.0
        }
    };
    let cid_forward = ratio(
        4.0 * (45.0 * alpha_g + beta_g_squared - beta_a_squared) / c,
        raman_activity,
    );
    let cid_backward = ratio(roa_backward, raman_activity);
    let cid_polarized_90 = ratio(
        2.0 * (45.0 * alpha_g + 7.0 * beta_g_squared + beta_a_squared) / c,
        raman_activity,
    );
    let cid_depolarized_90 = ratio(
        2.0 * (3.0 * beta_g_squared - beta_a_squared) / c,
        3.0 * beta_alpha_squared,
    );
    RoaMode {
        frequency_cm,
        rigid_body,
        alpha_q,
        g_prime_q,
        dipole_quadrupole_q,
        alpha_squared,
        beta_alpha_squared,
        alpha_g,
        beta_g_squared,
        beta_a_squared,
        raman_activity,
        roa_backward,
        cid_forward,
        cid_backward,
        cid_polarized_90,
        cid_depolarized_90,
    }
}

/// Raman optical activity at the laser frequency `omega` (Eh) about the
/// gauge origin `origin` (bohr): the SCF, the tensor derivatives of
/// [`roa_tensor_derivatives`], the analytic Hessian's Eckart-projected
/// modes, and per mode the invariants and CIDs of theory §27.4.
///
/// # Errors
/// As [`roa_tensor_derivatives`], plus everything the analytic Hessian
/// refuses.
pub fn raman_optical_activity(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    omega: f64,
    origin: [f64; 3],
    dynamic: &DynamicPolarizabilityOptions,
    config: &ResponseSolverConfig,
) -> Result<RamanOpticalActivity> {
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    let derivatives = roa_tensor_derivatives(
        calculator,
        molecule,
        options,
        &mut generated,
        omega,
        origin,
        dynamic,
        config,
    )?;
    let hessian = crate::hessian::analytic_hessian_report(calculator, molecule, options)?;
    let harmonic = harmonic_modes(&hessian.cartesian, molecule, RigidBodyTreatment::Project)?;
    let nat = molecule.len();
    let n = 3 * nat;
    let mut inverse_sqrt_mass = Vec::with_capacity(n);
    for atom in molecule.atoms() {
        let mass = atomic_mass(atom.atomic_number)?;
        for _ in 0..3 {
            inverse_sqrt_mass.push(1.0 / mass.sqrt());
        }
    }
    let mut modes = Vec::with_capacity(n);
    for index in 0..harmonic.frequencies_cm.len() {
        let vector = &harmonic.eigenvectors[index];
        let mut alpha_q = [[0.0f64; 3]; 3];
        let mut g_prime_q = [[0.0f64; 3]; 3];
        let mut a_q = [[[0.0f64; 3]; 3]; 3];
        for i in 0..n {
            let weight = vector[i] * inverse_sqrt_mass[i];
            for a in 0..3 {
                for b in 0..3 {
                    alpha_q[a][b] += derivatives.dalpha_dr[i][a][b] * weight;
                    g_prime_q[a][b] += derivatives.dg_prime_dr[i][a][b] * weight;
                    for c in 0..3 {
                        a_q[a][b][c] += derivatives.ddipole_quadrupole_dr[i][a][b][c] * weight;
                    }
                }
            }
        }
        modes.push(mode_record(
            harmonic.frequencies_cm[index],
            harmonic.rigid_body[index],
            omega,
            alpha_q,
            g_prime_q,
            a_q,
        ));
    }
    let mut warnings = derivatives.warnings.clone();
    for line in hessian.warnings.iter().chain(harmonic.warnings.iter()) {
        if !warnings.contains(line) {
            warnings.push(line.clone());
        }
    }
    let converged = derivatives.converged && hessian.converged;
    Ok(RamanOpticalActivity {
        omega,
        origin,
        lowest_excitation: derivatives.lowest_excitation,
        modes,
        max_residual: derivatives.max_residual,
        hessian_converged: hessian.converged,
        converged,
        derivatives,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    fn mode_observables(mode: &RoaMode) -> ([f64; 3], [f64; 8]) {
        (
            [mode.alpha_squared, mode.beta_alpha_squared, mode.raman_activity],
            [mode.alpha_g, mode.beta_g_squared, mode.beta_a_squared, mode.roa_backward,
             mode.cid_forward, mode.cid_backward, mode.cid_polarized_90, mode.cid_depolarized_90],
        )
    }

    #[test]
    fn raman_is_even_and_optical_activity_is_odd_under_reflection() {
        let alpha = [[2.0,0.1,0.2],[0.1,1.0,0.3],[0.2,0.3,4.0]];
        let g = [[0.01,0.02,-0.01],[0.03,-0.04,0.02],[0.01,0.01,0.05]];
        let mut quadrupole = [[[0.0;3];3];3];
        for (i,j,k,v) in [(0,1,2,0.08),(1,2,0,-0.06),(2,0,1,0.04)] {
            quadrupole[i][j][k]=v;
            quadrupole[i][k][j]=v;
        }
        let original = mode_record(1000.0,false,0.125,alpha,g,quadrupole);
        let sign = [-1.0,1.0,1.0];
        let even = std::array::from_fn(|i| std::array::from_fn(|j| sign[i]*sign[j]*alpha[i][j]));
        let axial = std::array::from_fn(|i| std::array::from_fn(|j| -sign[i]*sign[j]*g[i][j]));
        let odd = std::array::from_fn(|i| std::array::from_fn(|j| std::array::from_fn(|k| {
            sign[i]*sign[j]*sign[k]*quadrupole[i][j][k]
        })));
        let reflected = mode_record(1000.0,false,0.125,even,axial,odd);
        let changed_phase = mode_record(
            1000.0,false,0.125,alpha.map(|r| r.map(|v| -v)),g.map(|r| r.map(|v| -v)),
            quadrupole.map(|m| m.map(|r| r.map(|v|-v))),
        );
        let reference = mode_observables(&original);
        let flipped = mode_observables(&reflected);
        assert!(original.beta_a_squared.abs() > 1.0e-4 && original.alpha_g.abs()>1.0e-4);
        assert!(reference.1[4..].iter().all(|&v| v.is_finite() && v != 0.0));
        assert_eq!(flipped.0,reference.0);
        assert_eq!(flipped.1,reference.1.map(|v| -v));
        assert_eq!(mode_observables(&changed_phase),reference);
        println!("ROA reflection exact for {} invariants, quadrupolar invariant {:.12e}", reference.1.len(),original.beta_a_squared);
    }

    #[test]
    fn tiny_bright_mode_keeps_its_circular_intensity_differences() {
        let alpha = [[1.0,0.0,0.0],[0.0,2.0,0.0],[0.0,0.0,4.0]];
        let g = [[0.1,0.0,0.0],[0.0,0.2,0.0],[0.0,0.0,0.3]];
        let quadrupole = [[[0.0;3];3];3];
        let reference = mode_record(1000.0,false,0.125,alpha,g,quadrupole);
        assert!((reference.raman_activity-294.0).abs()<1.0e-13);
        assert_eq!(reference.beta_alpha_squared,7.0);
        let (_, optical) = mode_observables(&reference);
        assert!(optical[4..].iter().all(|&v| v != 0.0));
        let mut worst = 0.0_f64;
        for power in [-20,-60,-500] {
            let amplitude = 2.0_f64.powi(power);
            let scaled = mode_record(1000.0,false,0.125,alpha.map(|r| r.map(|v|v*amplitude)),
                g.map(|r| r.map(|v|v*amplitude)),quadrupole);
            let (raman,intensities) = mode_observables(&scaled);
            let (baseline, _) = mode_observables(&reference);
            assert!(scaled.raman_activity>0.0);
            for (actual, exact) in raman.into_iter().zip(baseline)
                .chain(intensities[..4].iter().copied().zip(optical[..4].iter().copied()))
            {
                if exact == 0.0 {
                    assert_eq!(actual,0.0);
                } else {
                    worst=worst.max((actual/2.0_f64.powi(2*power)/exact-1.0).abs());
                }
            }
            for (actual, exact) in intensities[4..].iter().copied().zip(optical[4..].iter().copied()) {
                worst=worst.max((actual/exact-1.0).abs());
            }
        }
        let exact_dark = mode_record(1000.0,false,0.125,[[0.0;3];3],[[0.0;3];3],quadrupole);
        assert_eq!(mode_observables(&exact_dark),([0.0;3],[0.0;8]));
        assert!(worst<3.0e-12);
        println!("ROA brightness scaling maximum relative difference {worst:.3e}");
    }

    #[test]
    fn near_isotropic_derivatives_keep_their_depolarized_signal_under_scaling() {
        let d = 2.0_f64.powi(-26);
        for scale in [1.0, 2.0_f64.powi(-60)] {
            let alpha = [[scale,0.0,0.0],[0.0,scale,0.0],[0.0,0.0,scale*(1.0+d)]];
            let g = alpha.map(|row| row.map(|a| a / 1024.0));
            let mode = super::mode_record(1000.0,false,0.1,alpha,g,[[[0.;3];3];3]);
            assert_eq!(mode.beta_alpha_squared, (scale*d).powi(2));
            assert_eq!(mode.beta_g_squared, (scale*d).powi(2) / 1024.0);
            let expected = 2.0 / (1024.0 * super::SPEED_OF_LIGHT_AU);
            assert!((mode.cid_depolarized_90-expected).abs() < 1e-19);
        }
    }

    use super::*;
    use crate::magnetic::optical_activity;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// H2O2 at a 90 degree HOOH dihedral (bohr): the chiral fixture of §26.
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

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.2217],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.4309, -0.8867],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.4309, -0.8867],
                },
            ],
            0,
        )
        .expect("water")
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

    fn displaced(molecule: &Molecule, coordinate: usize, step: f64) -> Molecule {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        Molecule::new(atoms, molecule.total_charge()).expect("displaced")
    }

    fn max_abs<const N: usize>(rows: &[[f64; N]]) -> f64 {
        rows.iter()
            .flat_map(|r| r.iter())
            .fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    /// GATE 2: the AO contractions (27.2) against §26's `vo` sums at the
    /// reference geometry — an identity — and the structure of `A`.
    #[test]
    fn the_reference_contractions_reproduce_the_optical_activity_tensors() {
        let calc = calculator();
        let molecule = hooh();
        let opts = options();
        let origin = [0.1, -0.2, 0.3];
        let omega = 0.02;
        let dynamic = DynamicPolarizabilityOptions::default();
        let mut generated = calc
            .generate_scf_state(&molecule, opts.clone())
            .expect("SCF");
        let oa = optical_activity(&mut generated, &opts, &[omega], origin, &dynamic, &tight())
            .expect("G'");
        let mut generated = calc
            .generate_scf_state(&molecule, opts.clone())
            .expect("SCF");
        let roa = roa_tensor_derivatives(
            &calc,
            &molecule,
            &opts,
            &mut generated,
            omega,
            origin,
            &dynamic,
            &tight(),
        )
        .expect("ROA derivatives");
        assert!(roa.converged, "unconverged: {:?}", roa.warnings);
        let at = &oa.at[0];
        let scale_g = SPEED_OF_LIGHT_AU * max_abs(&at.g_prime);
        let scale_a = max_abs(&at.alpha_length);
        let scale_q = at
            .dipole_quadrupole
            .iter()
            .map(|r| max_abs(r))
            .fold(0.0_f64, f64::max);
        assert!(
            scale_g > 1e-6 && scale_a > 1e-2 && scale_q > 1e-2,
            "vacuous reference"
        );
        for a in 0..3 {
            for b in 0..3 {
                // Two INDEPENDENT paired solves (section 26's and this module's,
                // both to 1e-12) agree to the solver level, ~1e-10 of the scale.
                assert!(
                    (roa.g_prime[a][b] - SPEED_OF_LIGHT_AU * at.g_prime[a][b]).abs()
                        <= 1e-9 * scale_g,
                    "G'[{a}][{b}]: {:+.12e} vs {:+.12e}",
                    roa.g_prime[a][b],
                    SPEED_OF_LIGHT_AU * at.g_prime[a][b]
                );
                // alpha is origin independent for a neutral closed shell:
                // section 26 takes r about the coordinate origin, this
                // module about O.
                assert!(
                    (roa.alpha[a][b] - at.alpha_length[a][b]).abs() <= 1e-9 * scale_a,
                    "alpha[{a}][{b}]: {:+.12e} vs {:+.12e}",
                    roa.alpha[a][b],
                    at.alpha_length[a][b]
                );
                for c in 0..3 {
                    assert!(
                        (roa.dipole_quadrupole[a][b][c] - at.dipole_quadrupole[a][b][c]).abs()
                            <= 1e-9 * scale_q,
                        "A[{a}][{b}][{c}]"
                    );
                    assert!(
                        (roa.dipole_quadrupole[a][b][c] - roa.dipole_quadrupole[a][c][b]).abs()
                            <= 1e-13 * scale_q,
                        "A not symmetric in bc"
                    );
                }
            }
            let trace: f64 = (0..3).map(|b| roa.dipole_quadrupole[a][b][b]).sum();
            assert!(
                trace.abs() <= 1e-13 * scale_q,
                "A not traceless: {trace:.3e}"
            );
        }
        println!(
            "reference: |alpha| {scale_a:.3e}, |G'| {scale_g:.3e}, |A| {scale_q:.3e} at omega = {omega}"
        );
    }

    /// GATE 1: the analytic Cartesian derivatives of the three tensors
    /// against Richardson-arbitrated central differences of §26's
    /// `optical_activity` along two nuclear coordinates of the chiral H2O2
    /// (an H along x, which moves the chiral frame; an O along z, the O–O
    /// bond), at a fixed off-centre origin, every component: the even sector
    /// (`alpha`, `A`) tests the source line of (27.8), `G'` the odd sector
    /// (27.7)–(27.10) on top of it.
    #[test]
    fn the_analytic_nuclear_derivatives_match_richardson_differences_of_the_tensors() {
        let calc = calculator();
        let molecule = hooh();
        let opts = options();
        let origin = [0.1, -0.2, 0.3];
        let omega = 0.02;
        let dynamic = DynamicPolarizabilityOptions::default();
        let mut generated = calc
            .generate_scf_state(&molecule, opts.clone())
            .expect("SCF");
        let roa = roa_tensor_derivatives(
            &calc,
            &molecule,
            &opts,
            &mut generated,
            omega,
            origin,
            &dynamic,
            &tight(),
        )
        .expect("ROA derivatives");
        assert!(roa.converged, "unconverged: {:?}", roa.warnings);
        // h = 1e-2 bohr: the h^2 term of a smooth component (~3e-6 |f'''|) sits
        // two orders above the SCF/solver noise of the differences (~1e-8 |f|),
        // so the convergence ratio is RESOLVED for components with |f'''/f| >= 0.1,
        // while the Richardson remainder (h^4) stays far below the gap tolerance.
        let h = 1.0e-2;
        for &coordinate in &[6usize, 2usize] {
            let evaluate = |step: f64| -> ([[f64; 3]; 3], [[f64; 3]; 3], [[[f64; 3]; 3]; 3]) {
                let displaced = displaced(&molecule, coordinate, step);
                let mut state = calc
                    .generate_scf_state(&displaced, opts.clone())
                    .expect("SCF");
                let oa = optical_activity(&mut state, &opts, &[omega], origin, &dynamic, &tight())
                    .expect("G'");
                let at = &oa.at[0];
                (
                    at.alpha_length,
                    at.g_prime.map(|row| row.map(|g| SPEED_OF_LIGHT_AU * g)),
                    at.dipole_quadrupole,
                )
            };
            // Six evaluations, shared by every component: the central differences
            // at h, h/2, h/4, the Richardson value (4 d_{h/2} - d_h)/3 and the
            // convergence ratio, exactly as `jet::richardson_arbitrated` forms them;
            // the ratio window is asserted per component ABOVE the noise floor
            // (a component that vanishes by symmetry has a 0/0 ratio and is
            // gated on its gap alone).
            let steps = [h, -h, 0.5 * h, -0.5 * h, 0.25 * h, -0.25 * h];
            let samples: Vec<_> = steps.iter().map(|&s| evaluate(s)).collect();
            let sampled = |pick: &dyn Fn(
                &([[f64; 3]; 3], [[f64; 3]; 3], [[[f64; 3]; 3]; 3]),
            ) -> f64|
             -> (f64, f64, f64) {
                let t: Vec<f64> = samples.iter().map(pick).collect();
                let d_h = (t[0] - t[1]) / (2.0 * h);
                let d_h2 = (t[2] - t[3]) / h;
                let d_h4 = (t[4] - t[5]) / (0.5 * h);
                let richardson = (4.0 * d_h2 - d_h) / 3.0;
                let ratio = (d_h - d_h2) / (d_h2 - d_h4);
                (richardson, ratio, (d_h2 - d_h4).abs())
            };
            let gate = |name: &str, analytic: f64, estimate: (f64, f64, f64), scale: f64| {
                let (richardson, ratio, curvature) = estimate;
                assert!(richardson.is_finite(), "{name}: non-finite difference");
                let gap = (richardson - analytic).abs();
                // The ratio is arbitrated where the h^2 term is RESOLVED above the
                // SCF noise of the differences; a component whose curvature is
                // below 1e-4 of its value is gated on its gap alone.
                let resolvable = curvature >= 3e-7 * analytic.abs();
                if analytic.abs() > 1e-2 * scale && resolvable {
                    assert!(
                        (3.5..=4.5).contains(&ratio),
                        "{name} (coordinate {coordinate}): Richardson ratio {ratio:.3} outside \
                         [3.5, 4.5]; analytic {analytic:+.6e}, FD {richardson:+.6e}"
                    );
                }
                assert!(
                    gap <= 2e-6 * scale,
                    "{name} (coordinate {coordinate}): analytic {analytic:+.10e} vs Richardson \
                     {richardson:+.10e} (gap {gap:.3e} on scale {scale:.3e}, ratio {ratio:.3})"
                );
                gap
            };
            let scale_a = max_abs(&roa.dalpha_dr[coordinate]);
            let scale_g = max_abs(&roa.dg_prime_dr[coordinate]);
            let scale_q = roa.ddipole_quadrupole_dr[coordinate]
                .iter()
                .map(|r| max_abs(r))
                .fold(0.0_f64, f64::max);
            assert!(
                scale_a > 1e-3 && scale_g > 1e-7 && scale_q > 1e-3,
                "vacuous derivatives at coordinate {coordinate}: {scale_a:.3e} {scale_g:.3e} {scale_q:.3e}"
            );
            let mut worst = [0.0f64; 3];
            let mut windowed = 0usize;
            for a in 0..3 {
                for b in 0..3 {
                    for (value, estimate, scale) in [
                        (
                            roa.dalpha_dr[coordinate][a][b],
                            sampled(&|s| s.0[a][b]),
                            scale_a,
                        ),
                        (
                            roa.dg_prime_dr[coordinate][a][b],
                            sampled(&|s| s.1[a][b]),
                            scale_g,
                        ),
                    ] {
                        if value.abs() > 1e-2 * scale && estimate.2 >= 3e-7 * value.abs() {
                            windowed += 1;
                        }
                    }
                    let ga = gate(
                        &format!("d alpha[{a}][{b}]"),
                        roa.dalpha_dr[coordinate][a][b],
                        sampled(&|s| s.0[a][b]),
                        scale_a,
                    );
                    let gg = gate(
                        &format!("d G'[{a}][{b}]"),
                        roa.dg_prime_dr[coordinate][a][b],
                        sampled(&|s| s.1[a][b]),
                        scale_g,
                    );
                    worst[0] = worst[0].max(ga / scale_a);
                    worst[1] = worst[1].max(gg / scale_g);
                    for c in 0..3 {
                        let gq = gate(
                            &format!("d A[{a}][{b}][{c}]"),
                            roa.ddipole_quadrupole_dr[coordinate][a][b][c],
                            sampled(&|s| s.2[a][b][c]),
                            scale_q,
                        );
                        worst[2] = worst[2].max(gq / scale_q);
                    }
                }
            }
            assert!(
                windowed >= 4,
                "only {windowed} components carried a resolvable ratio"
            );
            println!(
                "coordinate {coordinate}: worst relative gaps alpha {:.3e}, G' {:.3e}, A {:.3e} \
                 (scales {scale_a:.3e}, {scale_g:.3e}, {scale_q:.3e}; {windowed} ratios in the window)",
                worst[0], worst[1], worst[2]
            );
        }
    }

    /// GATE 3: on water every ROA invariant is a structural zero per mode
    /// (each bounded by the same sum taken with absolute values, i.e. the
    /// scale it cancels from), while the Raman side is not.
    #[test]
    fn the_roa_invariants_vanish_on_an_achiral_molecule() {
        let calc = calculator();
        let molecule = water();
        let opts = options();
        let omega = 0.02;
        let roa = raman_optical_activity(
            &calc,
            &molecule,
            &opts,
            omega,
            [0.0, 0.0, 0.0],
            &DynamicPolarizabilityOptions::default(),
            &tight(),
        )
        .expect("ROA");
        assert!(roa.converged, "unconverged: {:?}", roa.warnings);
        assert_eq!(roa.modes.len(), 9);
        let mut vibrations = 0usize;
        for mode in &roa.modes {
            if mode.rigid_body {
                continue;
            }
            vibrations += 1;
            let alpha = &mode.alpha_q;
            let g = &mode.g_prime_q;
            // The scale each pseudoscalar cancels from is the product of the
            // WHOLE tensors: on a symmetric geometry the individual terms of the
            // invariant (a trace, an epsilon-filtered sum) are themselves
            // symmetry zeros, so their absolute sums would be a noise floor and
            // not a scale.
            let size_alpha: f64 = alpha.iter().flatten().map(|v| v.abs()).sum();
            let size_g: f64 = g.iter().flatten().map(|v| v.abs()).sum();
            let size_a: f64 = mode
                .dipole_quadrupole_q
                .iter()
                .flatten()
                .flatten()
                .map(|v| v.abs())
                .sum();
            let scale_ag = size_alpha * size_g / 9.0;
            let scale_bg = 2.0 * size_alpha * size_g;
            let scale_ba = 0.5 * omega * size_alpha * size_a;
            assert!(mode.raman_activity > 0.0, "vacuous Raman activity");
            assert!(
                mode.alpha_g.abs() <= 1e-9 * scale_ag.max(1e-300),
                "alpha G' = {:+.3e} on scale {:.3e} at {:.1} cm-1",
                mode.alpha_g,
                scale_ag,
                mode.frequency_cm
            );
            assert!(
                mode.beta_g_squared.abs() <= 1e-9 * scale_bg.max(1e-300),
                "beta(G')^2 = {:+.3e} on scale {:.3e} at {:.1} cm-1",
                mode.beta_g_squared,
                scale_bg,
                mode.frequency_cm
            );
            assert!(
                mode.beta_a_squared.abs() <= 1e-9 * scale_ba.max(1e-300),
                "beta(A)^2 = {:+.3e} on scale {:.3e} at {:.1} cm-1",
                mode.beta_a_squared,
                scale_ba,
                mode.frequency_cm
            );
            println!(
                "water {:8.1} cm-1: Raman {:.3e}, alphaG' {:+.2e}/{:.2e}, beta(G')^2 {:+.2e}/{:.2e}, \
                 beta(A)^2 {:+.2e}/{:.2e}",
                mode.frequency_cm,
                mode.raman_activity,
                mode.alpha_g,
                scale_ag,
                mode.beta_g_squared,
                scale_bg,
                mode.beta_a_squared,
                scale_ba
            );
        }
        assert_eq!(vibrations, 3);
    }

    /// GATE 4: the chiral H2O2 has non-vacuous CIDs of both signs across its
    /// six vibrations, and the origin dependence of the per-mode ROA
    /// invariants is MEASURED for a 1-bohr shift.
    #[test]
    fn the_chiral_molecule_has_nonvacuous_cids_and_the_origin_dependence_is_measured() {
        let calc = calculator();
        let molecule = hooh();
        let opts = options();
        let omega = 0.02;
        let dynamic = DynamicPolarizabilityOptions::default();
        let at_origin = raman_optical_activity(
            &calc,
            &molecule,
            &opts,
            omega,
            [0.0, 0.0, 0.0],
            &dynamic,
            &tight(),
        )
        .expect("ROA");
        let shifted = raman_optical_activity(
            &calc,
            &molecule,
            &opts,
            omega,
            [1.0, 0.0, 0.0],
            &dynamic,
            &tight(),
        )
        .expect("ROA shifted");
        assert!(at_origin.converged && shifted.converged);
        assert_eq!(at_origin.modes.len(), 12);
        let mut reflected = molecule.atoms().to_vec();
        for atom in &mut reflected {
            atom.position[0] = -atom.position[0];
        }
        let mirror = raman_optical_activity(
            &calc,
            &Molecule::new(reflected, 0).unwrap(),
            &opts,
            omega,
            [0.0; 3],
            &dynamic,
            &tight(),
        )
        .unwrap();
        assert!(mirror.converged);
        for (left, right) in at_origin
            .modes
            .iter()
            .zip(&mirror.modes)
            .filter(|(m, _)| !m.rigid_body)
        {
            assert!(
                (left.raman_activity - right.raman_activity).abs()
                    < 1e-7 * left.raman_activity.max(1e-12)
            );
            for (x, y) in [
                (left.cid_forward, right.cid_forward),
                (left.cid_backward, right.cid_backward),
                (left.cid_polarized_90, right.cid_polarized_90),
                (left.cid_depolarized_90, right.cid_depolarized_90),
            ] {
                assert!(
                    (x + y).abs() < 1e-8 * x.abs().max(1e-4),
                    "mirror CID {x:e} {y:e}"
                );
            }
        }
        let mut vibrations = 0usize;
        let mut nonvacuous = 0usize;
        let mut worst_shift = 0.0f64;
        for (mode, other) in at_origin.modes.iter().zip(shifted.modes.iter()) {
            if mode.rigid_body {
                continue;
            }
            vibrations += 1;
            assert!(mode.cid_backward.is_finite() && mode.cid_backward.abs() < 1.0);
            if mode.cid_backward.abs() > 1e-7 {
                nonvacuous += 1;
            }
            // The backscattering numerator's origin dependence, relative to
            // the mode's own Raman activity so that a near-zero mode does not
            // dominate the report.
            let denominator = mode.raman_activity.max(1e-300);
            let shift = (mode.roa_backward - other.roa_backward).abs() / denominator;
            worst_shift = worst_shift.max(shift);
            println!(
                "H2O2 {:8.1} cm-1: Raman {:.3e}, Delta(180) {:+.3e} (shifted origin {:+.3e}), \
                 Delta(0) {:+.3e}, Delta_x(90) {:+.3e}, Delta_z(90) {:+.3e}",
                mode.frequency_cm,
                mode.raman_activity,
                mode.cid_backward,
                other.cid_backward,
                mode.cid_forward,
                mode.cid_polarized_90,
                mode.cid_depolarized_90
            );
        }
        assert_eq!(vibrations, 6);
        assert!(
            nonvacuous >= 3,
            "only {nonvacuous} vibrations carry a CID above 1e-7"
        );
        assert!(worst_shift.is_finite());
        println!(
            "origin dependence of Delta(180) for a 1-bohr shift: worst {worst_shift:.3e} (measured, \
             a finite-basis length-gauge artefact, theory 27.3)"
        );
    }
    #[test]
    fn backward_cid_combines_magnetic_and_quadrupole_terms_in_atomic_units() {
        let mut alpha = [[0.0; 3]; 3];
        alpha[0][0] = 1.0;
        for (moment, quadrupole, expected) in [(1.0, 0.0, 24.0), (0.0, 4.0, 8.0), (1.0, -12.0, 0.0)]
        {
            let mut g = [[0.0; 3]; 3];
            g[0][0] = moment;
            let mut a = [[[0.0; 3]; 3]; 3];
            a[1][2][0] = quadrupole;
            a[1][0][2] = quadrupole;
            let record = mode_record(1000.0, false, 0.5, alpha, g, a);
            assert!((record.raman_activity - 12.0).abs() < 1e-13);
            assert!((record.cid_backward - expected / (12.0 * SPEED_OF_LIGHT_AU)).abs() < 1e-14);
        }
    }
}
